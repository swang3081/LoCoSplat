"""Feed-forward 3DGS from a folder of posed images with a released LoCoSplat checkpoint.

Input folder layout:
  images/view_000.png, view_001.png, ...   (all the same size)
  cameras.npz with
      c2w          [V,4,4]  camera-to-world, OpenCV axes (x right, y down, z forward), metres
      intrinsics   [V,3,3]  in pixels
      image_width, image_height  (ints)

Writes to --out:
  gaussians_world.ply         3DGS ply in the input world frame (view 0 camera frame, meters)
  render_ctx_*.png            re-rendered input views;  depth_*.png; render_novel_*.png
  grid_inputs_vs_renders.png  meta.json

Usage (from the repository root):
  JAXTYPING_DISABLE=1 CUDA_VISIBLE_DEVICES=0 python demo/run_custom_views.py \
      --input /path/to/my_scene --out outputs/my_scene --shape 256 256 \
      --ckpt models/locosplat_re10k_6v.ckpt
The network input shape (--shape H W, e.g. 256 256 or 256 448) is what the images are
centre-cropped / resized to; near/far are in the same units as the poses.
"""
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import repeat
from hydra import compose, initialize
from PIL import Image
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation as R
from torchvision.utils import save_image

from src.config import load_typed_root_config
from src.dataset.shims.crop_shim import apply_crop_shim_to_views
from src.global_cfg import set_cfg
from src.loss import get_losses
from src.misc.step_tracker import StepTracker
from src.model.decoder import get_decoder
from src.model.encoder import get_encoder
from src.model.model_wrapper import ModelWrapper

# exact configuration of the released RealEstate10K checkpoints
RT_V1_OVERRIDES = [
    "+experiment=locosplat_re10k",
    "dataset.num_context_views=6",
]
RT_V1_CKPT = "models/locosplat_re10k_6v.ckpt"


def load_views(input_dir: Path):
    cams = np.load(input_dir / "cameras.npz")
    c2w = torch.from_numpy(cams["c2w"]).float()
    K = cams["intrinsics"].astype(np.float32)
    W, H = int(cams["image_width"]), int(cams["image_height"])
    k_norm = K.copy()
    k_norm[:, 0, :] /= W
    k_norm[:, 1, :] /= H
    names = sorted(p.name for p in (input_dir / "images").glob("view_*.png"))
    assert len(names) == c2w.shape[0], (names, c2w.shape)
    images = []
    for n in names:
        img = np.asarray(Image.open(input_dir / "images" / n).convert("RGB"), dtype=np.float32) / 255.0
        assert img.shape[:2] == (H, W)
        images.append(torch.from_numpy(img).permute(2, 0, 1))
    return torch.stack(images), c2w, torch.from_numpy(k_norm), names, (H, W)


def cov_to_scale_rot(cov: torch.Tensor):
    """[G,3,3] world covariances -> scales [G,3] (std, m) and rotation quats xyzw [G,4]."""
    # batched eigh on the CPU in float64: robust for hundreds of thousands of
    # 3x3 matrices (the batched cuSOLVER path can fail on large batches)
    cov = 0.5 * (cov + cov.transpose(-1, -2)).double().cpu()
    evals, evecs = torch.linalg.eigh(cov)
    evals = evals.clamp(min=1e-14)
    # make a proper rotation (det +1)
    det = torch.linalg.det(evecs)
    evecs[det < 0, :, 0] *= -1
    scales = evals.sqrt().float()
    quats = R.from_matrix(evecs.numpy()).as_quat()  # xyzw
    return scales, quats


def export_ply_world(means, scales, quats_xyzw, dc_sh, opacities, path: Path):
    x, y, z, w = quats_xyzw.T
    rot_wxyz = np.stack((w, x, y, z), axis=-1)
    attrs = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
             "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    el = np.empty(means.shape[0], dtype=[(a, "f4") for a in attrs])
    data = np.concatenate([means, np.zeros_like(means), dc_sh,
                           np.log(opacities / (1 - opacities))[:, None], np.log(scales), rot_wxyz], axis=1)
    el[:] = list(map(tuple, data.astype(np.float32)))
    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(el, "vertex")]).write(str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpt", default=RT_V1_CKPT)
    ap.add_argument("--shape", type=int, nargs=2, default=[256, 256])
    ap.add_argument("--near", type=float, default=0.5)
    ap.add_argument("--far", type=float, default=100.0)
    ap.add_argument("--opacity_min", type=float, default=0.0)
    ap.add_argument("--novel", type=float, nargs="*", default=[-0.3, 0.3, 0.6],
                    help="novel cameras: view-0 pose translated along its x axis by these meters, "
                         "plus a 20-degree yaw pair")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    with initialize(version_base=None, config_path="../config"):
        cfg_dict = compose(config_name="main", overrides=RT_V1_OVERRIDES + [
            f"dataset.image_shape=[{args.shape[0]},{args.shape[1]}]",
            f"checkpointing.pretrained_model={args.ckpt}",
            "mode=test", "wandb.mode=disabled", f"output_dir={args.out}",
        ])
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)
    encoder, encoder_visualizer = get_encoder(cfg.model.encoder)
    model = ModelWrapper(cfg.optimizer, cfg.test, cfg.train, encoder, encoder_visualizer,
                         get_decoder(cfg.model.decoder, cfg.dataset), get_losses(cfg.loss), StepTracker())
    sd = torch.load(args.ckpt, map_location="cpu")
    sd = sd.get("state_dict", sd)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad = [k for k in missing if "lpips" not in k]
    print(f"loaded {args.ckpt}: missing={len(missing)} (non-lpips {len(bad)}) unexpected={len(unexpected)}")
    assert not bad, bad[:10]
    if unexpected:
        print("unexpected keys (first 5):", unexpected[:5])
    model = model.cuda().eval()

    images, c2ws, ks, names, (H0, W0) = load_views(args.input)
    v = images.shape[0]
    ctx = {
        "image": images[None], "extrinsics": c2ws[None], "intrinsics": ks[None],
        "near": torch.full((1, v), args.near), "far": torch.full((1, v), args.far),
        "index": torch.arange(v)[None],
    }
    ctx = apply_crop_shim_to_views(ctx, tuple(args.shape))
    ctx = {k: t.cuda() for k, t in ctx.items()}
    h, w = ctx["image"].shape[-2:]
    print(f"{v} views, network input {h}x{w}, normalized K[0]:\n{ctx['intrinsics'][0,0].cpu().numpy()}")
    for i in range(v):
        save_image(ctx["image"][0, i], args.out / f"input_ctx_{i}.png")

    dump = {}
    with torch.no_grad():
        gaussians = model.encoder(ctx, 0, deterministic=True, visualization_dump=dump)
    if isinstance(gaussians, dict):
        gaussians = gaussians["gaussians"]
    G = gaussians.means.shape[1]
    print(f"{G} Gaussians; dump keys: {list(dump.keys())}")
    if "depth" in dump:
        d = dump["depth"][0]
        while d.dim() > 3:
            d = d[..., 0]
        print("depth range per view:", [(round(float(x.min()), 3), round(float(x.max()), 3)) for x in d],
              "median", round(float(d.median()), 3))
        for i in range(v):
            inv = 1 / d[i]
            inv = (inv - inv.min()) / (inv.max() - inv.min() + 1e-8)
            save_image(inv[None].repeat(3, 1, 1), args.out / f"depth_ctx_{i}.png")
        np.save(args.out / "depth_ctx.npy", d.cpu().numpy())

    decoder = model.decoder
    with torch.no_grad():
        renders = decoder(gaussians, ctx["extrinsics"], ctx["intrinsics"], ctx["near"], ctx["far"], (h, w)).color[0]
        psnrs = []
        for i in range(v):
            save_image(renders[i], args.out / f"render_ctx_{i}.png")
            psnrs.append(float(-10 * torch.log10(F.mse_loss(renders[i], ctx["image"][0, i]))))
            print(f"ctx view {i} ({names[i]}): re-render PSNR {psnrs[-1]:.2f} dB")
        top = torch.cat(list(ctx["image"][0]), dim=-1)
        bot = torch.cat(list(renders), dim=-1)
        save_image(torch.cat([top, bot], dim=-2), args.out / "grid_inputs_vs_renders.png")

        # novel views: translate view 0 sideways, and yaw +-20 deg about its own axis
        novel = []
        c0 = ctx["extrinsics"][0, 0].cpu().numpy()
        for dx in args.novel:
            c = c0.copy(); c[:3, 3] += c0[:3, 0] * dx; novel.append((f"tx{dx:+.1f}m", c))
        for yaw in (-20, 20):
            th = math.radians(yaw)
            Ry = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
            c = c0.copy(); c[:3, :3] = c0[:3, :3] @ Ry; novel.append((f"yaw{yaw:+d}deg", c))
        ex = torch.tensor(np.stack([c for _, c in novel])).float()[None].cuda()
        kk = ctx["intrinsics"][:, :1].repeat(1, len(novel), 1, 1)
        nf = torch.full((1, len(novel)), args.near, device="cuda"), torch.full((1, len(novel)), args.far, device="cuda")
        nv = decoder(gaussians, ex, kk, nf[0], nf[1], (h, w)).color[0]
        for (name, _), im in zip(novel, nv):
            save_image(im, args.out / f"render_novel_{name}.png")
        save_image(torch.cat(list(nv), dim=-1), args.out / "grid_novel.png")

    # ---- ply export (world frame = input world frame); scales/rotations from the world covariances
    means = gaussians.means[0]
    opac = gaussians.opacities[0]
    keep = opac > args.opacity_min
    scales, quats = cov_to_scale_rot(gaussians.covariances[0][keep])
    dc = gaussians.harmonics[0][keep][..., 0]
    ply_path = args.out / "gaussians_world.ply"
    export_ply_world(means[keep].cpu().numpy(), scales.cpu().numpy(), quats, dc.cpu().numpy(),
                     opac[keep].clamp(1e-6, 1 - 1e-6).cpu().numpy(), ply_path)
    print(f"wrote {ply_path}: {int(keep.sum())} Gaussians, mean opacity {float(opac.mean()):.3f}, "
          f"median scale {float(scales.median()):.4f} m, bbox {means.min(0).values.cpu().numpy().round(2)} .. "
          f"{means.max(0).values.cpu().numpy().round(2)}")
    json.dump({"model": "LoCoSplat (RealEstate10K, 150k steps)", "ckpt": args.ckpt, "network_input_hw": [h, w],
               "near": args.near, "far": args.far, "num_gaussians": int(keep.sum()),
               "rerender_psnr": psnrs, "frame": "input world frame (= view_000 camera, OpenCV axes, meters)",
               "sh": "DC band only"}, open(args.out / "meta.json", "w"), indent=2)


if __name__ == "__main__":
    main()
