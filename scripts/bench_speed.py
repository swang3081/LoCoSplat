"""Pure-inference speed benchmark for LoCoSplat (and the VolSplat baseline in
this repository) on RealEstate10K, the protocol of the paper's efficiency
tables.

Protocol:
  * RE10K test split, 256x256, batch 1, official context/target indices
    (6v: assets/re10k_evaluation/evaluation_index_re10k.json,
     12v/24v: assets/re10k_evaluation/re10k_ctx_{12,24}v_tgt_8v_n50.json),
    8 target views per scene; the first --num scenes of the split (in chunk
    order) that appear in the index, after --warmup discarded scenes.
  * torch.inference_mode, cudnn.benchmark, TF32 matmul ("high") - the same
    flags src/main.py uses for evaluation.
  * Per scene: encoder = images + cameras -> Gaussians; render = the 8 target
    views. Both wall-clock with torch.cuda.synchronize() before and after.
    Reports median / mean and the peak allocated memory over the timed scenes.

Run from the repository root:
  # plain fp32
  JAXTYPING_DISABLE=1 python scripts/bench_speed.py --views 6 --ckpt models/locosplat_re10k_6v.ckpt
  # deployed path (fp16 image side, static 3D stage, whole-encoder CUDA graph)
  JAXTYPING_DISABLE=1 python scripts/bench_speed.py --views 6 --ckpt models/locosplat_re10k_6v.ckpt \
      model.encoder.encoder_half=true model.encoder.cost_volume_half=true \
      model.encoder.static_3d=true model.encoder.cuda_graph_full=true model.encoder.stream_parallel=true
  # VolSplat baseline
  JAXTYPING_DISABLE=1 python scripts/bench_speed.py --views 6 --experiment re10k --ckpt <volsplat.ckpt> \
      model.encoder.num_scales=2 model.encoder.upsample_factor=2 \
      model.encoder.lowest_feature_resolution=4 model.encoder.monodepth_vit_type=vitb
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
INDEX = {
    6: "assets/re10k_evaluation/evaluation_index_re10k.json",
    12: "assets/re10k_evaluation/re10k_ctx_12v_tgt_8v_n50.json",
    24: "assets/re10k_evaluation/re10k_ctx_24v_tgt_8v_n50.json",
}


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--views", type=int, required=True, choices=[6, 12, 24])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--experiment", default="locosplat_re10k", help="hydra +experiment name")
    p.add_argument("--data", default="datasets/re10k", help="RE10K root (contains test/)")
    p.add_argument("--num", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--out", default=None, help="write the full result (incl. per-scene times) as JSON")
    p.add_argument("--tag", default="")
    p.add_argument("overrides", nargs="*", help="extra hydra overrides")
    return p.parse_args()


def main():
    args = parse()
    sys.path.insert(0, str(ROOT))
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True

    from src.config import load_typed_root_config
    from src.dataset import get_dataset
    from src.dataset.data_module import get_data_shim
    from src.global_cfg import set_cfg
    from src.misc.step_tracker import StepTracker
    from src.model.decoder import get_decoder
    from src.model.encoder import get_encoder

    overrides = [
        f"+experiment={args.experiment}",
        f"dataset.roots=[{args.data}]",
        "dataset.test_chunk_interval=1",
        "dataset/view_sampler=evaluation",
        f"dataset.view_sampler.index_path={INDEX[args.views]}",
        f"dataset.view_sampler.num_context_views={args.views}",
        "mode=test",
        "wandb.mode=disabled",
    ] + list(args.overrides)
    with initialize_config_dir(config_dir=str(ROOT / "config"), version_base=None):
        cfg_dict = compose(config_name="main", overrides=overrides)
    OmegaConf.set_struct(cfg_dict, False)
    if "output_dir" in cfg_dict and cfg_dict.output_dir is None:
        cfg_dict.output_dir = "outputs/bench_speed_tmp"
    set_cfg(cfg_dict)
    cfg = load_typed_root_config(cfg_dict)

    encoder, _ = get_encoder(cfg.model.encoder)
    decoder = get_decoder(cfg.model.decoder, cfg.dataset)
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    enc_sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    dec_sd = {k[len("decoder."):]: v for k, v in sd.items() if k.startswith("decoder.")}
    r = encoder.load_state_dict(enc_sd, strict=False)
    print(f"[ckpt] encoder: {len(enc_sd)} keys loaded, missing={len(r.missing_keys)}, unexpected={len(r.unexpected_keys)}")
    if r.missing_keys:
        print("[ckpt] missing:", r.missing_keys[:20])
    if r.unexpected_keys:
        print("[ckpt] unexpected:", r.unexpected_keys[:20])
    if dec_sd:
        decoder.load_state_dict(dec_sd, strict=False)
    device = torch.device("cuda")
    encoder = encoder.to(device).eval()
    decoder = decoder.to(device).eval()
    data_shim = get_data_shim(encoder)

    dataset = get_dataset(cfg.dataset, "test", StepTracker())
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, num_workers=2, shuffle=False)

    def to_dev(x):
        if isinstance(x, torch.Tensor):
            return x.to(device, non_blocking=True)
        if isinstance(x, dict):
            return {k: to_dev(v) for k, v in x.items()}
        return x

    def unwrap(g):
        return g["gaussians"] if isinstance(g, dict) else g

    def count(g):
        m = g.means
        return int(m.shape[1] if m.dim() > 1 else m.shape[0])

    enc_t, ren_t, n_gs, scenes = [], [], [], []
    total = args.warmup + args.num
    with torch.inference_mode():
        for i, batch in enumerate(loader):
            if i >= total:
                break
            batch = data_shim(to_dev(batch))
            ctx, tgt = batch["context"], batch["target"]
            _, v, _, h, w = ctx["image"].shape
            assert v == args.views, (v, args.views)
            scene = batch["scene"][0]

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            g = unwrap(encoder(ctx, 0, deterministic=True))
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            out = decoder.forward(g, tgt["extrinsics"], tgt["intrinsics"], tgt["near"], tgt["far"], (h, w), depth_mode=None)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            if i == args.warmup - 1 or (args.warmup == 0 and i == 0):
                torch.cuda.reset_peak_memory_stats()
            if i >= args.warmup:
                enc_t.append((t1 - t0) * 1e3)
                ren_t.append((t2 - t1) * 1e3)
                n_gs.append(count(g))
                scenes.append(scene)
            if i % 20 == 0:
                print(f"[{i}/{total}] {scene} enc {(t1-t0)*1e3:.1f} ms render(8v) {(t2-t1)*1e3:.1f} ms gs={count(g)}", flush=True)
        peak = torch.cuda.max_memory_allocated() / 2**20
    del out

    enc, ren = np.array(enc_t), np.array(ren_t)
    res = {
        "tag": args.tag, "views": args.views, "ckpt": args.ckpt, "experiment": args.experiment,
        "overrides": list(args.overrides), "gpu": torch.cuda.get_device_name(0),
        "num_scenes": len(enc_t), "warmup": args.warmup,
        "encoder_ms_median": float(np.median(enc)), "encoder_ms_mean": float(enc.mean()), "encoder_ms_std": float(enc.std()),
        "render8_ms_median": float(np.median(ren)), "render8_ms_mean": float(ren.mean()),
        "total_ms_median": float(np.median(enc + ren)),
        "num_gaussians_mean": float(np.mean(n_gs)), "peak_mem_MB": float(peak),
        "scenes": scenes, "encoder_ms": enc_t, "render8_ms": ren_t,
    }
    print(json.dumps({k: v for k, v in res.items() if k not in ("scenes", "encoder_ms", "render8_ms")}, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
