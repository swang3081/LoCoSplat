"""Build both encoders from their hydra configs and run forward+backward on a
synthetic batch. Run: python tests/smoke_encoder_ngp.py [volsplat|volsplat_ngp] [hydra overrides...]
"""

import sys
from pathlib import Path

import torch
from hydra import compose, initialize
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_typed_root_config  # noqa: E402
from src.model.encoder import get_encoder  # noqa: E402


def synthetic_context(b=1, v=6, h=128, w=128, device="cuda"):
    intr = torch.eye(3, device=device).expand(b, v, 3, 3).clone()
    intr[..., 0, 0] = 0.8
    intr[..., 1, 1] = 0.8
    intr[..., 0, 2] = 0.5
    intr[..., 1, 2] = 0.5
    extr = torch.eye(4, device=device).expand(b, v, 4, 4).clone()
    extr[..., 0, 3] = torch.linspace(0, 0.5, v, device=device)
    return {
        "image": torch.rand(b, v, 3, h, w, device=device),
        "intrinsics": intr,
        "extrinsics": extr,
        "near": torch.full((b, v), 0.5, device=device),
        "far": torch.full((b, v), 100.0, device=device),
    }


def main():
    exp = sys.argv[1] if len(sys.argv) > 1 else "re10k_ngp"
    with initialize(version_base=None, config_path="../config"):
        cfg = compose(
            config_name="main", overrides=[f"+experiment={exp}", *sys.argv[2:]]
        )
    cfg = load_typed_root_config(cfg)
    enc_cfg = cfg.model.encoder
    print("encoder cfg type:", type(enc_cfg).__name__, "name:", enc_cfg.name)

    device = "cuda"
    encoder, _ = get_encoder(enc_cfg)
    encoder = encoder.to(device)
    n_params = sum(p.numel() for p in encoder.parameters())
    print(f"params: {n_params/1e6:.2f}M")

    ctx = synthetic_context(device=device)
    out = encoder(ctx, global_step=0)
    g = out["gaussians"]
    print("gaussians:", g.means.shape, "depths:", out["depths"].shape,
          "intermediate:", "intermediate_gaussians" in out)
    loss = (
        g.means.square().mean()
        + g.opacities.mean()
        + g.harmonics.square().mean()
        + g.covariances.square().mean()
    )
    if "intermediate_gaussians" in out:
        ig = out["intermediate_gaussians"]
        loss = loss + ig.means.square().mean() + ig.opacities.mean()
    loss.backward()
    grads = sum(
        1 for p in encoder.parameters() if p.grad is not None and p.grad.abs().sum() > 0
    )
    total = sum(1 for _ in encoder.parameters())
    print(f"params with nonzero grad: {grads}/{total}")
    for name in ["level_proj", "grid_decoder", "gaussian_head", "gaussian_regressor"]:
        mod = getattr(encoder, name, None)
        if mod is None:
            continue
        got = any(p.grad is not None and p.grad.abs().sum() > 0 for p in mod.parameters())
        print(f"  grad through {name}: {got}")
    print(f"peak mem: {torch.cuda.max_memory_allocated()/1024**3:.2f} GiB")
    print("SMOKE_OK")


if __name__ == "__main__":
    main()
