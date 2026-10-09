"""Checkpointed sparse U-Net (with the MinkowskiEngine save_for_backward
patch) must match the direct unpatched path: outputs, gradients, and
BatchNorm running stats (updated exactly once per step).

Run: PYTHONPATH=. python tests/test_grad_checkpoint.py
"""
import types

import MinkowskiEngine as ME
import torch

from src.model.encoder.common.sparse_net import SparseUNetWithAttention
from src.model.encoder.encoder_volsplat import EncoderVolSplat

torch.manual_seed(0)
device = "cuda"

C_IN = 32
N = 20000
unet_a = SparseUNetWithAttention(C_IN, C_IN, num_blocks=4).to(device)
unet_b = SparseUNetWithAttention(C_IN, C_IN, num_blocks=4).to(device)
unet_b.load_state_dict(unet_a.state_dict())

coords = torch.unique(torch.randint(0, 300, (N, 3)), dim=0)
coords = ME.utils.batched_coordinates([coords]).to(device)
n = coords.shape[0]


def run(unet, use_ckpt):
    dummy = types.SimpleNamespace(
        cfg=types.SimpleNamespace(grad_checkpointing=use_ckpt), spare_unet=unet
    )
    torch.manual_seed(1)
    feats = torch.randn(n, C_IN, device=device, requires_grad=True)
    x = ME.SparseTensor(features=feats, coordinates=coords)
    out = EncoderVolSplat._run_sparse_unet(dummy, x)
    assert torch.equal(out.C, x.C), "output coords differ from input coords"
    loss = (out.F ** 2).mean()
    loss.backward()
    grads = [p.grad.clone() for p in unet.parameters() if p.grad is not None]
    stats = [
        (m.bn.running_mean.clone(), m.bn.running_var.clone())
        for m in unet.modules()
        if isinstance(m, ME.MinkowskiBatchNorm)
    ]
    return out.F.detach(), feats.grad.clone(), grads, stats


# reference: unpatched ME, no checkpointing
f_a, g_in_a, g_a, s_a = run(unet_a, False)

# apply the ME patch (as the encoder does when grad_checkpointing=true)
from src.model.encoder.common.me_ckpt_compat import (
    patch_minkowski_save_for_backward,
)
patch_minkowski_save_for_backward()

f_b, g_in_b, g_b, s_b = run(unet_b, True)


def maxdiff(a, b):
    return (a - b).abs().max().item()


print("forward maxdiff:", maxdiff(f_a, f_b))
print("input-grad maxdiff:", maxdiff(g_in_a, g_in_b))
print("param-grad maxdiff:", max(maxdiff(a, b) for a, b in zip(g_a, g_b)))
print("bn running-mean maxdiff:",
      max(maxdiff(a[0], b[0]) for a, b in zip(s_a, s_b)))
print("bn running-var maxdiff:",
      max(maxdiff(a[1], b[1]) for a, b in zip(s_a, s_b)))

assert maxdiff(f_a, f_b) < 1e-4
assert maxdiff(g_in_a, g_in_b) < 1e-4
assert max(maxdiff(a, b) for a, b in zip(g_a, g_b)) < 1e-3
assert max(maxdiff(a[0], b[0]) for a, b in zip(s_a, s_b)) < 1e-6
assert max(maxdiff(a[1], b[1]) for a, b in zip(s_a, s_b)) < 1e-6
print("OK: patched+checkpointed sparse U-Net matches unpatched direct path")
