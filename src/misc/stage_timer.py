"""CUDA-event stage timer for the inference profiling script.

Zero-overhead no-ops unless `enable()` was called. Marks segment the forward
pass exhaustively: each `mark(name)` records a CUDA event and attributes the
GPU time since the previous mark to `name`. `collect()` (after a sync)
returns {name: ms} summed over repeated marks (e.g. per-scale loops).
"""
import torch

_enabled = False
_events: list = []  # [(name, torch.cuda.Event)]


def enable():
    global _enabled
    _enabled = True


def disable():
    global _enabled
    _enabled = False


def reset():
    _events.clear()


def mark(name: str):
    if not _enabled:
        return
    ev = torch.cuda.Event(enable_timing=True)
    ev.record()
    _events.append((name, ev))


def collect() -> dict:
    """Call after torch.cuda.synchronize(). Segment i is attributed to the
    name of mark i (time since mark i-1); the first mark is the origin."""
    out: dict = {}
    for (prev_name, prev_ev), (name, ev) in zip(_events, _events[1:]):
        out[name] = out.get(name, 0.0) + prev_ev.elapsed_time(ev)
    return out
