"""Re-export of the fused plane-sweep correlation kernel.

The implementation lives in the top-level `tritonops` package because this
module is imported under jaxtyping's beartype import hook (src.main), which
rewraps every function it sees — fatal for `@triton.jit` (triton resolves the
`tl.constexpr` annotations through the function's __globals__, which the
wrapper replaces: NameError('tl is not defined') at kernel compile).
"""

from tritonops.fused_sweep_kernel import (  # noqa: F401
    fused_sweep_available,
    fused_sweep_corr,
)
