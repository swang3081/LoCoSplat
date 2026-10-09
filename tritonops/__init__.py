"""Triton kernels, deliberately OUTSIDE the `src` package: src.main wraps
`src` in jaxtyping's beartype import hook, whose function rewrapping breaks
`@triton.jit` (the wrapper's __globals__ lose the module namespace, so
triton's annotation evaluation raises NameError('tl is not defined'))."""
