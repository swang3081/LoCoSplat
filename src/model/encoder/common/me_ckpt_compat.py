"""Make MinkowskiEngine convolutions compatible with gradient checkpointing.

MinkowskiEngine's autograd functions stash their saved tensors as plain ctx
attributes (ctx.input_features / ctx.kernel_weights) instead of using
ctx.save_for_backward. Plain attributes are invisible to
torch.utils.checkpoint's (and torch.autograd.graph.save_on_cpu's)
saved-tensor hooks, so checkpointing an ME network keeps all first-pass
activations alive AND allocates a second copy during recompute — increasing
peak memory instead of reducing it.

patch_minkowski_save_for_backward() replaces the forward/backward of
MinkowskiConvolutionFunction and MinkowskiConvolutionTransposeFunction with
byte-equivalent versions that route the two saved tensors through
ctx.save_for_backward. The computation is unchanged (same C++ kernels, same
arguments); only the storage mechanism differs, which additionally gives
correct in-place-modification version checking for free.
"""
import sys

import torch
import MinkowskiEngine  # noqa: F401  (ensures submodules are in sys.modules)

# NOTE: `from MinkowskiEngine.MinkowskiConvolution import ...` would rebind
# the submodule over the identically-named class on the MinkowskiEngine
# package ("'module' object is not callable" downstream). ME registers its
# submodules under top-level names, so fetch them from sys.modules instead.
_mconv = sys.modules["MinkowskiConvolution"]
_mcommon = sys.modules["MinkowskiCommon"]

MinkowskiConvolutionFunction = _mconv.MinkowskiConvolutionFunction
MinkowskiConvolutionTransposeFunction = _mconv.MinkowskiConvolutionTransposeFunction
CoordinateMapKey = _mconv.CoordinateMapKey
get_minkowski_function = _mcommon.get_minkowski_function

_patched = False


def _make_forward(fw_name):
    @staticmethod
    def forward(
        ctx,
        input_features,
        kernel_weights,
        kernel_generator,
        convolution_mode,
        in_coordinate_map_key,
        out_coordinate_map_key=None,
        coordinate_manager=None,
    ):
        if out_coordinate_map_key is None:
            out_coordinate_map_key = CoordinateMapKey(
                in_coordinate_map_key.get_coordinate_size()
            )
        input_features = input_features.contiguous()
        ctx.save_for_backward(input_features, kernel_weights)
        ctx.misc = (
            kernel_generator,
            convolution_mode,
            in_coordinate_map_key,
            out_coordinate_map_key,
            coordinate_manager,
        )
        fw_fn = get_minkowski_function(fw_name, input_features)
        return fw_fn(
            input_features,
            kernel_weights,
            kernel_generator.kernel_size,
            kernel_generator.kernel_stride,
            kernel_generator.kernel_dilation,
            kernel_generator.region_type,
            kernel_generator.region_offsets,
            kernel_generator.expand_coordinates,
            convolution_mode,
            in_coordinate_map_key,
            out_coordinate_map_key,
            coordinate_manager._manager,
        )

    return forward


def _make_backward(bw_name):
    @staticmethod
    def backward(ctx, grad_out_feat):
        grad_out_feat = grad_out_feat.contiguous()
        input_features, kernel_weights = ctx.saved_tensors
        (
            kernel_generator,
            convolution_mode,
            in_coordinate_map_key,
            out_coordinate_map_key,
            coordinate_manager,
        ) = ctx.misc
        bw_fn = get_minkowski_function(bw_name, grad_out_feat)
        grad_in_feat, grad_kernel = bw_fn(
            input_features,
            grad_out_feat,
            kernel_weights,
            kernel_generator.kernel_size,
            kernel_generator.kernel_stride,
            kernel_generator.kernel_dilation,
            kernel_generator.region_type,
            kernel_generator.region_offsets,
            convolution_mode,
            in_coordinate_map_key,
            out_coordinate_map_key,
            coordinate_manager._manager,
        )
        return (grad_in_feat, grad_kernel, None, None, None, None, None)

    return backward


def patch_minkowski_save_for_backward():
    global _patched
    if _patched:
        return
    _patched = True
    MinkowskiConvolutionFunction.forward = _make_forward("ConvolutionForward")
    MinkowskiConvolutionFunction.backward = _make_backward("ConvolutionBackward")
    MinkowskiConvolutionTransposeFunction.forward = _make_forward(
        "ConvolutionTransposeForward"
    )
    MinkowskiConvolutionTransposeFunction.backward = _make_backward(
        "ConvolutionTransposeBackward"
    )
