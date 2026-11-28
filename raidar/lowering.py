"""The compiler's view of raidar's RF-DETR predictor: the library's own inference path as torch, fixed-size.

Installed by the ``[compile]`` extra and listed under the entry-point group ``torpaido.lowerings``. The steps are
:func:`raidar.rfdetr.predict_as_tensors` — the predictor runs the same ones when a gradient is asked — and the
lowering hands them the compiler's network and buffers. They
mirror ``RFDETR.predict`` step for step — the bilinear resize to the predictor's ``input_size`` without antialiasing
(the picture's own size for a predictor with ``keep_picture_size``, where the resize changes nothing),
the ImageNet normalization, the network, the library's own top-k selection and box scaling — and replace the
one thing an exported program cannot do, the score filter that changes the row count, with a ``keep`` mask over
the fixed ``num_select`` rows. A segmenting model's mask logits leave as the selected rows' ``[B, K, Hm, Wm]``
at the mask head's own resolution — the upsample to the picture and the cut at zero are the consumer's, as the
library's ``PostProcess`` does them, so the artifact's output stays bounded. The ``any_class`` score mode is the
predictor's own logit rewrite, applied before the selection exactly as the predictor applies it.

The contract is the one a detector op's lowering states: ``[B, 3, H, W]`` pictures in ``[0, 1]`` in; ``boxes``
``[B, K, 4]`` xyxy in the picture's pixels, ``scores`` ``[B, K]``, ``labels`` ``[B, K]``, ``keep`` ``[B, K]`` and
``class_count`` out.

The network runs in its TRACEABLE form (:func:`traceable`): the segmentation head's ``DepthwiseConvBlock`` routes its
depthwise convolution through a custom ``torch.autograd.Function`` (cuDNN disabled in forward and backward, a GPU
training workaround) that TorchScript cannot serialize — ``Could not export Python function call
'_DepthwiseConvWithoutCuDNN'`` at ``torch.jit.save`` (measured 2026-10-13 on a real segmenting package). The lowering
binds the same convolution as a plain ``F.conv2d`` on each such block, in place: the kernel is the one the Function
calls, so the predictor's own answers do not move (parity holds the two together). The batch reaches the network as
a ``NestedTensor`` built directly (:func:`raidar.rfdetr.nested`): the library's own
``nested_tensor_from_tensor_list`` copies the pictures one by one, and a trace of that loop bakes the batch size in
(``Expected 5 elements in a list but found 3`` on the next capture's piece count, measured 2026-10-13); the
pictures are already one size, so the mask is all False.
"""

from typing import Any, Dict

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torpaido.lowering import Context, lowers_model

from raidar.rfdetr import RFDETRPredictor, nested, predict_as_tensors

__all__ = ["lower_rfdetr_predictor", "nested", "traceable"]


def traceable(network: nn.Module) -> nn.Module:
    """``network`` with every segmentation-head ``DepthwiseConvBlock`` running its depthwise convolution as a plain
    ``F.conv2d`` — the same kernel its autograd Function calls, minus the cuDNN switch — so a TorchScript trace of
    the network saves. In place, idempotent; a box-only model (no segmentation head installed or held) is returned
    as it is."""
    try:
        from rfdetr.models.heads.segmentation import DepthwiseConvBlock
    except ImportError:  # an rfdetr without the segmentation head
        return network
    for block in network.modules():
        if isinstance(block, DepthwiseConvBlock) and not getattr(block, "_plain_depthwise_conv", False):
            conv = block.dwconv

            def plain(x: Tensor, conv: nn.Conv2d = conv) -> Tensor:
                return F.conv2d(x, conv.weight, conv.bias, conv.stride, conv.padding, conv.dilation, conv.groups)

            setattr(block, "_depthwise_conv", plain)  # an instance binding over the class method
            setattr(block, "_plain_depthwise_conv", True)
    return network


@lowers_model(RFDETRPredictor)
def lower_rfdetr_predictor(model: RFDETRPredictor, pictures: Tensor, ctx: Context) -> Dict[str, Any]:
    rf = model.solidify()
    network = ctx.module("network", traceable(rf.model.model))
    mean = ctx.buffer("mean", lambda: torch.tensor(list(rf.means), dtype=torch.float32).view(1, -1, 1, 1))
    std = ctx.buffer("std", lambda: torch.tensor(list(rf.stds), dtype=torch.float32).view(1, -1, 1, 1))
    counted = ctx.buffer("counted", lambda: model._counted_slots(rf)) if model.score_mode == "any_class" else None
    return predict_as_tensors(model, pictures, network, mean, std, counted)
