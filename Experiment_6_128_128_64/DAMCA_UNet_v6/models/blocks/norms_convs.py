# -*- coding: utf-8 -*-
"""
models/blocks/norms_convs.py — Normalisation helpers, AMP-preserving checkpointing, and basic conv wrappers.

Ensures all InstanceNorm3d and GroupNorm layers compute statistics in float32 when AMP is active
(preventing half-precision variance overflow or NaN gradients) while returning float16 under
autocast so feature maps and skip connections do not silently balloon to float32 in VRAM.
"""

import inspect
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

_CKPT_HAS_USE_REENTRANT = (
    hasattr(inspect, "signature")
    and "use_reentrant" in inspect.signature(checkpoint).parameters
)


def _amp_output_dtype(x):
    if x.is_cuda and hasattr(torch, "is_autocast_enabled") and torch.is_autocast_enabled():
        return torch.float16
    return x.dtype


def ckpt_block(fn, *args, **kwargs):
    """
    Executes `fn(*args)` with gradient checkpointing while preserving the active
    `torch.cuda.amp.autocast` state during backward recomputation.
    """
    enable = kwargs.get("enable", True)
    if enable and any(isinstance(t, torch.Tensor) and t.requires_grad for t in args):
        amp_enabled = bool(torch.is_autocast_enabled()) if hasattr(torch, "is_autocast_enabled") else False

        def _runner(*inputs):
            if amp_enabled:
                with torch.cuda.amp.autocast(enabled=True):
                    return fn(*inputs)
            return fn(*inputs)

        if _CKPT_HAS_USE_REENTRANT:
            return checkpoint(_runner, *args, use_reentrant=False)
        return checkpoint(_runner, *args)
    return fn(*args)


class FP32InstanceNorm3d(nn.InstanceNorm3d):
    """
    InstanceNorm3d(affine=True) that explicitly executes statistics in float32 under AMP
    and casts back to float16 when autocast is active (or input dtype otherwise).
    """
    def __init__(self, num_features, eps=1e-5, affine=True):
        super(FP32InstanceNorm3d, self).__init__(num_features, eps=eps, affine=affine)

    def forward(self, x):
        out_dtype = _amp_output_dtype(x)
        if x.is_cuda:
            with torch.cuda.amp.autocast(enabled=False):
                if self.weight is not None and self.weight.dtype != torch.float32:
                    self.float()
                out = super(FP32InstanceNorm3d, self).forward(x.float())
            return out.to(out_dtype)
        return super(FP32InstanceNorm3d, self).forward(x.float()).to(out_dtype)


class FP32GroupNorm(nn.GroupNorm):
    """
    GroupNorm that computes group statistics in float32 under AMP and casts back to
    float16 when autocast is active so activations do not upcast to float32.
    """
    def forward(self, x):
        out_dtype = _amp_output_dtype(x)
        if x.is_cuda:
            with torch.cuda.amp.autocast(enabled=False):
                if self.weight is not None and self.weight.dtype != torch.float32:
                    self.float()
                out = super(FP32GroupNorm, self).forward(x.float())
            return out.to(out_dtype)
        return super(FP32GroupNorm, self).forward(x.float()).to(out_dtype)


def _in(channels):
    """InstanceNorm3d with learnable affine parameters and FP32 AMP protection."""
    return FP32InstanceNorm3d(channels, affine=True)


def _gn(channels, groups=32):
    """GroupNorm — automatically finds largest divisor <= groups with FP32 stats & AMP output dtype."""
    g = min(groups, channels)
    while g > 1 and channels % g != 0:
        g -= 1
    return FP32GroupNorm(g, channels)


class ConvInLReLU(nn.Sequential):
    """Conv3d -> InstanceNorm3d(affine=True) -> LeakyReLU(0.01)."""
    def __init__(self, in_c, out_c, k=3, p=1, dilation=1, groups=1):
        if isinstance(k, int) and isinstance(p, int) and isinstance(dilation, int):
            pad = p * dilation
        else:
            pad = p
        super(ConvInLReLU, self).__init__(
            nn.Conv3d(
                in_c, out_c, k,
                padding=pad, dilation=dilation,
                bias=False, groups=groups,
            ),
            _in(out_c),
            nn.LeakyReLU(0.01, inplace=True),
        )


class ConvGnReLU(nn.Sequential):
    """Conv3d -> GroupNorm -> ReLU."""
    def __init__(self, in_c, out_c, k=3, p=1, dilation=1):
        if isinstance(k, int) and isinstance(p, int) and isinstance(dilation, int):
            pad = p * dilation
        else:
            pad = p
        super(ConvGnReLU, self).__init__(
            nn.Conv3d(
                in_c, out_c, k,
                padding=pad, dilation=dilation,
                bias=False,
            ),
            _gn(out_c),
            nn.ReLU(inplace=True),
        )
