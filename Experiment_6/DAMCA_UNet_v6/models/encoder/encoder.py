# -*- coding: utf-8 -*-
"""
models/encoder/encoder.py — AnisotropicTissueAwareDualStem and DualEncoderStage (Diagram Boxes b & c).

Architecture (100% Faithful to Attached Architecture Diagram Boxes b & c):
  - AnisotropicTissueAwareDualStem:
      * Fine Stream (cartilage detail): 3x3x3 conv -> (1, 3, 3) in-plane sagittal conv + residual.
      * Coarse Stream (bone context)  : (3, 5, 5) conv -> 3x3x3 conv + residual.
  - DualEncoderStage:
      * Box (b) Dual stream:
          x_c -> ResBlock3D (Coarse 3D isotropic context)
          x_f -> AnisoResBlock3D (Fine (1,3,3) + (3,3,3) cartilage-thickness-preserving block)
          (x_c, x_f) -> CSG (Cross-Stream Gate: gated feature exchange)
      * Box (c) Skip connection assembly:
          Concat(x_c, x_f) -> Alignment (1x1x1 Conv + GN + ReLU) -> Residual CSFA -> FP32-safe BoundaryGate3D
      * Hierarchical downsampling:
          MaxPool3D (Coarse) -> x_c_down, MaxPool3D (Fine) -> x_f_down
"""

import torch
import torch.nn as nn

from models.blocks import (
    ResBlock3D,
    AnisoResBlock3D,
    ConvFusion,
    CrossStreamGate,
    CSFA,
    BoundaryGate3D,
    ckpt_block,
    _in,
)


class AnisotropicTissueAwareDualStem(nn.Module):
    """
    Dual-Stream Input Stem with Residual Shortcuts:
      - Fine stream (`self.fine`): 3x3x3 conv -> (1, 3, 3) in-plane conv for thin cartilage edges.
      - Coarse stream (`self.coarse`): (3, 5, 5) conv -> 3x3x3 conv for broader bone context.
    """
    def __init__(self, in_c, out_c, dropout=0.02):
        super(AnisotropicTissueAwareDualStem, self).__init__()
        self.fine_conv = nn.Sequential(
            nn.Conv3d(in_c, out_c, kernel_size=(3, 3, 3), padding=(1, 1, 1), bias=False),
            _in(out_c),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(out_c, out_c, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False),
            _in(out_c),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Dropout3d(dropout),
        )
        self.fine_proj = nn.Conv3d(in_c, out_c, kernel_size=1, bias=False)

        self.coarse_conv = nn.Sequential(
            nn.Conv3d(in_c, out_c, kernel_size=(3, 5, 5), padding=(1, 2, 2), bias=False),
            _in(out_c),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(out_c, out_c, kernel_size=(3, 3, 3), padding=(1, 1, 1), bias=False),
            _in(out_c),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Dropout3d(dropout),
        )
        self.coarse_proj = nn.Conv3d(in_c, out_c, kernel_size=1, bias=False)

    def forward(self, x):
        x_c = self.coarse_conv(x) + self.coarse_proj(x)
        x_f = self.fine_conv(x) + self.fine_proj(x)
        return x_c, x_f


DualStem = AnisotropicTissueAwareDualStem


class DualEncoderStage(nn.Module):
    """
    Dual-Stream Encoder Stage (Diagram Boxes b & c):
      1. Box (b): ResBlock3D (Coarse) & AnisoResBlock3D (Fine) -> CSG (CrossStreamGate)
      2. Box (c): Skip assembly: Concat(x_c, x_f) -> 1x1x1 Align + GN + ReLU -> Residual CSFA -> BoundaryGate3D
      3. Hierarchical downsampling: MaxPool3d(pool_kernel) on both streams.
    """
    def __init__(
        self,
        in_c,
        out_c,
        dropout=0.08,
        downsample=True,
        pool_kernel=(2, 2, 2),
        use_ckpt=True,
        **kwargs
    ):
        super(DualEncoderStage, self).__init__()
        self.downsample = downsample and (pool_kernel is not None)
        self.use_ckpt = use_ckpt
        self.res_c = ResBlock3D(in_c, out_c, dropout=dropout * 0.5)
        self.res_f = AnisoResBlock3D(in_c, out_c, dropout=dropout * 0.5)
        self.csg   = CrossStreamGate(out_c)
        self.fuse  = ConvFusion(out_c, out_c)
        self.csfa  = CSFA(out_c)
        self.bgate = BoundaryGate3D(out_c)

        if self.downsample:
            self.pool_c = nn.MaxPool3d(kernel_size=pool_kernel, stride=pool_kernel)
            self.pool_f = nn.MaxPool3d(kernel_size=pool_kernel, stride=pool_kernel)

    def _forward_streams(self, x_c, x_f):
        x_c = self.res_c(x_c)
        x_f = self.res_f(x_f)
        x_c, x_f = self.csg(x_c, x_f)
        skip = self.bgate(self.csfa(self.fuse(x_c, x_f)))
        return x_c, x_f, skip

    def forward(self, x_c, x_f):
        ck = self.use_ckpt and self.training
        if ck:
            x_c, x_f, skip = ckpt_block(self._forward_streams, x_c, x_f, enable=True)
            if self.downsample:
                return self.pool_c(x_c), self.pool_f(x_f), skip
            return x_c, x_f, skip

        x_c = self.res_c(x_c)
        x_f = self.res_f(x_f)
        x_c, x_f = self.csg(x_c, x_f)
        if self.downsample:
            x_c_down = self.pool_c(x_c)
            x_f_down = self.pool_f(x_f)
            skip = self.bgate(self.csfa(self.fuse(x_c, x_f)))
            del x_c, x_f
            return x_c_down, x_f_down, skip
        skip = self.bgate(self.csfa(self.fuse(x_c, x_f)))
        return x_c, x_f, skip


class SingleStem(nn.Module):
    """Single-stream input stem (for single-stem ablation)."""
    def __init__(self, in_c, out_c, dropout=0.02):
        super(SingleStem, self).__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_c, out_c, kernel_size=(3, 3, 3), padding=(1, 1, 1), bias=False),
            _in(out_c),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(out_c, out_c, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False),
            _in(out_c),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Dropout3d(dropout),
        )
        self.proj = nn.Conv3d(in_c, out_c, kernel_size=1, bias=False)

    def forward(self, x):
        return self.stem(x) + self.proj(x)


class SingleEncoderStage(nn.Module):
    """Single-stream encoder stage (for single-stem ablation)."""
    def __init__(
        self,
        in_c,
        out_c,
        dropout=0.08,
        downsample=True,
        pool_kernel=(2, 2, 2),
        use_ckpt=True,
        **kwargs
    ):
        super(SingleEncoderStage, self).__init__()
        self.downsample = downsample and (pool_kernel is not None)
        self.use_ckpt = use_ckpt
        self.res   = ResBlock3D(in_c, out_c, dropout=dropout * 0.5)
        self.csfa  = CSFA(out_c)
        self.bgate = BoundaryGate3D(out_c)
        if self.downsample:
            self.pool = nn.MaxPool3d(kernel_size=pool_kernel, stride=pool_kernel)

    def _forward_body(self, x):
        return self.bgate(self.csfa(self.res(x)))

    def forward(self, x):
        ck = self.use_ckpt and self.training
        skip = ckpt_block(self._forward_body, x, enable=ck)
        if self.downsample:
            return self.pool(skip), skip
        return skip, skip
