# -*- coding: utf-8 -*-
"""
models/bottleneck/bottleneck.py — DAMCABottleneck (Diagram Boxes d & e).

Pipeline (100% Faithful to Attached Architecture Diagram Boxes d & e):
  - Box (d) Cross-stream interaction:
      ResBlock3D (Coarse & Fine) -> GDSCAM (4x4x4 pooled bidirectional cross-attention, 16x fewer tokens)
      -> Fusion (Concat -> 1x1x1 Conv -> GN -> ReLU, 2*C -> C)
  - Box (e) Multi-scale context and selection:
      DenseASPP3D (d in {1, 2, 3, 5} + Image Pooling) -> Concat -> DSFS (FP32-safe temperature gate) -> Output B.
"""

import torch
import torch.nn as nn

from models.blocks import (
    ResBlock3D,
    GDSCAM,
    ConvFusion,
    ConvGnReLU,
    DenseASPP3D,
    DSFS,
)


class DAMCABottleneck(nn.Module):
    """
    DAMCA U-Net Bottleneck (Diagram Boxes d & e):
      - Dual-stream mode (default):
          res_c / res_f (ResBlock3D) -> GDSCAM -> Fusion (1x1x1 Conv + GN + ReLU) -> DenseASPP3D(d=1,2,3,5) -> DSFS
      - Single-stream mode (ablation USE_DUAL_STEM=False):
          res_s (ResBlock3D) -> 1x1 projection -> DenseASPP3D(d=1,2,3,5) -> DSFS
    """
    def __init__(self, in_c, out_c, cfg_obj=None, dual=True):
        super(DAMCABottleneck, self).__init__()
        self.dual = dual
        aspp_dilations = getattr(cfg_obj, "ASPP_DILATIONS", (1, 2, 3, 5))
        aspp_growth    = getattr(cfg_obj, "ASPP_GROWTH", max(out_c // 4, 32))
        gdscam_pool    = getattr(cfg_obj, "GDSCAM_POOL", 4)
        dropout        = getattr(cfg_obj, "DROPOUT", 0.10)
        self.use_aspp  = getattr(cfg_obj, "USE_ASPP", True)

        if self.dual:
            self.res_c  = ResBlock3D(in_c, in_c, dropout=dropout * 0.5)
            self.res_f  = ResBlock3D(in_c, in_c, dropout=dropout * 0.5)
            self.gdscam = GDSCAM(in_c, pool_size=gdscam_pool)
            self.fuse   = ConvFusion(in_c, out_c)
        else:
            self.res_s  = ResBlock3D(in_c, in_c, dropout=dropout * 0.5)
            self.fuse_s = ConvGnReLU(in_c, out_c, k=1, p=0)

        if self.use_aspp:
            self.aspp = DenseASPP3D(
                out_c,
                out_c,
                dilations=aspp_dilations,
                growth=aspp_growth,
                dropout=dropout,
            )

        self.dsfs = DSFS(out_c, out_c)

    def forward(self, *streams):
        if self.dual and len(streams) == 2:
            x_c, x_f = streams
            x_c = self.res_c(x_c)
            x_f = self.res_f(x_f)
            x_c, x_f = self.gdscam(x_c, x_f)
            b = self.fuse(x_c, x_f)
        else:
            x = streams[0]
            b = self.fuse_s(self.res_s(x))

        if self.use_aspp:
            b = self.aspp(b)
        b = self.dsfs(b)
        return b


Bottleneck = DAMCABottleneck
