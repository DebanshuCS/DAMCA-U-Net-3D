# -*- coding: utf-8 -*-
"""
models/blocks/conv_blocks.py — Core Convolutional, Anisotropic Fine-Stream Residual, DenseASPP3D,
and DSFS Blocks for DAMCAUNet3D.

Contains:
  - ResBlock3D      : Isotropic 3x3x3 pre-activation residual block (for Coarse bone stream & Decoder)
  - AnisoResBlock3D : Anisotropic (1x3x3 in-plane + 3x3x3) residual block (for Fine cartilage stream,
                      preventing cross-slice blurring of 1-3 voxel cartilage sheets across 0.7 mm slices)
  - ConvFusion      : 1x1x1 Alignment + GN + ReLU dual-stream fusion (Diagram Boxes c & d)
  - DenseASPP3D     : Yang et al. (CVPR 2018) DenseASPP cascade (d in {1, 2, 3, 5} on 3x3x3 convs +
                      1x1x1 bottleneck compression + Image Pooling + residual shortcut)
  - DSFS            : FP32-safe Dynamic Scale Feature Selection with residual reinforcement
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .norms_convs import _in, _gn, ConvInLReLU, ConvGnReLU


class ResBlock3D(nn.Module):
    """
    Pre-activation isotropic 3D residual block:
      InstanceNorm3d -> LeakyReLU(0.01) -> 3x3x3 Conv3d -> InstanceNorm3d -> LeakyReLU(0.01) -> 3x3x3 Conv3d.
    """
    def __init__(self, in_c, out_c, dropout=0.08):
        super(ResBlock3D, self).__init__()
        self.norm1 = _in(in_c)
        self.act1  = nn.LeakyReLU(0.01, inplace=True)
        self.conv1 = nn.Conv3d(in_c, out_c, 3, padding=1, bias=False)
        self.norm2 = _in(out_c)
        self.act2  = nn.LeakyReLU(0.01, inplace=True)
        self.conv2 = nn.Conv3d(out_c, out_c, 3, padding=1, bias=False)
        self.drop  = nn.Dropout3d(dropout)
        self.proj  = (
            nn.Conv3d(in_c, out_c, 1, bias=False) if in_c != out_c else nn.Identity()
        )

    def forward(self, x):
        r   = self.proj(x)
        out = self.conv1(self.act1(self.norm1(x)))
        out = self.drop(self.conv2(self.act2(self.norm2(out))))
        return out + r


class AnisoResBlock3D(nn.Module):
    """
    Anisotropic Cartilage-Preserving 3D Residual Block for the Fine Encoder Stream:
      - First conv uses an in-plane (1, 3, 3) kernel to sharpen 1-3 voxel sagittal cartilage
        interfaces at native 0.365 mm resolution without blurring across 0.70 mm sagittal slices.
      - Second conv uses a (3, 3, 3) kernel for 3D continuity, with a residual shortcut.
    """
    def __init__(self, in_c, out_c, dropout=0.08):
        super(AnisoResBlock3D, self).__init__()
        self.norm1 = _in(in_c)
        self.act1  = nn.LeakyReLU(0.01, inplace=True)
        self.conv1 = nn.Conv3d(in_c, out_c, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False)
        self.norm2 = _in(out_c)
        self.act2  = nn.LeakyReLU(0.01, inplace=True)
        self.conv2 = nn.Conv3d(out_c, out_c, kernel_size=(3, 3, 3), padding=(1, 1, 1), bias=False)
        self.drop  = nn.Dropout3d(dropout)
        self.proj  = (
            nn.Conv3d(in_c, out_c, 1, bias=False) if in_c != out_c else nn.Identity()
        )

    def forward(self, x):
        r   = self.proj(x)
        out = self.conv1(self.act1(self.norm1(x)))
        out = self.drop(self.conv2(self.act2(self.norm2(out))))
        return out + r


HybridDilatedConvBlock = ResBlock3D


class ConvFusion(nn.Module):
    """
    Dual-Stream Fusion & Alignment Block (Diagram Box c & Box d):
      Concat(x_c, x_f) -> 1x1x1 Conv -> GroupNorm -> ReLU (2*C -> out_c).
    """
    def __init__(self, channels, out_c=None):
        super(ConvFusion, self).__init__()
        out_c = out_c or channels
        self.align = nn.Sequential(
            nn.Conv3d(channels * 2, out_c, kernel_size=1, padding=0, bias=False),
            _gn(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x_c, x_f):
        if x_c.shape[2:] != x_f.shape[2:]:
            x_f = F.interpolate(x_f, x_c.shape[2:], mode="trilinear", align_corners=False)
        return self.align(torch.cat([x_c, x_f], dim=1))


class DenseASPPLayer3D(nn.Module):
    """
    Single DenseASPP branch (Yang et al., CVPR 2018 Section 3.3 & Diagram Box e):
      1. 1x1x1 bottleneck convolution (`c_in -> inter_c = c_0 / 2`) + GroupNorm + ReLU
      2. 3x3x3 dilated convolution with dilation rate `d` (`inter_c -> growth`) + GroupNorm + ReLU
         (Every branch d in {1, 2, 3, 5} uses a 1x1x1 compression conv followed by a 3x3x3 dilated conv).
    """
    def __init__(self, c_in, inter_c, growth, dilation, dropout=0.05):
        super(DenseASPPLayer3D, self).__init__()
        self.dilation = int(dilation)
        self.conv1x1 = nn.Sequential(
            nn.Conv3d(c_in, inter_c, kernel_size=1, padding=0, bias=False),
            _gn(inter_c),
            nn.ReLU(inplace=True),
        )
        self.conv3x3 = nn.Sequential(
            nn.Conv3d(
                inter_c,
                growth,
                kernel_size=3,
                padding=self.dilation,
                dilation=self.dilation,
                bias=False,
            ),
            _gn(growth),
            nn.ReLU(inplace=True),
            nn.Dropout3d(dropout),
        )

    def forward(self, x):
        return self.conv3x3(self.conv1x1(x))


class DenseASPP3D(nn.Module):
    """
    3D Dense Atrous Spatial Pyramid Pooling (Yang et al., CVPR 2018 & Diagram Box e):
      - Dilation rates: d in (1, 2, 3, 5) + Global Image Pooling (GAP).
      - Dense cascade (Eq. 3 of Yang et al.):
          y_l = H_{3, d_l}([y_{l-1}, ..., y_1, X])
        where each branch compresses concatenated features to `inter_c = in_c // 2` via 1x1x1 conv
        before applying its 3x3x3 dilated conv (`d in {1, 2, 3, 5}`).
      - All multi-scale representations `[X, y_1, y_2, y_3, y_5, y_GAP]` are concatenated,
        projected via a 1x1x1 conv to `out_c`, and added to a residual shortcut from `X`.
    """
    def __init__(
        self,
        in_c,
        out_c=256,
        dilations=(1, 2, 3, 5),
        growth=64,
        dropout=0.08,
    ):
        super(DenseASPP3D, self).__init__()
        self.dilations = tuple(int(d) for d in dilations)
        self.growth    = int(growth)
        inter_c        = max(in_c // 2, self.growth)

        self.branches = nn.ModuleList()
        c_running = in_c
        for d in self.dilations:
            self.branches.append(
                DenseASPPLayer3D(
                    c_in=c_running,
                    inter_c=inter_c,
                    growth=self.growth,
                    dilation=d,
                    dropout=dropout * 0.5,
                )
            )
            c_running += self.growth

        self.gap = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(in_c, self.growth, kernel_size=1, bias=False),
            nn.GroupNorm(1, self.growth),
            nn.ReLU(inplace=True),
        )

        project_in = c_running + self.growth
        self.project = nn.Sequential(
            nn.Conv3d(project_in, out_c, kernel_size=1, bias=False),
            _gn(out_c),
            nn.ReLU(inplace=True),
            nn.Dropout3d(dropout),
        )
        self.shortcut = (
            nn.Conv3d(in_c, out_c, kernel_size=1, bias=False)
            if in_c != out_c
            else nn.Identity()
        )

    def forward(self, x):
        sz = x.shape[2:]
        feats = [x]
        for br in self.branches:
            feats.append(br(torch.cat(feats, dim=1)))
        gap_out = F.interpolate(
            self.gap(x), sz, mode="trilinear", align_corners=False
        )
        feats.append(gap_out)
        return self.project(torch.cat(feats, dim=1)) + self.shortcut(x)


class DSFS(nn.Module):
    """
    DSFS — Dynamic Scale Feature Selection (Diagram Box e):
      GAP -> MLP -> sigmoid((s - 0.5) / tau) gate with learnable temperature tau.
      Executed in float32 with residual reinforcement `x * (0.5 + gate)` so bottleneck
      features are never attenuated and division by tau can never overflow float16.
    """
    def __init__(self, in_c, out_c):
        super(DSFS, self).__init__()
        mid = max(in_c // 2, 8)
        self.relevance = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(in_c, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, in_c),
            nn.Sigmoid(),
        )
        self.temperature = nn.Parameter(torch.ones(1) * 0.5)
        self.proj = nn.Sequential(
            nn.Conv3d(in_c, out_c, 1, bias=False),
            _gn(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        orig_dtype = x.dtype
        with torch.cuda.amp.autocast(enabled=False):
            xf = x.float()
            s  = self.relevance(xf)
            t  = self.temperature.float().abs().clamp(min=0.10, max=10.0)
            gate = torch.sigmoid((s - 0.5) / t).view(xf.size(0), xf.size(1), 1, 1, 1)
            gated = (xf * (0.5 + gate)).to(orig_dtype)
        return self.proj(gated)
