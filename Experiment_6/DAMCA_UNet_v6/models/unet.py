# -*- coding: utf-8 -*-
"""
models/unet.py — Diagram-Faithful ~36.5M-Parameter DAMCAUNet3D (Experiment 6 / DAMCA_UNet_v6).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from configs import cfg as default_cfg
from models.blocks import ckpt_block
from models.encoder import (
    AnisotropicTissueAwareDualStem,
    DualEncoderStage,
    SingleStem,
    SingleEncoderStage,
)
from models.bottleneck import DAMCABottleneck
from models.decoder import (
    DecoderBlock,
    RefinementBlock,
    CartilageRefinementBranch,
)


def _append_default_coords_3d(x):
    """
    If a 1-channel tensor (B, 1, D, H, W) is passed to a 4-channel coordinate-aware model,
    automatically appends normalized [-1, 1] 3D spatial coordinate channels (z, y, x).
    """
    B, _, D, H, W = x.shape
    dev = x.device
    dt = x.dtype
    z = torch.linspace(-1.0, 1.0, steps=max(D, 1), device=dev, dtype=dt).view(1, 1, D, 1, 1).expand(B, 1, D, H, W)
    y = torch.linspace(-1.0, 1.0, steps=max(H, 1), device=dev, dtype=dt).view(1, 1, 1, H, 1).expand(B, 1, D, H, W)
    w = torch.linspace(-1.0, 1.0, steps=max(W, 1), device=dev, dtype=dt).view(1, 1, 1, 1, W).expand(B, 1, D, H, W)
    return torch.cat([x, z, y, w], dim=1)


class DAMCAUNet3D(nn.Module):
    """Dual-branch Attention & Multi-scale Cartilage-Aware 3D U-Net (DAMCAUNet3D)."""

    def __init__(self, cfg_obj=None):
        super(DAMCAUNet3D, self).__init__()
        cfg_obj = cfg_obj if cfg_obj is not None else default_cfg
        f    = getattr(cfg_obj, "BASE_FEATURES", 34)
        nc   = getattr(cfg_obj, "NUM_CLASSES", 6)
        in_c = getattr(cfg_obj, "IN_CHANNELS", 4)
        drop = getattr(cfg_obj, "DROPOUT", 0.08)

        self._cfg      = cfg_obj
        self._nc       = nc
        self._in_c     = in_c
        self._cart_idx = tuple(getattr(cfg_obj, "CARTILAGE_IDX", (2, 4, 5)))
        self._bone_idx = tuple(getattr(cfg_obj, "BONE_IDX", (1, 3)))
        self._use_ckpt = getattr(cfg_obj, "USE_CHECKPOINT", True)
        self._dual     = getattr(cfg_obj, "USE_DUAL_STEM", True)

        # ── Stem & 4-Stage Dual Encoder (Diagram Boxes a, b, c) ───────────────
        if self._dual:
            self.stem = AnisotropicTissueAwareDualStem(in_c, f, dropout=drop * 0.25)
            Stage = DualEncoderStage
        else:
            self.stem = SingleStem(in_c, f, dropout=drop * 0.25)
            Stage = SingleEncoderStage

        self.enc1 = Stage(f,     f * 2, dropout=drop, downsample=True, pool_kernel=(2, 2, 2), use_ckpt=self._use_ckpt)
        self.enc2 = Stage(f * 2, f * 4, dropout=drop, downsample=True, pool_kernel=(2, 2, 2), use_ckpt=self._use_ckpt)
        self.enc3 = Stage(f * 4, f * 8, dropout=drop, downsample=True, pool_kernel=(2, 2, 2), use_ckpt=self._use_ckpt)
        self.enc4 = Stage(f * 8, f * 8, dropout=drop, downsample=True, pool_kernel=(1, 2, 2), use_ckpt=self._use_ckpt)

        # ── Bottleneck (Diagram Boxes d & e: 2*(8f) -> 8f) ────────────────────
        self.bottleneck = DAMCABottleneck(f * 8, f * 8, cfg_obj=cfg_obj, dual=self._dual)

        # ── Decoder (matches enc4..enc1 pooling schedule) ─────────────────────
        self.dec1 = DecoderBlock(f * 8, f * 8, f * 8, dropout=drop, upsample=True, scale_factor=(1, 2, 2))
        self.dec2 = DecoderBlock(f * 8, f * 8, f * 4, dropout=drop, upsample=True, scale_factor=(2, 2, 2))
        self.dec3 = DecoderBlock(f * 4, f * 4, f * 2, dropout=drop, upsample=True, scale_factor=(2, 2, 2))
        self.dec4 = DecoderBlock(f * 2, f * 2, f,     dropout=drop, upsample=True, scale_factor=(2, 2, 2))

        # ── Full-Resolution Refinement & Deep Supervision Heads ───────────────
        self.refine      = RefinementBlock(f, f, f, dropout=drop * 0.25)
        self.head        = nn.Conv3d(f, nc, 1)
        self.head_aux1   = nn.Conv3d(f, nc, 1)      # full-res auxiliary head on d4
        self.head_aux2   = nn.Conv3d(f * 2, nc, 1)  # 1/2-res auxiliary head on d3
        self.head_aux3   = nn.Conv3d(f * 4, nc, 1)  # 1/4-res auxiliary head on d2
        self.cart_refine = CartilageRefinementBranch(
            f, nc, cartilage_idx=self._cart_idx, bone_idx=self._bone_idx
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(m.weight, a=0.01, nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.GroupNorm, nn.InstanceNorm3d)):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                if hasattr(nn.init, "trunc_normal_"):
                    nn.init.trunc_normal_(m.weight, std=0.02)
                else:
                    nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Initialize refinement head conv weights to small values so refined_logits starts aligned with main_logits
        nn.init.normal_(self.cart_refine.head.weight, mean=0.0, std=0.005)
        if self.cart_refine.head.bias is not None:
            nn.init.zeros_(self.cart_refine.head.bias)

    def _ckpt(self, module, *args):
        return ckpt_block(module, *args, enable=(self._use_ckpt and self.training))

    def forward(self, x):
        if x.shape[1] == 1 and self._in_c == 4:
            x = _append_default_coords_3d(x)
        elif x.shape[1] == 4 and self._in_c == 1:
            x = x[:, :1]

        # ── Encoder ───────────────────────────────────────────────────────────
        if self._dual:
            x_c, x_f = self._ckpt(self.stem, x)
            x_f_stem = x_f
            x_c, x_f, s1 = self.enc1(x_c, x_f)
            x_c, x_f, s2 = self.enc2(x_c, x_f)
            x_c, x_f, s3 = self.enc3(x_c, x_f)
            x_c, x_f, s4 = self.enc4(x_c, x_f)
            b = self._ckpt(self.bottleneck, x_c, x_f)
        else:
            h = self._ckpt(self.stem, x)
            x_f_stem = h
            h, s1 = self.enc1(h)
            h, s2 = self.enc2(h)
            h, s3 = self.enc3(h)
            h, s4 = self.enc4(h)
            b = self._ckpt(self.bottleneck, h)

        # ── Decoder ───────────────────────────────────────────────────────────
        d1 = self._ckpt(self.dec1, b,  s4)
        d2 = self._ckpt(self.dec2, d1, s3)
        d3 = self._ckpt(self.dec3, d2, s2)
        d4 = self._ckpt(self.dec4, d3, s1)
        d5 = self._ckpt(self.refine, d4, x_f_stem)

        main_logits    = self.head(d5)
        refined_logits = self._ckpt(self.cart_refine, d5, main_logits)

        if self.training:
            return (
                refined_logits,
                main_logits,
                self.head_aux1(d4),
                self.head_aux2(d3),
                self.head_aux3(d2),
            )

        return refined_logits


DualBranchCSFAUNet3D = DAMCAUNet3D
