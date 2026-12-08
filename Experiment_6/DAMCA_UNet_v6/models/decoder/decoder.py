# -*- coding: utf-8 -*-
"""
models/decoder/decoder.py — Residual DecoderBlock, Multi-Scale Full-Res RefinementBlock,
and Connected 6-Channel Sub-Voxel CartilageRefinementBranch for DAMCAUNet3D (Experiment 6).

Key Upgrades for 95%+ Cartilage Dice & IoU:
  1. Residual DecoderBlock:
     - Uses ConvGnReLU(out_c + skip_c -> out_c) followed by a residual ResBlock3D(out_c -> out_c)
       and Residual CSFA, establishing an unbroken gradient highway across all 4 decoder stages.
  2. Residual RefinementBlock:
     - Fuses dec4 output (d4) with full-resolution fine-stem features (x_f_stem) using
       ConvGnReLU + AnisoResBlock3D + Residual CSFA to preserve 1-3 voxel chondral thickness.
  3. End-to-End Differentiable 6-Channel CartilageRefinementBranch:
     - Keeps gradient flow intact through `prob_prior = F.softmax(main_logits.float(), dim=1)`
       (no `.detach()`).
     - Predicts a calibrated 6-channel residual logit update across all 6 classes together
       (`main_logits + tanh(refine_scale) * head(x)`), simultaneously sharpening cartilage
       boundaries and suppressing competing background/bone false positives.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import (
    AttentionGate3D,
    BoundaryGate3D,
    CSFA,
    ConvGnReLU,
    ResBlock3D,
    AnisoResBlock3D,
    sobel_3d,
    _gn,
)


class DecoderBlock(nn.Module):
    """
    Residual Decoder Stage matching encoder pooling schedule:
      ConvTranspose3d -> Residual AttentionGate3D on incoming skip ->
      Concat -> ConvGnReLU -> ResBlock3D -> Residual CSFA.
    """
    def __init__(
        self,
        in_c,
        skip_c,
        out_c,
        dropout=0.08,
        upsample=True,
        scale_factor=(2, 2, 2),
    ):
        super(DecoderBlock, self).__init__()
        if upsample and scale_factor is not None:
            self.up = nn.ConvTranspose3d(
                in_c, out_c, kernel_size=scale_factor, stride=scale_factor
            )
        else:
            self.up = nn.Conv3d(in_c, out_c, 1, bias=False)

        F_int = max(min(out_c, skip_c) // 2, 16)
        self.att = AttentionGate3D(F_g=out_c, F_l=skip_c, F_int=F_int)

        self.align = ConvGnReLU(out_c + skip_c, out_c)
        self.res   = ResBlock3D(out_c, out_c, dropout=dropout * 0.5)
        self.csfa  = CSFA(out_c)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(
                x, skip.shape[2:], mode="trilinear", align_corners=False
            )
        skip = self.att(g=x, x=skip)
        out = self.align(torch.cat([x, skip], dim=1))
        out = self.res(out)
        return self.csfa(out)


class RefinementBlock(nn.Module):
    """
    Full-Resolution Residual Refinement Block:
      Fuses dec4 output (d4) with full-resolution fine-stem features (x_f_stem)
      via BoundaryGate3D, Residual CSFA, ConvGnReLU alignment, and AnisoResBlock3D.
    """
    def __init__(self, feat_c, stem_c, out_c, dropout=0.025):
        super(RefinementBlock, self).__init__()
        self.bgate_stem = BoundaryGate3D(stem_c)
        self.csfa_stem  = CSFA(stem_c)
        self.align      = ConvGnReLU(feat_c + stem_c, out_c)
        self.res        = AnisoResBlock3D(out_c, out_c, dropout=dropout)
        self.csfa_out   = CSFA(out_c)

    def forward(self, d4, x_f_stem):
        if d4.shape[2:] != x_f_stem.shape[2:]:
            d4 = F.interpolate(
                d4, x_f_stem.shape[2:], mode="trilinear", align_corners=False
            )
        gated_stem = self.csfa_stem(self.bgate_stem(x_f_stem))
        fused = self.align(torch.cat([d4, gated_stem], dim=1))
        fused = self.res(fused)
        return self.csfa_out(fused)


class CartilageRefinementBranch(nn.Module):
    """
    End-to-End Differentiable 6-Channel Sub-Voxel Bone-Guided Cartilage Refinement Branch:
      - Extracts differentiable class probability priors `prob_prior = softmax(main_logits)`
      - Extracts FP32-safe 3D Sobel chondral surface gradients `cart_edge`
      - Extracts FP32-safe 3D Sobel subchondral bone plate gradients `bone_edge`
      - Extracts 3D perichondral bone-proximity envelopes `bone_prox`
      - Applies an Anatomical Joint-Zone Spatial Gate + Anisotropic Residual Refinement
        and adds a calibrated 6-channel residual delta `tanh(refine_scale) * head(x)` to `main_logits`.
    """
    def __init__(
        self,
        feat_c,
        nc=6,
        cartilage_idx=(2, 4, 5),
        bone_idx=(1, 3),
    ):
        super(CartilageRefinementBranch, self).__init__()
        self.nc = nc
        self.cartilage_idx = tuple(cartilage_idx)
        self.bone_idx = tuple(node_i for node_i in bone_idx if node_i < nc)
        prior_in_c = nc + len(self.cartilage_idx) + 2 * len(self.bone_idx)
        mid = max(feat_c, 34)
        prior_c = max(mid // 2, 16)
        fused_in_c = feat_c + prior_c

        self.prior_conv = nn.Sequential(
            nn.Conv3d(prior_in_c, prior_c, 1, bias=False),
            _gn(prior_c),
            nn.ReLU(inplace=True),
        )
        self.spatial_gate = nn.Conv3d(prior_c, 1, kernel_size=3, padding=1, bias=True)

        self.dw   = nn.Conv3d(fused_in_c, fused_in_c, 3, padding=1, groups=fused_in_c, bias=False)
        self.pw   = nn.Conv3d(fused_in_c, mid, 1, bias=False)
        self.norm = _gn(mid)
        self.act  = nn.ReLU(inplace=True)

        self.res_refine = AnisoResBlock3D(mid, mid, dropout=0.025)

        se_r = max(mid // 4, 4)
        self.se_avg = nn.AdaptiveAvgPool3d(1)
        self.se_fc1 = nn.Linear(mid, se_r)
        self.se_fc2 = nn.Linear(se_r, mid)
        self.se_sig = nn.Sigmoid()

        self.head = nn.Conv3d(mid, nc, 1)
        self.refine_scale = nn.Parameter(torch.full((1, nc, 1, 1, 1), 0.35))

    def forward(self, d5, main_logits):
        prob_prior = F.softmax(main_logits.float(), dim=1).to(d5.dtype)
        cart_edge  = sobel_3d(prob_prior[:, list(self.cartilage_idx)])
        if len(self.bone_idx) > 0:
            bone_prob = prob_prior[:, list(self.bone_idx)]
            bone_edge = sobel_3d(bone_prob)
            bone_prox = F.max_pool3d(bone_prob, kernel_size=7, stride=1, padding=3)
            prior_in  = torch.cat([prob_prior, cart_edge, bone_edge, bone_prox], dim=1)
        else:
            prior_in  = torch.cat([prob_prior, cart_edge], dim=1)

        prior_feat = self.prior_conv(prior_in)
        gate = torch.sigmoid(self.spatial_gate(prior_feat))
        d5_gated = d5 * (0.5 + gate)

        cat_in = torch.cat([d5_gated, prior_feat], dim=1)
        x = self.act(self.norm(self.pw(self.dw(cat_in))))
        x = self.res_refine(x)

        B, C = x.shape[:2]
        s = self.se_fc2(F.relu(self.se_fc1(self.se_avg(x).view(B, C)), inplace=True))
        x = x * (0.5 + self.se_sig(s).view(B, C, 1, 1, 1))

        scale = torch.tanh(self.refine_scale.float()).to(main_logits.dtype)
        return main_logits + scale * self.head(x)
