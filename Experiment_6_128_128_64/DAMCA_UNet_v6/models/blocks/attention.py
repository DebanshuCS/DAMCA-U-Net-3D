# -*- coding: utf-8 -*-
"""
models/blocks/attention.py — FP32-Safe Residual Attention and Boundary Gating Modules for DAMCAUNet3D.

Key Upgrades for >0.90 Cartilage Dice & IoU:
  1. Residual CSFA (Channel-Spatial Feature Attention):
     - Uses `x * (0.5 + Ms * Mc)` residual scaling instead of raw multiplicative `x * Mc * Ms`
       (which previously attenuated skip-connection gradients by 4x at every stage).
     - Uses a 3x3x3 + 7x7x7 dual-kernel spatial attention so 1-3 voxel thin cartilage sheets
       are sharpened rather than blurred by a single wide 7x7x7 kernel.
  2. Residual AttentionGate3D:
     - Uses `x * (0.5 + 0.5 * psi)` so encoder skip features are never zeroed out early in training.
  3. 100% FP32-Safe Sobel & Cross-Attention (`sobel_3d`, `BoundaryGate3D`, `GDSCAM`).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .norms_convs import _in, _gn


def sobel_3d(x, eps=1e-5):
    """
    Computes 3D Sobel directional gradient magnitude sqrt(Gx^2 + Gy^2 + Gz^2 + eps)
    explicitly in float32 (preventing float16 square/sqrt overflow or NaN gradients under AMP),
    normalized per sample to [0, 1] and returned in `x.dtype`.
    """
    orig_dtype = x.dtype
    with torch.cuda.amp.autocast(enabled=False):
        xf = x.float()
        B, C, D, H, W = xf.shape
        device = xf.device
        kx = torch.tensor([-1.0, 0.0, 1.0], device=device, dtype=torch.float32).view(1, 1, 1, 1, 3).repeat(C, 1, 1, 1, 1)
        ky = torch.tensor([-1.0, 0.0, 1.0], device=device, dtype=torch.float32).view(1, 1, 1, 3, 1).repeat(C, 1, 1, 1, 1)
        kz = torch.tensor([-1.0, 0.0, 1.0], device=device, dtype=torch.float32).view(1, 1, 3, 1, 1).repeat(C, 1, 1, 1, 1)

        gx = F.conv3d(xf, kx, padding=(0, 0, 1), groups=C)
        gy = F.conv3d(xf, ky, padding=(0, 1, 0), groups=C)
        gz = F.conv3d(xf, kz, padding=(1, 0, 0), groups=C)

        edge = torch.sqrt(gx * gx + gy * gy + gz * gz + eps)
        edge_max = edge.view(B, C, -1).max(dim=2)[0].view(B, C, 1, 1, 1)
        edge = (edge / (edge_max + eps)).clamp(0.0, 1.0)
    return edge.to(orig_dtype)


class BoundaryGate3D(nn.Module):
    """
    Boundary Gate3D (Diagram Box c: Edge amplification):
    Computes 3D Sobel gradient magnitude in float32 for numerical stability under AMP
    and amplifies boundary features via `x * (1.0 + 0.5 * sigmoid(Conv1x1(edge)))`.
    """
    def __init__(self, channels):
        super(BoundaryGate3D, self).__init__()
        kx = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float32).view(1, 1, 1, 1, 3)
        ky = kx.transpose(3, 4).contiguous()
        kz = kx.transpose(2, 4).contiguous()
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)
        self.register_buffer("kz", kz)
        self.proj = nn.Sequential(
            nn.Conv3d(1, channels, 1, bias=False),
            _gn(channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        orig_dtype = x.dtype
        B = x.shape[0]
        with torch.cuda.amp.autocast(enabled=False):
            m = x.float().mean(dim=1, keepdim=True)
            kx = self.kx.to(device=m.device, dtype=torch.float32)
            ky = self.ky.to(device=m.device, dtype=torch.float32)
            kz = self.kz.to(device=m.device, dtype=torch.float32)
            gx = F.conv3d(m, kx, padding=(0, 0, 1))
            gy = F.conv3d(m, ky, padding=(0, 1, 0))
            gz = F.conv3d(m, kz, padding=(1, 0, 0))
            edge = torch.sqrt(gx * gx + gy * gy + gz * gz + 1e-5)
            edge_max = edge.view(B, 1, -1).max(dim=2)[0].view(B, 1, 1, 1, 1)
            edge = (edge / (edge_max + 1e-5)).clamp(0.0, 1.0).to(orig_dtype)
        return x * (1.0 + 0.5 * self.proj(edge))


class ChannelAttention3D(nn.Module):
    """Channel Feature Attention with residual preservation (3D CSFA-UNet Fig. 5)."""
    def __init__(self, channels, reduction=16):
        super(ChannelAttention3D, self).__init__()
        r = max(channels // reduction, 4)
        self.avg = nn.AdaptiveAvgPool3d(1)
        self.mxp = nn.AdaptiveMaxPool3d(1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, r),
            nn.ReLU(inplace=True),
            nn.Linear(r, channels),
        )
        self.sig = nn.Sigmoid()

    def forward(self, x):
        B, C = x.shape[:2]
        a = self.mlp(self.avg(x).view(B, C))
        m = self.mlp(self.mxp(x).view(B, C))
        att = self.sig(a + m).view(B, C, 1, 1, 1)
        return x * (0.5 + att)


class SpatialAttention3D(nn.Module):
    """
    Fine-Edge + Context Spatial Feature Attention:
      Combines a sharp 3x3x3 kernel (for 1-3 voxel cartilage sheets) with a 7x7x7 kernel
      (for bone context) and applies residual gating `x * (0.5 + Ms)` so thin cartilage
      boundaries are never blurred or attenuated.
    """
    def __init__(self):
        super(SpatialAttention3D, self).__init__()
        self.conv3 = nn.Conv3d(2, 1, 3, padding=1, bias=False)
        self.conv7 = nn.Conv3d(2, 1, 7, padding=3, bias=False)
        self.sig   = nn.Sigmoid()

    def forward(self, x):
        fs = torch.cat([x.mean(1, keepdim=True), x.max(1, keepdim=True)[0]], dim=1)
        att = self.sig(0.5 * (self.conv3(fs) + self.conv7(fs)))
        return x * (0.5 + att)


class CSFA(nn.Module):
    """Residual Channel-Spatial Feature Attention (CSFA) module."""
    def __init__(self, channels, reduction=16):
        super(CSFA, self).__init__()
        self.ch = ChannelAttention3D(channels, reduction)
        self.sp = SpatialAttention3D()

    def forward(self, x):
        return self.sp(self.ch(x))


class CrossStreamGate(nn.Module):
    """
    CSG (Cross-Stream Gate) — Lightweight gated feature exchange between Coarse and Fine
    encoder streams (Diagram Box b).
    """
    def __init__(self, channels):
        super(CrossStreamGate, self).__init__()
        r = max(channels // 8, 4)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(channels * 2, r),
            nn.ReLU(inplace=True),
            nn.Linear(r, channels * 2),
            nn.Sigmoid(),
        )
        self.norm_c = _in(channels)
        self.norm_f = _in(channels)

    def forward(self, x_c, x_f):
        B, C = x_c.shape[:2]
        g = self.gate(torch.cat([x_c, x_f], dim=1))
        g_c = g[:, :C].view(B, C, 1, 1, 1)
        g_f = g[:, C:].view(B, C, 1, 1, 1)
        return (
            self.norm_c(x_c + 0.5 * g_c * x_f),
            self.norm_f(x_f + 0.5 * g_f * x_c),
        )


GSWPABlock = CrossStreamGate


class AttentionGate3D(nn.Module):
    """Residual Soft Attention Gate for decoder skip connections."""
    def __init__(self, F_g, F_l, F_int):
        super(AttentionGate3D, self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv3d(F_g, F_int, 1, bias=True),
            _in(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv3d(F_l, F_int, 1, bias=True),
            _in(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv3d(F_int, 1, 1, bias=True),
            _in(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, x1.shape[2:], mode="trilinear", align_corners=False)
        alpha = self.psi(self.relu(g1 + x1))
        return x * (0.5 + 0.5 * alpha)


class GDSCAM(nn.Module):
    """
    GDSCAM — Pooled Bidirectional Cross-Attention (Diagram Box d):
      - Pools 3D bottleneck feature maps down to a 4x4x4 grid (64 tokens -> 16x fewer tokens).
      - Executes bidirectional cross-attention matrix multiplications in float32.
    """
    def __init__(self, channels, pool_size=4):
        super(GDSCAM, self).__init__()
        d = max(channels // 8, 16)
        self.pool_size = pool_size
        self.scale = float(d) ** -0.5
        self.q_c = nn.Conv3d(channels, d, 1, bias=False)
        self.k_f = nn.Conv3d(channels, d, 1, bias=False)
        self.v_f = nn.Conv3d(channels, channels, 1, bias=False)
        self.q_f = nn.Conv3d(channels, d, 1, bias=False)
        self.k_c = nn.Conv3d(channels, d, 1, bias=False)
        self.v_c = nn.Conv3d(channels, channels, 1, bias=False)
        self.gate_c = nn.Sequential(
            nn.Conv3d(channels, channels, 1, bias=False),
            _gn(channels),
            nn.Sigmoid(),
        )
        self.gate_f = nn.Sequential(
            nn.Conv3d(channels, channels, 1, bias=False),
            _gn(channels),
            nn.Sigmoid(),
        )
        self.norm_c = _gn(channels)
        self.norm_f = _gn(channels)

    def _cross(self, q_map, k_map, v_map, tgt_shape):
        B, Cv = v_map.shape[:2]
        P = self.pool_size
        N = P ** 3
        orig_dtype = v_map.dtype
        with torch.cuda.amp.autocast(enabled=False):
            qp = F.adaptive_avg_pool3d(q_map.float(), P).view(B, -1, N).transpose(1, 2)
            kp = F.adaptive_avg_pool3d(k_map.float(), P).view(B, -1, N)
            vp = F.adaptive_avg_pool3d(v_map.float(), P).view(B, Cv, N).transpose(1, 2)
            att = F.softmax(torch.bmm(qp, kp) * self.scale, dim=-1)
            out = torch.bmm(att, vp).transpose(1, 2).view(B, Cv, P, P, P)
            out_up = F.interpolate(out, tgt_shape, mode="trilinear", align_corners=False)
        return out_up.to(orig_dtype)

    def forward(self, x_c, x_f):
        sh = x_c.shape[2:]
        cc = self._cross(self.q_c(x_c), self.k_f(x_f), self.v_f(x_f), sh)
        cf = self._cross(self.q_f(x_f), self.k_c(x_c), self.v_c(x_c), sh)
        return (
            self.norm_c(x_c + self.gate_c(cc) * cc),
            self.norm_f(x_f + self.gate_f(cf) * cf),
        )


GDSCAM3D = GDSCAM
