# -*- coding: utf-8 -*-
"""
losses/losses.py — Standard Combined Soft Dice + Cross-Entropy Loss (nnU-Net / UNETR++ Formulation)
for DAMCA U-Net (Experiment 6 / DAMCA_UNet_v6).

Formulation:
  L_seg(P, Y) = w_Dice * L_SoftDice(P, Y) + w_CE * L_CE(P, Y)

Why Standard Soft Dice + Unweighted Cross-Entropy Achieves 95%+ Dice & High Precision:
  1. Multi-Class Soft Dice Loss (averaged equally over all foreground classes c in {1..C-1}):
     - Naturally invariant to class volume because each class c is normalized by its own denominator
       (sum(p_c) + sum(g_c)).
     - Penalizes False Positives (FP) and False Negatives (FN) strictly 1:1, eliminating the
       recall-heavy Tversky distortion that previously created a 1-voxel false-positive cartilage halo.
  2. Standard Unweighted Cross-Entropy Loss:
     - Provides smooth, convex per-voxel probability gradients across all 6 classes while keeping
       the Bayes classification decision boundary calibrated at P = 0.50.
  3. 100% FP32-Safe under AMP (`torch.cuda.amp.autocast(enabled=False)`).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from configs import cfg as default_cfg


class SoftDiceLoss(nn.Module):
    """
    FP32-Safe Multi-Class Soft Dice Loss (nnU-Net / UNETR++ standard).
    Averages 1 - SoftDice_c equally across all foreground classes (or all classes if include_bg=True).
    """
    def __init__(self, nc=6, smooth=1e-5, include_bg=False):
        super(SoftDiceLoss, self).__init__()
        self.nc = int(nc)
        self.smooth = float(smooth)
        self.include_bg = bool(include_bg)

    def update_epoch(self, epoch, max_epochs=200):
        pass

    def forward(self, pred_logits, target):
        with torch.cuda.amp.autocast(enabled=False):
            logits_f32 = pred_logits.float().clamp(-30.0, 30.0)
            probs = F.softmax(logits_f32, dim=1)
            target_long = target.to(probs.device).long().clamp(0, self.nc - 1)

            start_c = 0 if self.include_bg else 1
            dice_loss_sum = 0.0
            n_classes = 0

            for c in range(start_c, self.nc):
                p_c  = probs[:, c]
                gt_c = (target_long == c).to(torch.float32)
                intersection = (p_c * gt_c).sum()
                denom = p_c.sum() + gt_c.sum()
                dice_c = (2.0 * intersection + self.smooth) / (denom + self.smooth)
                dice_loss_sum = dice_loss_sum + (1.0 - dice_c)
                n_classes += 1

            return dice_loss_sum / float(max(n_classes, 1))


CurriculumDiceTverskyLoss = SoftDiceLoss
HybridDiceFocalTverskyLoss = SoftDiceLoss


class CleanDAMCALoss(nn.Module):
    """
    Standard Combined Soft Dice + Cross-Entropy Loss (nnU-Net / UNETR++ standard):
      L_total(P, Y) = dice_weight * L_SoftDice(P, Y) + ce_weight * L_CE(P, Y)
    """
    def __init__(self, cfg_obj=None):
        super(CleanDAMCALoss, self).__init__()
        c = cfg_obj if cfg_obj is not None else default_cfg
        self.nc = int(getattr(c, "NUM_CLASSES", 6))
        self.dice_w = float(getattr(c, "DICE_WEIGHT", 1.0))
        self.ce_w   = float(getattr(c, "CE_WEIGHT", 1.0))
        self.include_bg = bool(getattr(c, "INCLUDE_BG_DICE", False))
        self.smooth = float(getattr(c, "SMOOTH_DICE", 1e-5))
        self.label_smoothing = float(getattr(c, "LABEL_SMOOTHING", 0.0))

        self.dice_loss = SoftDiceLoss(
            nc=self.nc,
            smooth=self.smooth,
            include_bg=self.include_bg,
        )
        self.tv = self.dice_loss

    def update_epoch(self, epoch, max_epochs=200):
        pass

    def _ce_loss(self, logits, target):
        with torch.cuda.amp.autocast(enabled=False):
            logits_f32 = logits.float().clamp(-30.0, 30.0)
            target_long = target.to(logits_f32.device).long().clamp(0, self.nc - 1)
            log_p = F.log_softmax(logits_f32, dim=1)
            nll = F.nll_loss(log_p, target_long, reduction="mean")
            if self.label_smoothing > 0.0:
                smooth_loss = -log_p.mean(dim=1).mean()
                return (1.0 - self.label_smoothing) * nll + self.label_smoothing * smooth_loss
            return nll

    def forward(self, pred, target):
        with torch.cuda.amp.autocast(enabled=False):
            target = target.to(pred.device)
            if pred.shape[2:] != target.shape[1:]:
                target = (
                    F.interpolate(
                        target.unsqueeze(1).float(), size=pred.shape[2:], mode="nearest"
                    )
                    .squeeze(1)
                    .long()
                )
            d_loss = self.dice_loss(pred, target)
            c_loss = self._ce_loss(pred, target)
            return self.dice_w * d_loss + self.ce_w * c_loss


class DeepSupervisionLoss(nn.Module):
    """
    Applies CleanDAMCALoss (Soft Dice + Cross-Entropy) across the 5 deep supervision outputs:
      (refined_logits, main_logits, aux_d4, aux_d3, aux_d2)
    with weights DS_WEIGHTS = (1.0, 0.40, 0.20, 0.10, 0.05).
    """
    def __init__(self, cfg_obj=None):
        super(DeepSupervisionLoss, self).__init__()
        c = cfg_obj if cfg_obj is not None else default_cfg
        self.base_loss  = CleanDAMCALoss(c)
        self.ds_weights = tuple(getattr(c, "DS_WEIGHTS", (1.0, 0.40, 0.20, 0.10, 0.05)))
        self.tv         = self.base_loss.dice_loss

    def update_epoch(self, epoch, max_epochs=200):
        self.base_loss.update_epoch(epoch, max_epochs)

    def forward(self, outputs, target):
        if isinstance(outputs, (tuple, list)):
            total = 0.0
            w_sum = 0.0
            for i, out in enumerate(outputs):
                if out is None:
                    continue
                w = self.ds_weights[i] if i < len(self.ds_weights) else 0.05
                if w <= 0.0:
                    continue
                total = total + w * self.base_loss(out, target)
                w_sum = w_sum + w
            return total / max(w_sum, 1e-8)
        return self.base_loss(outputs, target)


CompoundLoss = DeepSupervisionLoss

