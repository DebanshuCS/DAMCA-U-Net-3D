# -*- coding: utf-8 -*-
"""
scripts/engine.py — NaN-Safe Training Epoch Loop & Fast GPU Sliding-Window Validation/Test Evaluator
with Single-Pass GPU Metrics, Per-Volume Physical-Spacing HD95 Tracking, and Pure Inference Timing.
"""

import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from configs import cfg, CLASS_NAMES
from utils import (
    dice_score,
    iou_score,
    precision_score,
    recall_score,
    dice_per_class,
    iou_per_class,
    precision_per_class,
    recall_per_class,
    hausdorff_per_class,
    hausdorff_distance,
    save_nifti_segmentation,
    append_scores_csv,
)
from utils.inference_utils import sliding_window_inference, _autocast_ctx


def _sanitize_gradients(model):
    """Replace any non-finite gradient elements with 0.0 so GradScaler never freezes optimizer steps."""
    for p in model.parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            torch.nan_to_num_(p.grad, nan=0.0, posinf=0.0, neginf=0.0)


@torch.no_grad()
def _fast_all_class_metrics(pred, target, nc, device=None):
    """
    Computes per-class (dice, iou, precision, recall) in a single pass on GPU (if available).
    Avoids 3x redundant CPU float32 allocations across 23.6M-voxel full volumes.
    """
    if device is not None and device.type == "cuda":
        p_t = pred.to(device, non_blocking=True)
        g_t = target.to(device, non_blocking=True)
    else:
        p_t = pred
        g_t = target

    dices, ious, precs, recs = [], [], [], []
    for c in range(1, nc):
        pm = (p_t == c)
        gm = (g_t == c)
        tp = float((pm & gm).sum().item())
        p_sum = float(pm.sum().item())
        g_sum = float(gm.sum().item())
        fp = p_sum - tp
        fn = g_sum - tp

        dices.append((2.0 * tp + 1e-6) / (p_sum + g_sum + 1e-6))
        ious.append((tp + 1e-6) / (tp + fp + fn + 1e-6))
        precs.append((tp + 1e-6) / (tp + fp + 1e-6))
        recs.append((tp + 1e-6) / (tp + fn + 1e-6))
    return dices, ious, precs, recs


def run_epoch(model, loader, optimizer, criterion, device, train=True, scaler=None):
    model.train() if train else model.eval()
    tot_loss = tot_dice = tot_iou = 0.0
    valid_loss_steps = 0
    accum = max(1, int(getattr(cfg, "GRAD_ACCUM", 1)))
    amp_on = bool(getattr(cfg, "USE_AMP", True)) and device.type == "cuda"
    use_scaler = scaler is not None and amp_on

    n_batches = len(loader)
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for step, (mri, lbl, _) in enumerate(
            tqdm(loader, leave=False, desc="Train" if train else "Val  ")
        ):
            mri = mri.to(device, non_blocking=True)
            lbl = lbl.to(device, non_blocking=True)

            if train and (step % accum == 0):
                try:
                    optimizer.zero_grad(set_to_none=True)
                except TypeError:
                    optimizer.zero_grad()

            rem = n_batches - (step - (step % accum))
            cur_accum = min(accum, rem)

            with _autocast_ctx(device, amp_on):
                outputs = model(mri)
                main_logits = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
                pred = main_logits.detach().argmax(dim=1)
                del main_logits
                loss = criterion(outputs, lbl) / float(cur_accum)
                del outputs

            is_finite = bool(torch.isfinite(loss).all().item())
            if is_finite:
                loss_val = float(loss.detach().item()) * float(cur_accum)
                tot_loss += loss_val
                valid_loss_steps += 1

            if train:
                if use_scaler:
                    if is_finite:
                        scaler.scale(loss).backward()
                    if (step + 1) % accum == 0 or (step + 1) == n_batches:
                        scaler.unscale_(optimizer)
                        _sanitize_gradients(model)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                else:
                    if is_finite:
                        loss.backward()
                    if (step + 1) % accum == 0 or (step + 1) == n_batches:
                        _sanitize_gradients(model)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
            del loss

            d_cls, i_cls, _, _ = _fast_all_class_metrics(pred, lbl, cfg.NUM_CLASSES, device=device)
            tot_dice += float(np.mean(d_cls))
            tot_iou  += float(np.mean(i_cls))
            del pred, mri, lbl

    n = max(n_batches, 1)
    n_loss = max(valid_loss_steps, 1)
    return tot_loss / n_loss, tot_dice / n, tot_iou / n


@torch.no_grad()
def validate_full(
    model,
    loader,
    criterion,
    device,
    scores_csv=None,
    scores_fields=None,
    seg_dir=None,
    save_nifti=False,
    dataset=None,
    epoch=0,
    split="val",
):
    """
    Evaluate on full volumes using coordinate-aware Gaussian-weighted sliding-window inference
    and true 3D Single-LCC + Hole-Filling anatomical post-processing.
    """
    model.eval()
    amp_on = bool(getattr(cfg, "USE_AMP", True)) and device.type == "cuda"

    if device.type == "cuda":
        torch.cuda.empty_cache()

    tot_loss = tot_dice = tot_iou = tot_prec = tot_rec = tot_hd = 0.0
    tot_pure_inf_sec = 0.0
    per_class_dice = [0.0] * cfg.NUM_CLASSES
    per_class_iou  = [0.0] * cfg.NUM_CLASSES
    per_class_prec = [0.0] * cfg.NUM_CLASSES
    per_class_rec  = [0.0] * cfg.NUM_CLASSES
    per_class_hd   = [0.0] * cfg.NUM_CLASSES
    per_class_hd_n = [0]   * cfg.NUM_CLASSES
    per_subj = []
    vis      = None

    sw_overlap = (
        float(getattr(cfg, "SW_OVERLAP", 0.50))
        if split == "test"
        else float(getattr(cfg, "VAL_SW_OVERLAP", 0.25))
    )
    use_tta  = bool(getattr(cfg, "TTA_ENABLE", True)) and (split == "test")
    # Keep validation 100% GPU-resident; run 3D LCC & hole-filling postprocessing on final test set
    do_post  = bool(getattr(cfg, "POSTPROCESS_ENABLE", True)) and (split == "test")
    prox_rad = int(getattr(cfg, "BONE_PROXIMITY_RAD", 8)) if split == "test" else 0
    default_spacing = tuple(getattr(cfg, "VOXEL_SPACING", (0.70, 0.365, 0.365)))
    max_test_vis = int(getattr(cfg, "TEST_VIS_MAX_SAMPLES", 10))
    vis_saved_cnt = 0

    for i, (mri, lbl, idx) in enumerate(tqdm(loader, leave=False, desc="%-5s" % split.capitalize())):
        need_prob = (i == 0) or (split == "test" and vis_saved_cnt < max_test_vis)
        if device.type == "cuda":
            torch.cuda.synchronize()
        v0 = time.time()
        pred, prob = sliding_window_inference(
            model=model,
            vol=mri,
            patch_size=cfg.PATCH_SIZE,
            overlap=sw_overlap,
            device=device,
            amp_on=amp_on,
            num_classes=cfg.NUM_CLASSES,
            use_tta=use_tta,
            postprocess=do_post,
            bone_idx=cfg.BONE_IDX,
            cartilage_idx=cfg.CARTILAGE_IDX,
            min_cartilage_voxels=getattr(cfg, "MIN_CARTILAGE_ISLAND", 30),
            bone_proximity_rad=prox_rad,
            sw_batch_size=getattr(cfg, "SW_BATCH_SIZE", 2),
            return_prob=need_prob,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        vol_inf_sec = time.time() - v0
        tot_pure_inf_sec += vol_inf_sec

        vi0 = int(idx[0].item()) if isinstance(idx, torch.Tensor) else int(idx[0])
        if dataset is not None and hasattr(dataset, "nib_spacings") and vi0 < len(dataset.nib_spacings):
            vol_spacing = dataset.nib_spacings[vi0]
        else:
            vol_spacing = default_spacing

        lbl_dev = lbl.to(device, non_blocking=True) if device.type == "cuda" else lbl
        pred_dev = pred.to(device, non_blocking=True) if (device.type == "cuda" and not pred.is_cuda) else pred

        # Single-pass 100% GPU metrics computation
        b_dc, b_ic, b_pr, b_rc = _fast_all_class_metrics(pred_dev, lbl_dev, cfg.NUM_CLASSES, device=device)
        vol_dice = float(np.mean(b_dc))
        vol_iou  = float(np.mean(b_ic))
        vol_prec = float(np.mean(b_pr))
        vol_rec  = float(np.mean(b_rc))

        tot_dice += vol_dice
        tot_iou  += vol_iou
        tot_prec += vol_prec
        tot_rec  += vol_rec
        tot_loss += (1.0 - vol_dice)

        # 100% GPU 3D HD95 computation (~0.04s/vol on RTX A5000)
        hd_per_cls = hausdorff_per_class(pred_dev, lbl_dev, cfg.NUM_CLASSES, spacing=vol_spacing)

        valid_hd_cls = [float(v) for v in hd_per_cls if v is not None and not np.isnan(v)]
        vol_mean_hd = float(np.mean(valid_hd_cls)) if valid_hd_cls else 0.0
        tot_hd += vol_mean_hd

        for c in range(1, cfg.NUM_CLASSES):
            per_class_dice[c] += b_dc[c - 1]
            per_class_iou[c]  += b_ic[c - 1]
            per_class_prec[c] += b_pr[c - 1]
            per_class_rec[c]  += b_rc[c - 1]
            v_hd = hd_per_cls[c - 1]
            if v_hd is not None and not np.isnan(v_hd):
                per_class_hd[c]   += float(v_hd)
                per_class_hd_n[c] += 1

        if i == 0 and prob is not None:
            vis = (mri.cpu(), lbl.cpu(), pred.cpu(), prob.cpu())

        if dataset is not None:
            for b in range(pred.shape[0]):
                vi = int(idx[b].item()) if isinstance(idx, torch.Tensor) else int(idx[b])
                sid = os.path.basename(dataset.mri_paths[vi]).split(".")[0]
                b_hd = [
                    float(v) if (v is not None and not np.isnan(v)) else 0.0
                    for v in hd_per_cls
                ]
                per_subj.append(
                    {
                        "sid": sid,
                        "dice": b_dc,
                        "iou": b_ic,
                        "prec": b_pr,
                        "rec": b_rc,
                        "hd": b_hd,
                        "inference_seconds": vol_inf_sec,
                    }
                )

                if scores_csv and scores_fields:
                    row = {
                        "epoch": epoch,
                        "subject_id": sid,
                        "mean_dice": vol_dice,
                        "mean_iou": vol_iou,
                        "mean_precision": vol_prec,
                        "mean_recall": vol_rec,
                        "hausdorff": vol_mean_hd,
                    }
                    for c in range(1, cfg.NUM_CLASSES):
                        n = CLASS_NAMES[c].replace(" ", "_").replace(".", "")
                        row["dice_%s" % n] = b_dc[c - 1]
                        row["iou_%s" % n]  = b_ic[c - 1]
                        row["prec_%s" % n] = b_pr[c - 1]
                        row["rec_%s" % n]  = b_rc[c - 1]
                        row["hd_%s" % n]   = b_hd[c - 1]
                    append_scores_csv(scores_csv, scores_fields, row)

        if split == "test" and dataset is not None and vis_saved_cnt < max_test_vis:
            from utils import save_vis

            for b in range(pred.shape[0]):
                if vis_saved_cnt >= max_test_vis:
                    break
                vi = int(idx[b].item()) if isinstance(idx, torch.Tensor) else int(idx[b])
                sid = os.path.basename(dataset.mri_paths[vi]).split(".")[0]
                save_vis(
                    mri[b : b + 1].cpu(),
                    lbl[b : b + 1].cpu(),
                    pred[b : b + 1].cpu(),
                    prob[b : b + 1].cpu(),
                    epoch="Final-Test",
                    save_dir=cfg.TEST_VIS_DIR,
                    subject_id=sid,
                    num_classes=cfg.NUM_CLASSES,
                    dpi=300,
                )
                vis_saved_cnt += 1

        if save_nifti and dataset and seg_dir:
            for b in range(pred.shape[0]):
                vi = int(idx[b].item()) if isinstance(idx, torch.Tensor) else int(idx[b])
                aff = dataset.nib_affines[vi]
                name = os.path.basename(dataset.mri_paths[vi]).replace(".nii.gz", "_seg.nii.gz")
                pred_np = pred[b].cpu().numpy()
                if hasattr(dataset, "restore_full_volume"):
                    pred_np = dataset.restore_full_volume(vi, pred_np)
                save_nifti_segmentation(pred_np, aff, os.path.join(seg_dir, name))

    n    = max(len(loader), 1)
    pcd  = [v / n for v in per_class_dice]
    pcio = [v / n for v in per_class_iou]
    pcpr = [v / n for v in per_class_prec]
    pcre = [v / n for v in per_class_rec]
    pchd = [
        (per_class_hd[c] / per_class_hd_n[c]) if per_class_hd_n[c] > 0 else 0.0
        for c in range(cfg.NUM_CLASSES)
    ]

    pure_inf_sec = tot_pure_inf_sec / float(max(n, 1))
    return (
        tot_loss / n,
        tot_dice / n,
        tot_iou / n,
        tot_prec / n,
        tot_rec / n,
        tot_hd / n,
        vis,
        pcd,
        pcio,
        pcpr,
        pcre,
        pchd,
        per_subj,
        pure_inf_sec,
    )
