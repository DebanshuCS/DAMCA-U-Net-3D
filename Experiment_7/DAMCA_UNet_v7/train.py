# -*- coding: utf-8 -*-
"""
train.py — DAMCA U-Net (DAMCAUNet3D) Training & Evaluation Pipeline (Experiment 6 / DAMCA_UNet_v6).
"""

import os
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

if sys.version_info[0] < 3 and not os.environ.get("_DAMCA_PY3_REEXEC"):
    os.environ["_DAMCA_PY3_REEXEC"] = "1"
    for _cand in (
        "/nas_hcfc/debanshu001/DAMCA_Experiments/colab_env/bin/python",
        "/home/debanshu001/colab_env/bin/python",
        "/home/debanshu001/miniconda3/bin/python",
        "/home/debanshu001/anaconda3/bin/python",
        "python3",
    ):
        try:
            os.execvp(_cand, [_cand] + sys.argv)
        except OSError:
            continue

import math
import time
import inspect
import warnings
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torch.optim.lr_scheduler import LambdaLR
from torch.cuda.amp import GradScaler

warnings.filterwarnings("ignore")

from configs import cfg, CLASS_NAMES
from data import KneeDataset
from models import DAMCAUNet3D
from losses import DeepSupervisionLoss
from utils import (
    init_scores_csv,
    write_summary_txt,
    save_vis,
    plot_curves,
    plot_test_metrics,
)
from scripts.engine import run_epoch, validate_full

torch.manual_seed(cfg.SEED)
np.random.seed(cfg.SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(cfg.SEED)


def _safe_torch_load(path, map_location):
    kwargs = {"map_location": map_location}
    if hasattr(inspect, "signature") and "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = False
    return torch.load(path, **kwargs)


def cosine_schedule_with_warmup(optimizer, warmup_ep, total_ep, eta_min=1e-7, base_lr=2.0e-4):
    def lr_fn(epoch):
        if epoch < warmup_ep:
            return float(epoch + 1) / float(max(warmup_ep, 1))
        progress = float(epoch - warmup_ep) / float(max(total_ep - warmup_ep, 1))
        return eta_min / base_lr + 0.5 * (1.0 - eta_min / base_lr) * (1.0 + math.cos(math.pi * progress))
    return LambdaLR(optimizer, lr_fn)


def build_optimizer(model, cfg_obj):
    cart_keywords = ("cart_refine", "fine_conv", "fine_proj", "stem.fine", "res_f")
    base_params, cart_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in cart_keywords):
            cart_params.append(p)
        else:
            base_params.append(p)

    lr = float(getattr(cfg_obj, "LR", 2.0e-4))
    cart_mult = float(getattr(cfg_obj, "LR_CART_MULT", 1.0))
    wd = float(getattr(cfg_obj, "WEIGHT_DECAY", 1e-4))

    param_groups = [{"params": base_params, "lr": lr}]
    if cart_params:
        param_groups.append({"params": cart_params, "lr": lr * cart_mult})
    return torch.optim.AdamW(param_groups, lr=lr, weight_decay=wd)


def main():
    t_wall_start = time.time()
    dev = cfg.DEVICE

    for _d in (
        cfg.CKPT_DIR,
        cfg.VIS_DIR,
        cfg.TEST_VIS_DIR,
        cfg.SAVE_DIR,
        cfg.SCORES_DIR,
        cfg.SEG_DIR,
        cfg.TEST_METRICS_DIR,
    ):
        if not os.path.exists(_d):
            os.makedirs(_d)

    if dev.type == "cuda" and cfg.VRAM_FRACTION < 1.0:
        idx = dev.index or 0
        if hasattr(torch.cuda, "set_per_process_memory_fraction"):
            torch.cuda.set_per_process_memory_fraction(cfg.VRAM_FRACTION, device=idx)
        total_gb = torch.cuda.get_device_properties(idx).total_memory / 1e9
        print("  VRAM cap: %.0f%% of %.1f GB (~%.1f GB)" % (
            cfg.VRAM_FRACTION * 100.0, total_gb, total_gb * cfg.VRAM_FRACTION
        ))

    print("\n" + "=" * 76)
    print("  DAMCA U-Net (DAMCAUNet3D) - 3D Knee MRI Segmentation (Experiment 7)")
    print("  Device: %s   InChannels: %d (3D Coords: %s)   Classes: %d   AMP: %s" % (
        str(dev), cfg.IN_CHANNELS, str(getattr(cfg, "USE_COORD_CHANNELS", True)), cfg.NUM_CLASSES, str(cfg.USE_AMP)
    ))
    print("  Patch Size: %s (x%d/vol)   Val Overlap: %s   Test Overlap: %s   SW Batch: %d" % (
        str(cfg.PATCH_SIZE), cfg.PATCHES_PER_VOLUME, str(cfg.VAL_SW_OVERLAP), str(cfg.SW_OVERLAP), getattr(cfg, "SW_BATCH_SIZE", 4)
    ))
    print("  DualStem: %s   DenseASPP: %s (d=%s)   BaseFeatures: %d" % (
        str(cfg.USE_DUAL_STEM), str(cfg.USE_ASPP), str(cfg.ASPP_DILATIONS), cfg.BASE_FEATURES
    ))
    print("  Batch: %d   GradAccum: %d   LR: %s (Cart x%s)   GGF Blur: %s   ROI Crop: %s" % (
        cfg.BATCH_SIZE, cfg.GRAD_ACCUM, str(cfg.LR), str(cfg.LR_CART_MULT), str(cfg.GGF_ENABLE), str(getattr(cfg, "ROI_ENABLE", False))
    ))
    print("  Loss: %.2f SoftDice + %.2f CrossEntropy (nnU-Net / UNETR++ Standard)" % (
        getattr(cfg, "DICE_WEIGHT", 1.0), getattr(cfg, "CE_WEIGHT", 1.0)
    ))
    print("=" * 76 + "\n")

    # ── Datasets ──────────────────────────────────────────────────────────────
    train_patch_ds = KneeDataset(
        cfg.TRAIN_MRI_DIR,
        cfg.TRAIN_LABEL_DIR,
        augment=True,
        num_classes=cfg.NUM_CLASSES,
        return_full=False,
    )
    val_full_ds = KneeDataset(
        cfg.TRAIN_MRI_DIR,
        cfg.TRAIN_LABEL_DIR,
        augment=False,
        num_classes=cfg.NUM_CLASSES,
        return_full=True,
    )
    test_ds = KneeDataset(
        cfg.TEST_MRI_DIR,
        cfg.TEST_LABEL_DIR,
        augment=False,
        num_classes=cfg.NUM_CLASSES,
        return_full=True,
    )

    val_n = max(1, int(0.2 * len(train_patch_ds)))
    trn_n = len(train_patch_ds) - val_n
    g = torch.Generator().manual_seed(cfg.SEED)
    indices = torch.randperm(len(train_patch_ds), generator=g).tolist()
    trn_idx, val_idx = indices[:trn_n], indices[trn_n:]

    patches_per_vol = max(1, int(getattr(cfg, "PATCHES_PER_VOLUME", 1)))
    trn_patch_indices = trn_idx * patches_per_vol

    trn_ds = Subset(train_patch_ds, trn_patch_indices)
    val_ds = Subset(val_full_ds, val_idx)

    nw = min(4, os.cpu_count() or 1)
    try:
        trn_dl = DataLoader(
            trn_ds,
            cfg.BATCH_SIZE,
            shuffle=True,
            num_workers=nw,
            pin_memory=True,
            persistent_workers=(nw > 0),
        )
    except TypeError:
        trn_dl = DataLoader(
            trn_ds,
            cfg.BATCH_SIZE,
            shuffle=True,
            num_workers=nw,
            pin_memory=True,
        )
    val_dl = DataLoader(val_ds, 1, shuffle=False, num_workers=nw, pin_memory=True)
    tst_dl = DataLoader(test_ds, 1, shuffle=False, num_workers=nw, pin_memory=True)
    print(
        "  Train=%d vols (%d patches/ep)  Val=%d vols  Test=%d vols\n"
        % (len(trn_idx), len(trn_ds), len(val_ds), len(test_ds))
    )

    # ── Model, Optimizer, Loss ────────────────────────────────────────────────
    model = DAMCAUNet3D(cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("  Trainable parameters: %s (~%.2fM)\n" % (format(n_params, ","), n_params / 1e6))

    if cfg.USE_AMP and dev.type == "cuda":
        for m in model.modules():
            if isinstance(m, nn.InstanceNorm3d):
                m.float()

    optimizer = build_optimizer(model, cfg)
    scheduler = cosine_schedule_with_warmup(
        optimizer, cfg.WARMUP_EPOCHS, cfg.EPOCHS, eta_min=1e-7, base_lr=cfg.LR
    )
    criterion = DeepSupervisionLoss(cfg).to(dev)
    scaler = GradScaler(enabled=(cfg.USE_AMP and dev.type == "cuda"))

    val_csv, val_fields   = init_scores_csv(cfg.SCORES_DIR, cfg.NUM_CLASSES, "val")
    test_csv, test_fields = init_scores_csv(cfg.SCORES_DIR, cfg.NUM_CLASSES, "test")

    hist = {
        k: []
        for k in [
            "train_loss",
            "train_dice",
            "train_iou",
            "val_loss",
            "val_dice",
            "val_bone_dice",
            "val_cart_dice",
            "val_iou",
            "val_hd",
            "lr",
        ]
    }
    for c in range(1, cfg.NUM_CLASSES):
        hist["val_dice_c%d" % c] = []

    best_fg_dice   = -1.0
    best_cart_dice = -1.0
    best_epoch     = 1
    best_cart_ep   = 1
    patience_cnt   = 0
    pure_train_sec = 0.0
    total_val_sec  = 0.0
    last_val_inf_sec = 0.0

    # ── Resume ────────────────────────────────────────────────────────────────
    LATEST = os.path.join(cfg.CKPT_DIR, "latest.pth")
    start_epoch = 1
    if "--resume" in sys.argv and os.path.exists(LATEST):
        ckpt = _safe_torch_load(LATEST, map_location=dev)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optim"])
        scheduler.load_state_dict(ckpt["sched"])
        hist = ckpt.get("hist", hist)
        start_epoch = ckpt["epoch"] + 1
        best_fg_dice = ckpt.get(
            "best_fg_dice",
            max(hist["val_dice"]) if hist.get("val_dice") else -1.0,
        )
        best_cart_dice = ckpt.get(
            "best_cart_dice",
            max(hist.get("val_cart_dice", [-1.0])) if hist.get("val_cart_dice") else -1.0,
        )
        best_epoch = ckpt.get("best_epoch", ckpt["epoch"])
        best_cart_ep = ckpt.get("best_cart_ep", ckpt["epoch"])
        pure_train_sec = float(ckpt.get("pure_train_sec", 0.0))
        total_val_sec  = float(ckpt.get("total_val_sec", 0.0))
        print(
            "  Resumed from epoch %d  (best FG Dice: %.4f, best Cart Dice: %.4f)\n"
            % (ckpt["epoch"], best_fg_dice, best_cart_dice)
        )

    print("%s\n  Training ...\n%s" % ("-" * 76, "-" * 76))

    epoch_times = []
    for epoch in range(start_epoch, cfg.EPOCHS + 1):
        criterion.update_epoch(epoch, cfg.EPOCHS)

        t_trn0 = time.time()
        tl, td, ti = run_epoch(
            model, trn_dl, optimizer, criterion, dev, train=True, scaler=scaler
        )
        trn_elapsed = time.time() - t_trn0
        pure_train_sec += trn_elapsed
        epoch_times.append(round(trn_elapsed, 2))

        do_val = (
            (epoch == 1)
            or (epoch % cfg.VAL_EVERY_N_EPOCHS == 0)
            or (epoch == cfg.EPOCHS)
        )
        val_elapsed = 0.0
        if do_val:
            t_val0 = time.time()
            save_val_nifti = bool(getattr(cfg, "SAVE_VAL_NIFTI", False)) and (epoch % 10 == 0)
            vl, vd, vi, vp, vr, vh, vis, pcd, pcio, pcpr, pcre, pchd, _, val_inf_s = validate_full(
                model,
                val_dl,
                criterion,
                dev,
                dataset=val_full_ds,
                seg_dir=cfg.SEG_DIR,
                save_nifti=save_val_nifti,
                scores_csv=val_csv,
                scores_fields=val_fields,
                epoch=epoch,
                split="val",
            )
            val_elapsed = time.time() - t_val0
            total_val_sec += val_elapsed
            last_val_inf_sec = val_inf_s
            mean_fg_dice   = float(vd)
            mean_bone_dice = float(np.mean([pcd[c] for c in cfg.BONE_IDX]))
            mean_cart_dice = float(np.mean([pcd[c] for c in cfg.CARTILAGE_IDX]))
        else:
            vl = hist["val_loss"][-1] if hist["val_loss"] else tl
            vd = hist["val_dice"][-1] if hist["val_dice"] else td
            vi = hist["val_iou"][-1]  if hist["val_iou"]  else ti
            vh = hist["val_hd"][-1]   if hist["val_hd"]   else 0.0
            vp = vr = 0.0
            vis = None
            pcd = [0.0] + [
                hist["val_dice_c%d" % c][-1] if hist["val_dice_c%d" % c] else 0.0
                for c in range(1, cfg.NUM_CLASSES)
            ]
            mean_fg_dice   = float(vd)
            mean_bone_dice = hist["val_bone_dice"][-1] if hist["val_bone_dice"] else 0.0
            mean_cart_dice = hist["val_cart_dice"][-1] if hist["val_cart_dice"] else 0.0

        scheduler.step()
        cur_lr = optimizer.param_groups[0]["lr"]

        for k, v in [
            ("train_loss", tl),
            ("train_dice", td),
            ("train_iou", ti),
            ("val_loss", vl),
            ("val_dice", mean_fg_dice),
            ("val_bone_dice", mean_bone_dice),
            ("val_cart_dice", mean_cart_dice),
            ("val_iou", vi),
            ("val_hd", vh),
            ("lr", cur_lr),
        ]:
            hist[k].append(v)
        for c in range(1, cfg.NUM_CLASSES):
            hist["val_dice_c%d" % c].append(pcd[c])

        if do_val and vis is not None and (epoch % 5 == 0 or epoch == 1):
            try:
                subj_id = os.path.basename(val_full_ds.mri_paths[val_idx[0]]).split(".")[0]
            except Exception:
                subj_id = "Unknown"
            save_vis(
                vis[0],
                vis[1],
                vis[2],
                vis[3],
                epoch=epoch,
                save_dir=cfg.VIS_DIR,
                subject_id=subj_id,
                num_classes=cfg.NUM_CLASSES,
                dpi=300,
            )

        bone_str = "  ".join("L%d:%.3f" % (c, pcd[c]) for c in cfg.BONE_IDX)
        cart_str = "  ".join("L%d:%.3f" % (c, pcd[c]) for c in cfg.CARTILAGE_IDX)
        if do_val:
            time_tag = "train=%.0fs, val=%.0fs" % (trn_elapsed, val_elapsed)
        else:
            time_tag = "train=%.0fs" % trn_elapsed
        print("\nEpoch %03d/%d  [%s]  LR=%.2e" % (epoch, cfg.EPOCHS, time_tag, cur_lr))
        print("  Train  loss=%.4f  Dice=%.4f  IoU=%.4f" % (tl, td, ti))
        print(
            "  Val    loss=%.4f  mean_fg_dice=%.4f  mean_bone_dice=%.4f  mean_cart_dice=%.4f  IoU=%.4f  Prec=%.4f  Rec=%.4f  HD95=%.2fmm"
            % (vl, mean_fg_dice, mean_bone_dice, mean_cart_dice, vi, vp, vr, vh)
        )
        print("  Bone      (%.4f) : %s" % (mean_bone_dice, bone_str))
        print("  Cartilage (%.4f) : %s" % (mean_cart_dice, cart_str))

        if do_val:
            improved = False
            if mean_fg_dice > best_fg_dice:
                best_fg_dice, best_epoch, patience_cnt = mean_fg_dice, epoch, 0
                improved = True
                torch.save(
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "optim": optimizer.state_dict(),
                        "dice": mean_fg_dice,
                        "mean_fg_dice": mean_fg_dice,
                        "mean_bone_dice": mean_bone_dice,
                        "mean_cart_dice": mean_cart_dice,
                        "iou": vi,
                        "hd": vh,
                    },
                    os.path.join(cfg.CKPT_DIR, "best_model.pth"),
                )
                print("  [OK] Best FG checkpoint saved        (mean_fg_dice=%.4f)" % mean_fg_dice)

            if mean_cart_dice > best_cart_dice:
                best_cart_dice, best_cart_ep = mean_cart_dice, epoch
                patience_cnt = 0
                improved = True
                torch.save(
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "optim": optimizer.state_dict(),
                        "dice": mean_fg_dice,
                        "mean_fg_dice": mean_fg_dice,
                        "mean_bone_dice": mean_bone_dice,
                        "mean_cart_dice": mean_cart_dice,
                        "iou": vi,
                        "hd": vh,
                    },
                    os.path.join(cfg.CKPT_DIR, "best_cartilage_model.pth"),
                )
                print("  [*]  Best Cartilage checkpoint saved (mean_cart_dice=%.4f)" % mean_cart_dice)

            if not improved:
                patience_cnt += 1
                print("  EarlyStopping %d/%d" % (patience_cnt, cfg.PATIENCE))
                if patience_cnt >= cfg.PATIENCE:
                    print("\n  Early stopping at epoch %d  (best FG epoch=%d, best Cart epoch=%d)" % (
                        epoch, best_epoch, best_cart_ep
                    ))
                    break

        torch.save(
            {
                "epoch": epoch,
                "hist": hist,
                "best_fg_dice": best_fg_dice,
                "best_cart_dice": best_cart_dice,
                "best_epoch": best_epoch,
                "best_cart_ep": best_cart_ep,
                "pure_train_sec": pure_train_sec,
                "total_val_sec": total_val_sec,
                "model": model.state_dict(),
                "optim": optimizer.state_dict(),
                "sched": scheduler.state_dict(),
            },
            os.path.join(cfg.CKPT_DIR, "latest.pth"),
        )

        if epoch % 5 == 0 or epoch == 1:
            plot_curves(hist, cfg.SAVE_DIR, "ep%03d" % epoch, cfg.NUM_CLASSES)

    plot_curves(hist, cfg.SAVE_DIR, "final", cfg.NUM_CLASSES)
    print("\n  Pure Training complete in %.2f hrs (Val time: %.2f hrs)" % (
        pure_train_sec / 3600.0, total_val_sec / 3600.0
    ))

    # ── Test evaluation ───────────────────────────────────────────────────────
    cart_ckpt_path = os.path.join(cfg.CKPT_DIR, "best_cartilage_model.pth")
    best_ckpt_path = os.path.join(cfg.CKPT_DIR, "best_model.pth")
    if os.path.exists(best_ckpt_path) and best_fg_dice >= best_cart_dice:
        eval_ckpt_path, eval_ep = best_ckpt_path, best_epoch
    elif os.path.exists(cart_ckpt_path):
        eval_ckpt_path, eval_ep = cart_ckpt_path, best_cart_ep
    elif os.path.exists(best_ckpt_path):
        eval_ckpt_path, eval_ep = best_ckpt_path, best_epoch
    else:
        eval_ckpt_path, eval_ep = LATEST, cfg.EPOCHS

    print("\n" + "-" * 76)
    print("  Test evaluation  (checkpoint=%s, epoch=%s) ..." % (os.path.basename(eval_ckpt_path), str(eval_ep)))
    print("-" * 76)

    # Free training optimizer/scaler states so full GPU VRAM is dedicated to batched test inference
    del optimizer, scheduler, scaler
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    if os.path.exists(eval_ckpt_path):
        ckpt = _safe_torch_load(eval_ckpt_path, map_location=dev)
        model.load_state_dict(ckpt["model"])

    tl, td, ti, tp, tr, th, vis, pcd, pcio, pcpr, pcre, pchd, per_subj, test_inf_sec = validate_full(
        model,
        tst_dl,
        criterion,
        dev,
        dataset=test_ds,
        seg_dir=cfg.SEG_DIR,
        save_nifti=True,
        scores_csv=test_csv,
        scores_fields=test_fields,
        epoch=eval_ep,
        split="test",
    )

    test_bone_dice = float(np.mean([pcd[c] for c in cfg.BONE_IDX]))
    test_cart_dice = float(np.mean([pcd[c] for c in cfg.CARTILAGE_IDX]))

    W = 86
    print("\n  +" + "=" * W + "+")
    print("  |  %-*s|" % (W - 2, "TEST RESULTS - DAMCA U-Net (DAMCAUNet3D - Experiment 6)"))
    print("  |  Mean FG Dice: %.4f   Bone Dice: %.4f   Cartilage Dice: %.4f%-*s|" % (
        td, test_bone_dice, test_cart_dice, W - 75, ""
    ))
    print("  |  Mean IoU: %.4f       Precision: %.4f   Recall: %.4f          HD95: %.2f mm%-*s|" % (
        ti, tp, tr, th, W - 77, ""
    ))
    print("  +" + "-" * W + "+")
    print("  |  %-22s  %7s  %7s  %7s  %7s  %7s  %10s|" % ("Class", "Dice", "IoU", "Prec", "Rec", "HD95", ""))
    print("  +" + "-" * W + "+")
    summary = {
        "Mean_Dice": td,
        "Mean_Bone_Dice": test_bone_dice,
        "Mean_Cartilage_Dice": test_cart_dice,
        "Mean_IoU": ti,
        "Mean_Precision": tp,
        "Mean_Recall": tr,
        "HD95_mm": th,
    }
    for c in range(1, cfg.NUM_CLASSES):
        flag     = "[>=0.95]" if pcd[c] >= 0.95 else "[>=0.90]" if pcd[c] >= 0.90 else "[<0.90] "
        cart_tag = " *" if c in cfg.CARTILAGE_IDX else "  "
        print("  |  %-22s  %7.4f  %7.4f  %7.4f  %7.4f  %7.2f  %s%s|" % (
            CLASS_NAMES[c], pcd[c], pcio[c], pcpr[c], pcre[c], pchd[c], flag, cart_tag
        ))
        summary["Dice_%s" % CLASS_NAMES[c]] = pcd[c]
        summary["IoU_%s" % CLASS_NAMES[c]]  = pcio[c]
        summary["HD95_%s" % CLASS_NAMES[c]] = pchd[c]
    print("  +" + "=" * W + "+")
    print("  (* = cartilage class)")
    write_summary_txt(cfg.SCORES_DIR, summary, eval_ep, "test")

    from utils.logging_utils import save_execution_timing
    save_execution_timing(
        cfg.SCORES_DIR,
        pure_train_sec,
        val_inf_sec_per_vol=last_val_inf_sec if last_val_inf_sec > 0 else test_inf_sec,
        test_inf_sec_per_vol=test_inf_sec,
        epoch_timings=epoch_times,
        total_val_sec=total_val_sec,
        total_wall_sec=(time.time() - t_wall_start),
    )

    if per_subj:
        dices = [np.mean(s["dice"]) for s in per_subj]
        print(
            "\n  Test Dice spread: min=%.4f  max=%.4f  mean=%.4f  std=%.4f"
            % (np.min(dices), np.max(dices), np.mean(dices), np.std(dices))
        )

    plot_test_metrics(
        pcd,
        pcio,
        pchd,
        per_subj,
        save_dir=cfg.TEST_METRICS_DIR,
        epoch=eval_ep,
        num_classes=cfg.NUM_CLASSES,
    )

    if vis is not None:
        save_vis(
            vis[0],
            vis[1],
            vis[2],
            vis[3],
            epoch="Final-Test",
            save_dir=cfg.TEST_VIS_DIR,
            subject_id="TEST",
            num_classes=cfg.NUM_CLASSES,
            dpi=300,
        )

    print("\n  Run complete in %.2f hrs (Pure Train: %.2f hrs)" % (
        (time.time() - t_wall_start) / 3600.0, pure_train_sec / 3600.0
    ))


if __name__ == "__main__":
    main()
