# -*- coding: utf-8 -*-
"""
utils/visualization.py — Uncropped 1:1 Physical-Aspect Diagnostic Visualization Panel
+ Training Curves & Test Metrics Dashboard (Experiment 6 / DAMCA_UNet_v6).

Key Upgrades:
  1. Full Uncropped Anatomical FOV with Exact 1:1 Physical Proportions (Matching Reference Image 2):
     - Never crops off the outer leg circumference in Row 2 (Coronal) or Row 3 (Axial).
     - Pads the shorter physical axis with clean dark margins so the physical millimeter width
       (W * dx_mm) equals the physical millimeter height (H * dy_mm = 384 * 0.365 = 140.16 mm),
       rendering every view at true 1:1 physical proportions with zero horizontal stretching.
     - Row 3 (Axial) displays the entire circular cross-section of the knee, while Row 4
       (Axial joint crop) zooms into the patellofemoral/condylar cartilage interface.
  2. Explicit `HD95 (mm)` Labeling across all training curves and test metric dashboards.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.ndimage import gaussian_filter

from configs import cfg, CLASS_NAMES, CLASS_COLORS

_CMAP   = ListedColormap(CLASS_COLORS)
_NORM   = BoundaryNorm(boundaries=np.arange(-0.5, cfg.NUM_CLASSES),
                       ncolors=cfg.NUM_CLASSES)
_BG_COL = "#0a0a0f"


def _norm_gray(s):
    """Percentile-based contrast normalization with gamma midtone brightening."""
    valid = s[s != 0] if np.any(s != 0) else s
    p1, p99 = np.percentile(valid, (0.5, 99.5))
    if p99 <= p1:
        p1, p99 = float(s.min()), float(s.max())
    norm = np.clip((s - p1) / (p99 - p1 + 1e-8), 0.0, 1.0)
    out = (norm ** 0.80).astype(np.float32)
    if np.any(s == 0):
        out[s == 0] = 0.0
    return out


def _to_label(s):
    return s.astype(np.int32)


def _to_f32(s):
    return s.astype(np.float32)


def _style_legend(leg):
    if leg is not None:
        for txt in leg.get_texts():
            txt.set_color("white")
    return leg


def _draw_dice_bars(ax, dc, num_classes):
    ax.set_facecolor("#0a0a0a")
    ypos = np.arange(num_classes - 1)
    ax.barh(ypos, 1.0, color="#1c1c1c", height=0.55, edgecolor="none")
    ax.barh(ypos, dc, color=CLASS_COLORS[1:], height=0.55, alpha=0.92,
            edgecolor="none")
    for i, v in enumerate(dc):
        col = "#ffffff" if v >= 0.5 else "#ff6666"
        ax.text(1.02, i, "%.3f" % v, va="center", ha="left", color=col,
                fontsize=8.5, family="monospace", fontweight="bold")
    ax.set_xlim(0, 1.16)
    ax.set_ylim(-0.6, num_classes - 1.4)
    ax.invert_yaxis()
    ax.set_yticks(ypos)
    ax.set_yticklabels(CLASS_NAMES[1:], color="#cccccc", fontsize=7.5,
                       family="monospace")
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)


def _style_cell(ax):
    ax.set_facecolor("#000000")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#1e1e2e")
        sp.set_linewidth(0.4)


def _square_aspect(sl):
    """
    Returns the Matplotlib aspect ratio that renders `sl` (which already represents a
    1:1 physical millimeter square FOV after `_physical_square_fov`) into a square cell
    without distorting physical anatomy.
    """
    H, W = sl.shape
    if H <= 0 or W <= 0:
        return "equal"
    return float(W) / float(H)


def _seg_overlay(ax, mri_sl, seg_sl, num_classes, alpha=0.82):
    H, W = mri_sl.shape
    asp = _square_aspect(mri_sl)
    ax.imshow(_norm_gray(mri_sl), cmap="gray", origin="upper", aspect=asp,
              vmin=0, vmax=1, interpolation="bilinear")
    masked = np.ma.masked_where(seg_sl == 0, seg_sl.astype(np.int32))
    ax.imshow(masked, cmap=_CMAP, norm=_NORM, origin="upper", aspect=asp,
              alpha=alpha, interpolation="nearest")
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)


def _contour_overlay(ax, mri_sl, pred_sl, gt_sl, num_classes):
    H, W = mri_sl.shape
    asp = _square_aspect(mri_sl)
    ax.imshow(_norm_gray(mri_sl), cmap="gray", origin="upper", aspect=asp,
              vmin=0, vmax=1, interpolation="bilinear")
    for c in range(1, num_classes):
        pm = (pred_sl == c).astype(np.float32)
        if pm.max() > 0:
            pm_smooth = gaussian_filter(pm, sigma=0.6)
            ax.contour(pm_smooth, [0.5], colors=[CLASS_COLORS[c]], linewidths=[1.2],
                       linestyles=["solid"])
        gm = (gt_sl == c).astype(np.float32)
        if gm.max() > 0:
            gm_smooth = gaussian_filter(gm, sigma=0.6)
            ax.contour(gm_smooth, [0.5], colors=["white"], linewidths=[0.8],
                       linestyles=["dashed"], alpha=0.7)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)


def _physical_square_fov(slices, gt_slice, dy_mm=0.365, dx_mm=0.365, view="coronal"):
    """
    Produces an edge-to-edge 1:1 physical-aspect 2D slice with ZERO black side padding:
      - Keeps 100% of the 160-slice width from the left border to the right border (never calls np.pad).
      - When physical height (H * dy_mm = 140.16 mm) exceeds physical width (W * dx_mm = 112.0 mm),
        crops the vertical height symmetrically around the anatomical joint/tissue centroid so the
        slice fills the square panel edge-to-edge at true physical proportions without black bars.
    """
    Hh, Ww = gt_slice.shape
    phys_h = float(Hh) * float(dy_mm)
    phys_w = float(Ww) * float(dx_mm)

    if phys_h > phys_w * 1.02:
        if view == "axial":
            # In Axial view, trim outer top/bottom background air while keeping the full circular leg cross-section
            mri_sl = slices[0]
            thr = np.percentile(mri_sl, 15.0)
            fg_y = np.where(np.any(mri_sl > thr, axis=1))[0]
            target_h = min(Hh, max(int(round(phys_w / max(dy_mm, 1e-6))), int(len(fg_y) * 0.96) if len(fg_y) > 0 else Hh))
            cy = int(np.round(fg_y.mean())) if len(fg_y) > 0 else (Hh // 2)
        else:
            # In Coronal view, center vertically on the tibiofemoral joint so physical height == physical width (112 mm x 112 mm)
            target_h = min(Hh, max(16, int(round(phys_w / max(dy_mm, 1e-6)))))
            nz = np.argwhere(gt_slice > 0)
            cy = int(np.round(nz[:, 0].mean())) if len(nz) > 0 else (Hh // 2)
        y0 = int(np.clip(cy - target_h // 2, 0, max(0, Hh - target_h)))
        y1 = y0 + target_h
        return tuple(a[y0:y1, :] for a in slices)
    elif phys_w > phys_h * 1.02:
        target_w = min(Ww, max(16, int(round(phys_h / max(dx_mm, 1e-6)))))
        nz = np.argwhere(gt_slice > 0)
        cx = int(np.round(nz[:, 1].mean())) if len(nz) > 0 else (Ww // 2)
        x0 = int(np.clip(cx - target_w // 2, 0, max(0, Ww - target_w)))
        x1 = x0 + target_w
        return tuple(a[:, x0:x1] for a in slices)
    return slices


def _joint_crop(slices, gt_slice, margin=0.08, dy_mm=0.365, dx_mm=0.70):
    """
    Zooms tightly into the axial trochlear/condylar cartilage-bone interface for Row 4
    (`Axial (joint crop)`) with zero black side padding, matching the high-magnification
    reference view while preserving 1:1 physical millimeter proportions.
    """
    Hh, Ww = gt_slice.shape
    cart_mask = np.isin(gt_slice, (2, 4, 5))
    nz_cart = np.argwhere(cart_mask)
    nz_all = np.argwhere(gt_slice > 0)

    # Target a focused ~54 mm x 54 mm physical zoom window centered on the trochlear cartilage groove
    side_mm = 54.0
    sh = min(Hh, max(32, int(round(side_mm / max(dy_mm, 1e-6)))))
    sw = min(Ww, max(24, int(round(side_mm / max(dx_mm, 1e-6)))))

    if len(nz_cart) > 0:
        # Focus on the anterior/trochlear cartilage groove (upper cartilage arc in axial slice)
        y_min = int(nz_cart[:, 0].min())
        cx = int(np.round(nz_cart[:, 1].mean()))
        cy = y_min + int(sh * 0.38)
    elif len(nz_all) > 0:
        cy = int(np.round(nz_all[:, 0].mean()))
        cx = int(np.round(nz_all[:, 1].mean()))
    else:
        cy, cx = Hh // 2, Ww // 2

    y0 = int(np.clip(cy - sh // 2, 0, max(0, Hh - sh)))
    x0 = int(np.clip(cx - sw // 2, 0, max(0, Ww - sw)))
    y1, x1 = y0 + sh, x0 + sw
    return tuple(a[y0:y1, x0:x1] for a in slices)


def save_vis(mri_b, gt_b, pred_b, prob_b, epoch, save_dir,
             subject_id="Unknown", num_classes=6, dpi=300):
    """
    Scale-invariant 4-row diagnostic visualization panel matching reference Image 2:
      - Row 1: Sagittal (upright: Femur top, Tibia bottom, Patella left, full 384x384 FOV)
      - Row 2: Coronal  (upright: Femur top, Tibia bottom, full uncropped 160-slice width, 1:1 physical aspect)
      - Row 3: Axial    (full uncropped leg cross-section, 1:1 physical aspect)
      - Row 4: Axial (joint crop) zoomed into the patellofemoral/condylar cartilage interface
    """
    mri  = mri_b[0, 0].cpu().numpy()
    gt   = gt_b[0].cpu().numpy()
    pred = pred_b[0].cpu().numpy()
    prob = prob_b[0].cpu().numpy()

    D, H, W = mri.shape
    eps     = 1e-7
    entropy = -(prob * np.log(prob + eps)).sum(0) / (np.log(num_classes) + eps)

    nonbg = np.argwhere(gt > 0)
    dc = [float(2. * ((pred == c) * (gt == c)).sum() /
                ((pred == c).sum() + (gt == c).sum() + 1e-6))
          for c in range(1, num_classes)]
    mean_fg = float(np.mean(dc)) if dc else 0.0

    # Detect whether axis 0 is sagittal (standard OAI-ZIB (160, 384, 384)) or axis 2 ((384, 384, 160))
    sag_is_ax0 = (D <= H and D <= W)
    if len(nonbg) > 0:
        i0 = int(np.round(nonbg[:, 0].mean()))
        i1 = int(np.round(nonbg[:, 1].mean()))
        i2 = int(np.round(nonbg[:, 2].mean()))
    else:
        i0, i1, i2 = D // 2, H // 2, W // 2

    if sag_is_ax0:
        i_sag, i_cor, i_ax = i0, i1, i2
        n_sag, n_cor, n_ax = D, H, W
        raw_sag = tuple(np.rot90(a[i_sag, :, :], k=1) for a in (mri, gt, pred, entropy))
        raw_cor = tuple(np.rot90(a[:, i_cor, :], k=1) for a in (mri, gt, pred, entropy))
        raw_axi = tuple(np.rot90(a[:, :, i_ax],  k=1) for a in (mri, gt, pred, entropy))
        sag_dx = 0.365
        cor_dx = 0.70 if (H > D * 1.5) else 0.365
        axi_dx = 0.70 if (W > D * 1.5) else 0.365
    else:
        i_cor, i_ax, i_sag = i0, i1, i2
        n_cor, n_ax, n_sag = D, H, W
        raw_sag = tuple(np.rot90(a[:, :, i_sag], k=1) for a in (mri, gt, pred, entropy))
        raw_cor = tuple(np.rot90(a[i_cor, :, :], k=1) for a in (mri, gt, pred, entropy))
        raw_axi = tuple(np.rot90(a[:, i_ax, :],  k=1) for a in (mri, gt, pred, entropy))
        sag_dx = 0.365
        cor_dx = 0.70 if (D > W * 1.5) else 0.365
        axi_dx = 0.70 if (H > W * 1.5) else 0.365

    sag_slices = _physical_square_fov(raw_sag, raw_sag[1], dy_mm=0.365, dx_mm=sag_dx, view="sagittal")
    cor_slices = _physical_square_fov(raw_cor, raw_cor[1], dy_mm=0.365, dx_mm=cor_dx, view="coronal")
    axi_slices = _physical_square_fov(raw_axi, raw_axi[1], dy_mm=0.365, dx_mm=axi_dx, view="axial")
    axi_crop_slices = _joint_crop(raw_axi, raw_axi[1], margin=0.08, dy_mm=0.365, dx_mm=axi_dx)

    row_labels = [
        "Sagittal\n(%d/%d)" % (i_sag, n_sag),
        "Coronal\n(%d/%d)" % (i_cor, n_cor),
        "Axial\n(%d/%d)" % (i_ax, n_ax),
        "Axial\n(joint crop)",
    ]

    rows = [
        (row_labels[0], sag_slices),
        (row_labels[1], cor_slices),
        (row_labels[2], axi_slices),
        (row_labels[3], axi_crop_slices),
    ]

    col_widths = [1., 1., 1., 1., 1., 1.55]
    total_w    = sum(col_widths)
    cell_h     = 4.2
    fig = plt.figure(figsize=(total_w * cell_h, len(rows) * cell_h + 1.0),
                     facecolor=_BG_COL, dpi=dpi)
    gs  = gridspec.GridSpec(len(rows), 6, figure=fig, width_ratios=col_widths,
                            top=0.930, bottom=0.065, left=0.050, right=0.995,
                            hspace=0.04, wspace=0.03)

    epoch_str = str(epoch).zfill(3) if isinstance(epoch, int) else str(epoch)
    fig.text(0.5, 0.965,
             "Subject: %s  |  Epoch %s  |  Mean FG Dice = %.4f" % (str(subject_id), epoch_str, mean_fg),
             ha="center", va="center", color="white", fontsize=12,
             fontweight="bold", family="monospace")

    headers = ["MRI", "Ground Truth", "Prediction",
               "Contour Diff\n(pred=solid / GT=white dash)",
               "Uncertainty\n(entropy)", "Per-class Dice"]
    cx, sw = 0.050, 0.945 / total_w
    for w, h in zip(col_widths, headers):
        fig.text(cx + w * sw / 2, 0.943, h, ha="center", va="center",
                 color="#e0e0e0", fontsize=8, fontweight="bold",
                 family="monospace", multialignment="center")
        cx += w * sw

    for ri, (vname, (ms, gs_s, ps, es)) in enumerate(rows):
        asp = _square_aspect(ms)
        for ci in range(6):
            ax = fig.add_subplot(gs[ri, ci])
            _style_cell(ax)
            if ci == 0:
                ax.imshow(_norm_gray(ms), cmap="gray", origin="upper",
                          aspect=asp, interpolation="bilinear")
                ax.set_ylabel(vname, color="#cccccc", fontsize=8.5, rotation=90,
                              labelpad=6, fontweight="bold",
                              family="monospace")
            elif ci == 1:
                _seg_overlay(ax, ms, gs_s, num_classes)
            elif ci == 2:
                _seg_overlay(ax, ms, ps, num_classes)
            elif ci == 3:
                _contour_overlay(ax, ms, ps, gs_s, num_classes)
            elif ci == 4:
                ax.imshow(_to_f32(es), cmap="inferno", origin="upper",
                          aspect=asp, vmin=0.,
                          vmax=max(float(es.max()), 0.05),
                          interpolation="bilinear")
            else:
                _draw_dice_bars(ax, dc, num_classes)

    patches = [mpatches.Patch(facecolor=CLASS_COLORS[c], edgecolor="#444",
                              linewidth=0.5, label=CLASS_NAMES[c])
               for c in range(1, num_classes)]
    leg = fig.legend(handles=patches, loc="lower center", ncol=num_classes - 1,
                     fontsize=9.5, framealpha=0.85, facecolor="#111118",
                     edgecolor="#333344",
                     bbox_to_anchor=(0.5, 0.006), borderpad=0.6,
                     handlelength=1.4, columnspacing=1.1)
    _style_legend(leg)

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    safe_sid = str(subject_id).replace(os.sep, "_").replace(" ", "_")
    fname = os.path.join(save_dir, "%s_epoch_%s.png" % (safe_sid, epoch_str))
    fig.savefig(fname, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print("  [Vis] -> %s" % fname)
    return fname


def plot_curves(history, save_dir, tag="latest", num_classes=6):
    ep  = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), facecolor="#0d0d1a")
    fig.suptitle("Training Curves - DAMCA U-Net (DAMCAUNet3D - Experiment 6)",
                 color="white", fontsize=14, fontweight="bold")

    pairs = [
        (axes[0, 0], "train_loss", "val_loss", "Soft Dice + CE Loss"),
        (axes[0, 1], "train_dice", "val_dice", "Mean FG Dice"),
        (axes[0, 2], "train_iou",  "val_iou",  "Mean IoU"),
    ]
    for ax, tk, vk, title in pairs:
        ax.set_facecolor("#111122")
        ax.plot(ep, history[tk], color="#4fc3f7", lw=1.8, label="Train")
        ax.plot(ep, history[vk], color="#ef5350", lw=1.8, label="Val")
        if "loss" not in tk:
            ax.axhline(0.95, color="#aaffaa", lw=1, ls="--", alpha=0.6, label="0.95")
            ax.axhline(0.90, color="#ffaa44", lw=1, ls=":", alpha=0.5, label="0.90")
        ax.set_title(title, color="white", fontsize=11)
        _style_legend(ax.legend(facecolor="#1a1a2e", fontsize=8))
        ax.grid(alpha=0.15, color="#444")
        ax.set_xlabel("Epoch", color="#aaa")
        ax.tick_params(colors="#aaa")
        for sp in ax.spines.values():
            sp.set_color("#333")

    ax = axes[1, 0]
    ax.set_facecolor("#111122")
    ax.plot(ep, history["val_hd"], color="#66bb6a", lw=1.8, label="Val HD95 (mm)")
    ax.set_title("HD95 (mm) (Val)", color="white", fontsize=11)
    _style_legend(ax.legend(facecolor="#1a1a2e", fontsize=8))
    ax.grid(alpha=0.15, color="#444")
    ax.set_xlabel("Epoch", color="#aaa")
    ax.tick_params(colors="#aaa")
    for sp in ax.spines.values():
        sp.set_color("#333")

    ax2 = axes[1, 1]
    ax2.set_facecolor("#111122")
    for ci in range(1, num_classes):
        k = "val_dice_c%d" % ci
        if k in history and len(history[k]) == len(ep):
            ax2.plot(ep, history[k], color=CLASS_COLORS[ci],
                     lw=1.5, label=CLASS_NAMES[ci][:12])
    ax2.axhline(0.95, color="#aaffaa", lw=1, ls="--", alpha=0.6)
    ax2.set_title("Per-class Val Dice", color="white", fontsize=11)
    _style_legend(ax2.legend(facecolor="#1a1a2e", fontsize=7, ncol=2))
    ax2.grid(alpha=0.15, color="#444")
    ax2.set_xlabel("Epoch", color="#aaa")
    ax2.tick_params(colors="#aaa")
    for sp in ax2.spines.values():
        sp.set_color("#333")

    ax3 = axes[1, 2]
    ax3.set_facecolor("#111122")
    if history.get("lr"):
        ax3.plot(ep, history["lr"], color="#ffa726", lw=1.5)
    ax3.set_title("Learning Rate", color="white", fontsize=11)
    ax3.grid(alpha=0.15, color="#444")
    ax3.set_xlabel("Epoch", color="#aaa")
    ax3.tick_params(colors="#aaa")
    for sp in ax3.spines.values():
        sp.set_color("#333")

    plt.tight_layout()
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    fname = os.path.join(save_dir, "curves_%s.png" % str(tag))
    fig.savefig(fname, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print("  [Curves] -> %s" % fname)


def plot_test_metrics(per_class_dice, per_class_iou, per_class_hd,
                      per_subject_results, save_dir, epoch, num_classes=6):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    nc   = num_classes
    labs = CLASS_NAMES[1:]
    cols = CLASS_COLORS[1:]
    xpos = np.arange(nc - 1)

    subj_dice = np.array([r["dice"] for r in per_subject_results])
    subj_iou  = np.array([r["iou"]  for r in per_subject_results])
    subj_hd   = np.array([r["hd"]   for r in per_subject_results])

    mean_d = np.array(per_class_dice[1:])
    mean_i = np.array(per_class_iou[1:])
    mean_h = np.array(per_class_hd[1:])
    std_d  = subj_dice.std(axis=0) if len(per_subject_results) > 1 else np.zeros(nc - 1)
    std_i  = subj_iou.std(axis=0)  if len(per_subject_results) > 1 else np.zeros(nc - 1)
    std_h  = subj_hd.std(axis=0)   if len(per_subject_results) > 1 else np.zeros(nc - 1)

    fig, axes = plt.subplots(2, 3, figsize=(20, 11), facecolor="#0a0a0f")
    fig.suptitle(
        "Test-Set Metrics Dashboard  |  Epoch %s  |  Mean FG Dice=%.4f  |  Mean IoU=%.4f  |  Mean HD95=%.2f mm"
        % (str(epoch), mean_d.mean(), mean_i.mean(), mean_h.mean()),
        color="white", fontsize=12, fontweight="bold", y=0.98)

    def _bar_panel(ax, means, stds, title, is_pct=True, target_line=None):
        ax.set_facecolor("#111122")
        ax.bar(xpos, means, color=cols, width=0.62,
               edgecolor="#333", linewidth=0.5)
        ax.errorbar(xpos, means, yerr=stds, fmt="none",
                    ecolor="white", elinewidth=1.2, capsize=4, capthick=1.2)
        top = float(np.max(means + stds)) if len(means) else 1.0
        headroom = top * 1.22 if is_pct else top * 1.30
        ax.set_ylim(0, max(headroom, 1.15 if is_pct else top + 1))
        for xi, (m, s) in enumerate(zip(means, stds)):
            label = ("%.3f\n+/-%.3f" % (m, s)) if is_pct else ("%.2f\n+/-%.2f" % (m, s))
            ax.text(xi, m + s + (ax.get_ylim()[1] * 0.02), label,
                    ha="center", va="bottom", color="white",
                    fontsize=7.5, family="monospace")
        if target_line is not None:
            ax.axhline(target_line, color="#aaffaa", lw=1.2,
                       ls="--", alpha=0.7, label="target %s" % str(target_line))
            _style_legend(ax.legend(facecolor="#1a1a2e", fontsize=8, loc="lower right"))
        ax.set_xticks(xpos)
        ax.set_xticklabels(labs, color="#cccccc", fontsize=8,
                           rotation=15, ha="right", family="monospace")
        ax.set_title(title, color="white", fontsize=11, pad=6)
        ax.grid(axis="y", alpha=0.15, color="#444")
        ax.tick_params(colors="#aaa")
        for sp in ax.spines.values():
            sp.set_color("#333")

    _bar_panel(axes[0, 0], mean_d, std_d, "Per-class Dice (mean +/- std)", target_line=0.95)
    _bar_panel(axes[0, 1], mean_i, std_i, "Per-class IoU (mean +/- std)", target_line=0.90)
    _bar_panel(axes[0, 2], mean_h, std_h, "Per-class HD95 (mm) (mean +/- std)",
               is_pct=False, target_line=None)

    def _box_panel(ax, data, title, is_pct=True):
        ax.set_facecolor("#111122")
        bp = ax.boxplot(
            [data[:, ci] for ci in range(nc - 1)],
            positions=xpos, widths=0.55, patch_artist=True,
            medianprops=dict(color="white", linewidth=1.8),
            whiskerprops=dict(color="#888", linewidth=1.0),
            capprops=dict(color="#888", linewidth=1.0),
            flierprops=dict(marker="o", color="#ff6666",
                            markerfacecolor="#ff6666", markersize=3, alpha=0.7),
        )
        for patch, col in zip(bp["boxes"], cols):
            patch.set_facecolor(col)
            patch.set_alpha(0.75)
        ax.set_xticks(xpos)
        ax.set_xticklabels(labs, color="#cccccc", fontsize=8,
                           rotation=15, ha="right", family="monospace")
        ax.set_title(title, color="white", fontsize=11, pad=6)
        ax.grid(axis="y", alpha=0.15, color="#444")
        ax.tick_params(colors="#aaa")
        for sp in ax.spines.values():
            sp.set_color("#333")
        if is_pct:
            ax.set_ylim(0, 1.05)

    if len(per_subject_results) > 1:
        _box_panel(axes[1, 0], subj_dice, "Per-subject Dice spread")
        _box_panel(axes[1, 1], subj_iou,  "Per-subject IoU spread")
        _box_panel(axes[1, 2], subj_hd,   "Per-subject HD95 (mm) spread",
                   is_pct=False)
    else:
        for ax, means, title in [
            (axes[1, 0], mean_d, "Test Dice (single subject)"),
            (axes[1, 1], mean_i, "Test IoU (single subject)"),
            (axes[1, 2], mean_h, "Test HD95 (mm) (single subject)"),
        ]:
            ax.set_facecolor("#111122")
            ax.barh(xpos, means, color=cols, height=0.55, edgecolor="#333")
            ax.set_yticks(xpos)
            ax.set_yticklabels(labs, color="#cccccc", fontsize=8,
                               family="monospace")
            ax.set_title(title, color="white", fontsize=11)
            ax.tick_params(colors="#aaa")
            for sp in ax.spines.values():
                sp.set_color("#333")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    epoch_str = str(epoch).zfill(3) if isinstance(epoch, int) else str(epoch)
    fname = os.path.join(save_dir, "test_metrics_ep%s.png" % epoch_str)
    fig.savefig(fname, dpi=180, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print("  [Test Metrics] -> %s" % fname)
    return fname
