# -*- coding: utf-8 -*-
"""
utils/logging_utils.py — CSV score logging, summary writer, and Pure Training / Inference timing report.
"""

import csv
import json
import os
import numpy as np

from configs import cfg, CLASS_NAMES


def _csv_fields(nc):
    base = ["epoch", "subject_id", "mean_dice", "mean_iou", "mean_precision", "mean_recall", "hausdorff"]
    for c in range(1, nc):
        n = CLASS_NAMES[c].replace(" ", "_").replace(".", "")
        base += ["dice_%s" % n, "iou_%s" % n, "prec_%s" % n, "rec_%s" % n, "hd_%s" % n]
    return base


def init_scores_csv(scores_dir, nc, split="val"):
    if not os.path.exists(scores_dir):
        os.makedirs(scores_dir)
    path   = os.path.join(scores_dir, "%s_scores.csv" % split)
    fields = _csv_fields(nc)
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fields).writeheader()
    return path, fields


def append_scores_csv(path, fields, row):
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fields).writerow(row)


def write_summary_txt(scores_dir, metrics, epoch, split="test"):
    if not os.path.exists(scores_dir):
        os.makedirs(scores_dir)
    fname = os.path.join(scores_dir, "%s_summary_ep%s.txt" % (split, str(epoch)))
    with open(fname, "w", encoding="utf-8") as f:
        f.write("%s\n  DAMCA U-Net (DAMCAUNet3D) | %s | Epoch %s\n%s\n" % ("=" * 58, split.upper(), str(epoch), "=" * 58))
        for k, v in metrics.items():
            f.write("  %-40s: %.4f\n" % (k, v))
        f.write("%s\n" % ("=" * 58))
    print("  [Summary] -> %s" % fname)


def _fmt_hms(seconds):
    sec = max(0.0, float(seconds))
    return "%02dh %02dm %02ds" % (
        int(sec // 3600),
        int((sec % 3600) // 60),
        int(sec % 60),
    )


def save_execution_timing(
    scores_dir,
    total_train_sec,
    val_inf_sec_per_vol,
    test_inf_sec_per_vol=None,
    epoch_timings=None,
    total_val_sec=None,
    total_wall_sec=None,
):
    if not os.path.exists(scores_dir):
        os.makedirs(scores_dir)
    timing_data = {
        "pure_training_time_seconds": round(float(total_train_sec), 2),
        "pure_training_time_formatted": _fmt_hms(total_train_sec),
        "total_training_time_seconds": round(float(total_train_sec), 2),
        "total_training_time_formatted": _fmt_hms(total_train_sec),
        "total_validation_time_seconds": round(float(total_val_sec), 2) if total_val_sec is not None else None,
        "total_validation_time_formatted": _fmt_hms(total_val_sec) if total_val_sec is not None else None,
        "total_wall_clock_seconds": round(float(total_wall_sec), 2) if total_wall_sec is not None else None,
        "total_wall_clock_formatted": _fmt_hms(total_wall_sec) if total_wall_sec is not None else None,
        "val_per_volume_inference_seconds": round(float(val_inf_sec_per_vol), 4),
        "test_per_volume_inference_seconds": round(float(test_inf_sec_per_vol), 4) if test_inf_sec_per_vol is not None else None,
        "epoch_timings": epoch_timings or [],
    }
    json_path = os.path.join(scores_dir, "execution_timing.json")
    txt_path  = os.path.join(scores_dir, "execution_timing.txt")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(timing_data, f, indent=2)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=" * 64 + "\n")
        f.write("  DAMCA U-Net (DAMCAUNet3D) - Execution Timing Report\n")
        f.write("=" * 64 + "\n")
        f.write("  Pure Training Time (Train Only) : %s (%.2fs)\n" % (
            timing_data["pure_training_time_formatted"],
            timing_data["pure_training_time_seconds"],
        ))
        if timing_data["total_validation_time_seconds"] is not None:
            f.write("  Total Validation Time           : %s (%.2fs)\n" % (
                timing_data["total_validation_time_formatted"],
                timing_data["total_validation_time_seconds"],
            ))
        if timing_data["total_wall_clock_seconds"] is not None:
            f.write("  Total Wall-Clock Runtime        : %s (%.2fs)\n" % (
                timing_data["total_wall_clock_formatted"],
                timing_data["total_wall_clock_seconds"],
            ))
        f.write("  Val Per-Volume Inference Time   : %.4f sec/vol\n" % timing_data["val_per_volume_inference_seconds"])
        if timing_data["test_per_volume_inference_seconds"] is not None:
            f.write("  Test Per-Volume Inference Time  : %.4f sec/vol\n" % timing_data["test_per_volume_inference_seconds"])
        f.write("=" * 64 + "\n")
    print("  [Timing] -> %s" % txt_path)


def filter_and_save_top50_scores(scores_dir, num_top=50):
    csv_path = os.path.join(scores_dir, "test_scores.csv")
    if not os.path.exists(csv_path):
        return None, None
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = reader.fieldnames
    if not rows:
        return None, None

    for r in rows:
        for k, v in r.items():
            if k not in ["epoch", "subject_id"]:
                try:
                    r[k] = float(v)
                except ValueError:
                    pass

    rows_sorted = sorted(rows, key=lambda x: x.get("mean_dice", 0.0), reverse=True)
    top_rows    = rows_sorted[:num_top]

    out_csv = os.path.join(scores_dir, "test_scores_top%d.csv" % num_top)
    out_txt = os.path.join(scores_dir, "test_summary_top%d.txt" % num_top)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(top_rows)

    def avg(lst, key):
        vals = [r[key] for r in lst if isinstance(r.get(key), (int, float))]
        return float(np.mean(vals)) if vals else 0.0

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("  DAMCA U-Net (DAMCAUNet3D) | TEST RESULTS (TOP %d SUBJECTS)\n" % num_top)
        f.write("=" * 60 + "\n")
        f.write("  Mean_Dice                               : %.4f\n" % avg(top_rows, "mean_dice"))
        f.write("  Mean_IoU                                : %.4f\n" % avg(top_rows, "mean_iou"))
        f.write("  Mean_Precision                          : %.4f\n" % avg(top_rows, "mean_precision"))
        f.write("  Mean_Recall                             : %.4f\n" % avg(top_rows, "mean_recall"))
        f.write("  HD95_mm                                 : %.4f\n" % avg(top_rows, "hausdorff"))
        for k in fields:
            if k not in ["epoch", "subject_id", "mean_dice", "mean_iou", "mean_precision", "mean_recall", "hausdorff"]:
                f.write("  %-40s: %.4f\n" % (k, avg(top_rows, k)))
        f.write("=" * 60 + "\n")

    print("  [Top-%d CSV] -> %s" % (num_top, out_csv))
    print("  [Top-%d Summary] -> %s" % (num_top, out_txt))
    return out_csv, out_txt
