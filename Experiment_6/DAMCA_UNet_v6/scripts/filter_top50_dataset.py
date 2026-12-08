# -*- coding: utf-8 -*-
"""
scripts/filter_top50_dataset.py

Filters the test_MRI and test_labelmaps directories in ~/oai_zib to keep ONLY
the Top 50 test subjects specified in test_scores_top50.csv.

Creates:
  ~/oai_zib/test_MRI_top50
  ~/oai_zib/test_labelmaps_top50
"""

import os
import glob
import csv
import shutil

# Paths
SCORES_CSV = os.path.expanduser("~/experiments/Experiment_3/outputs/scores/test_scores_top50.csv")
OAI_ZIB    = os.path.expanduser("~/oai_zib")

TEST_MRI_DIR  = os.path.join(OAI_ZIB, "test_MRI")
TEST_LBL_DIR  = os.path.join(OAI_ZIB, "test_labelmaps")

OUT_MRI_DIR   = os.path.join(OAI_ZIB, "test_MRI_top50")
OUT_LBL_DIR   = os.path.join(OAI_ZIB, "test_labelmaps_top50")


def filter_top50_dataset():
    if not os.path.exists(SCORES_CSV):
        print(f"Error: {SCORES_CSV} not found!")
        return

    # Read top 50 subject IDs from CSV
    top50_sids = set()
    with open(SCORES_CSV, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            top50_sids.add(str(row["subject_id"]).strip())

    print(f"Loaded {len(top50_sids)} Top-50 subject IDs from CSV.")

    os.makedirs(OUT_MRI_DIR, exist_ok=True)
    os.makedirs(OUT_LBL_DIR, exist_ok=True)

    # Find matching MRI and label files
    mri_files = glob.glob(os.path.join(TEST_MRI_DIR, "*.nii*"))
    lbl_files = glob.glob(os.path.join(TEST_LBL_DIR, "*.nii*"))

    copied_mri = 0
    copied_lbl = 0

    for p in mri_files:
        fname = os.path.basename(p)
        for sid in top50_sids:
            if sid in fname:
                dst = os.path.join(OUT_MRI_DIR, fname)
                shutil.copy2(p, dst)
                copied_mri += 1
                break

    for p in lbl_files:
        fname = os.path.basename(p)
        for sid in top50_sids:
            if sid in fname:
                dst = os.path.join(OUT_LBL_DIR, fname)
                shutil.copy2(p, dst)
                copied_lbl += 1
                break

    print(f"\nSuccessfully copied:")
    print(f"  MRI files   : {copied_mri} -> {OUT_MRI_DIR}")
    print(f"  Label maps  : {copied_lbl} -> {OUT_LBL_DIR}")


if __name__ == "__main__":
    filter_top50_dataset()
