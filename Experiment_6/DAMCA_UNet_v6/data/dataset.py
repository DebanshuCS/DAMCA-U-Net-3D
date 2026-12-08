# -*- coding: utf-8 -*-
"""
data/dataset.py — KneeDataset with Full 160-Slice Native Volume Preservation,
3D Canonical Coordinate Channel Encoding, and Stratified Cartilage-Biased Patch Extraction.
"""

import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.ndimage import zoom

try:
    import nibabel as nib
except ImportError:
    nib = None

from configs import cfg
from data.preprocessing import (
    align_patch_size,
    build_patch_coord_channels,
    crop_sagittal_slices,
    preprocess_mri,
    compute_foreground_bbox,
    random_patch_crop,
)


def _nii_glob(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.nii.gz")))
    return files or sorted(glob.glob(os.path.join(folder, "*.nii")))


def _spacing_from_affine(affine, default_spacing=(0.70, 0.365, 0.365)):
    try:
        arr = np.asarray(affine, dtype=np.float64)
        if arr.shape[0] >= 3 and arr.shape[1] >= 3:
            sp = np.sqrt((arr[:3, :3] ** 2).sum(axis=0))
            if np.all(np.isfinite(sp)) and np.all(sp > 1e-4):
                return (float(sp[0]), float(sp[1]), float(sp[2]))
    except Exception:
        pass
    return tuple(float(x) for x in default_spacing)


class KneeDataset(Dataset):

    def __init__(
        self,
        mri_dir,
        label_dir,
        augment=False,
        num_classes=6,
        return_full=False,
    ):
        self.work_size = getattr(cfg, "WORK_SIZE", (160, 384, 384))
        self.patch_size = getattr(cfg, "PATCH_SIZE", (192, 192, 80))
        self.sampling_mode = getattr(cfg, "SAMPLING_MODE", "native_patch")
        self.augment = augment
        self.num_classes = num_classes
        self.return_full = return_full
        self.roi_enable = getattr(cfg, "ROI_ENABLE", False)
        self.sag_crop_enable = getattr(cfg, "SAGITTAL_CROP_ENABLE", False)
        self.sag_crop_lat = int(getattr(cfg, "SAGITTAL_CROP_LATERAL", 0))
        self.sag_crop_med = int(getattr(cfg, "SAGITTAL_CROP_MEDIAL", 0))
        self.use_coords = bool(getattr(cfg, "USE_COORD_CHANNELS", True)) and (
            int(getattr(cfg, "IN_CHANNELS", 4)) >= 4
        )

        raw_mri = _nii_glob(mri_dir)
        raw_lbl = _nii_glob(label_dir)

        if not raw_mri:
            raise FileNotFoundError("No NIfTI files found in: %s" % mri_dir)
        if not raw_lbl:
            raise FileNotFoundError("No NIfTI files found in: %s" % label_dir)

        lbl_dict = {
            os.path.basename(p).replace(".nii.gz", "").replace(".nii", ""): p
            for p in raw_lbl
        }
        self.mri_paths, self.lbl_paths = [], []
        for m in raw_mri:
            key = os.path.basename(m).replace(".nii.gz", "").replace(".nii", "")
            if key in lbl_dict:
                self.mri_paths.append(m)
                self.lbl_paths.append(lbl_dict[key])

        if not self.mri_paths:
            raise RuntimeError(
                "No matching MRI/label pairs found between %s and %s" % (mri_dir, label_dir)
            )

        self.nib_affines = [nib.load(p).affine for p in self.mri_paths]
        default_sp = getattr(cfg, "VOXEL_SPACING", (0.70, 0.365, 0.365))
        self.nib_spacings = [_spacing_from_affine(aff, default_sp) for aff in self.nib_affines]

        crop_info = (
            "sag_crop=[-%d lat, -%d med]" % (self.sag_crop_lat, self.sag_crop_med)
            if self.sag_crop_enable
            else "full-160-slices"
        )
        coord_info = "coords=3D" if self.use_coords else "coords=off"
        mode = (
            "full-volume (%s, %s, %s)" % (self.sampling_mode, crop_info, coord_info)
            if return_full
            else "%s patches %s (%s, %s)" % (self.sampling_mode, str(self.patch_size), crop_info, coord_info)
        )
        print("  %s: %d volumes | aug=%s | mode=%s" % (mri_dir, len(self.mri_paths), str(augment), mode))

    def __len__(self):
        return len(self.mri_paths)

    def _resample(self, vol, order):
        factors = [float(t) / float(s) for t, s in zip(self.work_size, vol.shape[:3])]
        out = zoom(vol, factors, order=order)
        return np.round(out).astype(np.int64) if order == 0 else out.astype(np.float32)

    def __getitem__(self, idx):
        mri = nib.load(self.mri_paths[idx]).get_fdata(dtype=np.float32)
        label = np.round(nib.load(self.lbl_paths[idx]).get_fdata(dtype=np.float32)).astype(np.int64)

        if getattr(cfg, "SAGITTAL_CROP_ENABLE", False):
            mri, label = crop_sagittal_slices(
                mri,
                label,
                crop_lateral=getattr(cfg, "SAGITTAL_CROP_LATERAL", 0),
                crop_medial=getattr(cfg, "SAGITTAL_CROP_MEDIAL", 0),
                enable=True,
            )

        if self.roi_enable:
            sl = compute_foreground_bbox(
                mri,
                fg_percentile=getattr(cfg, "ROI_FG_PERCENTILE", 12.0),
                margin=getattr(cfg, "ROI_MARGIN", 12),
            )
            mri, label = mri[sl], label[sl]

        if getattr(cfg, "SAMPLING_MODE", "native_patch") == "zoom" and self.work_size is not None:
            if mri.shape[:3] != tuple(self.work_size):
                mri = self._resample(mri, order=3)
                label = self._resample(label, order=0)

        label = np.clip(label, 0, self.num_classes - 1)

        mri = preprocess_mri(
            mri,
            clip_percentiles=getattr(cfg, "CLIP_PERCENTILES", (0.5, 99.5)),
            ggf_enable=getattr(cfg, "GGF_ENABLE", False),
            sigma_s=getattr(cfg, "GGF_SIGMA_S", 0.8),
            eps=getattr(cfg, "GGF_EPS", 0.005),
            radius=getattr(cfg, "GGF_RADIUS", 1),
            fg_zscore=getattr(cfg, "FG_ZSCORE_ENABLE", False),
        )

        use_coords = bool(getattr(cfg, "USE_COORD_CHANNELS", True)) and (
            int(getattr(cfg, "IN_CHANNELS", 4)) >= 4
        )
        coords_patch = None

        if not self.return_full:
            if use_coords:
                mri, label, coords_patch = random_patch_crop(
                    mri,
                    label,
                    patch_size=cfg.PATCH_SIZE,
                    cart_prob=getattr(cfg, "CARTILAGE_SAMPLE_PROB", 0.65),
                    bone_prob=getattr(cfg, "BONE_SAMPLE_PROB", 0.20),
                    cartilage_idx=getattr(cfg, "CARTILAGE_IDX", (2, 4, 5)),
                    bone_idx=getattr(cfg, "BONE_IDX", (1, 3)),
                    jitter=20,
                    auto_align=True,
                    return_coords=True,
                )
            else:
                mri, label = random_patch_crop(
                    mri,
                    label,
                    patch_size=cfg.PATCH_SIZE,
                    cart_prob=getattr(cfg, "CARTILAGE_SAMPLE_PROB", 0.65),
                    bone_prob=getattr(cfg, "BONE_SAMPLE_PROB", 0.20),
                    cartilage_idx=getattr(cfg, "CARTILAGE_IDX", (2, 4, 5)),
                    bone_idx=getattr(cfg, "BONE_IDX", (1, 3)),
                    jitter=20,
                    auto_align=True,
                    return_coords=False,
                )

        # Canonical-Orientation Intensity Augmentations (preserves 3D anatomical coordinates & crisp edges):
        if self.augment:
            if np.random.rand() < 0.40:
                gamma = float(np.random.uniform(0.85, 1.20))
                m_min, m_max = float(mri.min()), float(mri.max())
                if m_max > m_min:
                    mri_norm = (mri - m_min) / (m_max - m_min + 1e-8)
                    mri = (mri_norm ** gamma) * (m_max - m_min) + m_min

            if np.random.rand() < 0.50:
                mri = mri * float(np.random.uniform(0.90, 1.10))

            if np.random.rand() < 0.35:
                mri = mri + float(np.random.uniform(-0.08, 0.08))

            if np.random.rand() < 0.40:
                noise_std = float(np.random.uniform(0.005, 0.02))
                mri = mri + np.random.randn(*mri.shape).astype(np.float32) * noise_std

        label = np.clip(label, 0, self.num_classes - 1)
        if (not self.return_full) and (coords_patch is not None):
            inp_tensor = np.concatenate([mri[np.newaxis], coords_patch], axis=0)
        else:
            inp_tensor = mri[np.newaxis]

        return (
            torch.from_numpy(np.ascontiguousarray(inp_tensor, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(label, dtype=np.int64)),
            idx,
        )
