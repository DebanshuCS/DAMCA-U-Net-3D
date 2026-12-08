# -*- coding: utf-8 -*-
"""
data/preprocessing.py — Full-Volume Sharp Chondral Intensity Normalization,
3D Canonical Anatomical Coordinate Encoding, and Stratified Patch Sampling.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, label as cc_label


def align_patch_size(vol_shape, patch_size=(192, 192, 80)):
    """
    Aligns a 3D `patch_size` (e.g., (192, 192, 80) = 192x192 in-plane x 80 sagittal slices)
    with the actual spatial axis order of `vol_shape` (e.g., (160, 384, 384) -> (80, 192, 192)).
    """
    ps = [int(p) for p in patch_size[:3]]
    vs = [int(s) for s in vol_shape[:3]]
    if len(ps) != 3 or len(vs) != 3:
        return tuple(ps)

    vol_min_ax = int(np.argmin(vs))
    patch_min_ax = int(np.argmin(ps))

    if min(ps) < max(ps) and min(vs) < max(vs) and vol_min_ax != patch_min_ax:
        p_depth = min(ps)
        inplane = [p for i, p in enumerate(ps) if i != patch_min_ax]
        aligned = [0, 0, 0]
        aligned[vol_min_ax] = p_depth
        rem_axes = [i for i in range(3) if i != vol_min_ax]
        aligned[rem_axes[0]] = inplane[0]
        aligned[rem_axes[1]] = inplane[1]
        return tuple(aligned)
    return tuple(ps)


def build_patch_coord_channels(vol_shape, starts, patch_shape):
    """
    Computes the 3 normalized full-volume anatomical coordinate grids (z_norm, y_norm, x_norm)
    in [-1.0, 1.0] for a patch of shape `patch_shape` extracted at `starts` from a full volume
    of shape `vol_shape`.
    Returns numpy array of shape (3, pD, pH, pW), dtype float32.
    """
    D, H, W = [max(int(s), 1) for s in vol_shape[:3]]
    z0, y0, x0 = [int(st) for st in starts[:3]]
    pD, pH, pW = [int(p) for p in patch_shape[:3]]

    z_coords = (2.0 * np.arange(z0, z0 + pD, dtype=np.float32) / float(max(D - 1, 1)) - 1.0).clip(-1.0, 1.0)
    y_coords = (2.0 * np.arange(y0, y0 + pH, dtype=np.float32) / float(max(H - 1, 1)) - 1.0).clip(-1.0, 1.0)
    x_coords = (2.0 * np.arange(x0, x0 + pW, dtype=np.float32) / float(max(W - 1, 1)) - 1.0).clip(-1.0, 1.0)

    zz = np.broadcast_to(z_coords[:, None, None], (pD, pH, pW))
    yy = np.broadcast_to(y_coords[None, :, None], (pD, pH, pW))
    xx = np.broadcast_to(x_coords[None, None, :], (pD, pH, pW))
    return np.stack([zz, yy, xx], axis=0).astype(np.float32, copy=False)


def crop_sagittal_slices(
    mri,
    label=None,
    crop_lateral=0,
    crop_medial=0,
    enable=False,
):
    if not enable or (crop_lateral <= 0 and crop_medial <= 0):
        return (mri, label) if label is not None else mri

    shape = mri.shape
    if shape[0] == 160:
        sag_axis = 0
    elif len(shape) >= 3 and shape[2] == 160:
        sag_axis = 2
    elif len(shape) >= 3 and shape[1] == 160:
        sag_axis = 1
    else:
        sag_axis = int(np.argmin(shape[:3]))

    n_slices = shape[sag_axis]
    if n_slices < 120 or (crop_lateral + crop_medial) >= n_slices:
        return (mri, label) if label is not None else mri

    s_start = max(0, int(crop_lateral))
    s_end   = n_slices - max(0, int(crop_medial))

    sl = [slice(None), slice(None), slice(None)]
    sl[sag_axis] = slice(s_start, s_end)
    sl_t = tuple(sl)

    mri_cropped = np.ascontiguousarray(mri[sl_t])
    if label is not None:
        label_cropped = np.ascontiguousarray(label[sl_t])
        return mri_cropped, label_cropped
    return mri_cropped


def percentile_clip(vol, percentiles=(0.5, 99.5), fg_only=False):
    lo, hi = percentiles
    if fg_only:
        fg = vol[vol > 0]
        ref = fg if fg.size > 100 else vol
    else:
        ref = vol
    p_lo = float(np.percentile(ref, lo))
    p_hi = float(np.percentile(ref, hi))
    if p_hi <= p_lo:
        return vol.astype(np.float32, copy=False)
    return np.clip(vol, p_lo, p_hi).astype(np.float32, copy=False)


def gaussian_guided_filter_3d(
    I,
    P=None,
    sigma_s=0.5,
    eps=0.005,
    radius=1,
):
    if P is None:
        P = I
    I = I.astype(np.float32, copy=False)
    P = P.astype(np.float32, copy=False)
    tr = max(radius / max(sigma_s, 1e-6), 1.0)
    _g = lambda x: gaussian_filter(x, sigma=sigma_s, truncate=tr, mode="reflect")
    mI = _g(I)
    mP = _g(P) if P is not I else mI
    corr_IP = _g(I * P)
    corr_II = _g(I * I) if P is not I else corr_IP
    var_I = np.maximum(corr_II - mI * mI, 0.0)
    cov_IP = corr_IP - mI * mP
    a = cov_IP / (var_I + float(eps))
    b = mP - a * mI
    return (_g(a) * I + _g(b)).astype(np.float32, copy=False)


def zscore_normalize(vol, fg_only=False):
    vol = vol.astype(np.float32, copy=False)
    if fg_only:
        p5 = float(np.percentile(vol, 5.0))
        fg = vol[vol > p5]
        if fg.size > 100 and float(fg.std()) > 1e-6:
            mu = float(fg.mean())
            sd = float(fg.std())
            norm = np.clip((vol - mu) / (sd + 1e-8), -5.0, 5.0)
            mu_all = float(norm.mean())
            sd_all = float(norm.std())
            return ((norm - mu_all) / (sd_all + 1e-8)).astype(np.float32, copy=False)
    mu = float(vol.mean())
    sd = float(vol.std())
    return ((vol - mu) / (sd + 1e-8)).astype(np.float32, copy=False)


def preprocess_mri(
    mri,
    clip_percentiles=(0.5, 99.5),
    ggf_enable=False,
    sigma_s=0.5,
    eps=0.005,
    radius=1,
    fg_zscore=False,
):
    mri = mri.astype(np.float32, copy=True)
    mri = percentile_clip(mri, percentiles=clip_percentiles, fg_only=fg_zscore)
    mri = zscore_normalize(mri, fg_only=fg_zscore)
    if ggf_enable:
        mri = gaussian_guided_filter_3d(mri, sigma_s=sigma_s, eps=eps, radius=radius)
        mri = zscore_normalize(mri, fg_only=False)
    return mri


def compute_foreground_bbox(
    vol,
    fg_percentile=12.0,
    margin=12,
):
    thr = np.percentile(vol, fg_percentile)
    fg = vol > thr
    if not fg.any():
        return tuple(slice(0, s) for s in vol.shape)

    lbl, n = cc_label(fg)
    if n > 1:
        counts = np.bincount(lbl.ravel())
        counts[0] = 0
        fg = lbl == counts.argmax()

    coords = np.array(np.nonzero(fg))
    lo = np.clip(coords.min(axis=1) - margin, 0, None)
    hi = np.minimum(coords.max(axis=1) + 1 + margin, np.array(vol.shape))
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def random_patch_crop(
    mri,
    label,
    patch_size=(192, 192, 80),
    cart_prob=0.65,
    bone_prob=0.20,
    cartilage_idx=(2, 4, 5),
    bone_idx=(1, 3),
    jitter=20,
    auto_align=True,
    return_coords=False,
):
    eff_patch = align_patch_size(mri.shape, patch_size) if auto_align else tuple(int(p) for p in patch_size[:3])
    pD, pH, pW = eff_patch
    D, H, W = mri.shape

    pad_d = max(0, pD - D)
    pad_h = max(0, pH - H)
    pad_w = max(0, pW - W)
    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        pad_spec = (
            (pad_d // 2, pad_d - pad_d // 2),
            (pad_h // 2, pad_h - pad_h // 2),
            (pad_w // 2, pad_w - pad_w // 2),
        )
        mri = np.pad(mri, pad_spec, mode="constant", constant_values=0)
        label = np.pad(label, pad_spec, mode="constant", constant_values=0)
        D, H, W = mri.shape

    shape = (D, H, W)
    r = np.random.rand()

    center = None
    active_jitter = jitter
    if r < cart_prob:
        present_cart = [c for c in cartilage_idx if np.any(label == c)]
        if present_cart:
            chosen_c = int(np.random.choice(present_cart))
            cart_coords = np.argwhere(label == chosen_c)
            if len(cart_coords) > 0:
                center = cart_coords[np.random.randint(len(cart_coords))]
                active_jitter = jitter
    elif r < (cart_prob + bone_prob):
        bone_coords = np.argwhere(np.isin(label, bone_idx))
        if len(bone_coords) > 0:
            center = bone_coords[np.random.randint(len(bone_coords))]
            active_jitter = max(jitter, 28)

    if center is not None:
        starts = []
        for c, p, s in zip(center, eff_patch, shape):
            j = np.random.randint(-active_jitter, active_jitter + 1) if active_jitter > 0 else 0
            st = int(np.clip(int(c) + j - p // 2, 0, max(0, s - p)))
            starts.append(st)
    else:
        starts = [
            int(np.random.randint(0, max(1, s - p + 1)))
            for p, s in zip(eff_patch, shape)
        ]

    sl = tuple(slice(a, a + p) for a, p in zip(starts, eff_patch))
    mri_patch = mri[sl].copy()
    lbl_patch = label[sl].copy()

    if return_coords:
        coords_patch = build_patch_coord_channels(shape, starts, eff_patch)
        return mri_patch, lbl_patch, coords_patch
    return mri_patch, lbl_patch


def elastic_deform_3d(
    mri,
    label,
    alpha=4.0,
    sigma=4.0,
):
    if alpha <= 0.0:
        return mri.astype(np.float32), label.astype(np.int64)
    shape = mri.shape
    dx = gaussian_filter(np.random.randn(*shape).astype(np.float32), sigma) * alpha
    dy = gaussian_filter(np.random.randn(*shape).astype(np.float32), sigma) * alpha
    dz = gaussian_filter(np.random.randn(*shape).astype(np.float32), sigma) * alpha
    x, y, z = np.meshgrid(
        np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing="ij"
    )
    coords = (
        np.clip(x + dx, 0, shape[0] - 1).ravel(),
        np.clip(y + dy, 0, shape[1] - 1).ravel(),
        np.clip(z + dz, 0, shape[2] - 1).ravel(),
    )
    mri_d = map_coordinates(mri, coords, order=1, mode="nearest").reshape(shape)
    lbl_d = map_coordinates(label.astype(np.float32), coords, order=0, mode="nearest").reshape(shape)
    return mri_d.astype(np.float32), np.round(lbl_d).astype(np.int64)
