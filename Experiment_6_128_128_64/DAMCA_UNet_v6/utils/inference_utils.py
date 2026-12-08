# -*- coding: utf-8 -*-
"""
utils/inference_utils.py — Coordinate-Aware Batched GPU Sliding-Window Inference,
Coordinate-Preserving TTA, and Fast Bounding-Box 3D Single-LCC + Hole-Filling Post-Processing.
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import (
    label as cc_label,
    binary_fill_holes,
)

from data.preprocessing import align_patch_size

try:
    import nibabel as nib
except ImportError:
    nib = None


try:
    from contextlib import nullcontext
except ImportError:
    from contextlib import contextmanager

    @contextmanager
    def nullcontext(enter_result=None):
        yield enter_result


def _autocast_ctx(device, enabled):
    if enabled and device.type == "cuda":
        return torch.cuda.amp.autocast(enabled=True)
    return nullcontext()


def build_gaussian_window(patch_size=(80, 160, 160), sigma_scale=0.125):
    """
    Constructs a 3D Gaussian importance weighting window for smooth patch stitching.
    Returns tensor of shape (1, 1, pD, pH, pW).
    """
    coords = []
    for p in patch_size:
        sigma = max(float(p) * sigma_scale, 1e-3)
        grid = torch.arange(p, dtype=torch.float32) - (float(p) - 1.0) / 2.0
        coords.append(torch.exp(-0.5 * (grid / sigma) ** 2))
    gauss = coords[0][:, None, None] * coords[1][None, :, None] * coords[2][None, None, :]
    gauss = gauss.clamp_min(1e-5)
    gauss = gauss / gauss.max()
    return gauss.unsqueeze(0).unsqueeze(0)


@torch.no_grad()
def tta_predict(model, x):
    """
    Coordinate-preserving multi-scale intensity Test-Time Augmentation (TTA).
    Only scales channel 0 (MRI intensity), keeping coordinate channels 1..3 intact.
    """
    prob_sum = None
    n_passes = 0

    for scale in (1.0, 0.97, 1.03):
        if scale == 1.0:
            inp = x
        elif x.shape[1] > 1:
            inp = torch.cat([x[:, :1] * scale, x[:, 1:]], dim=1)
        else:
            inp = x * scale
        out = model(inp)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        prob = F.softmax(logits.float(), dim=1)
        prob_sum = prob if prob_sum is None else (prob_sum + prob)
        n_passes += 1

    return prob_sum / float(max(n_passes, 1))


def _fast_bbox_slices(mask):
    """Finds tight 3D bounding box slices of a 3D boolean mask via fast 1D axis reductions."""
    z_idx = np.where(np.any(mask, axis=(1, 2)))[0]
    if len(z_idx) == 0:
        return None
    y_idx = np.where(np.any(mask, axis=(0, 2)))[0]
    x_idx = np.where(np.any(mask, axis=(0, 1)))[0]
    if len(y_idx) == 0 or len(x_idx) == 0:
        return None
    return (
        slice(int(z_idx[0]), int(z_idx[-1]) + 1),
        slice(int(y_idx[0]), int(y_idx[-1]) + 1),
        slice(int(x_idx[0]), int(x_idx[-1]) + 1),
    )


def _fast_fill_holes_3d(mask):
    """
    Executes 3D binary_fill_holes strictly inside the tight 3D bounding box of `mask`
    (padded by 1 zero voxel on all sides so exterior background stays connected).
    100% mathematically equivalent to full-volume hole filling while running ~10x faster.
    """
    sl = _fast_bbox_slices(mask)
    if sl is None:
        return mask
    sub = np.pad(mask[sl], 1, mode="constant", constant_values=False)
    filled_sub = binary_fill_holes(sub)[1:-1, 1:-1, 1:-1]
    out = mask.copy()
    out[sl] = filled_sub
    return out


def postprocess_segmentation(
    pred_vol,
    bone_idx=(1, 3),
    cartilage_idx=(2, 4, 5),
    min_cartilage_voxels=30,
    bone_proximity_rad=8,
    keep_largest_bone_cc=True,
    fill_bone_holes=True,
    device=None,
):
    """
    Fast 3D Single-LCC + Bounding-Box Hole-Filling Bone Cleanup & GPU Bone-Proximity Cartilage Post-Processing:
      1. Bone classes (1: Femur, 3: Tibia):
         - Keeps strictly the single Largest 3D Connected Component (`counts.argmax()`) for each bone.
         - Fills internal 3D bone holes/cysts via fast bounding-box `binary_fill_holes`.
      2. Cartilage classes (2, 4, 5):
         - Enforces 3D bone proximity via GPU `F.max_pool3d` envelope (`cuda` when available)
           and removes isolated noise speckles `< min_cartilage_voxels` inside each class bounding box.
    """
    is_tensor = isinstance(pred_vol, torch.Tensor)
    orig_device = pred_vol.device if is_tensor else None
    orig_dtype  = pred_vol.dtype if is_tensor else None
    pp_device = device if device is not None else (
        orig_device if orig_device is not None else (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
    )
    arr = pred_vol.detach().to(torch.uint8).cpu().numpy().copy() if is_tensor else np.asarray(pred_vol).copy()

    squeeze_batch = False
    if arr.ndim == 3:
        arr = arr[np.newaxis]
        squeeze_batch = True

    for b in range(arr.shape[0]):
        vol = arr[b]
        for c in bone_idx:
            mask = (vol == c)
            if not np.any(mask):
                continue
            sl = _fast_bbox_slices(mask)
            if sl is not None:
                sub_mask = mask[sl]
                labeled, num_cc = cc_label(sub_mask)
                if num_cc > 1:
                    counts = np.bincount(labeled.ravel())
                    counts[0] = 0
                    largest_id = int(counts.argmax())
                    if keep_largest_bone_cc:
                        keep_sub = (labeled == largest_id)
                    else:
                        max_cnt = int(counts[largest_id])
                        keep_thr = max(100, int(0.35 * max_cnt))
                        keep_ids = np.where(counts >= keep_thr)[0]
                        keep_ids = keep_ids[keep_ids != 0]
                        keep_sub = np.isin(labeled, keep_ids)
                    vol_sub = vol[sl]
                    vol_sub[sub_mask & (~keep_sub)] = 0
                    vol[sl] = vol_sub
                    mask = (vol == c)

            if fill_bone_holes and np.any(mask):
                filled = _fast_fill_holes_3d(mask)
                holes = filled & (~mask) & (vol == 0)
                if np.any(holes):
                    vol[holes] = c

        bone_near_mask = None
        if bone_proximity_rad > 0:
            bone_union = np.isin(vol, bone_idx)
            if np.any(bone_union):
                rad = int(bone_proximity_rad)
                k = 2 * rad + 1
                bt = torch.from_numpy(bone_union.astype(np.float32)).unsqueeze(0).unsqueeze(0)
                if pp_device is not None and pp_device.type == "cuda":
                    bt = bt.to(pp_device, non_blocking=True)
                # Separable 3D max-pooling on GPU: (k,1,1) -> (1,k,1) -> (1,1,k) is 100% identical to (k,k,k)
                dil = F.max_pool3d(bt, kernel_size=(k, 1, 1), stride=1, padding=(rad, 0, 0))
                dil = F.max_pool3d(dil, kernel_size=(1, k, 1), stride=1, padding=(0, rad, 0))
                dil = F.max_pool3d(dil, kernel_size=(1, 1, k), stride=1, padding=(0, 0, rad))
                bone_near_mask = (dil[0, 0].cpu().numpy() > 0.5)
                del bt, dil

        for c in cartilage_idx:
            mask = (vol == c)
            if not np.any(mask):
                continue
            if bone_near_mask is not None:
                far_mask = mask & (~bone_near_mask)
                if np.any(far_mask):
                    vol[far_mask] = 0
                    mask = (vol == c)

            sl = _fast_bbox_slices(mask)
            if sl is None:
                continue
            sub_mask = mask[sl]
            labeled, num_cc = cc_label(sub_mask)
            if num_cc > 0:
                counts = np.bincount(labeled.ravel())
                small_ids = np.where((counts > 0) & (counts < min_cartilage_voxels))[0]
                small_ids = small_ids[small_ids != 0]
                if len(small_ids) > 0:
                    vol_sub = vol[sl]
                    vol_sub[np.isin(labeled, small_ids)] = 0
                    vol[sl] = vol_sub

        arr[b] = vol

    if squeeze_batch:
        arr = arr[0]

    if is_tensor:
        return torch.from_numpy(arr).to(device=orig_device, dtype=orig_dtype)
    return arr


def _build_window_with_coords(vol_padded, batch_coords, pD, pH, pW, z_vec, y_vec, x_vec, device):
    """
    Slices a batch of sliding windows from `vol_padded` and attaches their exact full-volume
    3D normalized coordinate channels `[z_norm, y_norm, x_norm]` on `device`.
    """
    B = vol_padded.shape[0]
    patches = []
    for (z, y, x) in batch_coords:
        mri_win = vol_padded[:, :1, z : z + pD, y : y + pH, x : x + pW].to(device, non_blocking=True)
        if z_vec is not None and vol_padded.shape[1] == 1:
            zw = z_vec[z : z + pD].view(1, 1, pD, 1, 1).expand(B, 1, pD, pH, pW)
            yw = y_vec[y : y + pH].view(1, 1, 1, pH, 1).expand(B, 1, pD, pH, pW)
            xw = x_vec[x : x + pW].view(1, 1, 1, 1, pW).expand(B, 1, pD, pH, pW)
            win = torch.cat([mri_win, zw, yw, xw], dim=1)
        else:
            win = vol_padded[:, :, z : z + pD, y : y + pH, x : x + pW].to(device, non_blocking=True)
        patches.append(win)
    if len(patches) == 1:
        return patches[0]
    return torch.cat(patches, dim=0)


@torch.no_grad()
def sliding_window_inference(
    model,
    vol,
    patch_size=(160, 160, 80),
    overlap=0.25,
    device=None,
    amp_on=True,
    num_classes=6,
    use_tta=False,
    postprocess=False,
    bone_idx=(1, 3),
    cartilage_idx=(2, 4, 5),
    min_cartilage_voxels=30,
    bone_proximity_rad=0,
    sw_batch_size=2,
    return_prob=True,
):
    """
    Fast Batched GPU-Accelerated 3D Sliding-Window Inference with Full-Volume 3D Coordinate Encoding.
    """
    was_training = model.training
    model.eval()
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = vol.device

    if vol.ndim == 4:
        vol = vol.unsqueeze(0)

    B, C_in, orig_D, orig_H, orig_W = vol.shape
    eff_patch = align_patch_size((orig_D, orig_H, orig_W), patch_size)
    pD, pH, pW = eff_patch

    pad_d = max(0, pD - orig_D)
    pad_h = max(0, pH - orig_H)
    pad_w = max(0, pW - orig_W)
    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        vol_padded = F.pad(vol, (0, pad_w, 0, pad_h, 0, pad_d), mode="constant", value=0.0)
    else:
        vol_padded = vol

    _, _, D, H, W = vol_padded.shape

    model_in_c = int(getattr(model, "_in_c", C_in))
    need_coords = (C_in == 1 and model_in_c >= 4)
    if need_coords:
        z_vec = (2.0 * torch.arange(D, device=device, dtype=torch.float32) / float(max(orig_D - 1, 1)) - 1.0).clamp(-1.0, 1.0)
        y_vec = (2.0 * torch.arange(H, device=device, dtype=torch.float32) / float(max(orig_H - 1, 1)) - 1.0).clamp(-1.0, 1.0)
        x_vec = (2.0 * torch.arange(W, device=device, dtype=torch.float32) / float(max(orig_W - 1, 1)) - 1.0).clamp(-1.0, 1.0)
    else:
        z_vec = y_vec = x_vec = None

    sD = max(1, int(round(pD * (1.0 - overlap))))
    sH = max(1, int(round(pH * (1.0 - overlap))))
    sW = max(1, int(round(pW * (1.0 - overlap))))

    # Keep padded MRI volume on GPU so sliding windows slice inside VRAM without repeated PCIe copies
    try:
        vol_src = vol_padded.to(device, non_blocking=True)
    except RuntimeError:
        vol_src = vol_padded

    acc_device = device
    acc_dtype = torch.float32
    try:
        gauss = build_gaussian_window((pD, pH, pW), sigma_scale=0.125).to(device=acc_device, dtype=acc_dtype)
        prob_acc   = torch.zeros((B, num_classes, D, H, W), dtype=acc_dtype, device=acc_device)
        weight_acc = torch.zeros((B, 1, D, H, W), dtype=acc_dtype, device=acc_device)
    except RuntimeError:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        try:
            acc_dtype = torch.float16
            gauss = build_gaussian_window((pD, pH, pW), sigma_scale=0.125).to(device=acc_device, dtype=acc_dtype)
            prob_acc   = torch.zeros((B, num_classes, D, H, W), dtype=acc_dtype, device=acc_device)
            weight_acc = torch.zeros((B, 1, D, H, W), dtype=acc_dtype, device=acc_device)
        except RuntimeError:
            acc_device = torch.device("cpu")
            acc_dtype = torch.float32
            gauss = build_gaussian_window((pD, pH, pW), sigma_scale=0.125)
            prob_acc   = torch.zeros((B, num_classes, D, H, W), dtype=acc_dtype)
            weight_acc = torch.zeros((B, 1, D, H, W), dtype=acc_dtype)

    def make_starts(size, patch, stride):
        if size <= patch:
            return [0]
        if size <= 2 * patch and overlap <= 0.25:
            return [0, size - patch]
        starts = list(range(0, size - patch + 1, stride))
        if starts[-1] + patch < size:
            starts.append(size - patch)
        return starts

    starts_D = make_starts(D, pD, sD)
    starts_H = make_starts(H, pH, sH)
    starts_W = make_starts(W, pW, sW)

    coords_list = [(z, y, x) for z in starts_D for y in starts_H for x in starts_W]
    eff_sw_bs = max(1, int(sw_batch_size)) if (B == 1) else 1

    idx_ptr = 0
    while idx_ptr < len(coords_list):
        batch_coords = coords_list[idx_ptr : idx_ptr + eff_sw_bs]
        try:
            patch_b = _build_window_with_coords(
                vol_src, batch_coords, pD, pH, pW, z_vec, y_vec, x_vec, device
            )
            with _autocast_ctx(device, amp_on):
                if use_tta:
                    p_b = tta_predict(model, patch_b)
                else:
                    out = model(patch_b)
                    logits = out[0] if isinstance(out, (tuple, list)) else out
                    p_b = F.softmax(logits.float(), dim=1)
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and len(batch_coords) > 1:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                eff_sw_bs = max(1, eff_sw_bs // 2)
                continue
            raise
        idx_ptr += len(batch_coords)

        if acc_device.type != p_b.device.type or p_b.dtype != acc_dtype:
            p_b = p_b.to(device=acc_device, dtype=acc_dtype)

        if len(batch_coords) == 1:
            z, y, x = batch_coords[0]
            prob_acc[:, :, z : z + pD, y : y + pH, x : x + pW]   += p_b * gauss
            weight_acc[:, :, z : z + pD, y : y + pH, x : x + pW] += gauss
        else:
            for bi, (z, y, x) in enumerate(batch_coords):
                prob_acc[:, :, z : z + pD, y : y + pH, x : x + pW]   += p_b[bi : bi + 1] * gauss
                weight_acc[:, :, z : z + pD, y : y + pH, x : x + pW] += gauss

        del patch_b, p_b

    # Compute argmax directly on GPU (dividing by positive weight_acc does not change argmax)
    raw_pred = prob_acc[:, :, :orig_D, :orig_H, :orig_W].argmax(dim=1)
    if return_prob:
        prob = (
            prob_acc[:, :, :orig_D, :orig_H, :orig_W].float()
            / weight_acc[:, :, :orig_D, :orig_H, :orig_W].float().clamp_min(1e-8)
        ).cpu()
    else:
        prob = None
    del prob_acc, weight_acc, gauss, vol_src

    if postprocess:
        # Keep raw_pred on GPU and pass device so F.max_pool3d bone-proximity gating runs on CUDA
        pred = postprocess_segmentation(
            raw_pred,
            bone_idx=bone_idx,
            cartilage_idx=cartilage_idx,
            min_cartilage_voxels=min_cartilage_voxels,
            bone_proximity_rad=bone_proximity_rad,
            keep_largest_bone_cc=True,
            fill_bone_holes=True,
            device=device,
        )
        if prob is not None:
            pred_cpu = pred.cpu() if isinstance(pred, torch.Tensor) else torch.as_tensor(pred)
            raw_cpu = raw_pred.cpu()
            changed = (raw_cpu != pred_cpu)
            if torch.any(changed):
                removed_fg = changed & (pred_cpu == 0)
                if torch.any(removed_fg):
                    prob[:, 1:][removed_fg.unsqueeze(1).expand_as(prob[:, 1:])] = 0.0
                    prob[:, 0][removed_fg] = 1.0
    else:
        pred = raw_pred

    if was_training:
        model.train()

    return pred, prob


@torch.no_grad()
def predict_sliding_window(
    model,
    mri_tensor,
    device=None,
    patch_size=(160, 160, 80),
    overlap=0.25,
    amp_on=True,
    num_classes=6,
    use_tta=False,
    postprocess=False,
):
    return sliding_window_inference(
        model=model,
        vol=mri_tensor,
        patch_size=patch_size,
        overlap=overlap,
        device=device,
        amp_on=amp_on,
        num_classes=num_classes,
        use_tta=use_tta,
        postprocess=postprocess,
    )


def save_nifti_segmentation(pred_vol, affine, save_path):
    dirname = os.path.dirname(save_path)
    if dirname and not os.path.exists(dirname):
        os.makedirs(dirname)
    img = nib.Nifti1Image(np.asarray(pred_vol, dtype=np.int16), affine)
    img.header.set_data_dtype(np.int16)
    try:
        img.header.set_xyzt_units("mm")
    except Exception:
        pass
    nib.save(img, save_path)


@torch.no_grad()
def predict_full_volume(model, mri_tensor, device, amp_on=True):
    mri_tensor = mri_tensor.to(device)
    with _autocast_ctx(device, amp_on):
        out = model(mri_tensor)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        prob = F.softmax(logits.float(), dim=1)
    pred = prob.argmax(dim=1)
    return pred.cpu(), prob.cpu()
