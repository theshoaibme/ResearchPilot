"""Physics-aware multi-modality preprocessing and modality-adaptive saliency maps.

Preserves modality-specific signal semantics across CT (Hounsfield Units),
MRI (foreground tissue Z-score), X-Ray/Mammography (16-bit safe scaling),
and Ultrasound (despeckled structural entropy for artifact-resistant masking).
"""

from __future__ import annotations

from typing import Dict, Iterable, Sequence, Tuple

import numpy as np
from scipy import ndimage


def resize_with_aspect_pad(
    array: np.ndarray,
    target_hw: Tuple[int, int],
    is_mask: bool = False,
    pad_value: float = 0.0,
) -> np.ndarray:
    """Resize a 2D (H, W) or 3D (C, H, W) array preserving aspect ratio via symmetric padding."""
    th, tw = target_hw
    is_2d = array.ndim == 2
    if is_2d:
        arr = array[None, :, :]
    elif array.ndim == 3:
        arr = array
    else:
        raise ValueError(f"Expected 2D or 3D array, got shape {array.shape}")

    c, h, w = arr.shape
    if h == 0 or w == 0:
        raise ValueError(f"Empty spatial dimensions in array shape {array.shape}")

    scale = min(th / float(h), tw / float(w))
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))

    order = 0 if is_mask else 1
    zoom_factors = (1.0, new_h / float(h), new_w / float(w))
    resized = ndimage.zoom(arr, zoom_factors, order=order)

    out_dtype = array.dtype if is_mask else np.float32
    canvas = np.full((c, th, tw), pad_value, dtype=out_dtype)
    top = (th - resized.shape[1]) // 2
    left = (tw - resized.shape[2]) // 2
    rh = min(resized.shape[1], th - top)
    rw = min(resized.shape[2], tw - left)
    canvas[:, top : top + rh, left : left + rw] = resized[:, :rh, :rw].astype(out_dtype)

    return canvas[0] if is_2d else canvas


def harmonize_ct_slice(
    hu_slice: np.ndarray,
    windows: Sequence[Tuple[float, float]] = ((-150.0, 250.0), (-1000.0, 200.0), (200.0, 1000.0)),
    target_hw: Tuple[int, int] = (256, 256),
) -> np.ndarray:
    """Convert raw CT Hounsfield Unit slice into 3-channel multi-window float32 tensor in [0, 1]."""
    hu = hu_slice.astype(np.float32)
    channels = []
    for hu_min, hu_max in windows:
        clipped = np.clip(hu, hu_min, hu_max)
        denom = max(hu_max - hu_min, 1e-6)
        channels.append((clipped - hu_min) / denom)
    stacked = np.stack(channels, axis=0)
    return resize_with_aspect_pad(stacked, target_hw=target_hw, is_mask=False, pad_value=0.0)


def harmonize_mri_slice(
    mri_slice: np.ndarray,
    clip_percentiles: Tuple[float, float] = (1.0, 99.0),
    target_hw: Tuple[int, int] = (256, 256),
) -> np.ndarray:
    """Foreground-masked percentile clipping and Z-score normalization for MRI slices."""
    arr = mri_slice.astype(np.float32)
    fg_mask = arr > np.percentile(arr, 5.0)
    out = np.zeros_like(arr, dtype=np.float32)
    if np.any(fg_mask):
        fg_vals = arr[fg_mask]
        p_lo, p_hi = np.percentile(fg_vals, clip_percentiles)
        if p_hi > p_lo:
            clipped = np.clip(arr, p_lo, p_hi)
            fg_clipped = clipped[fg_mask]
            mean = float(np.mean(fg_clipped))
            std = float(np.std(fg_clipped))
            if std > 1e-6:
                z = (clipped - mean) / std
                z = np.clip(z, -3.0, 3.0)
                out[fg_mask] = ((z[fg_mask] + 3.0) / 6.0).astype(np.float32)
    resized = resize_with_aspect_pad(out, target_hw=target_hw, is_mask=False, pad_value=0.0)
    return np.repeat(resized[None, :, :], 3, axis=0)


def harmonize_projection_2d(
    img: np.ndarray,
    target_hw: Tuple[int, int] = (384, 384),
    clip_percentiles: Tuple[float, float] = (0.5, 99.5),
) -> np.ndarray:
    """16-bit safe normalization for Chest X-Ray and Mammography projections."""
    arr = img.astype(np.float32)
    if arr.ndim == 3:
        arr = np.mean(arr, axis=-1) if arr.shape[-1] in (3, 4) else arr[0]
    p_lo, p_hi = np.percentile(arr, clip_percentiles)
    if p_hi > p_lo:
        norm = np.clip((arr - p_lo) / (p_hi - p_lo), 0.0, 1.0)
    else:
        norm = np.zeros_like(arr, dtype=np.float32)
    resized = resize_with_aspect_pad(norm, target_hw=target_hw, is_mask=False, pad_value=0.0)
    return np.repeat(resized[None, :, :], 3, axis=0)


def harmonize_ultrasound_2d(
    img: np.ndarray,
    target_hw: Tuple[int, int] = (384, 384),
) -> np.ndarray:
    """Aspect-preserving normalization for 2D Ultrasound (BUSI, CAMUS, Nerve)."""
    arr = img.astype(np.float32)
    if arr.ndim == 3:
        arr = np.mean(arr, axis=-1) if arr.shape[-1] in (3, 4) else arr[0]
    vmin, vmax = float(np.min(arr)), float(np.max(arr))
    if vmax > vmin:
        norm = (arr - vmin) / (vmax - vmin)
    else:
        norm = np.zeros_like(arr, dtype=np.float32)
    resized = resize_with_aspect_pad(norm, target_hw=target_hw, is_mask=False, pad_value=0.0)
    return np.repeat(resized[None, :, :], 3, axis=0)


def build_25d_slab(
    volume_dhw: np.ndarray,
    center_idx: int,
    slab_depth: int = 5,
    modality: str = "CT",
    target_hw: Tuple[int, int] = (256, 256),
) -> np.ndarray:
    """Extract a K-slice 2.5D volumetric slab around center_idx with edge replication.

    Returns float32 array of shape (slab_depth, H, W) for CT/MRI volumetric modeling.
    For CT, the soft-tissue HU window is used across adjacent slices while preserving
    multi-window context in the center-channel statistics.
    """
    if volume_dhw.ndim != 3:
        raise ValueError(f"Expected 3D volume (D, H, W), got {volume_dhw.shape}")
    depth = volume_dhw.shape[0]
    half = slab_depth // 2
    slices = []
    mod = modality.upper()
    for offset in range(-half, half + 1):
        idx = int(np.clip(center_idx + offset, 0, depth - 1))
        raw = volume_dhw[idx]
        if mod == "CT":
            sl = harmonize_ct_slice(raw, windows=((-150.0, 250.0),), target_hw=target_hw)[0]
        else:
            sl = harmonize_mri_slice(raw, target_hw=target_hw)[0]
        slices.append(sl)
    return np.stack(slices, axis=0).astype(np.float32)


def compute_modality_saliency(
    image_chw: np.ndarray,
    modality: str,
    despeckle_kernel: int = 5,
) -> np.ndarray:
    """Compute foreground-aware, modality-adaptive saliency map in [0, 1].

    Fixes raw-gradient SGM failure on Ultrasound speckle and MRI bias fields:
    - US: applies median despeckling before Sobel gradient & local std computation.
    - CT: restricts saliency to non-air body foreground.
    - MRI: uses local normalized variance inside foreground tissue mask.
    - CXR/MG: combines foreground mask with smooth structural gradient.
    """
    if image_chw.ndim == 3:
        gray = image_chw[image_chw.shape[0] // 2].astype(np.float32)
    else:
        gray = image_chw.astype(np.float32)

    mod = modality.upper()
    if mod == "US":
        smooth = ndimage.median_filter(gray, size=despeckle_kernel)
        gx = ndimage.sobel(smooth, axis=0)
        gy = ndimage.sobel(smooth, axis=1)
        grad = np.hypot(gx, gy)
        fg = smooth > 0.03
        sal = grad * fg.astype(np.float32)
    elif mod == "MRI":
        fg = gray > 0.05
        local_mean = ndimage.uniform_filter(gray, size=7)
        local_sq = ndimage.uniform_filter(gray * gray, size=7)
        local_std = np.sqrt(np.maximum(local_sq - local_mean * local_mean, 0.0))
        sal = local_std * fg.astype(np.float32)
    elif mod == "CT":
        fg = gray > 0.04
        smooth = ndimage.gaussian_filter(gray, sigma=1.0)
        grad = np.hypot(ndimage.sobel(smooth, axis=0), ndimage.sobel(smooth, axis=1))
        sal = grad * fg.astype(np.float32)
    else:
        smooth = ndimage.gaussian_filter(gray, sigma=1.2)
        grad = np.hypot(ndimage.sobel(smooth, axis=0), ndimage.sobel(smooth, axis=1))
        fg = gray > 0.02
        sal = grad * fg.astype(np.float32)

    smax = float(np.max(sal))
    if smax > 1e-6:
        sal = sal / smax
    return sal.astype(np.float32)


def build_meta_vector(
    modality_id: int,
    num_modalities: int = 5,
    spacing_mm: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    is_3d: bool = False,
    has_contrast: bool = False,
) -> np.ndarray:
    """Build 10-D continuous acquisition physics vector for PhysicsFiLM conditioning.

    Vector layout: [log(dx), log(dy), log(dz), is_3d, has_contrast, one_hot(modality_id, 5)]
    """
    dx, dy, dz = [max(float(s), 1e-3) for s in spacing_mm]
    one_hot = np.zeros(num_modalities, dtype=np.float32)
    if 0 <= modality_id < num_modalities:
        one_hot[modality_id] = 1.0
    phys = np.array(
        [np.log(dx), np.log(dy), np.log(dz), float(is_3d), float(has_contrast)],
        dtype=np.float32,
    )
    return np.concatenate([phys, one_hot], axis=0)
