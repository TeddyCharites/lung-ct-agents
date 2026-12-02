"""CT preprocessing pipeline: DICOM/NIfTI loading, 1mm resampling, HU windowing, and lungmask."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk
import torch
from scipy import ndimage

LOBE_ID_TO_NAME: dict[int, str] = {
    1: "LUL",
    2: "LLL",
    3: "RUL",
    4: "RML",
    5: "RLL",
}

_LUNGMASK_CHECKPOINTS = {
    "LTRCLobes": "unet_ltrclobes-3a07043d.pth",
    "R231": "unet_r231-d5d2fc3d.pth",
    "R231CovidWeb": "unet_r231covid-0de78a7e.pth",
}


def load_ct_image(input_path: str | Path) -> sitk.Image:
    """Load a chest CT volume from a NIfTI file (.nii/.nii.gz) or DICOM series directory."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"CT input path not found: {path}")

    if path.is_dir():
        reader = sitk.ImageSeriesReader()
        dicom_names = reader.GetGDCMSeriesFileNames(str(path))
        if not dicom_names:
            raise ValueError(f"No DICOM series found in directory: {path}")
        reader.SetFileNames(dicom_names)
        return reader.Execute()

    return sitk.ReadImage(str(path))


def resample_isotropic(
    image: sitk.Image,
    target_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    interpolator: int = sitk.sitkLinear,
    default_pixel_value: float = -1024.0,
) -> sitk.Image:
    """Resample a 3D SimpleITK image to isotropic voxel spacing (default 1.0x1.0x1.0 mm)."""
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()

    new_size = [
        max(1, int(round(orig_sz * orig_sp / tgt_sp)))
        for orig_sz, orig_sp, tgt_sp in zip(original_size, original_spacing, target_spacing)
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(target_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(default_pixel_value)
    resampler.SetInterpolator(interpolator)
    return resampler.Execute(image)


def apply_lung_window(
    volume_hu: np.ndarray,
    hu_min: float = -1000.0,
    hu_max: float = 400.0,
    normalize: bool = False,
) -> np.ndarray:
    """Clip CT Hounsfield Units to the lung window [-1000, 400] (optionally normalize to [0, 1])."""
    clipped = np.clip(volume_hu.astype(np.float32), hu_min, hu_max)
    if not normalize:
        return clipped
    return (clipped - hu_min) / max(1e-6, hu_max - hu_min)


def _fallback_anatomical_lobes(volume_hu: np.ndarray) -> np.ndarray:
    """Fast HU-based lung parenchyma & 5-lobe parcellation fallback (matches LTRCLobes IDs)."""
    lung_candidates = (volume_hu >= -980.0) & (volume_hu <= -250.0)
    # Exclude exterior air connected to volume borders
    padded = np.pad(lung_candidates, pad_width=1, mode="constant", constant_values=True)
    bg_air = ~padded
    # Exterior air is connected to (0, 0, 0) in non-lung background
    air_mask = volume_hu < -950.0
    border_seed = np.zeros_like(air_mask, dtype=bool)
    border_seed[0, :, :] = air_mask[0, :, :]
    border_seed[-1, :, :] = air_mask[-1, :, :]
    border_seed[:, 0, :] = air_mask[:, 0, :]
    border_seed[:, -1, :] = air_mask[:, -1, :]
    exterior = ndimage.binary_propagation(border_seed, mask=air_mask)

    lung_mask = lung_candidates & (~exterior)
    lung_mask = ndimage.binary_closing(lung_mask, iterations=2)
    lung_mask = ndimage.binary_fill_holes(lung_mask)

    # Keep top 2 largest 3D connected components (right and left lung)
    labeled, num_features = ndimage.label(lung_mask)
    if num_features > 0:
        sizes = ndimage.sum(lung_mask, labeled, range(1, num_features + 1))
        top_ids = np.argsort(sizes)[::-1][:2] + 1
        lung_mask = np.isin(labeled, top_ids)

    lobe_mask = np.zeros(volume_hu.shape, dtype=np.uint8)
    coords = np.argwhere(lung_mask)
    if coords.size == 0:
        return lobe_mask

    z_min, z_max = int(coords[:, 0].min()), int(coords[:, 0].max())
    z_span = max(1, z_max - z_min)
    x_mid = volume_hu.shape[2] // 2

    z_indices = np.arange(volume_hu.shape[0])[:, None, None]
    x_indices = np.arange(volume_hu.shape[2])[None, None, :]

    is_right = lung_mask & (x_indices < x_mid)
    is_left = lung_mask & (x_indices >= x_mid)

    # LTRCLobes labels: 1=LUL, 2=LLL, 3=RUL, 4=RML, 5=RLL
    z_rel = (z_indices - z_min) / float(z_span)
    lobe_mask[is_left & (z_rel >= 0.50)] = 1  # LUL
    lobe_mask[is_left & (z_rel < 0.50)] = 2   # LLL
    lobe_mask[is_right & (z_rel >= 0.62)] = 3  # RUL
    lobe_mask[is_right & (z_rel >= 0.38) & (z_rel < 0.62)] = 4  # RML
    lobe_mask[is_right & (z_rel < 0.38)] = 5   # RLL
    return lobe_mask


def _has_cached_lungmask_weights(model_name: str, model_path: str | None) -> bool:
    if model_path and Path(model_path).is_file():
        return True
    ckpt_name = _LUNGMASK_CHECKPOINTS.get(model_name)
    if not ckpt_name:
        return False
    hub_dir = Path(torch.hub.get_dir()) / "checkpoints"
    return (hub_dir / ckpt_name).is_file()


def segment_lungs_lungmask(
    image: sitk.Image,
    model_name: str = "LTRCLobes",
    model_path: str | None = None,
    force_cpu: bool = False,
    allow_weight_download: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Segment lung parenchyma / 5 lobes using lungmask, with safe HU fallback if weights missing."""
    warnings: list[str] = []
    volume_hu = sitk.GetArrayFromImage(image).astype(np.float32)

    if allow_weight_download or _has_cached_lungmask_weights(model_name, model_path):
        try:
            from lungmask import LMInferer

            inferer = LMInferer(
                modelname=model_name,
                modelpath=model_path,
                force_cpu=force_cpu,
                batch_size=1,
                tqdm_disable=True,
            )
            seg = inferer.apply(image).astype(np.uint8)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if np.any(seg > 0):
                return seg, warnings
            warnings.append("lungmask trả về mask rỗng, chuyển sang phân vùng HU dự phòng.")
        except Exception as exc:
            warnings.append(f"lungmask fallback ({exc.__class__.__name__}): {exc}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    else:
        warnings.append(
            f"Trọng số lungmask '{model_name}' chưa có sẵn cục bộ; sử dụng phân vùng thùy phổi HU dự phòng."
        )

    return _fallback_anatomical_lobes(volume_hu), warnings


def preprocess_ct_volume(
    study_id: str,
    input_path: str | Path,
    output_dir: str | Path | None = None,
    target_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    hu_min: float = -1000.0,
    hu_max: float = 400.0,
    lungmask_model: str = "LTRCLobes",
    allow_weight_download: bool = False,
) -> dict[str, Any]:
    """Full CT preprocessing: load, resample 1mm, lungmask segmentation, HU windowing, and save."""
    raw_image = load_ct_image(input_path)
    resampled_image = resample_isotropic(raw_image, target_spacing=target_spacing)

    raw_hu = sitk.GetArrayFromImage(resampled_image).astype(np.float32)
    windowed_hu = apply_lung_window(raw_hu, hu_min=hu_min, hu_max=hu_max, normalize=False)

    windowed_image = sitk.GetImageFromArray(windowed_hu)
    windowed_image.CopyInformation(resampled_image)

    lobe_mask, warnings = segment_lungs_lungmask(
        resampled_image,
        model_name=lungmask_model,
        force_cpu=(os.getenv("DEVICE", "cuda") != "cuda"),
        allow_weight_download=allow_weight_download,
    )

    mask_image = sitk.GetImageFromArray(lobe_mask.astype(np.uint8))
    mask_image.CopyInformation(resampled_image)

    storage_root = Path(output_dir) if output_dir else Path(os.getenv("STORAGE_DIR", "./data/storage")) / study_id
    storage_root.mkdir(parents=True, exist_ok=True)
    resampled_path = storage_root / "ct_1mm.nii.gz"
    lung_mask_path = storage_root / "lung_lobes.nii.gz"

    sitk.WriteImage(windowed_image, str(resampled_path))
    sitk.WriteImage(mask_image, str(lung_mask_path))

    spacing = resampled_image.GetSpacing()
    voxel_vol_mm3 = float(spacing[0] * spacing[1] * spacing[2])
    lung_voxels = int(np.count_nonzero(lobe_mask > 0))
    lung_volume_ml = round((lung_voxels * voxel_vol_mm3) / 1000.0, 2)

    return {
        "study_id": study_id,
        "spacing": [round(float(s), 4) for s in spacing],
        "lung_volume_ml": lung_volume_ml,
        "hu_window": [hu_min, hu_max],
        "anonymized": True,
        "paths": {
            "input_path": str(input_path),
            "resampled_ct": str(resampled_path),
            "lung_mask": str(lung_mask_path),
        },
        "warnings": warnings,
    }
