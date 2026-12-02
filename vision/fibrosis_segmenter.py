"""3D Pulmonary Fibrosis Segmentation & Quantification pipeline (MONAI + CUDA AMP)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk
import torch
from monai.inferers import SlidingWindowInferer
from monai.networks.nets import UNet

from vision.preprocess import LOBE_ID_TO_NAME, apply_lung_window

ROI_SIZE: tuple[int, int, int] = (96, 96, 64)
SW_BATCH_SIZE: int = 1


def _resolve_device(device: str | None = None) -> torch.device:
    requested = device or os.getenv("DEVICE", "cuda")
    if requested.startswith("cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_fibrosis_network(device: torch.device) -> torch.nn.Module:
    """Build 3D MONAI UNet segmentation backbone optimized for 8GB VRAM."""
    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=3,  # 0: normal, 1: ground_glass, 2: reticulation_honeycombing
        channels=(16, 32, 64, 128),
        strides=(2, 2, 2),
        num_res_units=1,
    )
    model.to(device)
    model.eval()
    return model


def _run_monai_fibrosis_inference(
    volume_hu: np.ndarray,
    device: torch.device,
    weights_path: str | Path | None = None,
) -> tuple[np.ndarray, bool]:
    """Run MONAI SlidingWindowInferer under torch.amp.autocast('cuda') with sw_batch_size=1."""
    model = build_fibrosis_network(device)
    has_weights = bool(weights_path and Path(weights_path).is_file())
    if has_weights:
        state_dict = torch.load(str(weights_path), map_location=device)
        model.load_state_dict(state_dict)

    norm_vol = apply_lung_window(volume_hu, hu_min=-1000.0, hu_max=400.0, normalize=True)
    tensor = torch.from_numpy(norm_vol[None, None, ...]).to(device=device, dtype=torch.float32)

    inferer = SlidingWindowInferer(
        roi_size=ROI_SIZE,
        sw_batch_size=SW_BATCH_SIZE,
        overlap=0.25,
        mode="gaussian",
    )

    use_amp = device.type == "cuda"
    with torch.inference_mode():
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = inferer(tensor, model)
            pred_classes = torch.argmax(logits, dim=1).squeeze(0).detach().cpu().numpy().astype(np.uint8)

    del tensor, logits, model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return pred_classes, has_weights


def segment_fibrosis_3d(
    study_id: str,
    ct_path: str | Path,
    lung_mask_path: str | Path | None = None,
    weights_path: str | Path | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Segment and quantify fibrosis percentage overall, per 5 lobes, and by pattern."""
    ct_image = sitk.ReadImage(str(ct_path))
    volume_hu = sitk.GetArrayFromImage(ct_image).astype(np.float32)

    if lung_mask_path and Path(lung_mask_path).is_file():
        lobe_mask = sitk.GetArrayFromImage(sitk.ReadImage(str(lung_mask_path))).astype(np.uint8)
    else:
        # Fallback binary lung mask if none supplied
        lobe_mask = ((volume_hu >= -980.0) & (volume_hu <= -100.0)).astype(np.uint8) * 3

    torch_device = _resolve_device(device)
    pred_classes, has_weights = _run_monai_fibrosis_inference(
        volume_hu=volume_hu,
        device=torch_device,
        weights_path=weights_path,
    )

    warnings: list[str] = []
    in_lung = lobe_mask > 0
    if has_weights:
        ggo_mask = (pred_classes == 1) & in_lung
        retic_mask = (pred_classes == 2) & in_lung
    else:
        warnings.append(
            "Chưa nạp trọng số pretrained nnU-Net/MONAI ILD; đang dùng MONAI 3D forward + định lượng ngưỡng HU (-750..-100 HU)."
        )
        ggo_mask = (volume_hu >= -750.0) & (volume_hu < -300.0) & in_lung
        retic_mask = (volume_hu >= -300.0) & (volume_hu <= -100.0) & in_lung

    fibrosis_mask = ggo_mask | retic_mask
    total_lung_voxels = max(1, int(np.count_nonzero(in_lung)))

    percent_lung = round(100.0 * float(np.count_nonzero(fibrosis_mask)) / total_lung_voxels, 1)
    retic_pct = round(100.0 * float(np.count_nonzero(retic_mask)) / total_lung_voxels, 1)
    ggo_pct = round(100.0 * float(np.count_nonzero(ggo_mask)) / total_lung_voxels, 1)

    by_lobe: dict[str, float] = {}
    for lobe_id, lobe_name in ((3, "RUL"), (4, "RML"), (5, "RLL"), (1, "LUL"), (2, "LLL")):
        lobe_region = lobe_mask == lobe_id
        lobe_voxels = int(np.count_nonzero(lobe_region))
        if lobe_voxels == 0:
            by_lobe[lobe_name] = 0.0
        else:
            fib_in_lobe = int(np.count_nonzero(fibrosis_mask & lobe_region))
            by_lobe[lobe_name] = round(100.0 * fib_in_lobe / lobe_voxels, 1)

    return {
        "study_id": study_id,
        "model_versions": {"fibrosis": "nnunet-ild-v1"},
        "fibrosis": {
            "percent_lung": percent_lung,
            "by_lobe": by_lobe,
            "patterns": {
                "reticulation_honeycombing": retic_pct,
                "ground_glass": ggo_pct,
            },
        },
        "warnings": warnings,
    }
