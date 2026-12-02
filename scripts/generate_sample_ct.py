"""Generate a synthetic 3D chest CT NIfTI volume (.nii.gz) with a lung nodule and fibrosis."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def generate_sample_ct(output_path: str | Path = "data/sample_ct.nii.gz") -> Path:
    """Create a synthetic 3D thoracic CT (.nii.gz) containing a solid RUL nodule and lower-lobe fibrosis."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Shape (Z, Y, X) with anisotropic spacing (1.2, 1.2, 1.5) mm -> resamples to ~154x154x144 at 1mm
    nz, ny, nx = 96, 128, 128
    spacing_xyz = (1.2, 1.2, 1.5)

    zz, yy, xx = np.ogrid[:nz, :ny, :nx]
    vol = np.full((nz, ny, nx), -1000.0, dtype=np.float32)

    # Thorax / body cylinder
    body_2d = ((xx[0] - 64) / 52.0) ** 2 + ((yy[0] - 64) / 40.0) ** 2 <= 1.0
    vol[:, body_2d] = 40.0

    # Spine (posterior)
    spine_2d = ((xx[0] - 64) ** 2 + (yy[0] - 96) ** 2) <= 8.0**2
    vol[4:93, spine_2d] = 350.0

    # Right lung (x < 64) and Left lung (x >= 64)
    right_lung = (
        ((xx - 38) / 18.0) ** 2 + ((yy - 62) / 24.0) ** 2 + ((zz - 48) / 36.0) ** 2
    ) <= 1.0
    left_lung = (
        ((xx - 90) / 18.0) ** 2 + ((yy - 62) / 24.0) ** 2 + ((zz - 48) / 36.0) ** 2
    ) <= 1.0
    vol[right_lung | left_lung] = -850.0

    # Plant a ~9 mm solid pulmonary nodule in RUL (upper right lung: z ~ 68, y ~ 58, x ~ 36)
    dz = (zz - 68) * spacing_xyz[2]
    dy = (yy - 58) * spacing_xyz[1]
    dx = (xx - 36) * spacing_xyz[0]
    nodule_mask = (dx**2 + dy**2 + dz**2) <= 4.5**2
    vol[nodule_mask & right_lung] = 50.0

    # Plant basal fibrosis patterns in RLL & LLL (z in [20, 36])
    basal_zone = (zz >= 20) & (zz <= 36) & (yy >= 62)
    ggo_patch = basal_zone & (right_lung | left_lung) & (((xx + yy + zz) % 3) != 0)
    retic_patch = basal_zone & (right_lung | left_lung) & (((xx + 2 * yy + zz) % 5) == 0)
    vol[ggo_patch] = -520.0
    vol[retic_patch] = -210.0

    image = sitk.GetImageFromArray(vol)
    image.SetSpacing(spacing_xyz)
    image.SetOrigin((0.0, 0.0, 0.0))
    sitk.WriteImage(image, str(out))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic 3D lung CT NIfTI volume.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/sample_ct.nii.gz"),
        help="Output .nii.gz file path",
    )
    args = parser.parse_args()
    saved = generate_sample_ct(args.output)
    print(f"Generated sample 3D CT at: {saved}")


if __name__ == "__main__":
    main()
