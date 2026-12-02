"""CT preprocessing package re-exporting vision/preprocess.py."""

import importlib.util
from pathlib import Path

_IMPL_PATH = Path(__file__).resolve().parent.parent / "preprocess.py"
_SPEC = importlib.util.spec_from_file_location("vision._preprocess_impl", _IMPL_PATH)
if _SPEC is None or _SPEC.loader is None:  # pragma: no cover
    raise ImportError(f"Cannot load vision preprocess module at {_IMPL_PATH}")

_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)

LOBE_ID_TO_NAME = _MOD.LOBE_ID_TO_NAME
apply_lung_window = _MOD.apply_lung_window
load_ct_image = _MOD.load_ct_image
preprocess_ct_volume = _MOD.preprocess_ct_volume
resample_isotropic = _MOD.resample_isotropic
segment_lungs_lungmask = _MOD.segment_lungs_lungmask

__all__ = [
    "LOBE_ID_TO_NAME",
    "apply_lung_window",
    "load_ct_image",
    "preprocess_ct_volume",
    "resample_isotropic",
    "segment_lungs_lungmask",
]
