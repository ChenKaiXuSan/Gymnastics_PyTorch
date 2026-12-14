"""Canonical repository, configuration, runtime and data paths.

Every absolute path the project depends on is defined here once.

* Repository-relative roots are derived from this file's location.
* The gymnastics data root comes from ``GYMNASTICS_DATA_ROOT``. When the
  variable is unset, the first existing directory among the known machines is
  used and exported, so YAML files can interpolate
  ``${oc.env:GYMNASTICS_DATA_ROOT}`` without repeating a default path.
* The public datasets (FreeMan, Fit3D, ...) live below
  ``GYMNASTICS_PUBLIC_DATASETS_ROOT`` (default: the shared HP260146
  ``public_datasets`` directory, else ``public_datasets`` next to the data
  root), exported the same way; ``GYMNASTICS_DERIVED_ROOT`` likewise.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
CONFIG_ROOT = SRC_ROOT / "configs"
LOCAL_ROOT = PROJECT_ROOT / "local"
RUN_ROOT = LOCAL_ROOT / "runs"
CHECKPOINT_ROOT = LOCAL_ROOT / "checkpoints"
CALIBRATION_INPUT_ROOT = LOCAL_ROOT / "calibration_inputs"

DATA_ROOT_ENV = "GYMNASTICS_DATA_ROOT"
# Known locations of the private dataset, in order of preference.
_KNOWN_DATA_ROOTS = (
    # HP260146 / Pegasus; moved here from /work/1/HP260146/chenkaixu/gymnastics on 2026-12-14.
    Path("/work/1/HP260146/chenkaixu/TrunkRotation_SciRep/Gymnastics_PyTorch_data"),
    Path("/home/data/xchen/gymnastics"),  # lab workstation
)


def _first_existing(candidates) -> Path:
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return candidates[-1]


def _resolve_data_root() -> Path:
    configured = os.environ.get(DATA_ROOT_ENV)
    if configured:
        return Path(configured)
    return _first_existing(_KNOWN_DATA_ROOTS)


DATA_ROOT = _resolve_data_root()
os.environ.setdefault(DATA_ROOT_ENV, str(DATA_ROOT))

RAW_VIDEO_ROOT = DATA_ROOT / "raw"
SAM3D_RESULTS_ROOT = DATA_ROOT / "sam3d_body_results"
SAM3D_PERSON_ROOT = SAM3D_RESULTS_ROOT / "person"
SAM3D_LOG_ROOT = SAM3D_RESULTS_ROOT / "logs"
TRIANGULATED_ROOT = DATA_ROOT / "sam3d_triangulated" / "person"
UNITY_BENCHMARK_ROOT = DATA_ROOT / "unity_benchmark"
# Laboratory validation recording of 2026-12-04 (12 hardware-synchronised cameras,
# 10-camera reference); see src/fusion/benchmarks/lab.
LAB_VALIDATION_ROOT = DATA_ROOT / "lab_20261204_torso_rotation"

# The public datasets and derived SAM3D caches are shared with other projects and
# stay in the HP260146 account root; on the workstation they sit next to the data root.
PUBLIC_DATASETS_ROOT_ENV = "GYMNASTICS_PUBLIC_DATASETS_ROOT"
_KNOWN_PUBLIC_DATASETS_ROOTS = (
    Path("/work/1/HP260146/chenkaixu/public_datasets"),
    DATA_ROOT.parent / "public_datasets",
)
PUBLIC_DATASETS_ROOT = Path(
    os.environ.get(PUBLIC_DATASETS_ROOT_ENV) or _first_existing(_KNOWN_PUBLIC_DATASETS_ROOTS)
)
os.environ.setdefault(PUBLIC_DATASETS_ROOT_ENV, str(PUBLIC_DATASETS_ROOT))
FREEMAN_ROOT = PUBLIC_DATASETS_ROOT / "multiview_human" / "FreeMan"
FIT3D_ROOT = PUBLIC_DATASETS_ROOT / "multiview_human" / "Fit3D"

# Per-video SAM3D caches produced outside this repository's benchmark stages
# (derived/normal_camera/sam3d_<dataset>/...), keyed by dataset name.
DERIVED_ROOT_ENV = "GYMNASTICS_DERIVED_ROOT"
_KNOWN_DERIVED_ROOTS = (
    Path("/work/1/HP260146/chenkaixu/derived/normal_camera"),
    DATA_ROOT.parent / "derived" / "normal_camera",
)
DERIVED_ROOT = Path(os.environ.get(DERIVED_ROOT_ENV) or _first_existing(_KNOWN_DERIVED_ROOTS))
os.environ.setdefault(DERIVED_ROOT_ENV, str(DERIVED_ROOT))

