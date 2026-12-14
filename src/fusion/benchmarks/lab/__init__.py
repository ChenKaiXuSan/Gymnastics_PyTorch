"""Laboratory validation of the two-view trunk-rotation measurement.

Five participants repeat the field exercise in front of two portrait cameras
placed like the field cameras (frontal + lateral) and ten further
hardware-synchronised cameras that give a reference independent of the two
input videos (recording of 2026-12-04, package
``$GYMNASTICS_DATA_ROOT/lab_20261204_torso_rotation``). The participants are
in no training fold, so every fold model of the private recordings predicts
them out of sample.

    ``python -m fusion benchmark-lab sam3d --source field|packaged``  per-view SAM3D-Body inputs
    (later stages are listed by ``python -m fusion benchmark-lab --help``)

The analysis protocol is ``docs/research/lab_validation_protocol_2026-12-14.md``.
Outputs go to ``local/runs/lab_validation/``.
"""

from .takes import NATIVE_FPS, TAKES, VIEW_CAMERAS, LabTake, standard_subjects

__all__ = ["NATIVE_FPS", "TAKES", "VIEW_CAMERAS", "LabTake", "standard_subjects"]
