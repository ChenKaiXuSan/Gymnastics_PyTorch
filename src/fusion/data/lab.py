"""Laboratory takes as a dataset of their own.

Source layout: the outputs of ``python -m fusion benchmark-lab`` below
``options.run_root`` -- ``inputs_field`` (SAM 3D Body on the original frames of
the two field-style cameras, private layout), ``cycles`` (the private cycle
detector's records) and ``reference_gt`` (the 10-camera markerless reference
cut into those cycles). Skeleton, coordinate frames, cycle handling and
windowing are those of the private recordings (:mod:`fusion.data.gymnastics`);
the two views are paired by the row of the hardware-synchronised frame
mapping.

Unlike the private pseudo-reference, the reference here does not come from
the two input views, so it may be used as a training target.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from common.paths import PROJECT_ROOT

from .gymnastics import GymnasticsDataModule


def _resolve(path: Any) -> Path:
    path = Path(str(path))
    return path if path.is_absolute() else PROJECT_ROOT / path


class LabDataModule(GymnasticsDataModule):
    """The five standard laboratory takes (see module docstring)."""

    def __init__(self, config: Mapping[str, Any], *, trial_transform=None) -> None:
        from fusion.benchmarks.lab.predict import lab_reference_loader, lab_trial_loader

        options = dict(config.get("options") or {})
        root = _resolve(options.get("run_root", "local/runs/lab_validation"))
        cycles = _resolve(options.get("split_cycle_root", root / "cycles"))
        reference = _resolve(options.get("reference_root") or root / "reference_gt")
        self._independent_reference = not options.get("reference_root")
        super().__init__(config, trial_loader=lab_trial_loader(root / "inputs_field", cycles), reference_loader=lab_reference_loader(reference), trial_transform=trial_transform)

    @property
    def reference_allowed_in_training(self) -> bool:
        """The 10-camera reference is independent of the two input views; any other reference is for scoring only."""
        return self._independent_reference
