"""Optional inputs needed by Unity integration tests only."""

from pathlib import Path

import pytest

from common.paths import UNITY_BENCHMARK_ROOT


def _require(path: Path) -> None:
    if not path.is_file():
        pytest.skip(f"Missing local Unity test input: {path}")


@pytest.fixture(scope="session")
def unity_dataset():
    _require(UNITY_BENCHMARK_ROOT / "skeleton.json")


@pytest.fixture(scope="session")
def unity_predictions(unity_dataset):
    for camera in ("cam0", "cam1"):
        _require(Path("local/runs/unity_benchmark/sam3d") / camera / "00000000.npz")


@pytest.fixture(scope="session")
def unity_a4():
    _require(Path("local/runs/fuse_rotation_aware/runs/all137_a4_e100_seed0/checkpoints/best.pt"))


@pytest.fixture(scope="session")
def unity_a6():
    _require(Path("local/runs/fuse_rotation_aware/runs/all137_a6_e100_seed0/checkpoints/best.pt"))
