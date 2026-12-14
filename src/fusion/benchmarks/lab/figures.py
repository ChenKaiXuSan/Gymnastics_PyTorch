"""Figures of the laboratory validation (participant-level errors and agreement).

Every participant is drawn individually: five participants are a description,
not a sample to summarise by a bar.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

SOURCES = (("face", "View A"), ("side", "View B"), ("rule", "Prior"), ("model", "Full model"))
METRICS = (("rom_deg", "ROM (deg)"), ("speed_p95_deg_s", "Speed P95 (deg/s)"), ("log_jerk", "Log dimensionless jerk"))
INK, MUTED, GRID, DATA = "#191919", "#666666", "#e4e4e4", "#257de0"
MARKERS = ("o", "s", "^", "D", "v", "P")


def _style(axis) -> None:
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID)
    axis.tick_params(colors=MUTED, length=0, labelsize=8)
    axis.grid(axis="y", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)


def descriptor_errors(summary_path: Path, output: Path, *, group: str = "standard", protocol: str = "native") -> Path:
    """Participant-level absolute error (top) and signed bias (bottom) of the four sources."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    native = json.loads(Path(summary_path).read_text(encoding="utf-8"))["groups"][group]["measurement"][protocol]
    subjects = native["subjects"]
    figure, axes = plt.subplots(2, 3, figsize=(10.5, 6.2), sharex=True)
    positions = np.arange(len(SOURCES))
    for column, (metric, label) in enumerate(METRICS):
        for row, (key, title) in enumerate((("error", "absolute error"), ("bias", "bias, source minus reference"))):
            axis = axes[row, column]
            _style(axis)
            values = np.array([[native["sources"][source][metric][f"{key}_participants"][subject] for source, _ in SOURCES] for subject in subjects])
            for line in values:
                axis.plot(positions, line, color="#b9b9b9", linewidth=0.9, zorder=1)
                axis.scatter(positions, line, s=30, color=DATA, edgecolor="white", linewidth=0.8, zorder=2)
            means = values.mean(axis=0)
            axis.hlines(means, positions - 0.24, positions + 0.24, color=INK, linewidth=2.0, zorder=3)
            for x, mean in zip(positions, means):
                axis.annotate(f"{mean:.2f}" if abs(mean) < 10 else f"{mean:.1f}", (x + 0.27, mean), fontsize=8, color=INK, va="center")
            if key == "bias":
                axis.axhline(0.0, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
            axis.set_xlim(-0.5, len(SOURCES) - 0.2)
            axis.set_xticks(positions, [name for _, name in SOURCES])
            axis.set_title(f"{label}\n{title}", fontsize=8.5, color=INK, loc="left")
    figure.suptitle(f"Trunk descriptors against the 10-camera reference ({len(subjects)} participants; dots = participants, bar = their mean)", fontsize=10, color=INK, x=0.01, ha="left")
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200)
    plt.close(figure)
    return output


def bland_altman_rom(cycles_path: Path, output: Path, subjects: Sequence[str], *, metric: str = "rom_deg", protocol: str = "native") -> Path:
    """Per-cycle agreement of each source with the reference (fold-averaged), with repeated-measures limits."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    from .stats import bland_altman_repeated, fold_average

    table = pd.read_csv(cycles_path, dtype={"subject": str})
    table = fold_average(table[(table["protocol"] == protocol) & table["subject"].isin(list(subjects))])
    figure, axes = plt.subplots(1, 4, figsize=(11.5, 3.9), sharey=True)
    for axis, (source, name) in zip(axes, SOURCES):
        _style(axis)
        block = table[table["variant"] == source]
        for marker, subject in zip(MARKERS, sorted(block["subject"].unique())):
            person = block[block["subject"] == subject]
            axis.scatter((person[metric] + person[f"{metric}_reference"]) / 2, person[f"{metric}_bias"], s=22, marker=marker, color=DATA, edgecolor="white", linewidth=0.6, alpha=0.9, label=f"P{int(subject) % 100:02d}")
        agreement = bland_altman_repeated(block[f"{metric}_bias"].to_numpy(), block["subject"].to_numpy())
        axis.axhline(agreement["bias"], color=INK, linewidth=1.4)
        for limit in (agreement["loa_low"], agreement["loa_high"]):
            axis.axhline(limit, color=INK, linewidth=0.9, linestyle=(0, (4, 3)))
        axis.axhline(0.0, color=MUTED, linewidth=0.7, linestyle=(0, (1, 3)))
        axis.set_title(f"{name}: bias {agreement['bias']:.1f}, LoA {agreement['loa_low']:.1f} to {agreement['loa_high']:.1f}", fontsize=8.5, color=INK, loc="left")
        axis.set_xlabel("Mean of source and reference (deg)", fontsize=8, color=MUTED)
    axes[0].set_ylabel("Source - reference (deg)", fontsize=8, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, fontsize=8, loc="lower center", ncol=len(labels), handletextpad=0.2, columnspacing=1.6, title="Participant (marker shape)", title_fontsize=8)
    figure.suptitle("Trunk ROM per cycle against the 10-camera reference (solid = bias, dashed = 95% limits of agreement)", fontsize=10, color=INK, x=0.01, ha="left")
    figure.tight_layout(rect=(0, 0.11, 1, 0.93))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200)
    plt.close(figure)
    return output
