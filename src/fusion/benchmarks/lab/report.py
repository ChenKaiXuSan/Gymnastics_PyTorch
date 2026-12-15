"""Result tables of the laboratory validation, rendered from the stored JSON summaries.

The numbers of ``docs/research/lab_validation_results_*.md`` are pasted from
this output, never typed by hand.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from .cycles import record_path
from .takes import BY_SUBJECT, TAKES

SOURCES = (("face", "View A"), ("side", "View B"), ("rule", "Prior"), ("model", "Full model"))
METRICS = (("rom_deg", "ROM (deg)", 2), ("speed_p95_deg_s", "Speed P95 (deg/s)", 1), ("log_jerk", "Log jerk", 3))
MEASUREMENTS = (("native", "native (primary)"), ("decimate2", "every second frame"), ("savgol100ms", "100 ms Savitzky-Golay"))


def label(subject: str) -> str:
    take = BY_SUBJECT[str(subject)]
    return take.participant if take.standard else f"{take.participant} {take.take}"


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def _f(value: Any, digits: int = 2) -> str:
    return "n/a" if value is None or value != value else f"{value:.{digits}f}"


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def cycles_table(output: Path, field: dict) -> str:
    rows = []
    for take in TAKES:
        path = record_path(output / "cycles", take.subject_id)
        if not path.is_file():
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        lab = record["metadata"]["lab"]
        group = field["groups"].get("standard" if take.standard else "nonstandard")
        if group is None:
            continue
        eligible = group["eligible_cycles"].get(take.subject_id, 0)
        excluded = [f"cycle {e['cycle']} ({e['reason']})" for e in group["excluded_cycles_native"] if str(e["subject"]) == take.subject_id]
        lengths = [c["face_video_frames"]["end"] - c["face_video_frames"]["start"] for c in record["cycles"]]
        rows.append([take.subject_id, label(take.subject_id), lab["rows"], lab["detected_cycles"], len(lab["dropped_before_onset"]), len(record["cycles"]), f"{min(lengths)}-{max(lengths)}" if lengths else "n/a", eligible, "; ".join(excluded) or "none"])
    return _table(["Id", "Take", "Rows", "Detected", "Before onset", "Analysed", "Length (frames)", "Eligible (native)", "Excluded"], rows)


def sources_table(native: dict) -> str:
    rows = []
    for metric, name, digits in METRICS:
        for source, source_name in SOURCES:
            entry = native["sources"][source][metric]
            errors = entry["error_participants"]
            rows.append([name, source_name, _f(entry["error_mean_of_participants"], digits), f"{_f(min(errors.values()), digits)} to {_f(max(errors.values()), digits)}", _f(entry["bias_mean_of_participants"], digits), _f(entry["reference_mean_of_participants"], digits)])
    return _table(["Descriptor", "Source", "Abs. error (mean of participants)", "Participant range", "Bias (mean of participants)", "Reference (mean of participants)"], rows)


def participants_table(native: dict, key: str = "error") -> str:
    subjects = native["subjects"]
    rows = []
    for metric, name, digits in METRICS:
        for source, source_name in SOURCES:
            values = native["sources"][source][metric][f"{key}_participants"]
            rows.append([name, source_name, *[_f(values[s], digits) for s in subjects]])
    return _table(["Descriptor", "Source", *[label(s) for s in subjects]], rows)


NOISE_WORDING = "within the reference's noise"


def reported_wording(comparison: dict, floor: float | None) -> str:
    """The protocol's wording after its noise rule: a difference below the split-half difference is within the reference's noise."""
    if floor is not None and abs(comparison["other_minus_model_participant_mean"]) < floor:
        return NOISE_WORDING
    return comparison["wording"]


def comparisons_table(native: dict, floors: dict[str, dict[str, float]] | None = None, floor_variant: str | None = None) -> str:
    """Full model against each other source; ``floors`` maps a triangulation variant to the split-half difference per descriptor."""
    names = dict(SOURCES)
    digits = {m: d for m, _, d in METRICS}
    labels = {m: n for m, n, _ in METRICS}
    floors = floors or {}
    rows = []
    for comparison in native["comparisons"]:
        metric, d = comparison["metric"], digits[comparison["metric"]]
        mixed = comparison["mixed_model"]
        wald = mixed.get("ci95_wald_normal")
        row = [labels[metric], names[comparison["other"]], f"{comparison['model_better_participants']}/{comparison['participants']}", _f(comparison["other_minus_model_participant_mean"], d), f"{_f(mixed['estimate'], d)} [{_f(mixed['ci95'][0], d)}, {_f(mixed['ci95'][1], d)}]", "n/a" if wald is None else f"[{_f(wald[0], d)}, {_f(wald[1], d)}]", comparison["wording"]]
        for variant, floor in floors.items():
            value = floor.get(metric)
            row.append("n/a" if value is None else f"{'yes' if abs(comparison['other_minus_model_participant_mean']) < value else 'no'} ({_f(value, d)})")
        if floors:
            row.append(reported_wording(comparison, floors.get(floor_variant, {}).get(metric)))
        rows.append(row)
    header = ["Descriptor", "Compared with", "Participants with lower model error", "Other - model (participant mean)", "Mixed model estimate [95% CI, t]", "Wald interval (normal)", "Wording before the noise rule"]
    header += [f"Below the split-half difference, {variant} (value)" for variant in floors]
    return _table(header + ([f"Reported as (noise rule, {floor_variant} floor)"] if floors else []), rows)


def agreement_table(native: dict) -> str:
    rows = []
    for metric, name, digits in METRICS:
        for source, source_name in SOURCES:
            a = native["sources"][source][metric]["bland_altman"]
            rows.append([name, source_name, a["observations"], _f(a["bias"], digits), f"{_f(a['loa_low'], digits)} to {_f(a['loa_high'], digits)}", _f(a["within_sd"], digits), _f(a["between_sd"], digits)])
    return _table(["Descriptor", "Source", "Cycles", "Bias (all cycles)", "95% limits of agreement", "Within-participant SD", "Between-participant SD"], rows)


def fold_spread_table(native: dict) -> str:
    rows = []
    for metric, name, digits in METRICS:
        for source in ("rule", "model"):
            spread = native["sources"][source][metric]["error_fold_sd_participants"]
            rows.append([name, dict(SOURCES)[source], _f(max(spread.values()), digits + 1), _f(sum(spread.values()) / len(spread), digits + 1)])
    return _table(["Descriptor", "Source", "Largest between-fold SD of a participant's error", "Mean between-fold SD"], rows)


def procrustes_table(group: dict) -> str:
    rows = []
    subjects = sorted(next(iter(next(iter(group["procrustes_mm"].values())).values()))["participants"])
    for joint_set, name in (("comparison12", "12 comparison joints"), ("major20", "20 major joints")):
        for source, source_name in SOURCES:
            entry = group["procrustes_mm"][joint_set][source]
            rows.append([name, source_name, _f(entry["mean_of_participants"], 1), *[_f(entry["participants"][s], 1) for s in subjects], _f(entry["fold_sd"], 2)])
    return _table(["Joints", "Source", "PA-MPJPE (mm, mean of participants)", *[label(s) for s in subjects], "Between-fold SD"], rows)


def measurement_sensitivity_table(group: dict) -> str:
    rows = []
    for protocol, protocol_name in MEASUREMENTS:
        native = group["measurement"].get(protocol)
        if native is None:
            continue
        for metric, name, digits in METRICS:
            rows.append([protocol_name, name, native["cycles"], *[_f(native["sources"][source][metric]["error_mean_of_participants"], digits) for source, _ in SOURCES], _f(native["sources"]["model"][metric]["reference_mean_of_participants"], digits)])
    return _table(["Measurement", "Descriptor", "Cycles", *[name for _, name in SOURCES], "Reference (mean of participants)"], rows)


def variant_table(variants: dict[str, dict | None]) -> str:
    rows = []
    for variant, native in variants.items():
        if native is None:
            continue
        for metric, name, digits in METRICS:
            rows.append([variant, name, f"{native['cycles']} / {len(native['subjects'])}", *[_f(native["sources"][source][metric]["error_mean_of_participants"], digits) for source, _ in SOURCES], *[_f(native["sources"][source][metric]["bias_mean_of_participants"], digits) for source in ("face", "model")]])
    return _table(["Analysis", "Descriptor", "Cycles / takes", *[f"{name} error" for _, name in SOURCES], "View A bias", "Full model bias"], rows)


def bridge_tables(bridge: dict, field_native: dict) -> str:
    parts = []
    rows = [[label(s), e["frames_used"], _f(e["inlier_ratio"], 2), _f(e["holdout_reprojection_px"], 1), _f(e["estimated_view_angle_deg"], 1), _f(e["calibrated_view_angle_deg"], 1), _f(e["rotation_error_deg"], 1), _f(e["baseline_estimated_m"], 2), _f(e["baseline_calibrated_m"], 2), _f(e["translation_direction_error_deg"], 1)] for s, e in bridge["extrinsics"].items()]
    parts.append("Estimated relative pose of the two input cameras against the calibration:\n\n" + _table(["Take", "Frame pairs", "Inlier ratio", "Held-out reprojection (px)", "View angle, estimated (deg)", "View angle, calibrated (deg)", "Rotation error (deg)", "Baseline, estimated (m)", "Baseline, calibrated (m)", "Translation direction error (deg)"], rows))
    native = bridge["against_reference"]["standard"].get("native", {})
    rows = []
    for kind, name in (("estimated", "Same-source, estimated relative pose (private recipe)"), ("calibrated", "Same-source, calibrated relative pose")):
        if kind not in native:
            continue
        for metric, metric_name, digits in METRICS:
            entry = native[kind][metric]
            rows.append([name, metric_name, native[kind]["cycles"], _f(entry["abs_difference_mean_of_participants"], digits), _f(entry["signed_difference_mean_of_participants"], digits), _f(entry["value_mean"], digits), _f(entry["reference_mean"], digits)])
    parts.append("Descriptors of the same-source references against the 10-camera reference (five standard takes, native protocol):\n\n" + _table(["Reference", "Descriptor", "Cycles", "Abs. difference (mean of participants)", "Signed difference", "Its mean", "10-camera mean"], rows))
    rows = []
    scored = {"10-camera reference": field_native, "same-source, estimated": bridge["sources_scored_against"]["estimated"].get("standard"), "same-source, calibrated": bridge["sources_scored_against"]["calibrated"].get("standard")}
    for metric, metric_name, digits in METRICS:
        for name, native_block in scored.items():
            if native_block is None:
                continue
            errors = {source: native_block["sources"][source][metric]["error_mean_of_participants"] for source, _ in SOURCES}
            order = " < ".join(dict(SOURCES)[s] for s in sorted(errors, key=errors.get))
            gains = {source: errors[source] - errors["model"] for source in ("face", "side")}
            if name == "10-camera reference":
                independent = gains
                ratios = ["1 (definition)", "1 (definition)"]
            else:
                ratios = [_f(gains[source] / independent[source], 2) if abs(independent[source]) > 1e-9 else "n/a" for source in ("face", "side")]
            rows.append([metric_name, name, native_block["cycles"], *[_f(errors[source], digits) for source, _ in SOURCES], _f(gains["face"], digits), _f(gains["side"], digits), *ratios, order])
    parts.append("Errors of the four sources under each reference (mean of participants, native protocol). The gain is the single view's error minus the full model's; the ratio divides the gain under a same-source reference by the gain under the 10-camera reference (unstable when the latter is near zero):\n\n" + _table(["Descriptor", "Scored against", "Cycles", *[name for _, name in SOURCES], "Gain over view A", "Gain over view B", "Ratio, view A", "Ratio, view B", "Order (lowest error first)"], rows))
    return "\n".join(parts)


def sync_tables(estimation: dict | None, sensitivity: dict | None) -> str:
    parts = []
    if estimation:
        names = {"keypoint_dtw": "Keypoint DTW", "audio_xcorr": "Audio envelope cross-correlation", "chosen": "Chosen by the pipeline's rule"}
        rows = [[names[key], e["estimates"], _f(e["mean_signed_error_frames"], 2), _f(e["mean_abs_error_frames"], 2), _f(e["median_abs_error_frames"], 1), _f(e["max_abs_error_frames"], 0), _f(100 * e["within_1_frame"], 0), _f(100 * e["within_2_frames"], 0)] for key, e in estimation["estimators"].items()]
        parts.append("Offset estimation on known offsets (6 takes x 7 offsets; errors in frames at 59.94 fps):\n\n" + _table(["Estimator", "Estimates", "Mean signed error", "Mean abs. error", "Median abs. error", "Max abs. error", "Within 1 frame (%)", "Within 2 frames (%)"], rows))
        parts.append(f"Source chosen by the rule: {estimation['chosen_source_counts']}.\n")
        by_take: dict[str, list] = {}
        for row in estimation["rows"]:
            by_take.setdefault(row["subject"], []).append(row)
        rows = [[label(s), *[f"{r['keypoint_dtw_error']:+d} / {r['audio_xcorr_error']:+d} / {r['chosen_error']:+d}" if r["audio_xcorr_error"] is not None else f"{r['keypoint_dtw_error']:+d} / n/a / {r['chosen_error']:+d}" for r in sorted(rs, key=lambda r: r["true_offset"])], _f(sum(r["audio_confidence"] for r in rs) / len(rs), 2)] for s, rs in by_take.items()]
        offsets = sorted({r["true_offset"] for r in estimation["rows"]})
        parts.append("Per take: error of keypoint DTW / audio / chosen (frames) at each true offset:\n\n" + _table(["Take", *[f"{o:+d}" for o in offsets], "Mean audio confidence"], rows))
    if sensitivity and sensitivity.get("shifts"):
        rows = []
        for shift in sorted(sensitivity["shifts"], key=int):
            entry = sensitivity["shifts"][shift]
            rows.append([f"{int(shift):+d}", entry["cycles"], *[_f(entry["errors"][s]["rom_deg"], 2) for s in ("rule", "model")], *[_f(entry["errors"][s]["speed_p95_deg_s"], 1) for s in ("rule", "model")], *[_f(entry["errors"][s]["log_jerk"], 3) for s in ("rule", "model")], *[_f(entry["procrustes_mm"].get("comparison12", {}).get(s), 1) for s in ("rule", "model")]])
        parts.append("Sensitivity to a synchronisation error (side view shifted by the given number of frames; five standard takes, mean of participants):\n\n" + _table(["Shift (frames)", "Cycles", "ROM error, prior", "ROM error, model", "Speed error, prior", "Speed error, model", "Jerk error, prior", "Jerk error, model", "PA-MPJPE 12 joints, prior (mm)", "PA-MPJPE 12 joints, model (mm)"], rows))
    return "\n".join(parts)


def noise_tables(noise: dict) -> tuple[str, dict[str, dict[str, float]]]:
    """Analysis D for every triangulation variant; also the split-half difference per variant and descriptor."""
    parts, floors = [], {}
    titles = {"ungated": "Ungated (every detection with score >= 0.35)", "gated": "Gated (pairwise consensus, 20 px)"}
    for variant, block in noise["variants"].items():
        title = titles.get(variant, variant)
        rows = [[label(s), *[f"{_f(e[j]['all10_vs_packaged_median_mm'], 1)} / {_f(e[j]['half_a_vs_half_b_median_mm'], 1)}" for j in ("left-shoulder", "right-shoulder", "left-hip", "right-hip")]] for s, e in block["joint_positions"].items()]
        parts.append(f"{title}. Trunk joint positions, median distance in mm (all ten cameras re-triangulated against the packaged reference / half A against half B):\n\n" + _table(["Take", "Left shoulder", "Right shoulder", "Left hip", "Right hip"], rows))
        rows = []
        names = {"all10_vs_packaged": ("all10", "All ten cameras (per frame) against the packaged reference"), "half_a_vs_half_b": ("half_a", "Half A against half B")}
        for comparison, (source, name) in names.items():
            standard = block["comparisons"][comparison]["standard"]
            for protocol, protocol_name in MEASUREMENTS:
                if protocol not in standard or source not in standard[protocol]:
                    continue
                entry = standard[protocol][source]
                rows.append([name, protocol_name, entry["cycles"], *[f"{_f(entry[m]['abs_difference_mean_of_participants'], d)} ({_f(entry[m]['signed_difference_mean_of_participants'], d)})" for m, _, d in METRICS], *[f"{_f(entry[m]['value_mean'], d)} / {_f(entry[m]['reference_mean'], d)}" for m, _, d in METRICS]])
                if comparison == "half_a_vs_half_b" and protocol == "savgol100ms":
                    floors[variant] = {m: entry[m]["abs_difference_mean_of_participants"] for m, _, _ in METRICS}
        parts.append(f"{title}. Descriptor differences, mean of participants: absolute (signed); then the two participant-mean values being compared:\n\n" + _table(["Comparison", "Measurement", "Cycles", "ROM (deg)", "Speed P95 (deg/s)", "Log jerk", "ROM means", "Speed means", "Jerk means"], rows))
    return "\n".join(parts), floors


def geometry_table(geometry: dict) -> str:
    names = {"face_horizontal_from_frontal_deg": "View A: horizontal angle to the antero-posterior axis, folded to 0-90", "face_elevation_deg": "View A: elevation", "side_horizontal_from_frontal_deg": "View B: horizontal angle to the antero-posterior axis, folded to 0-90", "side_elevation_deg": "View B: elevation", "between_views_deg": "Angle between the two optical axes"}
    subjects = list(next(iter(geometry["quantities"].values()))["lab"])
    rows = []
    for key, name in names.items():
        entry = geometry["quantities"][key]
        private = entry["private"]
        rows.append([name, f"{_f(private['median'], 1)} [{_f(private['p05'], 1)}, {_f(private['p95'], 1)}]", f"{_f(private['min'], 1)} to {_f(private['max'], 1)}", *[_f(entry["lab"][s]["value"], 1) for s in subjects]])
    azimuth = geometry.get("lab_azimuth_deg", {})
    if azimuth:
        rows.append(["View A: unfolded azimuth (0 = seen from the front, 180 = from behind)", "see range", f"{_f(geometry['private_face_azimuth_deg']['min'], 1)} to {_f(geometry['private_face_azimuth_deg']['max'], 1)}", *[_f(azimuth[s]["face"], 1) for s in subjects]])
        rows.append(["View B: unfolded azimuth (sign = side of the body)", f"{geometry['private_side_camera_on_positive_x']} of {geometry['private_persons']} positive", "n/a", *[_f(azimuth[s]["side"], 1) for s in subjects]])
    return _table(["Quantity (deg, body frame)", f"Private, median [5th, 95th] (n = {geometry['private_persons']})", "Private range", *[label(s) for s in subjects]], rows)


def input_check_table(check: dict) -> str:
    rows = []
    for subject, views in check.items():
        for view, name in (("face", "View A"), ("side", "View B")):
            e = views[view]
            rows.append([label(subject), name, e["rows"], e["rows_without_input"], _f(e["median_px"], 1), _f(e["p95_px"], 1), _f(e["max_px"], 1), e["rows_over_100px"], f"{e['cycle_rows_over_100px']} / {e['cycle_rows']}", " / ".join(_f(e["arm_median_px_by_lag"][lag], 1) for lag in ("-2", "-1", "0", "1", "2")), e["best_lag"]])
    return "Distance in the upright input image between the projected 10-camera reference and the SAM3D 2D keypoints (median over the 12 comparison joints, per row):\n\n" + _table(["Take", "View", "Rows", "Rows without input", "Median (px)", "P95 (px)", "Max (px)", "Rows over 100 px", "Of which in analysed cycles", "Arm joints at lag -2 / -1 / 0 / +1 / +2 rows (px)", "Best lag"], rows)


def line_table(lines: dict) -> str:
    names = {"reference": "10-camera reference", "face": "View A", "side": "View B"}
    rows = []
    for subject, entry in [*lines["takes"].items(), ("standard takes, mean", lines.get("standard_mean") or {})]:
        for source, name in names.items():
            if source not in entry:
                continue
            e = entry[source]
            rows.append([label(subject) if subject in lines["takes"] else subject, name, *[_f(e[f"{line}_range_deg"], 1) for line in ("shoulders", "hips", "trunk")], *["n/a" if source == "reference" else _f(e[f"{line}_slope"], 2) for line in ("shoulders", "hips", "trunk")]])
    return "Exploratory, not part of the protocol. Azimuth of the shoulder line, the hip line and their difference about the participant's long axis; range = Q95 - Q05 per cycle, slope = regression of the view's azimuth on the reference's (1 = same amplitude):\n\n" + _table(["Take", "Source", "Shoulder range (deg)", "Hip range (deg)", "Shoulder - hip range (deg)", "Shoulder slope", "Hip slope", "Shoulder - hip slope"], rows)


def bias_structure_table(structure: dict) -> str:
    names = dict(SOURCES)
    labels = {"rom_deg": ("ROM (deg)", 2), "speed_p95_deg_s": ("Speed P95 (deg/s)", 1)}
    rows = []
    for metric, entry in structure["metrics"].items():
        name, digits = labels[metric]
        for source, e in entry.items():
            rows.append([name, names[source], f"{_f(e['bias_mean_of_participants'], digits)} [{_f(e['bias_ci95_t'][0], digits)}, {_f(e['bias_ci95_t'][1], digits)}]", _f(e["between_slope"], 2), _f(e["between_pearson"], 2), _f(e["between_spearman"], 2), _f(e["within_slope"], 2), _f(e["within_pearson"], 2)])
    return f"Post hoc, not part of the protocol; {len(structure['participants'])} participants, descriptive. Between participants: line of the participants' mean estimate on their mean reference (slope below 1 = differences between people are compressed). Within participants: cycle values after removing each participant's means.\n\n" + _table(["Descriptor", "Source", "Bias, mean of participants [95% CI, t]", "Between: slope", "Between: Pearson r", "Between: Spearman", "Within: slope", "Within: Pearson r"], rows)


def comparators_table(comparators: dict) -> str:
    """Per-frame pose error of every label-free row of the paper's main table (post hoc)."""
    standard = comparators["groups"]["standard"]
    other = comparators["groups"].get("nonstandard", {})
    subjects = sorted(s for s in next(iter(comparators["methods"].values()))["participants_mm"] if BY_SUBJECT[s].standard)
    rows = []
    for method in comparators["order"]:
        entry, group = comparators["methods"][method], standard[method]
        paired = group.get("minus_model_mm")
        difference = "reference row" if paired is None else f"{_f(paired['estimate'], 2)} [{_f(paired['ci95'][0], 2)}, {_f(paired['ci95'][1], 2)}]"
        count = "" if paired is None else f"{paired['participants_with_lower_model_error']}/{paired['participants']}"
        rows.append([entry["label"], _f(group["mean_of_participants_mm"], 1), _f(group["sd_of_participants_mm"], 1), *[_f(entry["participants_mm"][s], 1) for s in subjects], difference, count, entry["runs"], _f(max(entry["run_sd_mm"].values()), 2), _f(other[method]["mean_of_participants_mm"], 1) if method in other else "n/a"])
    text = _table(["Method", "PA-MPJPE (mm, mean of participants)", "SD of participants", *[label(s) for s in subjects], "Method minus full model (mm, 95 % t interval)", "Participants with lower model error", "Models", "Largest between-model SD", "P02 take01 (non-standard)"], rows)
    checks = comparators.get("checks", {})
    notes = ["Twelve comparison joints, 10-camera reference, field inputs. Methods with weights use the five private-fold models and are averaged over them; no method saw a laboratory recording or a 3D target."]
    if "primary_analysis_max_abs_difference_mm" in checks:
        notes.append(f"The two views, the prior and the full model differ from the primary analysis by at most {checks['primary_analysis_max_abs_difference_mm']:.3f} mm.")
    if "same_view_loop_max_abs_difference_mm" in checks:
        notes.append(f"The rows the same-view loop shares with this table differ by at most {checks['same_view_loop_max_abs_difference_mm']:.3f} mm per participant.")
    return text + "\n" + " ".join(notes) + "\n"


def comparators_reference_table(by_reference: dict[str, dict]) -> str:
    """The comparators' errors against each reference side by side (standard takes)."""
    first = next(iter(by_reference.values()))
    header = ["Method"]
    for summary in by_reference.values():
        header += [f"Against the {summary['reference_label']} (mm)", "Minus full model (mm)"]
    rows = []
    for method in first["order"]:
        row = [first["methods"][method]["label"]]
        for summary in by_reference.values():
            group = summary["groups"]["standard"].get(method)
            paired = (group or {}).get("minus_model_mm")
            row += ["n/a" if group is None else _f(group["mean_of_participants_mm"], 1), "" if paired is None else f"{_f(paired['estimate'], 1)} ({paired['participants_with_lower_model_error']}/{paired['participants']})"]
        rows.append(row)
    return _table(header, rows) + "\nThe same predictions and joint-frames scored against two references; in brackets the participants in which the full model has the lower error. The same-source reference is built from the two input views themselves, like the reference of the private recordings.\n"


def render(output: Path) -> str:
    """Every table as one Markdown document."""
    results = Path(output) / "results"
    field = _load(results / "field" / "summary.json")
    if field is None:
        raise FileNotFoundError("run `benchmark-lab evaluate --name field` first")
    standard = field["groups"]["standard"]
    native = standard["measurement"]["native"]
    noise = _load(results / "gt_noise" / "summary.json")
    noise_text, floors = noise_tables(noise) if noise else ("", {})
    floor_variant = noise.get("floor_variant") if noise else None
    sections = [
        ("Cycles", cycles_table(Path(output), field)),
        ("A. Descriptor errors, five standard takes, field inputs, native protocol", sources_table(native)),
        ("A. Absolute error per participant", participants_table(native, "error")),
        ("A. Bias per participant", participants_table(native, "bias")),
        ("A. Full model against each other source", comparisons_table(native, floors or None, floor_variant)),
        ("A. Agreement with the reference (repeated-measures Bland-Altman)", agreement_table(native)),
        ("A. Between-fold spread", fold_spread_table(native)),
        ("A. Per-frame Procrustes error", procrustes_table(standard)),
        ("Sensitivity: measurement protocol", measurement_sensitivity_table(standard)),
    ]
    packaged = _load(results / "packaged" / "summary.json")
    variants = {"Field inputs, standard takes (primary)": native}
    if packaged:
        variants["Packaged SAM3D inputs, standard takes"] = packaged["groups"].get("standard", {}).get("measurement", {}).get("native")
    if "nonstandard" in field["groups"]:
        variants["Field inputs, P02 take01 (non-standard)"] = field["groups"]["nonstandard"]["measurement"].get("native")
    length = _load(results / "field_length_sensitivity" / "summary.json")
    if length and length.get("native"):
        dropped = ", ".join(f"{label(str(d['subject']))} cycle {d['cycle']} ({d['frames']} frames)" for d in length["dropped"])
        variants[f"Post hoc: field inputs without cycles longer than {length['ratio']} x the take's median ({dropped})"] = length["native"]
    sections.append(("Sensitivity: input variant and non-standard take", variant_table(variants)))
    check = _load(results / "input_check" / "summary.json")
    if check:
        sections.insert(1, ("Input check", input_check_table(check)))
    bridge = _load(results / "bridge" / "summary.json")
    if bridge:
        sections.append(("B. Same-source reference", bridge_tables(bridge, native)))
    estimation, sensitivity = _load(results / "sync_estimation" / "summary.json"), _load(results / "sync_sensitivity" / "summary.json")
    if estimation or sensitivity:
        sections.append(("C. Synchronisation", sync_tables(estimation, sensitivity)))
    if noise:
        sections.append(("D. Dependence of the reference's descriptors on the cameras used", noise_text))
    geometry = _load(results / "geometry" / "summary.json")
    if geometry:
        sections.append(("Camera geometry", geometry_table(geometry)))
    comparators = _load(results / "comparators" / "summary.json")
    if comparators:
        sections.append(("Post hoc: per-frame pose error of the label-free comparators", comparators_table(comparators)))
        same_source = _load(results / "comparators" / "summary_same_source_estimated.json")
        if same_source:
            sections.append(("Post hoc: the comparators against the two references", comparators_reference_table({"gt": {"reference_label": "10-camera reference", **comparators}, "same_source_estimated": same_source})))
    structure = _load(results / "field_bias_structure" / "summary.json")
    if structure:
        sections.append(("Post hoc: structure of the errors across and within participants", bias_structure_table(structure)))
    lines = _load(results / "exploratory_line_decomposition" / "summary.json")
    if lines:
        sections.append(("Exploratory: shoulder line and hip line", line_table(lines)))
    return "\n".join(f"### {title}\n\n{body}" for title, body in sections)
