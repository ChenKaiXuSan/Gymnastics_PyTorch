"""Validate the complete same-view matrix, then export paired statistics and TeX."""
from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

from common.paths import PROJECT_ROOT, RUN_ROOT
from ..external.published.evaluate import FOLD_DIRS
from ..external.published.stats import paired, holm
from .same_view import CONTRASTS, DATASETS, LEVELS, METHODS, MANIFEST, checkpoints, digest


def training_record(path):
    """Verify completion and the prespecified checkpoint rule from the training logs."""
    run = path.parent.parent
    with (run / "logs/version_0/metrics.csv").open() as stream:
        val = {int(row["epoch"]): float(row["val/total"]) for row in csv.DictReader(stream) if row["val/total"]}
    if set(val) != set(range(50)) or not all(map(math.isfinite, val.values())):
        raise ValueError(f"expected 50 finite validation losses in {run}")
    best = min(val, key=val.get)
    selected = 49 if path.name == "final.ckpt" else int(path.name.split("-")[0][5:])
    if path.name != "final.ckpt" and val[selected] != val[best]:
        raise ValueError(f"{path} is not the loss minimum")
    return {"selected_epoch": selected + 1, "minimum_epoch": best + 1, "validation_loss": val[selected]}


def original(dataset, level):
    """Earlier, separately executed rows available for replication."""
    root = RUN_ROOT / "external_published"
    run = json.loads(MANIFEST.read_text())["datasets"][dataset]["run"]
    files = {"AB": root / "corruption" / run / f"level_{level}_model.json"}
    if level == "0":
        files["AB"] = root / "model" / run / "summary_model_12joints.json"
        base = run.replace("_equal_reliability", "").replace("_v1_2_", "_v1_1_")
        for method, key in [("A", "face"), ("B", "side"), ("Prior", "rule")]:
            files[method] = root / "internal" / base / f"summary_{key}_12joints.json"
    if dataset == "freeman" and level == "0.5" and not files["AB"].exists():
        return {}
    return {key: json.loads(path.read_text())["folds"] for key, path in files.items()}


def read_fold(root, dataset, fold, kind):
    file = root / dataset / f"{fold.stem}_{kind}.json"
    data = json.loads(file.read_text())
    if (data["dataset"], data["fold"], data["kind"], data["fold_sha256"]) != (
            dataset, fold.stem, kind, digest(fold)):
        raise ValueError(f"mismatched fold metadata in {file}")
    if set(data["levels"]) != set(LEVELS):
        raise ValueError(f"missing corruption level in {file}")
    for key, ckpt in checkpoints(dataset, fold, kind).items():
        record = data["checkpoints"][key]
        if PROJECT_ROOT / record["file"] != ckpt or record["sha256"] != digest(ckpt):
            raise ValueError(f"checkpoint mismatch in {file}")
        if kind == "trained":
            record.update(training_record(ckpt))
    return data


def combine(frozen, trained, level):
    a, b = frozen["levels"][level], trained["levels"][level]
    if (a["input_sha256"] != b["input_sha256"] or a["reference_entries"] != b["reference_entries"]
            or frozen["test_subjects"] != trained["test_subjects"]):
        raise ValueError("inputs, references or timing differ between jobs")
    result = {mode: {**a[mode], **b[mode]} for mode in ("available", "matched")}
    for mode, methods in result.items():
        if set(methods) != set(METHODS):
            raise ValueError("incomplete controls")
        for row in methods.values():
            if (set(row["per_subject_mm"]) != set(frozen["test_subjects"])
                    or set(row["entries"]) != set(row["per_subject_mm"])
                    or min(row["entries"].values()) < 1
                    or not all(map(math.isfinite, [row["fold_mm"], *row["per_subject_mm"].values()]))
                    or row["windows"] != a["available"]["AB"]["windows"]):
                raise ValueError(f"invalid subjects, scores or windows in {mode}")
            if mode == "matched" and row["entries"] != methods["AB"]["entries"]:
                raise ValueError("unequal matched coverage")
    return result


def analyse(dataset, root):
    pairs, participants, audit = [], set(), []
    released = {level: original(dataset, level) for level in LEVELS}
    for i in range(5):
        fold = Path(FOLD_DIRS[dataset]) / f"fold_{i + 1:02d}.json"
        frozen, trained = (read_fold(root, dataset, fold, k) for k in ("frozen", "trained"))
        subjects = set(frozen["test_subjects"])
        if subjects & participants or subjects != set(released["0"]["AB"][i]["test_subjects"]):
            raise ValueError(f"test subject leakage or split change in {fold}")
        participants.update(subjects)
        levels = {}
        for level in LEVELS:
            rows = combine(frozen, trained, level)
            for key, baseline in released[level].items():
                old, new = baseline[i], rows["available"][key]
                delta = new["fold_mm"] - 1000 * old["pa_mpjpe"]
                if abs(delta) > 0.005 or new["windows"] != old["test_windows"] or old["fold"] != fold.stem:
                    raise ValueError(f"replication failed for {dataset} {fold} {level} {key}: {delta} mm")
                audit.append(dict(dataset=dataset, fold=fold.stem, level=level, method=key,
                                  windows=new["windows"], difference_mm=delta))
            levels[level] = rows
        pairs.append((levels, frozen, trained))
    if len(participants) != DATASETS[dataset]:
        raise ValueError(f"unexpected cohort size in {dataset}")
    summaries, tests = [], []
    for level in LEVELS:
        n_ref = sum(frozen["levels"][level]["reference_entries"] for _, frozen, _ in pairs)
        scores = {}
        for mode in ("available", "matched"):
            for method in METHODS:
                rows = [values[level][mode][method] for values, _, _ in pairs]
                values = [x["fold_mm"] for x in rows]
                entries = sum(sum(x["entries"].values()) for x in rows)
                summaries.append(dict(dataset=dataset, level=level, support=mode, method=method,
                                      subjects=len(participants), windows=sum(x["windows"] for x in rows),
                                      joint_frames=entries, reference_joint_frames=n_ref, coverage=entries / n_ref,
                                      mean_mm=statistics.fmean(values), sd_mm=statistics.pstdev(values),
                                      **{f"fold_{i+1:02d}": v for i, v in enumerate(values)}))
                if mode == "matched":
                    scores[method] = {k: v for x in rows for k, v in x["per_subject_mm"].items()}
        tests.extend(compare(scores, dataset, level))
    for row, p in zip(tests, holm([r["p_raw"] for r in tests])):
        row["p_holm"] = p
    selections = [dict(dataset=dataset, fold=job["fold"], method=name, **ckpt)
                  for _, _, job in pairs for name, ckpt in job["checkpoints"].items()]
    return summaries, tests, audit, selections


def compare(scores, dataset, level):
    tests = []
    for first, second in CONTRASTS:
        if scores[first].keys() != scores[second].keys():
            raise ValueError("different paired subjects")
        result = paired(scores[second], scores[first], bootstrap=10000, seed=0)
        p = result["wilcoxon_p"]
        if scores[first] == scores[second]:
            p = 1.
        if not math.isfinite(p):
            raise ValueError("invalid signed-rank result")
        tests.append(dict(dataset=dataset, level=level, first=first, second=second,
                          subjects=result["subjects"], second_better=result["a_better_subjects"],
                          difference_mm=result["diff_mean_mm"], low_mm=result["diff_ci95_mm"][0],
                          high_mm=result["diff_ci95_mm"][1], p_raw=p))
    return tests


def report(root):
    results = [analyse(data, root) for data in DATASETS]
    summaries, tests, audit, selections = [[row for group in groups for row in group] for groups in zip(*results)]
    for name, rows in (("scores", summaries), ("paired", tests), ("replication", audit), ("training", selections)):
        with (root / (name + ".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    from .same_view_tables import render
    for language in ("en", "zh"):
        render(summaries, tests, root / language, language)
    print(f"{len(selections)} trained models, {len(summaries)} score rows, {len(tests)} paired tests")
    print(f"Replicated {len(audit)} old fold scores, max absolute delta {max(abs(r['difference_mm']) for r in audit):.6g} mm")
