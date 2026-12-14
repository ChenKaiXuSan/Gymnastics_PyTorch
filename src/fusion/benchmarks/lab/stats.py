"""Statistics of the laboratory validation (protocol section 4).

Five participants cannot support subject-level tests, so everything here is
descriptive: participant-level errors, the count of participants in which the
full model has the lower error, a random-intercept model of the per-cycle
paired difference, and repeated-measures Bland-Altman limits of agreement
(Bland and Altman 2007, the case of a varying true value).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np

METRICS = ("rom_deg", "speed_p95_deg_s", "log_jerk")
SOURCES = ("face", "side", "rule", "model")
OTHERS = ("face", "side", "rule")
KEYS = ["protocol", "subject", "cycle", "variant"]


def fold_average(table):
    """Average each cycle's value, bias and error over the fold models.

    Errors are averaged after taking the absolute value per fold model (each
    fold model is one realisation of the method; poses are not ensembled).
    Cycles that are not eligible under every fold model are dropped.
    """
    folds = table["fold"].nunique()
    columns = [c for c in table.columns if c.split("_")[-1] in ("error", "bias", "reference") or c in METRICS]
    grouped = table.groupby(KEYS, as_index=False)
    averaged = grouped[columns].mean()
    counts = grouped["fold"].nunique().rename(columns={"fold": "folds"})
    averaged = averaged.merge(counts, on=KEYS)
    return averaged[averaged["folds"] == folds].drop(columns="folds").reset_index(drop=True)


def participant_table(table):
    """Per fold, participant and source: mean error and bias over cycles; then mean and SD over folds."""
    columns = [f"{m}_{s}" for m in METRICS for s in ("error", "bias")]
    per_fold = table.groupby(["protocol", "fold", "subject", "variant"], as_index=False)[columns].mean()
    cycles = table.groupby(["protocol", "fold", "subject", "variant"], as_index=False)["cycle"].nunique().rename(columns={"cycle": "cycles"})
    per_fold = per_fold.merge(cycles, on=["protocol", "fold", "subject", "variant"])
    grouped = per_fold.groupby(["protocol", "subject", "variant"], as_index=False)
    mean = grouped[columns + ["cycles"]].mean()
    spread = grouped[columns].std(ddof=1).rename(columns={c: f"{c}_fold_sd" for c in columns})
    return mean.merge(spread, on=["protocol", "subject", "variant"])


def mixed_difference(values: np.ndarray, groups: np.ndarray) -> dict[str, Any]:
    """Random-intercept estimate of a mean paired difference with a 95 % CI.

    The interval is the mixed model's estimate +- t(participants - 1) times its
    standard error. The model's own Wald interval uses the normal
    distribution, which is too narrow with five participants (it is kept as
    ``ci95_wald_normal``). Falls back to the participant-mean t interval when
    the mixed model does not converge (boundary variance with five groups is
    common).
    """
    import pandas as pd
    import statsmodels.formula.api as smf
    from scipy import stats

    frame = pd.DataFrame({"d": np.asarray(values, dtype=float), "g": np.asarray(groups).astype(str)})
    means = frame.groupby("g")["d"].mean().to_numpy()
    fallback = {"method": "participant-mean t interval", "estimate": float(means.mean())}
    if len(means) > 1:
        half = float(stats.t.ppf(0.975, len(means) - 1) * means.std(ddof=1) / np.sqrt(len(means)))
        fallback["ci95"] = [fallback["estimate"] - half, fallback["estimate"] + half]
    else:
        fallback["ci95"] = [float("nan"), float("nan")]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.mixedlm("d ~ 1", frame, groups=frame["g"]).fit(reml=True)
        estimate, error = float(fit.params["Intercept"]), float(fit.bse["Intercept"])
        wald = [float(v) for v in fit.conf_int().loc["Intercept"]]
        if not all(np.isfinite([estimate, error, *wald])) or len(means) < 2:
            raise ValueError("non-finite mixed-model estimate")
        half = float(stats.t.ppf(0.975, len(means) - 1) * error)
        return {"method": "random-intercept mixed model (REML), t interval with participants - 1 degrees of freedom", "estimate": estimate, "standard_error": error, "ci95": [estimate - half, estimate + half], "ci95_wald_normal": wald, "between_sd": float(np.sqrt(max(float(fit.cov_re.iloc[0, 0]), 0.0))), "within_sd": float(np.sqrt(fit.scale)), "participant_mean_t_interval": fallback["ci95"]}
    except Exception as exc:  # noqa: BLE001 - any fitting failure falls back to the simple interval
        return {**fallback, "mixed_model_error": str(exc)}


def bland_altman_repeated(differences: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    """Bias and 95 % limits of agreement with several observations per participant.

    One-way ANOVA of the differences by participant: the total SD combines the
    within-participant mean square and the between-participant component.
    """
    d = np.asarray(differences, dtype=float)
    g = np.asarray(groups).astype(str)
    labels = sorted(set(g))
    sizes = np.array([np.sum(g == label) for label in labels], dtype=float)
    means = np.array([d[g == label].mean() for label in labels])
    total, k = sizes.sum(), len(labels)
    within = float(sum(((d[g == label] - d[g == label].mean()) ** 2).sum() for label in labels) / max(total - k, 1))
    result = {"bias": float(d.mean()), "observations": int(total), "participants": int(k), "within_sd": float(np.sqrt(within))}
    if k > 1:
        between_ms = float((sizes * (means - d.mean()) ** 2).sum() / (k - 1))
        divisor = (total**2 - (sizes**2).sum()) / ((k - 1) * total)
        between = max((between_ms - within) / divisor, 0.0)
    else:
        between = 0.0
    sd = float(np.sqrt(between + within))
    result.update(between_sd=float(np.sqrt(between)), total_sd=sd, loa_low=float(d.mean() - 1.96 * sd), loa_high=float(d.mean() + 1.96 * sd))
    return result


def outcome_wording(better: int, participants: int, estimate: float, ci95: Sequence[float]) -> str:
    """The wording fixed in the protocol for one descriptor and one comparison source.

    "The interval excludes zero" is read as excluding zero in the model's
    favour; an interval that excludes zero against the model is reported as
    such instead of counting towards "mixed" (protocol deviations log, 1).
    """
    if participants < 5:
        return "not assessed (the rule is defined for five participants)"
    majority = better >= 4
    excludes_zero_in_favour = ci95[0] > 0
    if majority and excludes_zero_in_favour:
        return "lower error than this source in this sample"
    if majority or excludes_zero_in_favour:
        return "mixed"
    if ci95[1] < 0:
        return "no lower error was observed (the model's error was higher; interval excludes zero)"
    return "no lower error was observed"


def summarize(table, *, subjects: Sequence[str], protocol: str = "native") -> dict[str, Any]:
    """Every protocol-section-4 statistic for one set of takes and one measurement protocol."""
    subset = table[(table["protocol"] == protocol) & (table["subject"].isin(list(subjects)))]
    if subset.empty:
        raise ValueError(f"no rows for protocol {protocol} and subjects {list(subjects)}")
    averaged = fold_average(subset)
    # Participant-level errors use the same cycles as the fold averages: those eligible under every fold model.
    complete = averaged[["subject", "cycle"]].drop_duplicates()
    subset = subset.merge(complete, on=["subject", "cycle"])
    participants = participant_table(subset)
    result: dict[str, Any] = {"protocol": protocol, "subjects": sorted(averaged["subject"].unique().tolist()), "cycles": int(averaged[averaged["variant"] == "model"].shape[0]), "cycles_per_subject": {s: int(n) for s, n in averaged[averaged["variant"] == "model"].groupby("subject")["cycle"].nunique().items()}, "sources": {}, "comparisons": []}
    for source in [s for s in averaged["variant"].unique() if s in SOURCES] + [s for s in sorted(averaged["variant"].unique()) if s not in SOURCES]:
        entry: dict[str, Any] = {}
        person = participants[participants["variant"] == source]
        cycles = averaged[averaged["variant"] == source]
        for metric in METRICS:
            entry[metric] = {
                "error_mean_of_participants": float(person[f"{metric}_error"].mean()),
                "error_participants": {s: float(v) for s, v in zip(person["subject"], person[f"{metric}_error"])},
                "error_fold_sd_participants": {s: float(v) for s, v in zip(person["subject"], person[f"{metric}_error_fold_sd"])},
                "bias_mean_of_participants": float(person[f"{metric}_bias"].mean()),
                "bias_participants": {s: float(v) for s, v in zip(person["subject"], person[f"{metric}_bias"])},
                "reference_mean_of_participants": float(cycles.groupby("subject")[f"{metric}_reference"].mean().mean()),
                "reference_mean_all_cycles": float(cycles[f"{metric}_reference"].mean()),
                "bland_altman": bland_altman_repeated(cycles[f"{metric}_bias"].to_numpy(), cycles["subject"].to_numpy()),
            }
        result["sources"][source] = entry
    wide = averaged.pivot_table(index=["subject", "cycle"], columns="variant", values=[f"{m}_error" for m in METRICS])
    person_wide = participants.pivot(index="subject", columns="variant", values=[f"{m}_error" for m in METRICS])
    for metric in METRICS:
        for other in OTHERS:
            if other not in wide[f"{metric}_error"].columns:
                continue
            paired = (wide[f"{metric}_error"][other] - wide[f"{metric}_error"]["model"]).dropna()
            person_difference = (person_wide[f"{metric}_error"][other] - person_wide[f"{metric}_error"]["model"]).dropna()
            mixed = mixed_difference(paired.to_numpy(), paired.index.get_level_values("subject").to_numpy())
            better = int((person_difference > 0).sum())
            result["comparisons"].append({
                "metric": metric, "other": other, "cycles": int(len(paired)),
                "participants": int(len(person_difference)), "model_better_participants": better,
                "other_minus_model_participant_mean": float(person_difference.mean()),
                "other_minus_model_by_participant": {s: float(v) for s, v in person_difference.items()},
                "mixed_model": mixed,
                "wording": outcome_wording(better, int(len(person_difference)), mixed["estimate"], mixed["ci95"]),
            })
    return result


def write_tables(rows: list[dict], exclusions: list[dict], procrustes: list[dict], output: Path, *, groups: dict[str, Sequence[str]]) -> dict[str, Any]:
    """Write ``cycles.csv``, ``exclusions.csv``, ``procrustes.csv`` and ``summary.json`` for named take groups."""
    import pandas as pd

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table["subject"] = table["subject"].astype(str)
    table.to_csv(output / "cycles.csv", index=False)
    pd.DataFrame(exclusions).to_csv(output / "exclusions.csv", index=False)
    pa = pd.DataFrame(procrustes)
    pa.to_csv(output / "procrustes.csv", index=False)
    summary: dict[str, Any] = {"groups": {}}
    for name, subjects in groups.items():
        present = [s for s in subjects if s in set(table["subject"])]
        if not present:
            continue
        group: dict[str, Any] = {"measurement": {}}
        for protocol in ("native", "decimate2", "savgol100ms"):
            if ((table["protocol"] == protocol) & table["subject"].isin(present)).any():
                group["measurement"][protocol] = summarize(table, subjects=present, protocol=protocol)
        native = table[(table["protocol"] == "native") & table["subject"].isin(present)]
        physical = fold_average(native)
        physical = physical[physical["variant"] == "model"].groupby("subject")["cycle"].nunique()
        dropped = pd.DataFrame(exclusions)
        if not dropped.empty:
            dropped = dropped[(dropped["protocol"] == "native") & dropped["subject"].astype(str).isin(present)].drop_duplicates(["subject", "cycle"])
        group["eligible_cycles"] = {s: int(n) for s, n in physical.items()}
        group["excluded_cycles_native"] = [] if dropped.empty else dropped[["subject", "cycle", "frames", "valid_frames", "reason"]].to_dict("records")
        if not pa.empty:
            pa["subject"] = pa["subject"].astype(str)
            selected = pa[pa["subject"].isin(present)]
            per_subject = selected.groupby(["joint_set", "variant", "subject"], as_index=False)["pa_mpjpe_mm"].mean()
            fold_sd = selected.groupby(["joint_set", "variant", "fold"], as_index=False)["pa_mpjpe_mm"].mean().groupby(["joint_set", "variant"])["pa_mpjpe_mm"].std(ddof=1)
            group["procrustes_mm"] = {
                joint_set: {
                    variant: {"mean_of_participants": float(block["pa_mpjpe_mm"].mean()), "participants": {s: float(v) for s, v in zip(block["subject"], block["pa_mpjpe_mm"])}, "fold_sd": float(fold_sd.get((joint_set, variant), float("nan")))}
                    for variant, block in by_set.groupby("variant")
                }
                for joint_set, by_set in per_subject.groupby("joint_set")
            }
        summary["groups"][name] = group
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=True) + "\n", encoding="utf-8")
    return summary
