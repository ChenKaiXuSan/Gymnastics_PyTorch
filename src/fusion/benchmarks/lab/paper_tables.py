"""LaTeX tables of the laboratory validation for the manuscript and the Supplementary Information.

``python -m fusion benchmark-lab paper-tables --paper <paper directory>`` reads

- the per-frame pose errors of every method under leave-one-participant-out
  training (``<transfer root>/results/loso/summary.json``),
- the descriptor analyses with the laboratory models (``--output``, default
  ``local/runs/lab_validation_loso``), and
- the analysis with the private-fold weights (``--transfer``, default
  ``local/runs/lab_validation``), which also holds every analysis that uses
  no model,

and writes ``tables/lab_*.tex`` in English and in Chinese. Two files extend
tables that other scripts generate: ``same_view_main_lab.tex`` appends the
laboratory column to the same-view rows of the main table, and
``native_measurement_main_lab.tex`` appends the laboratory block to the
descriptor validation table. Rerun this command whenever either source table
is regenerated. Every number is taken from the result files; nothing is typed
by hand. The key numbers quoted in the text are printed and stored in
``lab_numbers.json`` next to the English tables.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from common.paths import PROJECT_ROOT

from . import report
from .ablation import validate_summary
from .takes import TAKES

#: Phrases of the tables in Chinese (method, dataset and statistic names stay in English).
ZH = {
    "Method": "方法", "3D targets": "3D 目标", "yes": "是", "no": "否", "Mean": "均值", "Take": "录像", "View": "视角",
    "Single view A": "单视角 A", "Single view B": "单视角 B", "Ours (A+A, frozen)": "本文模型（A+A，冻结）", "Ours (B+B, frozen)": "本文模型（B+B，冻结）",
    "Ours (A+A, retrained)": "本文模型（A+A，重训）", "Ours (B+B, retrained)": "本文模型（B+B，重训）", "Body-frame average": "身体坐标系平均",
    "Kalman-RTS fusion": "Kalman--RTS 融合", "Kalman--RTS fusion": "Kalman--RTS 融合", "Jitter-weighted fusion": "抖动加权融合", "MetaPose (stage 1)": "MetaPose（阶段 1）",
    "Optical-axis prior alone": "仅光轴先验", "Ours (A+B)": "本文模型（A+B）", "Ours (A+B), 600 epochs": "本文模型（A+B），600 轮", "Ours, reference-supervised": "本文模型，参考监督",
    "Ours minus method [95% CI]": "本文模型减该方法 [95% CI]", "Ours lower": "本文模型更低", "Private-fold weights": "私有折权重", "Two-view reference": "双视角参考",
    "Descriptor": "描述指标", "Source": "姿态来源", "Pose source": "姿态来源", "View A": "视角 A", "View B": "视角 B", "Prior alone": "仅先验", "Full model": "完整模型",
    "Full model, private-fold weights": "完整模型，私有折权重", "ROM (deg)": "ROM ($^\\circ$)", "Speed P95 (deg/s)": "角速度 P95 ($^\\circ$/s)", "Log jerk": "对数急动度",
    "Abs. error": "绝对误差", "Participant range": "参与者范围", "Bias": "偏差", "95% limits of agreement": "95% 一致性界限", "Within-participant SD": "参与者内 SD",
    "Between-participant SD": "参与者间 SD", "Reference": "参考", "Cycles": "周期数", "Compared with": "比较对象", "Model lower": "模型更低",
    "Other minus model [95% CI]": "对方减模型 [95% CI]", "Reference split-half difference": "参考的两半相机差异", "Reported as": "报告结论",
    "within the reference's noise": "在参考噪声之内", "lower error than this source in this sample": "本样本中误差低于该来源", "no lower error was observed": "未观察到更低的误差",
    "mixed": "不一致", "Scored against": "评分所用参考", "10-camera reference": "十相机参考", "two-view, estimated": "双视角，估计的相对位姿",
    "two-view, calibrated": "双视角，标定的相对位姿", "Two-view, estimated relative pose": "双视角，估计的相对位姿",
    "Two-view, calibrated relative pose": "双视角，标定的相对位姿", "Abs. difference": "绝对差", "Signed difference": "有符号差", "Its mean": "其均值", "10-camera mean": "十相机均值",
    "Comparison": "比较", "Measurement": "测量方式", "native (primary)": "原生采样（主分析）", "every second frame": "隔帧抽取", "100 ms Savitzky-Golay": "100 ms Savitzky--Golay",
    "All ten cameras (per frame) against the packaged reference": "十台相机逐帧重建 对 发布的参考", "Half A against half B": "相机半组 A 对 半组 B",
    "Estimator": "估计器", "Estimates": "估计次数", "Mean signed error": "平均有符号误差", "Mean abs. error": "平均绝对误差", "Max abs. error": "最大绝对误差",
    "Within 1 frame (%)": "1 帧以内 (%)", "Within 2 frames (%)": "2 帧以内 (%)", "Keypoint DTW": "关键点 DTW", "Audio envelope cross-correlation": "音频包络互相关",
    "Chosen by the pipeline's rule": "流程规则选用", "Shift (frames)": "偏移（帧）", "ROM error, prior ($^\\circ$)": "ROM 误差，先验 ($^\\circ$)", "ROM error, model ($^\\circ$)": "ROM 误差，模型 ($^\\circ$)",
    "Speed error, prior ($^\\circ$/s)": "角速度误差，先验 ($^\\circ$/s)", "Speed error, model ($^\\circ$/s)": "角速度误差，模型 ($^\\circ$/s)", "Jerk error, prior": "急动度误差，先验", "Jerk error, model": "急动度误差，模型",
    "PA-MPJPE, prior (mm)": "PA-MPJPE，先验 (mm)", "PA-MPJPE, model (mm)": "PA-MPJPE，模型 (mm)", "Quantity (deg, body frame)": "量（度，身体坐标系）",
    "Private, median [5th, 95th]": "私有数据，中位数 [5\\%, 95\\%]", "Private range": "私有数据范围", "View A: horizontal angle to the antero-posterior axis": "视角 A：与前后轴的水平夹角",
    "View A: elevation": "视角 A：仰角", "View B: horizontal angle to the antero-posterior axis": "视角 B：与前后轴的水平夹角", "View B: elevation": "视角 B：仰角",
    "Angle between the two optical axes": "两光轴夹角", "Analysis": "分析", "Cycles / takes": "周期 / 录像", "View A error": "视角 A 误差", "View B error": "视角 B 误差",
    "Prior error": "先验误差", "Full model error": "完整模型误差", "View A bias": "视角 A 偏差", "Full model bias": "完整模型偏差",
    "Field inputs, standard takes (primary)": "现场流程输入，标准录像（主分析）", "Packaged SAM3D inputs, standard takes": "数据包自带的 SAM3D 输入，标准录像",
    "Field inputs, P02 take01 (non-standard)": "现场流程输入，P02 take01（非标准）", "Field inputs without one long cycle (post hoc)": "现场流程输入，去掉一个过长周期（事后）",
    "Laboratory (5)": "实验室 (5)", "Rotation error (deg)": "旋转误差（度）", "View angle, estimated (deg)": "视角夹角，估计（度）", "Baseline, estimated (m)": "基线，估计 (m)",
    "Held-out reprojection (px)": "留出重投影 (px)", "Median (px)": "中位数 (px)", "P95 (px)": "P95 (px)", "Rows": "帧数", "Best lag": "最佳滞后",
    "Analysed": "分析周期", "Length (frames)": "长度（帧）", "Eligible": "合格", "to": "至",
    "Weights": "权重", "Level": "受损等级", "Prior minus model [95% CI]": "先验减模型 [95% CI]", "Leave-one-participant-out": "留一参与者",
    "Leave-one-participant-out, 600 epochs": "留一参与者，600 轮", "Frames": "帧的类别", "Share of frames": "帧占比", "Frame mean of prior minus model": "先验减模型，逐帧均值",
    "Participants": "参与者数", "Participant mean [95% CI]": "参与者均值 [95% CI]", "All frames": "全部帧", "View disagreement, top 1%": "两视角分歧最大的 1%",
    "One view: limb $>$ 60$^\\circ$ off": "一个视角：肢段偏离超过 60$^\\circ$", "Worse view $>$ 2$\\times$ better": "较差视角的误差超过较好视角的 2 倍",
    "Both views: limb $>$ 60$^\\circ$ off": "两个视角：肢段偏离超过 60$^\\circ$", "no such frames": "无此类帧", "n/a": "--", "Lowest at": "最低点",
}
SOURCE_LABELS = {"One view: limb > 60 deg off": "One view: limb $>$ 60$^\\circ$ off", "Worse view > 2x better": "Worse view $>$ 2$\\times$ better", "Both views: limb > 60 deg off": "Both views: limb $>$ 60$^\\circ$ off",
                 "Prior": "Prior alone", "Kalman-RTS fusion": "Kalman--RTS fusion", "ROM (deg)": "ROM ($^\\circ$)", "Speed P95 (deg/s)": "Speed P95 ($^\\circ$/s)",
                 "Two-view, estimated relative pose (private recipe)": "Two-view, estimated relative pose"}
POSE_ROWS = ("view_a", "view_b", "same_aa_frozen", "same_bb_frozen", "same_aa_retrained", "same_bb_retrained", "avg_body_current", "kalman_rts_body_fusion", "jitter_weighted_body_average", "canonpose", "metapose_s1", "prior", "model", "model_matched", "mdvpose", "mhformer", "videopose3d_trained", "model_refsup")
#: Blocks of the main table within which the lowest error is set in bold.
BLOCKS = (("view_a", "view_b", "same_aa_frozen", "same_bb_frozen", "same_aa_retrained", "same_bb_retrained", "avg_body_current", "kalman_rts_body_fusion", "jitter_weighted_body_average", "canonpose", "metapose_s1", "prior", "model"), ("mdvpose", "mhformer", "videopose3d_trained", "model_refsup"))
SAME_VIEW = ("same_aa_frozen", "same_bb_frozen", "same_aa_retrained", "same_bb_retrained")
PARTICIPANTS = [take.subject_id for take in TAKES if take.standard]


def _tex(text: Any, zh: bool = False) -> str:
    """One Markdown cell as LaTeX: translated when requested, with minus signs and escapes."""
    text = SOURCE_LABELS.get(str(text), str(text))
    if zh:
        text = ZH.get(text, text)
        text = re.sub(r"(?<=\d) to (?=-?\d)", " 至 ", text)
    text = text.replace("%", "\\%") if "\\%" not in text else text
    text = text.replace("±", "$\\pm$").replace(">=", "$\\ge$").replace("<", "$<$").replace("_", "\\_").replace(" x ", " $\\times$ ")
    return re.sub(r"(?<![\w.$\\])-(?=\d)", "$-$", text)


def parse_tables(markdown: str) -> list[tuple[list[str], list[list[str]]]]:
    """Every Markdown table of a report section as ``(header, rows)``."""
    tables, block = [], []
    for line in [*markdown.splitlines(), ""]:
        if line.startswith("|"):
            block.append([cell.strip() for cell in line.strip().strip("|").split("|")])
        elif block:
            tables.append((block[0], block[2:]))
            block = []
    return tables


def tabular(header: Sequence[str], rows: Sequence[Sequence[Any]], *, zh: bool = False, align: str | None = None, rules: Sequence[int] = (), repeat_first: bool = True) -> str:
    """A booktabs ``tabular``; ``rules`` are row indices before which a rule is drawn.

    With ``repeat_first=False`` a first-column value is printed only where it changes.
    """
    align = align or "l" * 2 + "r" * (len(header) - 2)
    lines = [f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(_tex(h, zh) for h in header) + "\\\\", "\\midrule"]
    previous = None
    for index, row in enumerate(rows):
        cells = [_tex(cell, zh) for cell in row]
        if index in rules:
            lines.append("\\midrule")
            previous = None
        if not repeat_first:
            cells[0], previous = ("" if cells[0] == previous else cells[0]), cells[0]
        lines.append(" & ".join(cells) + "\\\\")
    return "\n".join([*lines, "\\bottomrule", "\\end{tabular}"]) + "\n"


def _group_rules(rows: Sequence[Sequence[Any]], column: int = 0) -> list[int]:
    return [i for i in range(1, len(rows)) if rows[i][column] != rows[i - 1][column]]


def _native(root: Path, name: str = "field", group: str = "standard") -> dict | None:
    summary = report._load(root / "results" / name / "summary.json")
    return None if summary is None else summary["groups"].get(group, {}).get("measurement", {}).get("native")


# ---------------------------------------------------------------- main text
def main_cells(loso: dict[str, Any]) -> dict[str, str]:
    """Row -> ``mean $\\pm$ SD`` over the five folds, the lowest unrounded error per block in bold."""
    rows = loso["rows"]
    cells = {key: f"{rows[key]['mean_mm']:.1f} $\\pm$ {rows[key]['fold_sd_mm']:.1f}" for key in rows}
    for block in BLOCKS:
        present = [key for key in block if key in rows]
        if present:
            best = min(present, key=lambda key: rows[key]["mean_mm"])
            cells[best] = f"\\textbf{{{cells[best]}}}"
    return cells


def same_view_rows(source: Path, cells: dict[str, str]) -> str:
    """The generated same-view rows of the main table with the laboratory column appended."""
    lines = [line for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) != len(SAME_VIEW) or not all(line.rstrip().endswith("\\\\") for line in lines):
        raise ValueError(f"{source}: expected {len(SAME_VIEW)} table rows")
    return "".join(f"{line.rstrip()[:-2]} & {cells[key]}\\\\\n" for line, key in zip(lines, SAME_VIEW))


def measurement_block(native: dict, zh: bool) -> list[str]:
    """Rows of the laboratory block of the descriptor validation table: participant mean [participant range]."""
    digits = {"rom_deg": 2, "speed_p95_deg_s": 2, "log_jerk": 2}
    names = {"face": "View A", "side": "View B", "rule": "Prior alone", "model": "Full model"}
    lines = []
    for index, (source, name) in enumerate(names.items()):
        cells = [_tex("Laboratory (5)", zh) if index == 0 else "", _tex(name, zh)]
        for metric, d in digits.items():
            stats = native["sources"][source][metric]
            values = list(stats["error_participants"].values())
            cells.append(f"${stats['error_mean_of_participants']:.{d}f}$ [{min(values):.{d}f}, {max(values):.{d}f}]")
        lines.append(" & ".join(cells) + "\\\\")
    return lines


def measurement_table(source: Path, native: dict, zh: bool) -> str:
    """The generated descriptor validation table with the laboratory block and its caption note."""
    text = source.read_text(encoding="utf-8")
    cycles = int(native["cycles"])
    if zh:
        counts, note = f"；实验室 {cycles}/{cycles}", "FreeMan 的 37 人中有 1 人没有合格周期。实验室各行为留一参与者训练的模型相对独立十相机参考的误差，方括号内为五名参与者的取值范围。"
        anchor, end = "Fit3D 1496/1526", "未假设任何等价性或临床容差。}"
        title, lab_title = "[95\\% 受试者 bootstrap CI]。}", "[95\\% 受试者 bootstrap CI；实验室为范围]。}"
    else:
        counts, note = f"; Laboratory {cycles}/{cycles}", " One of the 37 FreeMan participants had no eligible cycles. Laboratory rows are errors against the independent ten-camera reference with the leave-one-participant-out models; their brackets give the range over the five participants."
        anchor, end = "Fit3D 1496/1526", "No equivalence or clinical tolerance is assumed.}"
        title, lab_title = "[95\\% subject-bootstrap CI].}", "[95\\% subject-bootstrap CI; laboratory: range].}"
    if text.count(anchor) != 1 or text.count(end) != 1 or text.count(title) != 1 or text.count("\\bottomrule") != 1:
        raise ValueError(f"{source}: the table no longer has the expected caption or rules")
    # the title names the laboratory brackets too: they give the range over five participants, not a bootstrap CI
    text = text.replace(title, lab_title).replace(anchor, anchor + counts).replace(end, end[:-1] + note + "}")
    return text.replace("\\bottomrule", "\n".join(["\\midrule", *measurement_block(native, zh), "\\bottomrule"]))


# ---------------------------------------------------------------- supplementary
def pose_table(loso: dict[str, Any], zh: bool) -> str:
    """Per-participant pose error of every row, its difference from our model, and the two side columns."""
    from .loso import paired

    rows, body, rules = loso["rows"], [], []
    names = [report.label(s) for s in PARTICIPANTS]
    for key in POSE_ROWS:
        if key not in rows:
            continue
        row = rows[key]
        if key == "mdvpose":
            rules.append(len(body))
        label = "Ours (A+B), 600 epochs" if key == "model_matched" else row["label"]
        cells = [label, "yes" if row["targets_3d"] else "no", *[f"{row['participants_mm'][s]:.1f}" if s in row["participants_mm"] else "" for s in PARTICIPANTS], f"{row['mean_mm']:.1f}"]
        other = None if key == "model" else paired(loso, "model", key)
        cells += ["", ""] if other is None else [f"{other['estimate']:.1f} [{other['ci95'][0]:.1f}, {other['ci95'][1]:.1f}]", f"{other['participants'] - other['participants_with_lower_second']}/{other['participants']}"]
        cells.append(f"{row['transfer_mean_mm']:.1f}" if "transfer_mean_mm" in row and key != "model_matched" else "--")
        cells.append(f"{row['same_source_mean_mm']:.1f}" if "same_source_mean_mm" in row else "--")
        body.append(cells)
    header = ["Method", "3D targets", *names, "Mean", "Ours minus method [95% CI]", "Ours lower", "Private-fold weights", "Two-view reference"]
    return tabular(header, body, zh=zh, rules=rules)


def descriptor_table(native: dict, transfer: dict | None, zh: bool) -> str:
    """Error, bias and limits of agreement of the four sources (and of the model with the private-fold weights)."""
    (_, errors), (_, agreement) = parse_tables(report.sources_table(native))[0], parse_tables(report.agreement_table(native))[0]
    by_key = {(r[0], r[1]): r for r in agreement}
    body = [[e[0], e[1], e[2], e[3], e[4], by_key[(e[0], e[1])][4], by_key[(e[0], e[1])][5], by_key[(e[0], e[1])][6], e[5]] for e in errors]
    if transfer is not None:
        (_, t_errors), (_, t_agreement) = parse_tables(report.sources_table(transfer))[0], parse_tables(report.agreement_table(transfer))[0]
        t_key = {(r[0], r[1]): r for r in t_agreement}
        for e in t_errors:
            if e[1] == "Full model":
                position = max(i for i, row in enumerate(body) if row[0] == e[0]) + 1
                a = t_key[(e[0], e[1])]
                body.insert(position, [e[0], "Full model, private-fold weights", e[2], e[3], e[4], a[4], a[5], a[6], e[5]])
    header = ["Descriptor", "Pose source", "Abs. error", "Participant range", "Bias", "95% limits of agreement", "Within-participant SD", "Between-participant SD", "Reference"]
    return tabular(header, body, zh=zh, rules=_group_rules(body), repeat_first=False)


def participant_table(native: dict, zh: bool) -> str:
    """Absolute error (signed bias) per participant."""
    (header, errors), (_, biases) = parse_tables(report.participants_table(native, "error"))[0], parse_tables(report.participants_table(native, "bias"))[0]
    body = [[e[0], e[1], *[f"{value} ({bias})" for value, bias in zip(e[2:], b[2:])]] for e, b in zip(errors, biases)]
    return tabular(["Descriptor", "Pose source", *header[2:]], body, zh=zh, rules=_group_rules(body), repeat_first=False)


def comparison_table(native: dict, floors: dict | None, floor_variant: str | None, zh: bool) -> str:
    """The full model against each other source, with the split-half difference of the reference."""
    _, rows = parse_tables(report.comparisons_table(native, floors, floor_variant))[0]
    body = [[r[0], r[1], r[2], r[4], re.sub(r"^yes |^no ", "", r[7]).strip("()"), r[9]] for r in rows]
    header = ["Descriptor", "Compared with", "Model lower", "Other minus model [95% CI]", "Reference split-half difference", "Reported as"]
    return tabular(header, body, zh=zh, align="lllrrl", rules=_group_rules(body), repeat_first=False)


def same_source_tables(bridge: dict, native: dict, zh: bool) -> tuple[str, str]:
    """Descriptors of the same-source references, and the four sources scored against each reference."""
    tables = parse_tables(report.bridge_tables(bridge, native))
    (h1, r1), (_, r2) = tables[1], tables[2]
    first = tabular([h1[0], "Descriptor", "Cycles", "Abs. difference", "Signed difference", "Its mean", "10-camera mean"], r1, zh=zh, rules=_group_rules(r1), repeat_first=False)
    body = [[r[0], r[1], r[3], r[4], r[5], r[6]] for r in r2]
    second = tabular(["Descriptor", "Scored against", "View A", "View B", "Prior alone", "Full model"], body, zh=zh, rules=_group_rules(body), repeat_first=False)
    return first, second


def reference_table(noise: dict, zh: bool) -> str:
    """How much the reference's descriptors change with the cameras that build it (ungated triangulation)."""
    _, rows = parse_tables(report.noise_tables(noise)[0])[1]
    body = [r[:6] for r in rows]
    return tabular(["Comparison", "Measurement", "Cycles", "ROM (deg)", "Speed P95 (deg/s)", "Log jerk"], body, zh=zh, rules=_group_rules(body), repeat_first=False)


def sync_tables(estimation: dict | None, sensitivity: dict | None, zh: bool) -> tuple[str, str]:
    tables = parse_tables(report.sync_tables(estimation, sensitivity))
    (h1, r1), (_, r2) = tables[0], tables[-1]
    keep = [0, 1, 2, 3, 5, 6, 7]
    first = tabular([h1[i] for i in keep], [[r[i] for i in keep] for r in r1], zh=zh, align="lrrrrrr")
    header = ["Shift (frames)", "Cycles", "ROM error, prior ($^\\circ$)", "ROM error, model ($^\\circ$)", "Speed error, prior ($^\\circ$/s)", "Speed error, model ($^\\circ$/s)", "Jerk error, prior", "Jerk error, model", "PA-MPJPE, prior (mm)", "PA-MPJPE, model (mm)"]
    return first, tabular(header, r2, zh=zh, align="r" * 10)


def geometry_table(geometry: dict, zh: bool) -> str:
    header, rows = parse_tables(report.geometry_table(geometry))[0]
    body = [[re.sub(r", folded to 0-90$", "", r[0]), *r[1:]] for r in rows[:5]]
    return tabular(["Quantity (deg, body frame)", "Private, median [5th, 95th]", "Private range", *header[3:]], body, zh=zh, align="l" + "r" * (len(header) - 1))


def sensitivity_table(root: Path, native: dict, zh: bool) -> str:
    """Input variant, non-standard take and the post hoc check without one long cycle."""
    variants: dict[str, dict | None] = {"Field inputs, standard takes (primary)": native, "Packaged SAM3D inputs, standard takes": _native(root, "packaged"), "Field inputs, P02 take01 (non-standard)": _native(root, "field", "nonstandard")}
    length = report._load(root / "results" / "field_length_sensitivity" / "summary.json")
    if length and length.get("native"):
        variants["Field inputs without one long cycle (post hoc)"] = length["native"]
    header, rows = parse_tables(report.variant_table(variants))[0]
    return tabular(header, rows, zh=zh, rules=_group_rules(rows), repeat_first=False)


def _signed_interval(difference: dict | None) -> str:
    if not difference:
        return "n/a"
    if "ci95" not in difference:
        return f"{difference['estimate']:+.2f}"
    return f"{difference['estimate']:+.2f} [{difference['ci95'][0]:+.2f}, {difference['ci95'][1]:+.2f}]"


def robustness_tables(result: dict, zh: bool) -> tuple[str, str]:
    """Corruption sweep and real-failure strata of the laboratory takes (``robustness.collect``)."""
    rows = []
    for block in result["sweeps"].values():
        for row in block["rows"]:
            difference = row["difference_rule_minus_model"]
            rows.append([block["label"], f"{row['level']:g}", f"{row['model']['mean_mm']:.1f} ± {row['model']['sd_mm']:.1f}", f"{row['rule']['mean_mm']:.1f} ± {row['rule']['sd_mm']:.1f}",
                         _signed_interval(difference), f"{difference['participants_positive']}/{difference['participants']}"])
    sweep = tabular(["Weights", "Level", "Full model", "Prior alone", "Prior minus model [95% CI]", "Model lower"], rows, zh=zh, align="llrrrr", rules=_group_rules(rows), repeat_first=False)
    rows = []
    for block in result.get("failures", {}).values():
        for row in block["rows"]:
            people = row.get("participants")
            if not row["frames"]:
                rows.append([block["label"], row["row"], "0.0%", "no such frames", "0", "n/a", "n/a"])
            else:
                rows.append([block["label"], row["row"], f"{100 * row['frame_share']:.1f}%", f"{row['diff_mm']:+.2f}", str(people["participants"]) if people else "0", _signed_interval(people),
                             f"{people['participants_positive']}/{people['participants']}" if people else "n/a"])
    failures = tabular(["Weights", "Frames", "Share of frames", "Frame mean of prior minus model", "Participants", "Participant mean [95% CI]", "Model lower"], rows, zh=zh, align="llrrrrr",
                       rules=_group_rules(rows), repeat_first=False)
    return sweep, failures


#: Row and block labels of the supplementary ablation statistics table, (English, Chinese).
ABLATION_LABELS = {
    "Residual": "残差", "Motion branches and FiLM": "运动分支与 FiLM", "FiLM conditioning": "FiLM 条件调制", "Cross-view attention": "跨视角注意力",
    "Long-motion branch": "长程运动分支", "Short-motion branch": "短程运动分支", "Phase encoding": "相位编码",
}
ABLATION_BLOCKS = {
    "loso": ("Laboratory, 5 participants, leave-one-participant-out models (95\\% interval)", "实验室，5 名参与者，留一参与者模型（95\\% 区间）"),
    "transfer": ("Laboratory, 5 participants, private-fold weights (95\\% interval)", "实验室，5 名参与者，私有折权重（95\\% 区间）"),
}


def _signed(value: float) -> str:
    text = f"{value:+.2f}"
    return "$+0.00$" if text == "-0.00" else f"${text}$"


def ablation_rows(result: dict, zh: bool) -> str:
    """Laboratory blocks of the supplementary ablation statistics table (``ablation.collect``).

    Rows only, in the columns of that table (clean and level 2: change with the
    number of participants with the lower final-model error, then the 95 %
    t interval where the other blocks give a p value); read into the table
    with the TeX primitive ``\\input``.
    """
    lines = []
    for key, block in result["sets"].items():
        title = ABLATION_BLOCKS[key][1 if zh else 0]
        lines += ["\\midrule", f"\\multicolumn{{5}}{{l}}{{\\textit{{{title}}}}}\\\\"]
        for row in block["rows"]:
            cells = [ABLATION_LABELS[row["row"]] if zh else row["row"]]
            for level in ("0", "2"):
                difference = row["levels"][level]["difference"]
                cells += [f"{_signed(difference['estimate'])} ({difference['participants_positive']})", f"[{_signed(difference['ci95'][0])}, {_signed(difference['ci95'][1])}]"]
            lines.append(" & ".join(cells) + "\\\\")
    return "\n".join(lines) + "\n"


def ablation_cells(result: dict, key: str = "loso") -> dict[str, list[str]]:
    """Laboratory cells of main Table 3 (clean, level 2) for one set of weights: the final model and every row."""
    block = result["sets"][key]
    cells = {"Final model (mm)": [f"{block['full_model'][level]['mean_mm']:.1f}" for level in ("0", "2")]}
    for row in block["rows"]:
        cells[row["row"]] = [_signed(row["levels"][level]["difference"]["estimate"]).strip("$") for level in ("0", "2")]
    return cells


ALPHA_ROOT = PROJECT_ROOT / "local" / "runs" / "external_published" / "alpha" / "lab"


def alpha_curves(root: Path = ALPHA_ROOT) -> dict[str, Any] | None:
    """Error of the optical-axis prior over its discount, against both references of the laboratory takes."""
    files = {"10-camera reference": root / "calibration_comparison12.json", "Two-view reference": root / "calibration_comparison12_samesource.json"}
    if not all(path.exists() for path in files.values()):
        return None
    curves: dict[str, Any] = {}
    for label, path in files.items():
        curve = json.loads(path.read_text(encoding="utf-8"))["dataset_table"]["curves"]
        alphas, errors = [float(a) for a in curve["alphas"]], [float(e) for e in curve["global_mm"]]
        at = {a: e for a, e in zip(alphas, errors)}
        curves[label] = {"alphas": alphas, "error_mm": errors, "best_alpha": alphas[errors.index(min(errors))],
                         "change_percent": {f"{a:g}": 100.0 * (at[a] - at[0.0]) / at[0.0] for a in alphas}}
    return curves


def alpha_table(curves: dict[str, Any], zh: bool) -> str:
    first = next(iter(curves.values()))
    header = ["Scored against", *[f"{a:g}" for a in first["alphas"]], "Lowest at"]
    rows = [[label, *[f"{e:.1f}" for e in curve["error_mm"]], f"{curve['best_alpha']:g}"] for label, curve in curves.items()]
    return tabular(header, rows, zh=zh, align="l" + "r" * (len(header) - 1))


def numbers(loso: dict[str, Any], native: dict, transfer: dict | None) -> dict[str, Any]:
    """Numbers quoted in the text, each with the file it comes from."""
    from .loso import paired

    rows = loso["rows"]
    facts: dict[str, Any] = {"pose_mm": {key: {"mean": round(rows[key]["mean_mm"], 2), "fold_sd": round(rows[key]["fold_sd_mm"], 2), "transfer": round(rows[key].get("transfer_mean_mm", float("nan")), 2), "same_source": round(rows[key].get("same_source_mean_mm", float("nan")), 2)} for key in rows}}
    facts["ours_minus_method"] = {key: paired(loso, "model", key) for key in rows if key != "model"}
    facts["ours_minus_method_same_source"] = {key: paired(loso, "model", key, field="same_source_participants_mm") for key in rows if key != "model"}
    better = min(rows["view_a"]["mean_mm"], rows["view_b"]["mean_mm"])
    facts["reduction_from_better_view_percent"] = round(100.0 * (1.0 - rows["model"]["mean_mm"] / better), 1) if "model" in rows else None
    facts["descriptors"] = {source: {metric: {"error": stats["error_mean_of_participants"], "bias": stats.get("bias_mean_of_participants")} for metric, stats in by_metric.items()} for source, by_metric in native["sources"].items()}
    if transfer is not None:
        facts["descriptors_private_fold_weights"] = {metric: {"error": stats["error_mean_of_participants"], "bias": stats.get("bias_mean_of_participants")} for metric, stats in transfer["sources"]["model"].items()}
    facts["cycles"] = native["cycles"]
    return facts


def write_tables(paper: Path, output: Path, transfer_root: Path) -> dict[str, Any]:
    """Write every table in both languages; returns the numbers quoted in the text."""
    loso = json.loads((transfer_root / "results" / "loso" / "summary.json").read_text(encoding="utf-8"))
    native, transfer = _native(output), _native(transfer_root)
    if native is None:
        raise FileNotFoundError(f"{output}: run pegasus/benchmark_lab_loso_analysis.sh first")
    noise = report._load(transfer_root / "results" / "gt_noise" / "summary.json")
    floors = report.noise_tables(noise)[1] if noise else None
    floor_variant = noise.get("floor_variant") if noise else None
    bridge = report._load(output / "results" / "bridge" / "summary.json")
    geometry = report._load(transfer_root / "results" / "geometry" / "summary.json")
    estimation, sensitivity = report._load(transfer_root / "results" / "sync_estimation" / "summary.json"), report._load(output / "results" / "sync_sensitivity" / "summary.json")
    robustness = report._load(transfer_root / "results" / "robustness" / "summary.json")
    ablation = report._load(transfer_root / "results" / "ablation" / "summary.json")
    if ablation is None:
        raise FileNotFoundError("Run benchmark-lab ablation before generating the manuscript tables")
    validate_summary(ablation)
    alpha = alpha_curves()
    cells = main_cells(loso)
    missing = [key for key in POSE_ROWS if key not in cells]
    if missing:
        print(f"[lab/paper-tables] WARNING: rows without a result (written as n/a): {missing}", flush=True)
        cells.update({key: "n/a" for key in missing})
    for zh, folder in ((False, paper / "scientific_report_initial" / "tables"), (True, paper / "zh" / "tables")):
        files = {
            "same_view_main_lab.tex": same_view_rows(folder / "same_view_main.tex", cells),
            "native_measurement_main_lab.tex": measurement_table(folder / "native_measurement_main.tex", native, zh),
            "lab_pose.tex": pose_table(loso, zh),
            "lab_descriptors.tex": descriptor_table(native, transfer, zh),
            "lab_participants.tex": participant_table(native, zh),
            "lab_comparisons.tex": comparison_table(native, floors, floor_variant, zh),
            "lab_sensitivity.tex": sensitivity_table(output, native, zh),
        }
        if bridge:
            files["lab_same_source_reference.tex"], files["lab_same_source_scores.tex"] = same_source_tables(bridge, native, zh)
        if noise:
            files["lab_reference.tex"] = reference_table(noise, zh)
        if estimation and sensitivity:
            files["lab_sync_estimation.tex"], files["lab_sync_sensitivity.tex"] = sync_tables(estimation, sensitivity, zh)
        if geometry:
            files["lab_geometry.tex"] = geometry_table(geometry, zh)
        if robustness and robustness.get("sweeps"):
            files["lab_robustness_sweep.tex"], files["lab_robustness_failures.tex"] = robustness_tables(robustness, zh)
        if alpha:
            files["lab_alpha.tex"] = alpha_table(alpha, zh)
        files["lab_ablation_rows.tex"] = ablation_rows(ablation, zh)
        for name, text in files.items():
            (folder / name).write_text(text, encoding="utf-8")
        print(f"[lab/paper-tables] {len(files)} tables -> {folder}", flush=True)
    facts = numbers(loso, native, transfer)
    facts["main_table_cells"] = cells
    if robustness:
        facts["robustness"] = robustness
    if alpha:
        facts["alpha_curves"] = alpha
    facts["ablation"] = ablation
    facts["ablation_table_cells"] = ablation_cells(ablation)
    facts["sources"] = {"pose": str((transfer_root / "results" / "loso" / "summary.json").relative_to(PROJECT_ROOT)), "descriptors": str((output / "results" / "field" / "summary.json").relative_to(PROJECT_ROOT))}
    target = paper / "scientific_report_initial" / "tables" / "lab_numbers.json"
    target.write_text(json.dumps(facts, indent=2, default=float) + "\n", encoding="utf-8")
    return facts


def main(*, paper: Path, output: Path, transfer: Path) -> int:
    facts = write_tables(paper, output, transfer)
    print(json.dumps({key: facts[key] for key in ("main_table_cells", "reduction_from_better_view_percent", "cycles")}, indent=2, ensure_ascii=False))
    return 0
