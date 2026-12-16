"""Bilingual numeric rows, generated only after all folds and controls pass QC."""
from .same_view import DATASETS, LEVELS, METHODS

LABELS = {
    "AA": ("Ours (A+A, frozen)", "本文模型（A+A，冻结）"),
    "BB": ("Ours (B+B, frozen)", "本文模型（B+B，冻结）"),
    "Train-A": ("Ours (A+A, retrained)", "本文模型（A+A，重训）"),
    "Train-B": ("Ours (B+B, retrained)", "本文模型（B+B，重训）"),
}


def cell(value, digits):
    return f"{value['mean_mm']:.{digits}f}" + r" $\pm$ " + f"{value['sd_mm']:.{digits}f}"


def p_value(x):
    if x < 0.001:
        m, e = f"{x:.2e}".split("e")
        return f"{m}" + r"\times10^{" + str(int(e)) + "}"
    if 0.049 <= x <= 0.051:
        return f"{x:.5f}"
    return f"{x:.4f}"


def signed(x):
    """Avoid rounding the small single-view effects to signed zeros."""
    return f"${x:+.4f}$" if abs(x) < 0.01 else f"${x:+.2f}$"


def line(values):
    return " & ".join(values) + r"\\"


def render(summaries, tests, folder, language):
    zh = language == "zh"
    folder.mkdir(parents=True, exist_ok=True)
    index = {(r["dataset"], r["level"], r["support"], r["method"]): r for r in summaries}
    main = [line([label[zh], "否" if zh else "no",
                  *(cell(index[d, "0", "available", name], 1) for d in DATASETS)])
            for name, label in LABELS.items()]
    (folder / "same_view_main.tex").write_text("\n".join(main) + "\n")
    output = []
    for dataset, n in DATASETS.items():
        name = {"gymnastics": "私有数据" if zh else "Private", "freeman": "FreeMan", "fit3d": "Fit3D"}[dataset]
        output += [r"\midrule", r"\multicolumn{5}{l}{\textbf{" + name + f" ({n})" + r"}}\\"]
        for method in METHODS:
            values = [index[dataset, level, "matched", method] for level in LEVELS]
            label = "光轴先验" if zh and method == "Prior" else method
            output.append(line([label, *(cell(v, 2) for v in values)]))
        output.append(line(["覆盖率" if zh else "Coverage",
                            *(f"{100*v['coverage']:.2f}" + r"\%" for v in values)]))
    (folder / "same_view_scores.tex").write_text("\n".join(output) + "\n")
    for dataset in DATASETS:
        rows = []
        for level in LEVELS:
            rows.append(r"\midrule")
            selected = [r for r in tests if r["dataset"] == dataset and r["level"] == level]
            for i, r in enumerate(selected):
                diff = f"{signed(r['difference_mm'])} [{signed(r['low_mm'])}, {signed(r['high_mm'])}]"
                rows.append(line([level if i == 0 else "", r["first"], r["second"], diff,
                                  f"{r['second_better']}/{r['subjects']}", "$" + p_value(r["p_raw"]) + "$",
                                  "$" + p_value(r["p_holm"]) + "$"]))
        (folder / f"same_view_{dataset}.tex").write_text("\n".join(rows) + "\n")
