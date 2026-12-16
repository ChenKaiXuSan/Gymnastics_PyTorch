"""``python -m fusion benchmark-lab <stage>``: the laboratory validation pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from common.paths import PROJECT_ROOT

from .takes import resolve_takes

DEFAULT_OUTPUT = Path("local/runs/lab_validation")


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else PROJECT_ROOT / value


def source_root(output: Path, source: str) -> Path:
    """Root of one SAM3D input source (``field`` or ``packaged``) under the output directory."""
    if source not in ("field", "packaged"):
        raise ValueError("source must be 'field' or 'packaged'")
    return output / f"inputs_{source}"


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="output root (default local/runs/lab_validation)")
    parser.add_argument("--subjects", nargs="*", default=None, help="lab subject ids (default: every take)")


def run_sam3d(args: argparse.Namespace) -> int:
    from . import sam3d

    output = _resolve(args.output)
    takes = resolve_takes(args.subjects)
    root = source_root(output, args.source)
    if args.check:
        summary = sam3d.check_inputs(takes, root)
        print(json.dumps({key: {"rows": value["rows"], "present": value["present"], "missing": len(value["missing"]), "unreadable": value["unreadable"]} for key, value in summary.items()}, indent=2))
        return 0 if all(value["present"] == value["rows"] for value in summary.values()) else 1
    if args.source == "field":
        summary = sam3d.run_field(takes, root, limit=args.limit, overrides=args.override or ())
    else:
        summary = sam3d.convert_packaged(takes, root)
    print(json.dumps({key: {k: v for k, v in value.items() if k not in ("failed", "missing")} for key, value in summary.items()}, indent=2))
    return 0


def run_cycles(args: argparse.Namespace) -> int:
    from . import cycles

    output = _resolve(args.output)
    summary = cycles.build_records(resolve_takes(args.subjects), source_root(output, args.source), output / "cycles")
    print(json.dumps(summary, indent=2))
    return 0


def run_reference(args: argparse.Namespace) -> int:
    from . import reference

    output = _resolve(args.output)
    takes = resolve_takes(args.subjects)
    points = {take.subject_id: reference.load_packaged_reference(take) for take in takes}
    print(json.dumps(reference.write_reference_from_rows(takes, output / "cycles", output / "reference_gt", points, source="10-camera reference gt_final_v20opt_20261205"), indent=2))
    return 0


def run_predict(args: argparse.Namespace) -> int:
    from . import predict

    output = _resolve(args.output)
    subjects = [take.subject_id for take in resolve_takes(args.subjects)]
    name = args.name or (args.source if args.side_shift == 0 else f"{args.source}_shift{args.side_shift:+d}")
    models = None
    if args.models == "loso":
        from .loso import loso_models

        models = loso_models(args.variant)
    predict.run_predictions(subjects, source_root(output, args.source), output / "cycles", output / "predictions" / name, reference_root=output / "reference_gt", side_shift=args.side_shift, device=args.device, models=models)
    return 0


def run_evaluate(args: argparse.Namespace) -> int:
    from . import evaluate, stats
    from .takes import TAKES

    output = _resolve(args.output)
    rows, exclusions, procrustes = evaluate.score_predictions(output / "predictions" / args.name)
    groups = {"standard": [t.subject_id for t in TAKES if t.standard], "nonstandard": [t.subject_id for t in TAKES if not t.standard]}
    summary = stats.write_tables(rows, exclusions, procrustes, output / "results" / args.name, groups=groups)
    for group, payload in summary["groups"].items():
        native = payload["measurement"].get("native")
        if native:
            print(f"[lab/evaluate] {args.name} {group}: {native['cycles']} eligible cycles of {len(native['subjects'])} takes")
    return 0


def run_report(args: argparse.Namespace) -> int:
    from . import figures, report
    from .takes import standard_subjects

    output = _resolve(args.output)
    results = output / "results"
    figure_dir = _resolve(args.figure_dir)
    figures.descriptor_errors(results / "field" / "summary.json", figure_dir / "lab_validation_descriptor_errors.png")
    figures.bland_altman_rom(results / "field" / "cycles.csv", figure_dir / "lab_validation_bland_altman_rom.png", standard_subjects())
    target = results / "tables.md"
    target.write_text(report.render(output), encoding="utf-8")
    print(f"[lab/report] {target}")
    return 0


def run_analysis(args: argparse.Namespace) -> int:
    from . import analyses

    output = _resolve(args.output)
    takes = resolve_takes(args.subjects)
    if args.which == "bridge":
        analyses.run_bridge(output, takes)
    elif args.which == "sync-estimation":
        analyses.run_sync_estimation(output, takes, ffmpeg=args.ffmpeg)
    elif args.which == "sync-sensitivity":
        analyses.run_sync_sensitivity(output, takes, [0, *args.shifts])
    elif args.which == "gt-noise":
        analyses.run_gt_noise(output, takes)
    elif args.which == "geometry":
        analyses.run_geometry(output, takes)
    elif args.which == "line-decomposition":
        analyses.run_line_decomposition(output, takes)
    elif args.which == "input-check":
        analyses.run_input_check(output, takes)
    elif args.which == "length-sensitivity":
        analyses.run_length_sensitivity(output)
    elif args.which == "bias-structure":
        analyses.run_bias_structure(output)
    elif args.which == "comparators":
        from .comparators import run_comparators

        run_comparators(output, takes, device=getattr(args, "device", "cpu") or "cpu")
        if (output / "reference_same_source" / "estimated").is_dir():  # written by the bridge analysis
            run_comparators(output, takes, device=getattr(args, "device", "cpu") or "cpu", reference="same_source_estimated")
    print(f"[lab/analysis] {args.which}: done")
    return 0


def run_loso(args: argparse.Namespace) -> int:
    from .loso import main as loso_main

    return loso_main(args.rest, output=_resolve(args.output))


def run_paper_tables(args: argparse.Namespace) -> int:
    from .paper_tables import main as tables_main

    return tables_main(paper=_resolve(args.paper), output=_resolve(args.output), transfer=_resolve(args.transfer))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m fusion benchmark-lab", description="Laboratory validation (2026-12-04 recording).")
    stages = parser.add_subparsers(dest="stage", required=True)
    sam3d = stages.add_parser("sam3d", help="per-view SAM3D-Body inputs in the private data layout")
    _add_common(sam3d)
    sam3d.add_argument("--source", choices=("field", "packaged"), default="field", help="field: rerun the private stage-1 stack (GPU); packaged: convert the package's results")
    sam3d.add_argument("--limit", type=int, default=None, help="only the first N rows per view (smoke test)")
    sam3d.add_argument("--check", action="store_true", help="only verify that every mapping row has a readable file (exit 1 otherwise)")
    sam3d.add_argument("--override", nargs="*", default=None, help="OmegaConf overrides of the stage-1 config")
    sam3d.set_defaults(handler=run_sam3d)
    cycles = stages.add_parser("cycles", help="cycle records (private detector, hardware synchronisation)")
    _add_common(cycles)
    cycles.add_argument("--source", choices=("field", "packaged"), default="field", help="inputs the cycles are detected on")
    cycles.set_defaults(handler=run_cycles)
    reference = stages.add_parser("reference", help="10-camera reference in the per-cycle layout of the private reference")
    _add_common(reference)
    reference.set_defaults(handler=run_reference)
    predict = stages.add_parser("predict", help="the four pose sources from every fold model")
    _add_common(predict)
    predict.add_argument("--source", choices=("field", "packaged"), default="field")
    predict.add_argument("--side-shift", type=int, default=0, help="read the side view this many rows later (synchronisation sensitivity)")
    predict.add_argument("--name", default=None, help="name of the prediction set (default: the source, with the shift)")
    predict.add_argument("--device", default="cpu")
    predict.add_argument("--models", choices=("private", "loso"), default="private", help="private: the paper's five private fold models predict every take; loso: each take is predicted by the laboratory model that did not train on its participant")
    predict.add_argument("--variant", default="label_free", help="leave-one-participant-out variant (with --models loso)")
    predict.set_defaults(handler=run_predict)
    evaluate = stages.add_parser("evaluate", help="descriptor and Procrustes errors against the 10-camera reference")
    _add_common(evaluate)
    evaluate.add_argument("--name", default="field", help="prediction set")
    evaluate.set_defaults(handler=run_evaluate)
    analysis = stages.add_parser("analysis", help="secondary analyses: bridge, sync-estimation, sync-sensitivity, gt-noise, geometry; line-decomposition is exploratory, length-sensitivity and bias-structure are post hoc")
    _add_common(analysis)
    analysis.add_argument("which", choices=("bridge", "sync-estimation", "sync-sensitivity", "gt-noise", "geometry", "line-decomposition", "input-check", "length-sensitivity", "bias-structure", "comparators"))
    analysis.add_argument("--shifts", type=int, nargs="*", default=[-10, -5, -2, -1, 1, 2, 5, 10], help="side-view shifts of sync-sensitivity (rows)")
    analysis.add_argument("--ffmpeg", default=None, help="ffmpeg binary for sync-estimation (default: PATH)")
    analysis.set_defaults(handler=run_analysis)
    report = stages.add_parser("report", help="figures and result tables from the stored results")
    _add_common(report)
    report.add_argument("--figure-dir", type=Path, default=Path("docs/figures"), help="where the figures go")
    report.set_defaults(handler=run_report)
    loso = stages.add_parser("loso", help="leave-one-participant-out training on the laboratory takes (post hoc): train --variant --fold | report")
    loso.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    loso.add_argument("rest", nargs=argparse.REMAINDER)
    loso.set_defaults(handler=run_loso)
    robustness = stages.add_parser("robustness", help="summary of the corruption sweep and the failure analysis on the laboratory takes (post hoc, protocol item 23)")
    robustness.add_argument("rest", nargs=argparse.REMAINDER)
    robustness.set_defaults(handler=lambda args: __import__("fusion.benchmarks.lab.robustness", fromlist=["main"]).main(args.rest))
    ablation = stages.add_parser("ablation", help="summary of the module ablations of the paper's Table 3 on the laboratory takes (post hoc, protocol item 27)")
    ablation.add_argument("rest", nargs=argparse.REMAINDER)
    ablation.set_defaults(handler=lambda args: __import__("fusion.benchmarks.lab.ablation", fromlist=["main"]).main(args.rest))
    tables = stages.add_parser("paper-tables", help="LaTeX tables of the laboratory results for the manuscript and the Supplementary Information (--paper DIR)")
    tables.add_argument("--output", type=Path, default=Path("local/runs/lab_validation_loso"), help="analysis with the leave-one-participant-out models")
    tables.add_argument("--transfer", type=Path, default=DEFAULT_OUTPUT, help="analysis with the private-fold weights (also holds the analyses without a model)")
    tables.add_argument("--paper", type=Path, default=PROJECT_ROOT.parent / "paper", help="directory with scientific_report_initial/ and zh/")
    tables.set_defaults(handler=run_paper_tables)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
