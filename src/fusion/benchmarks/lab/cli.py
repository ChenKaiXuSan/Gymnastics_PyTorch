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
    if args.source == "field":
        summary = sam3d.run_field(takes, root, limit=args.limit, overrides=args.override or ())
    else:
        summary = sam3d.convert_packaged(takes, root)
    print(json.dumps({key: {k: v for k, v in value.items() if k not in ("failed", "missing")} for key, value in summary.items()}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m fusion benchmark-lab", description="Laboratory validation (2026-12-04 recording).")
    stages = parser.add_subparsers(dest="stage", required=True)
    sam3d = stages.add_parser("sam3d", help="per-view SAM3D-Body inputs in the private data layout")
    _add_common(sam3d)
    sam3d.add_argument("--source", choices=("field", "packaged"), default="field", help="field: rerun the private stage-1 stack (GPU); packaged: convert the package's results")
    sam3d.add_argument("--limit", type=int, default=None, help="only the first N rows per view (smoke test)")
    sam3d.add_argument("--override", nargs="*", default=None, help="OmegaConf overrides of the stage-1 config")
    sam3d.set_defaults(handler=run_sam3d)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
