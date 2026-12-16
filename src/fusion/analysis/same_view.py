"""Frozen and separately trained same-view controls. See docs/research/same_view_protocol_2026-12-14.md."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from common.paths import PROJECT_ROOT, RUN_ROOT

ROOT = RUN_ROOT / "same_view"
MANIFEST = RUN_ROOT / "paper_revision/scientific_reports_20261031/manifest.json"
LEVELS = ("0", "0.5", "1", "2")
DATASETS = {"gymnastics": 137, "freeman": 37, "fit3d": 8}
METHODS = ("A", "B", "AA", "BB", "Train-A", "Train-B", "Prior", "AB")
CONTRASTS = (
    ("AA", "AB"), ("BB", "AB"), ("Train-A", "AB"), ("Train-B", "AB"),
    ("A", "AA"), ("B", "BB"), ("A", "Train-A"), ("B", "Train-B"),
    ("AA", "Train-A"), ("BB", "Train-B"),
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoints(dataset, fold, kind):
    """Verify the frozen model or use only completed 50-epoch runs."""
    from omegaconf import OmegaConf
    from ..external.published.model_rows import fold_checkpoint

    if kind == "frozen":
        records = json.loads(MANIFEST.read_text())["datasets"][dataset]["checkpoints"]
        record = next(row for row in records if row["fold"] == fold.stem)
        path = PROJECT_ROOT / record["checkpoint"]
        if digest(path) != record["sha256"]:
            raise ValueError(f"unexpected checkpoint for {dataset} {fold}")
        return {"AB": path}
    files = {}
    for source in ("a", "b"):
        run = RUN_ROOT / "cycle_aware" / f"{dataset}_v1_2_only_{source}_5fold_seed0"
        folder = run / fold.stem
        if not (folder / "result.json").exists():
            raise FileNotFoundError(f"unfinished training in {folder}")
        cfg = OmegaConf.load(folder / "config.yaml")
        if (cfg.data.single_source != source or cfg.data.train_with_reference or cfg.data.cycle_target.enabled
                or cfg.checkpoint or cfg.seed != 0 or cfg.trainer.max_epochs != 50 or cfg.data.name != dataset
                or (PROJECT_ROOT / cfg.data.fold_json).resolve() != fold.resolve()
                or cfg.model.name != "v1_2" or cfg.loss.recovery.target != "pseudo"):
            raise ValueError(f"invalid training configuration {folder}")
        which = "best" if dataset == "gymnastics" else "final"
        files["Train-" + source.upper()] = fold_checkpoint(run, fold.stem, which=which)
    return files


class Scores:
    """Keep the paper's batch-weighted fold mean and pooled per-person errors separately."""

    def __init__(self):
        self.subjects = {}
        self.total = 0.0
        self.windows = 0

    def add(self, batch, pose, valid):
        import torch
        from ..losses import masked_mean
        from ..metrics import per_joint_error

        error, mask = per_joint_error(pose, batch["reference"], valid)
        if not torch.isfinite(error).all() or not mask.any():
            raise ValueError("non-finite error or empty test batch")
        self.total += 1000 * float(masked_mean(error, mask)) * len(pose)
        self.windows += len(pose)
        for sid, val, n in zip(batch["subject_id"], error.sum((1, 2)).tolist(), mask.sum((1, 2)).tolist()):
            rec = self.subjects.setdefault(str(sid), [0., 0])
            rec[0] += 1000 * val
            rec[1] += n

    def result(self):
        return dict(fold_mm=self.total / self.windows, windows=self.windows,
                    per_subject_mm={s: total / n for s, (total, n) in self.subjects.items()},
                    entries={s: n for s, (_, n) in self.subjects.items()})


def predictions(batch, modules, device):
    """Predict with exactly the same corrupted stream and timing for each source."""
    from ..data.windows import duplicate_source

    keys = ("pose_a", "pose_b", "valid_a", "valid_b", "depth_a", "depth_b", "frame_mask",
            "delta_t", "phase", "phase_valid")
    moved = {k: batch[k].to(device) for k in keys}
    if "AB" in modules:
        output = modules["AB"](moved)
        yield "AB", output.pose.cpu(), output.valid.cpu()
        yield "Prior", output.base_pose.cpu(), output.valid.cpu()
    for source in ("a", "b"):
        label = source.upper()
        copied = duplicate_source(moved, source)
        if "AB" in modules:
            yield label, batch["pose_" + source], batch["valid_" + source]
            model, name = modules["AB"], label * 2
        else:
            name = "Train-" + label
            model = modules[name]
        output = model(copied)
        if not output.base_pose[output.valid].allclose(copied["pose_a"][output.valid], atol=1e-5):
            raise ValueError("same-view prior did not recover the input")
        if not output.valid.equal(copied["valid_a"] & moved["frame_mask"][..., None]):
            raise ValueError("same-view support mismatch")
        yield name, output.pose.cpu(), output.valid.cpu()


def matched_mask(batch, subset):
    mask = (batch["reference_valid"] & batch["frame_mask"][..., None] & subset
            & batch["valid_a"] & batch["valid_b"])
    return mask & (mask.sum(-1, keepdim=True) >= 3)


def evaluate_level(dm, modules, device, level):
    import torch
    from ..corruptions import CorruptionConfig
    from ..external.published.corruption_sweep import level_overrides
    from ..external.published.evaluate import COMPARISON_JOINTS
    from ..train import compose_config
    from omegaconf import OmegaConf

    cfg = compose_config(level_overrides(float(level)))
    ds = dm.dataset("test")
    ds.corruption = CorruptionConfig.from_mapping(OmegaConf.to_container(cfg.corruption)) if level != "0" else None
    names = list(dm.skeleton.joint_names)
    subset = torch.tensor([n in COMPARISON_JOINTS for n in names])
    if subset.sum() != 12:
        raise ValueError("unexpected joint subset")
    scores = {"available": {}, "matched": {}}
    checksum = hashlib.sha256()
    n_reference = 0
    with torch.inference_mode():
        for batch in dm.test_dataloader():
            ref = batch["reference_valid"] & batch["frame_mask"][..., None] & subset
            matched = matched_mask(batch, subset)
            n_reference += int(ref.sum())
            checksum.update(json.dumps(batch["window_id"]).encode())
            for k in ("pose_a", "pose_b", "depth_a", "depth_b", "valid_a", "valid_b", "phase",
                      "delta_t", "reference", "reference_valid"):
                checksum.update(batch[k].numpy().tobytes())
            for method, pose, support in predictions(batch, modules, device):
                if (matched & ~support).any():
                    raise ValueError("prediction missing a required joint")
                for mode, mask in (("available", ref & support), ("matched", matched)):
                    scores[mode].setdefault(method, Scores()).add(batch, pose, mask)
    return dict(input_sha256=checksum.hexdigest(), reference_entries=n_reference,
                **{mode: {k: v.result() for k, v in rows.items()} for mode, rows in scores.items()})


def evaluate(dataset, fold_name, kind, device, root):
    import torch
    from omegaconf import OmegaConf
    from ..data import build_datamodule
    from ..external.published.evaluate import FOLD_DIRS
    from ..external.published.model_rows import load_module
    from ..train import compose_config

    fold = Path(FOLD_DIRS[dataset]) / (fold_name + ".json")
    files = checkpoints(dataset, fold, kind)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested GPU unavailable")
    modules = {key: load_module(file, device) for key, file in files.items()}
    cfg = compose_config([f"data={dataset}", f"data.fold_json={fold}", "data.num_workers=2",
                          "data.cycle_target.enabled=false", "data.test_with_corruption=false"])
    dm = build_datamodule(OmegaConf.to_container(cfg.data, resolve=True))
    dm.setup("test")
    results = dict(dataset=dataset, fold=fold_name, kind=kind, fold_sha256=digest(fold),
                   checkpoints={k: dict(file=str(p.relative_to(PROJECT_ROOT)), sha256=digest(p))
                                for k, p in files.items()},
                   test_subjects=list(dm.split.test), levels={})
    for level in LEVELS:
        row = evaluate_level(dm, modules, device, level)
        print(dataset, fold_name, kind, level, {k: round(r["fold_mm"], 4) for k, r in row["matched"].items()}, flush=True)
        results["levels"][level] = row
    path = root / dataset / f"{fold_name}_{kind}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    sub = parser.add_subparsers(dest="action", required=True)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--dataset", required=True, choices=DATASETS)
    ev.add_argument("--fold", required=True, choices=[f"fold_{n:02d}" for n in range(1, 6)])
    ev.add_argument("--kind", required=True, choices=["frozen", "trained"])
    ev.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    sub.add_parser("report")
    args = parser.parse_args(argv)
    if args.action == "evaluate":
        evaluate(args.dataset, args.fold, args.kind, args.device, args.root)
    else:
        from .same_view_report import report
        report(args.root)
    return 0
