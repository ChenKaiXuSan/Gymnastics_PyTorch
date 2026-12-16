"""Evaluate the cohort's trunk descriptors at each dataset's native timestamps.

References are used only after inference. Four pose sources share cycle/frame
eligibility; physical cycles are counted once, regardless of window overlap.
The raw native protocol is primary. Fixed decimation and 100 ms Savitzky-Golay
checks assess derivative sensitivity without choosing a favourable filter.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from common.skeletons import MHR70_INDEX
from fusion.analysis.cohort_cycle.features import axial_rotation_from_pose, trunk_motion_scalars
from fusion.analysis.cohort_cycle.qc import interpolate_short_gaps

CORE = tuple(MHR70_INDEX[n] for n in ('left-hip', 'right-hip', 'left-shoulder', 'right-shoulder'))
METRICS = ('rom_deg', 'speed_p95_deg_s', 'log_jerk')
VARIANTS = ('face', 'side', 'rule', 'model')
PROTOCOL = {
    'version': 3, 'primary': 'native', 'sensitivity': ['decimate2', 'savgol100ms'],
    'angle': 'cohort canonical x-z shoulder versus pelvis angle',
    'reference_frame': 'independently canonicalized using its own hips and shoulder midpoint',
    'minimum_valid_frames': 60, 'minimum_valid_fraction': .8,
    'maximum_internal_gap_fraction': .1, 'edge_gaps': 'exclude',
    'maximum_omitted_time_fraction': .1,
    'metrics': {'rom_deg': 'Q95-Q05', 'speed_p95_deg_s': 'P95 abs(np.gradient(theta,t))',
                'log_jerk': 'cohort angular_jerk; natural log, dimensionless'},
    'time_grid': 'FreeMan 30FPS subset at 30 Hz for descriptors only; otherwise native timestamps',
    'comparison_family': '3 metrics x full model versus face, side, rule = 9 tests per dataset',
    'statistics': 'subject means; 10000 subject bootstrap samples seed 0; two-sided Wilcoxon; Holm',
    'duplicates': 'one physical cycle once; average overlapping residual predictions before interpolation',
}


def descriptor_times(dataset: str, timestamps: np.ndarray) -> np.ndarray:
    """Use the FreeMan 30FPS subset clock after prediction and interpolation.

    The MP4 time base can be 25 Hz. Rescale intervals rather than replacing
    them with a uniform grid, so omitted frames still trigger gap checks.
    """
    if dataset != 'freeman' or len(timestamps) < 2:
        return timestamps
    times = np.asarray(timestamps, dtype=np.float64)
    dt = np.median(np.diff(times))
    if not (np.isclose(dt, 1 / 25) or np.isclose(dt, 1 / 30)):
        raise ValueError(f'unexpected FreeMan frame interval {dt} in the 30FPS subset')
    return (times - times[0]) / (30 * dt)


def interpolate_cycle_residual(native_times, native_bounds, phase_times, phase_bounds, residual):
    """The cohort export's piecewise interpolation, without crossing cycle gaps."""
    nt, pt = np.asarray(native_times), np.asarray(phase_times)
    delta = np.asarray(residual)
    if len(native_bounds) != len(phase_bounds):
        raise ValueError('native and phase cycle counts differ')
    if len(delta) != len(pt) or not np.all(np.diff(nt) > 0) or not np.all(np.diff(pt) > 0):
        raise ValueError('residual times must be matching and increasing')
    output = np.zeros((len(nt), *delta.shape[1:]), dtype=delta.dtype)
    previous_n = previous_p = 0
    for (n0, n1), (p0, p1) in zip(native_bounds, phase_bounds):
        if not (previous_n <= n0 < n1 <= len(nt) and previous_p <= p0 < p1 <= len(pt)):
            raise ValueError('invalid or overlapping cycle bounds')
        previous_n, previous_p = n1, p1
        flat = delta[p0:p1].reshape(p1-p0, -1)
        values = np.stack([np.interp(nt[n0:n1], pt[p0:p1], flat[:, j]) for j in range(flat.shape[1])], axis=1)
        output[n0:n1] = values.reshape(n1-n0, *delta.shape[1:])
    return output


def validate_test_membership(subject: str, fold: dict, previous_subjects: set[str]) -> None:
    groups = {key: set(map(str, fold[key])) for key in ('train', 'val', 'test')}
    if subject not in groups['test'] or subject in groups['train'] | groups['val']:
        raise ValueError(f'{subject}: not an isolated test subject in this fold')
    if subject in previous_subjects:
        raise ValueError(f'duplicate test subject across folds: {subject}')


def cycle_descriptors(points70, timestamps, valid, *, protocol='native') -> dict[str, float]:
    """Same trunk scalars as the cohort; a common mask is supplied by the evaluator."""
    p = np.asarray(points70, dtype=np.float64)
    t = np.asarray(timestamps, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool)
    if t.ndim != 1 or p.shape != (len(t), 70, 3) or mask.shape != t.shape:
        raise ValueError('invalid measurement shapes')
    if not np.isfinite(t).all() or not np.all(np.diff(t) > 0):
        raise ValueError('timestamps must be finite and strictly increasing')
    if mask.sum() < 60 or mask.mean() < .8:
        raise ValueError('insufficient valid frames')
    # A loader may omit missing frames entirely, leaving an all-true mask.
    # Reject long unobserved intervals before any derivative crosses them.
    # Small nonuniform sampling remains valid and uses its actual timestamps.
    intervals = np.diff(t)
    omitted_time = intervals - np.median(intervals)
    if np.any(omitted_time > .1 * (t[-1] - t[0])):
        raise ValueError('unobserved timestamp gap exceeds interpolation limit')
    # Validate gap policy BEFORE differentiating. Primary follows the cohort:
    # derivative at observed timestamps, then bridge short signal gaps.
    interpolate_short_gaps(np.zeros(len(t)), mask)
    theta = np.full(len(t), np.nan)
    omega = np.full(len(t), np.nan)
    theta[mask] = axial_rotation_from_pose(p[mask])
    omega[mask] = np.gradient(theta[mask], t[mask])
    theta = interpolate_short_gaps(theta, mask)
    omega = interpolate_short_gaps(omega, mask)
    if protocol == 'decimate2':
        theta, t = theta[::2], t[::2]
        omega = np.gradient(theta, t)
    elif protocol == 'savgol100ms':
        from scipy.signal import savgol_filter
        # Fixed physical duration, not a tuned dataset-specific filter.
        width = max(5, int(round(.1 / np.median(np.diff(t)))) | 1)
        width = min(width, len(t) if len(t) % 2 else len(t)-1)
        theta = savgol_filter(theta, width, 3)
        omega = np.gradient(theta, t)
    elif protocol != 'native':
        raise ValueError(f'unknown measurement protocol: {protocol}')
    values = trunk_motion_scalars(theta, omega, t)
    if values['log_dimensionless_angular_jerk'] is None:
        raise ValueError('negligible ROM or invalid jerk')
    return {'rom_deg': float(np.rad2deg(values['trunk_axial_rotation_rom'])),
            'speed_p95_deg_s': float(np.rad2deg(values['angular_speed_p95'])),
            'log_jerk': float(values['log_dimensionless_angular_jerk'])}


def _holm(values):
    order = np.argsort(values)
    result = np.empty(len(values)); previous = 0.
    for i, index in enumerate(order):
        previous = max(previous, min(1., values[index] * (len(values)-i)))
        result[index] = previous
    return result.tolist()


def summarize(rows: list[dict[str, Any]], output: Path) -> dict:
    """Subject-level summaries and paired tests; cycles are never test replicates."""
    import pandas as pd
    from scipy.stats import wilcoxon
    table = pd.DataFrame(rows)
    if table.empty:
        raise ValueError('no eligible native-time cycles')
    value_cols = [f'{m}_{suffix}' for m in METRICS for suffix in ('error', 'bias')]
    subjects = table.groupby(['protocol', 'subject', 'variant'], as_index=False)[value_cols].mean()
    subjects.to_csv(output / 'subjects.csv', index=False)
    summary: dict[str, Any] = {'protocol': PROTOCOL, 'rows': [], 'comparisons': []}
    for protocol in ('native', 'decimate2', 'savgol100ms'):
        subset = subjects[subjects.protocol == protocol]
        for variant in VARIANTS:
            source = subset[subset.variant == variant]
            if source.empty:
                continue
            item = {'protocol': protocol, 'variant': variant, 'subjects': len(source)}
            rng = np.random.default_rng(0)
            indices = rng.integers(0, len(source), (10000, len(source)))
            for metric in METRICS:
                for suffix in ('error', 'bias'):
                    values = source[f'{metric}_{suffix}'].to_numpy()
                    item[f'{metric}_{suffix}'] = float(values.mean())
                    item[f'{metric}_{suffix}_ci95'] = np.quantile(values[indices].mean(1), [.025,.975]).tolist()
            summary['rows'].append(item)
        comparisons = []
        for metric in METRICS:
            pivot = subset.pivot(index='subject', columns='variant', values=f'{metric}_error')
            for other in ('face', 'side', 'rule'):
                difference = (pivot[other] - pivot['model']).dropna().to_numpy()
                rng = np.random.default_rng(0)
                boot = difference[rng.integers(0,len(difference),(10000,len(difference)))].mean(1)
                comparisons.append({'protocol': protocol, 'metric': metric, 'other': other,
                    'subjects': len(difference), 'other_minus_model': float(difference.mean()),
                    'ci95': np.quantile(boot,[.025,.975]).tolist(),
                    'model_better': int((difference > 0).sum()),
                    'raw_p': float(wilcoxon(difference).pvalue) if np.any(difference) else 1.})
        for comparison, p in zip(comparisons, _holm([r['raw_p'] for r in comparisons])):
            comparison['holm_p'] = p
        summary['comparisons'].extend(comparisons)
    return summary


def evaluate_native(dataset: str, run_dir: Path, output: Path, *, device='cuda', folds_dir=None, extra: Sequence[str]=()) -> dict:
    """Evaluate existing folds. No fitting, target-guided inference or cycle selection."""
    import pandas as pd
    import torch
    from omegaconf import OmegaConf
    from fusion.data import build_datamodule
    from fusion.train import compose_config
    from fusion.sample import canonicalize_view
    from fusion.analysis.cohort_cycle.model_export import _to_mhr70
    from fusion.external.published.evaluate import data_overrides, fold_files
    from fusion.external.published.model_rows import fold_checkpoint, load_module

    output.mkdir(parents=True, exist_ok=True)
    if (output/'cycles.csv').exists():
        raise FileExistsError(f'refusing to overwrite native measurements: {output}')
    (output/'measurement_protocol.json').write_text(json.dumps(PROTOCOL, indent=2)+'\n')
    rows, exclusions, provenance, coverage = [], [], [], []
    seen_subjects, seen_cycles = set(), set()
    target = torch.device(device if torch.cuda.is_available() or device=='cpu' else 'cpu')
    for fold in fold_files(dataset, folds_dir):
        spec = json.loads(fold.read_text())
        cfg = compose_config(data_overrides(dataset, fold, list(extra)))
        dm = build_datamodule(OmegaConf.to_container(cfg.data, resolve=True))
        dm.setup('test')
        windows = dm.dataset('test')
        checkpoint = fold_checkpoint(run_dir, fold.stem)
        module = load_module(checkpoint, device)
        provenance.append({'fold': fold.stem, 'checkpoint': str(checkpoint),
            'sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(), 'split': spec})
        # The dataloader is sequential. Average duplicate residual predictions
        # at shared window frames exactly as the cohort native export does.
        accumulated = {}
        cursor = 0
        for batch in dm.test_dataloader():
            inputs = {k: (v.to(target) if torch.is_tensor(v) else v) for k,v in batch.items()
                      if not k.startswith('reference')}
            with torch.no_grad():
                prediction = module(inputs)
            delta = prediction.delta_pose.float().cpu().numpy()
            valid = prediction.valid.cpu().numpy()
            for b in range(len(delta)):
                descriptor = windows._windows[cursor]; cursor += 1
                sample = descriptor.sample
                if sample.key not in accumulated:
                    accumulated[sample.key] = [sample, np.zeros_like(sample.view_a, dtype=np.float64),
                                               np.zeros_like(sample.valid_a, dtype=np.float64)]
                _, sums, counts = accumulated[sample.key]
                start = descriptor.start
                length = min(windows.length, sample.num_frames-start)
                usable = valid[b,:length]
                sums[start:start+length] += np.where(usable[...,None], delta[b,:length], 0.)
                counts[start:start+length] += usable
        if cursor != len(windows):
            raise ValueError('test dataloader/window order mismatch')
        natives = {s.key:s for s in dm._samples_for('test')}
        fold_subjects = set()
        for key, (phased, sums, counts) in accumulated.items():
            native = natives[key]
            subject = str(native.subject_id)
            validate_test_membership(subject, spec, seen_subjects)
            fold_subjects.add(subject)
            names = list(native.joint_names)
            tensor = lambda a: torch.from_numpy(np.array(a,copy=True))[None].to(target)
            a,b,va,vb = tensor(native.view_a),tensor(native.view_b),tensor(native.valid_a),tensor(native.valid_b)
            with torch.no_grad():
                rule, rule_valid = module.model.fuse_base(a,b,torch.full_like(a[...,:1],.5),torch.full_like(b[...,:1],.5),
                    va,vb,tensor(native.depth_a),tensor(native.depth_b))
            rule, rule_valid = rule[0].float().cpu().numpy(),rule_valid[0].cpu().numpy()
            residual = sums/np.maximum(counts,1)[...,None]
            fused = rule.copy()
            fused += interpolate_cycle_residual(native.timestamps,native.cycle_bounds,
                phased.timestamps,phased.cycle_bounds,residual)
            poses, masks = {}, {}
            for variant, points, mask in [('face',native.view_a,native.valid_a),('side',native.view_b,native.valid_b),
                                         ('rule',rule,rule_valid),('model',fused,rule_valid)]:
                poses[variant], masks[variant] = _to_mhr70(points,mask,names)
            if native.reference is not None:
                ref, ref_valid = _to_mhr70(native.reference,native.reference_valid,names)
                if not native.reference_canonical:
                    ref, ref_valid, _ = canonicalize_view(ref,ref_valid)
                poses['reference'], masks['reference'] = ref, ref_valid
            measurement_times = descriptor_times(dataset, native.timestamps)
            coverage.append({'fold':fold.stem,'subject':subject,'sequence':native.sequence_id,
                'native_frames':native.num_frames,'cycles':len(native.cycle_bounds),
                'input_median_dt':float(np.median(np.diff(native.timestamps))),
                'median_dt':float(np.median(np.diff(measurement_times))), 'reference':native.reference is not None})
            for cycle, (n0,n1) in enumerate(native.cycle_bounds):
                identity = (dataset,subject,native.sequence_id,cycle)
                if identity in seen_cycles:
                    raise ValueError(f'duplicate physical cycle: {identity}')
                seen_cycles.add(identity)
                meta = {'dataset':dataset,'fold':fold.stem,'subject':subject,'sequence':native.sequence_id,
                        'cycle':cycle,'frames':n1-n0}
                if 'reference' not in poses:
                    exclusions.append({**meta,'protocol':'all','reason':'missing reference'}); continue
                common = np.ones(n1-n0,dtype=bool)
                for name in poses:
                    common &= masks[name][n0:n1][:,CORE].all(1)
                    common &= np.isfinite(poses[name][n0:n1][:,CORE]).all((1,2))
                t = measurement_times[n0:n1]
                for protocol in ('native','decimate2','savgol100ms'):
                    try:
                        values = {name:cycle_descriptors(p[n0:n1],t,common,protocol=protocol) for name,p in poses.items()}
                    except ValueError as exc:
                        exclusions.append({**meta,'protocol':protocol,'reason':str(exc)}); continue
                    for variant in VARIANTS:
                        row = {**meta,'protocol':protocol,'variant':variant}
                        for metric in METRICS:
                            value, reference = values[variant][metric],values['reference'][metric]
                            row[metric],row[metric+'_reference'] = value,reference
                            row[metric+'_bias'],row[metric+'_error'] = value-reference,abs(value-reference)
                        rows.append(row)
        seen_subjects.update(fold_subjects)
        print(f'[native] {dataset} {fold.stem}: {len(fold_subjects)} subjects; {len(rows)} source-cycle rows',flush=True)
        del module, dm, windows, natives, accumulated
        if target.type=='cuda': torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(output/'cycles.csv',index=False)
    pd.DataFrame(exclusions,columns=['dataset','fold','subject','sequence','cycle','frames','protocol','reason']).to_csv(output/'exclusions.csv',index=False)
    (output/'provenance.json').write_text(json.dumps({'checkpoints':provenance,'coverage':coverage},indent=2)+'\n')
    summary = summarize(rows,output)
    summary.update(dataset=dataset, run=str(run_dir), physical_cycles=len(seen_cycles),
                   native_cycles=sum(r['protocol']=='native' and r['variant']=='model' for r in rows),
                   excluded_native=sum(r['protocol'] in ('native','all') for r in exclusions))
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    return summary
