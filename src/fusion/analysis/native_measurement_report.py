"""Render frozen native-time summaries into paper tables; never recompute metrics."""
from __future__ import annotations

import json
from pathlib import Path

from fusion.analysis.native_measurement import METRICS, VARIANTS

DATASETS = {'gymnastics': 'Private', 'freeman': 'FreeMan', 'fit3d': 'Fit3D'}
NAMES = {'face': 'View A', 'side': 'View B', 'rule': 'Prior alone', 'model': 'Full model'}
LABELS = {'rom_deg': 'ROM', 'speed_p95_deg_s': 'Speed P95', 'log_jerk': 'Log jerk'}


def _ci(row, key, *, signed=False):
    fmt = '+.2f' if signed else '.2f'
    lo, hi = row[key+'_ci95']
    return f"${row[key]:{fmt}}$ [{lo:.2f}, {hi:.2f}]"


def _p(value):
    if value >= .001:
        return f'{value:.3g}'
    mantissa, exponent = f'{value:.2e}'.split('e')
    return rf'${mantissa}\times10^{{{int(exponent)}}}$'


def _table(caption, label, header, rows, *, main=False):
    env = 'table' if main else 'tableorg'
    return '\n'.join([
        r'\begin{'+env+'}[!htbp]', r'\caption{'+caption+'}', r'\label{'+label+'}',
        r'\centering\scriptsize', r'\setlength{\tabcolsep}{2.5pt}',
        r'\begin{tabular}{llrrr}', r'\toprule', header+r'\\', r'\midrule',
        *rows, r'\bottomrule', r'\end{tabular}', r'\end{'+env+'}', ''])


def render_tables(results: Path, destination: Path):
    """Write four tables from all three completed, frozen summary files."""
    summaries = {d: json.loads((results/d/'native_measurement/summary.json').read_text()) for d in DATASETS}
    destination.mkdir(parents=True, exist_ok=True)
    main, bias, sensitivity, paired = [], [], [], []
    for dataset, title in DATASETS.items():
        summary = summaries[dataset]
        native = {r['variant']:r for r in summary['rows'] if r['protocol']=='native'}
        subject_count = native['model']['subjects']
        for index, variant in enumerate(VARIANTS):
            prefix = f'{title} ({subject_count})' if index == 0 else ''
            row = native[variant]
            main.append(' & '.join([prefix, NAMES[variant], *[_ci(row,m+'_error') for m in METRICS]])+r'\\')
            bias.append(' & '.join([prefix,NAMES[variant],*[_ci(row,m+'_bias',signed=True) for m in METRICS]])+r'\\')
            checks = {r['protocol']:r for r in summary['rows'] if r['variant']==variant}
            cells = [f"{checks['decimate2'][m+'_error']:.2f} / {checks['savgol100ms'][m+'_error']:.2f}" for m in METRICS]
            sensitivity.append(' & '.join([prefix,NAMES[variant],*cells])+r'\\')
        main.append(r'\midrule'); bias.append(r'\midrule'); sensitivity.append(r'\midrule')
        for c in summary['comparisons']:
            if c['protocol'] != 'native': continue
            lo,hi = c['ci95']
            paired.append(' & '.join([title, f"{LABELS[c['metric']]}: {NAMES[c['other']]}",
                f"${c['other_minus_model']:+.2f}$ [{lo:.2f}, {hi:.2f}]", _p(c['raw_p']), _p(c['holm_p'])])+r'\\')
        paired.append(r'\midrule')
    header = r'Dataset ($n$) & Pose source & ROM ($^\circ$) & Speed P95 ($^\circ$/s) & Log jerk'
    counts = '; '.join(f"{DATASETS[d]} {s['native_cycles']}/{s['physical_cycles']}" for d,s in summaries.items())
    (destination/'native_measurement_main.tex').write_text(_table(
        'Native-time validation of the cohort descriptors: subject-mean absolute error [95\\% subject-bootstrap CI]. '
        'Each physical cycle is counted once; all four sources share valid trunk frames and cycles. '
        'Numbers in parentheses are subjects; eligible/available cycles: '+counts+'. '
        'Private values are agreement with a same-source reference. ROM is Q95--Q05; speed is P95, not a maximum; '
        'log jerk is dimensionless. No equivalence or clinical tolerance is assumed.',
        'tab:measurement',header,main[:-1],main=True))
    (destination/'native_measurement_bias.tex').write_text(_table(
        'Native-time signed bias (prediction minus reference), subject mean [95\\% subject-bootstrap CI]. '
        'Sources, cycles and units are identical to main Table~3.', 'tab:native_bias',header,bias[:-1]))
    (destination/'native_measurement_sensitivity.tex').write_text(_table(
        'Prespecified sensitivity of subject-mean absolute errors: decimation by two / nominal 100\\,ms '
        'Savitzky--Golay smoothing (cubic, odd window, minimum five samples). Derivatives are recomputed '
        'after each transformation for predictions and reference alike. These checks are not alternate '
        'settings selected for accuracy. Units and definitions match main Table~3.',
        'tab:native_sensitivity',header,sensitivity[:-1]))
    (destination/'native_measurement_paired.tex').write_text(_table(
        'Native-time paired absolute-error comparisons over subjects. Difference = other source minus full model '
        '[95\\% paired subject-bootstrap CI]; positive favours the model. Two-sided Wilcoxon tests with Holm '
        'correction over nine comparisons per dataset (three metrics by three other sources). The reference '
        'and units match main Table~3. Full-precision values are retained in the '
        'accompanying summary.json files.', 'tab:native_paired',
        r'Dataset & Metric: other source & Difference [95\% CI] & Raw $p$ & Holm $p$',paired[:-1]))
    return summaries


def render_strata(results: Path, previous: Path, destination: Path):
    """Correct S5 from reruns and retain a before/after audit of every stratum."""
    runs = {'gymnastics':'gymnastics_v1_1_equal_reliability_5fold_seed0',
            'freeman':'freeman_rep_v1_1_equal_reliability_5fold_seed0',
            'fit3d':'fit3d_v1_2_5fold_seed0'}
    current, audit = {}, []
    for dataset, run in runs.items():
        old = json.loads((previous/run/'strata.json').read_text())['strata']
        new = json.loads((results/dataset/'strata.json').read_text())['strata']
        old = {(r['stratum'],r['level']):r for r in old}
        current[dataset] = {(r['stratum'],r['level']):r for r in new}
        for category in {r['stratum'] for r in new}:
            assert sum(r['frames'] for k,r in old.items() if k[0]==category) == sum(r['frames'] for r in new if r['stratum']==category), (dataset, category)
        for row in new:
            key=(row['stratum'],row['level'])
            audit.append({'dataset':dataset,'stratum':key[0],'level':key[1],
                          'before':old.get(key),'after':row})
    rows = []
    fields = [('Observed input $<80\\%$','observed_input','<80 %'),
              ('Observed input $\\ge95\\%$','observed_input','>=95 %'),
              ('Turn-around','phase_region','turn-around'),('Between','phase_region','between'),
              ('Mid-swing','phase_region','mid-swing'),('Unknown phase','phase_region','unknown'),
              ('Slow','speed','slow'),('Medium','speed','medium'),('Fast','speed','fast'),
              ('Older adults','cohort','elderly'),('Students','cohort','student')]
    for label,category,level in fields:
        cells=[]
        if level=='unknown' and not any((category,level) in d for d in current.values()): continue
        for dataset in DATASETS:
            row=current[dataset].get((category,level))
            if row is None:
                cells.append('--' if category=='cohort' else 'no frames');continue
            cell=f"${row['diff_mm']:+.2f}$"
            if level in ('<80 %','unknown'): cell+=f" ({row['frames']:,} frames)"
            cells.append(cell)
        rows.append(' & '.join([label,*cells])+r'\\')
    destination.write_text('\n'.join([
        r'\begin{tabular}{lrrr}', r'\toprule',
        r'Stratum & Private & FreeMan & Fit3D\\', r'\midrule',
        *rows, r'\bottomrule', r'\end{tabular}', '']))
    (results/'strata_before_after.json').write_text(json.dumps(audit,indent=2)+'\n')
