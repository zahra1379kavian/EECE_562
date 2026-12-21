"""Regenerate numerical rows inside the manuscript layout. Save a candidate, leaving the input unchanged."""
from pathlib import Path
import os
import re
import argparse

import numpy as np
import pandas as pd

from report_layout import LABELS, LUMBAR, SITES, TASKS

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = HERE / 'results'
COURSE = HERE.parent / 'alltracker/results'
FREQUENCY = HERE.parent / 'alltracker/steps34/results'

TASK_LABELS = ['Walk', r'$360^\circ$ turn', 'Chair rises', 'Timed Up and Go', 'Eyes open', 'Eyes closed']
EYES = ['eyes_closed', 'eyes_open']
SIGNALS = ['Accelerometer', 'Gyroscope']


def read(name):
    return pd.read_csv(OUT / (name + '.csv'))


def line(label, cells):
    s = '    ' + str(label) + ' & ' + ' & '.join(map(str, cells)) + r' \\'
    return re.sub(r'-0\.(0+)(?![0-9])', r'0.\1', s)


def table(text, key):
    label = r'\label{tab:' + key + '}'
    assert text.count(label) == 1
    return next(m.group() for m in re.finditer(r'\\begin\{(table\*?)\}\[.*?\\end\{\1\}', text, re.S) if label in m.group())


def rows(text, key, data):
    block = table(text, key)
    start = block.index('\n', block.index(r'\midrule')) + 1
    end = block.index(r'    \bottomrule', start)
    return text.replace(block, block[:start] + '\n'.join(data) + '\n' + block[end:])


def sway(text):
    df = read('sway_sites').query("band=='main' and method=='state'").set_index(['condition','sensor','channel'])
    def values(cond, site, channel):
        a = df.loc[cond, site, channel]
        return [f'{a.rmse:.4f}', '$%.3f$' % a.r]
    lines = [line(label, [x for c in EYES for k in ['acc','gyro'] for x in values(c, s, k)]) for label, s in zip(LABELS, SITES)]
    text = rows(text, 'ssm-sites', lines)
    matches = read('sway_paired').query("reference=='personal'")
    assert matches.change.abs().max() < 1e-10
    ap = df.loc['eyes_closed', 6360, 'ax']
    assert f'{ap.rmse:.4f}' in table(text, 'matched-ap') and f'{ap.r:.3f}' in table(text, 'matched-ap')
    old = pd.read_csv(COURSE / 'step2.csv').query("band=='0.1–3.5' and method=='gain'").set_index(['condition','channel'])
    lines = []
    for c, channel, label in [('eyes_open','ax','AP, open'),('eyes_closed','gy','Pitch, closed'),('eyes_open','gy','Pitch, open')]:
        lean = old.loc[c, 'acc' if channel=='ax' else 'pitch']
        lines.append(line(label, [f'{lean.median_rmse:.4f}',f'{lean.median_r:.3f}',*values(c,6360,channel)]))
    text = rows(text, 'ssm-secondary', lines)
    bands = read('sway_bands').query("condition=='eyes_closed' and sensor==6360 and channel=='ax'")
    ref = pd.read_csv(FREQUENCY / 'bands.csv').query("condition=='eyes_closed' and channel=='acc'").set_index(['band', 'method'])
    lines = []
    for a in bands.itertuples():
        shared, scaled = (ref.loc[a.band, method] for method in ['personal', 'personal_bend'])
        for b in [shared, scaled]:
            np.testing.assert_allclose([a.coherence,a.amplitude_ratio], [b.actual,b.amplitude_ratio], atol=1e-9)
        values = [scaled.expected, a.coherence, a.amplitude_ratio]
        lines.append(line(a.band.replace('–','-'), [f'{x:.3f}' for x in values]))
    text = rows(text, 'ap-bands', lines)
    df = read('ap_agreement').set_index(['condition','metric','method'])
    lines = []
    for metric in ['RMS','Power']:
        for method, label in [('gain','Lean'),('state','BMIR')]:
            values = []
            for c in EYES:
                a = df.loc[c,metric,method]
                values.extend([f'{a.icc:.3f}', f'{a.mae:.4f}'])
            lines.append(line(metric+', '+label, values))
    text = rows(text, 'ssm-agreement', lines)
    check = read('geometry_check').groupby('condition').median(numeric_only=True)
    pairs = read('sway_sites').query("band=='main' and method=='state' and sensor==7490 and channel=='ax'").set_index('condition')
    lines = []
    for name, prefix in [('Translation','translation'),('Gravity','gravity'),('Sum','total')]:
        values = []
        for c in EYES:
            rm = pairs.at[c,'predicted'] if prefix=='total' else check.at[c,prefix+'_rms']
            values.extend([f'{rm:.4f}', '$%.3f$' % check.at[c,prefix+'_r']])
        lines.append(line(name,values))
    return rows(text,'bend-check',lines)


def tasks(text):
    loss = read('loss_by_task')
    med = read('feature_agreement').query("family=='Sway magnitude'").groupby('condition').state.median()
    moving = loss.query("task!='sway'").groupby('signal').loss.mean()
    standing = loss.set_index(['condition','signal']).loss
    ma = [f'{moving[k]:.3f}' for k in SIGNALS]
    sa = [f'{standing.loc[c,k]:.3f}' for c in EYES[::-1] for k in SIGNALS]
    ia = [f'{med[c]:.2f}' for c in EYES[::-1]]
    a = read('lumbar_amplitude').iloc[0]
    amp = [ia[0],'---',ia[1],'---',f'{a.r:.2f}','---',f'{a.amplitude_error_pct:.1f}'+r'\%','---']
    for key, fields in [('selection',ma+ia),('selection-full',ma+sa+ia),('sway-calibration',amp)]:
        block = table(text,key)
        old = next(x for x in block.splitlines() if x.strip().startswith('BMIR &'))
        text = text.replace(block, block.replace(old,line(old.strip().split(' &')[0], fields)))
    df = read('task_sites').set_index(['condition','signal','sensor'])
    lines = [line(label, [f'{df.at[(k,channel,s),"rmse"]:.3f}' for k in TASKS for channel in SIGNALS]) for label,s in zip(LABELS,SITES)]
    text = rows(text,'ssm-task-sites',lines)
    df = read('lumbar_features').set_index(['feature','condition'])
    lines = []
    for label,f in zip(['AP RMS acceleration','ML RMS acceleration','Jerk cost','Sway area','Mean frequency'],LUMBAR):
        lines.append(line(label,['$%.3f$' % df.at[(f,c),m] for c in EYES[::-1] for m in ['body','tilt','routed','state']]))
    text = rows(text,'lumbar-sway',lines)
    df = read('paired_features').query("method=='state'").reset_index(drop=True)
    lines = []
    for i,label in zip([0,5,9,10,12,11],['Cadence','L turn time','Five rises','TUG turn','RMS, closed','RMS, open']):
        a = df.iloc[i]
        values = [int(a.people),r'$%.3f\,[%.3f,%.3f]$' % (a.icc_difference,a.icc_diff_lower,a.icc_diff_upper),'$%.4f$' % a.mae_difference]
        lines.append(line(label,values))
    text = rows(text,'ssm-paired-tasks',lines)
    coverage = read('coverage').set_index('condition')
    for key, fields in [('data',['development','people','clips','scored']),('ssm-coverage',['views','usable','unsupported'])]:
        lines = [line(name,[int(coverage.at[cond,k]) for k in fields]) for cond, name in zip(TASKS, TASK_LABELS)]
        text = rows(text,key,lines)
    return text


def comparison(text):
    labels = ['Cadence','L stride time','R stride time','L gait speed','L stride time CV','L turn duration','R turn duration','L peak turn speed','R peak turn speed','Five-rise duration','TUG turn duration','Lumbar RMS, open','Lumbar RMS, closed']
    groups = {5:[],4:[]}
    for label, (_,g) in zip(labels,read('generator_agreement').groupby('measure',sort=False),strict=True):
        assert g.people.nunique()==1
        values = [int(g.people.iloc[0])]
        group = g.set_index('method')
        for key in ['body','routed','state','vsmp','pose2imu']:
            if key in group.index:
                a = group.loc[key]
                values.append(r'\iccCI{%.2f}{%.2f}{%.2f}' % (a.icc,a.icc_lower,a.icc_upper))
            else:
                values.append('---')
        groups[len(group)].append(line(label,values))
    a = r'    \multicolumn{7}{@{}l}{\textit{A. Shared estimates from all five methods}} \\'
    b = r'    \multicolumn{7}{@{}l}{\textit{B. Shared estimates from four methods}} \\'
    text = rows(text,'generator-agreement',[a,*groups[5],r'    \midrule',b,*groups[4]])
    data = read('comparison').set_index(['condition','signal'])
    lines = []
    for k, label in [('Accelerometer',r'Three-axis force (m/s$^2$)'), ('Gyroscope','Three-axis rate (rad/s)'), ('Lumbar AP',r'Lumbar AP force (m/s$^2$)')]:
        lines.append(r'    \multicolumn{5}{@{}l}{\textit{' + label + r'}} \\')
        for cond, name in zip(TASKS, TASK_LABELS):
            if k == 'Lumbar AP' and cond not in EYES:
                continue
            a = data.loc[cond,k]
            digits = 5 if k == 'Gyroscope' and cond in EYES else 4
            diff = f'${a.change:+.{digits}f}' + rf'\,[{a.lower:.{digits}f},{a.upper:.{digits}f}]$'
            lines.append(line(name.replace('Timed Up and Go','TUG'), [int(a.people),f'{a.bayes:.4f}',f'{a.independent:.4f}',diff]))
    return rows(text,'independent-comparison',lines)


if __name__ == '__main__':
    paper = Path(os.getenv('BMIR_PAPER_DIR', REPO / 'manuscript'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manuscript', nargs='?', type=Path, default=paper / 'main.tex')
    parser.add_argument('--check', action='store_true', help='Compare the committed results with the manuscript.')
    args = parser.parse_args()
    if args.check:
        OUT = REPO / 'results/bmir'
        COURSE = REPO / 'results/alltracker'
        FREQUENCY = REPO / 'results/frequency'
    source = args.manuscript.read_text()
    candidate = comparison(tasks(sway(source)))
    assert r'15-site smoother' not in candidate
    if args.check:
        assert candidate == source, 'The generated BMIR table rows differ from the manuscript.'
        print('BMIR table rows match the manuscript.')
    else:
        (OUT / 'main.tex').write_text(candidate)
