"""Render the saved Step 1 and Step 2 results without recomputing any fits."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'
FIGURES.mkdir(exist_ok=True)
FONT = 'Times New Roman'
for weight in ['normal', 'bold']:
    path = font_manager.findfont(font_manager.FontProperties(family=FONT, weight=weight), fallback_to_default=False)
    assert font_manager.get_font(path).family_name == FONT

INK, MUTED, LINE = '#172f45', '#496074', '#d7e0e5'
TEAL, BLUE, GOLD = '#00756b', '#366da1', '#ac5027'
plt.rcParams.update({'font.family': FONT, 'font.size': 14, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': INK})
NAMES = dict(zero='Zero', frozen='GVHMR → WIMUSim', tilt='Corrected tilt', gain='Tilt + training gain', butter='Butterworth, 1 Hz', white='White noise', correlated='Correlated error', scale='+ Camera scale', personal='+ Personal sway', forward='Forward filter')
COLORS = dict(zero=MUTED, frozen=MUTED, tilt=BLUE, gain=TEAL, butter=TEAL, white=BLUE, correlated=BLUE, scale=BLUE, personal=BLUE, forward=GOLD)
MAIN = '0.1–3.5'


def save(fig, name):
    fig.savefig(FIGURES / (name + '.png'), dpi=200, bbox_inches='tight', pad_inches=.08, facecolor='white')
    plt.close(fig)


def heading(fig, title, note):
    fig.text(.015, .974, title, va='top', weight='bold', fontsize=20)
    fig.text(.015, .974 - .36 / fig.get_figheight(), note, va='top', color=MUTED, fontsize=14)


def bar_column(ax, data, column, title, fmt, maximum, show_names=False):
    rows = np.arange(len(data))
    ax.set_ylim(len(rows) - .45, -.55)
    ax.set_title(title, fontsize=15, weight='bold', color=INK, loc='left', pad=8)
    ax.set_yticks(rows, [NAMES[key] for key in data.index] if show_names else [])
    left = min(0., data[column].min() * 1.1)
    limit = maximum + (maximum - left) * .47
    ax.set_xlim(left, limit)
    ax.axvline(0, color=LINE, linewidth=1)
    for j, (key, value) in enumerate(data[column].items()):
        label = '—' if pd.isna(value) else format(value, fmt)
        if pd.notna(value):
            ax.barh(j, value, height=.38, color=COLORS[key], linewidth=0)
        ax.text(limit, j, label.replace('-', '−'), va='center', ha='right', fontsize=14)
    ax.set_xticks([])
    ax.tick_params(axis='y', length=0, pad=10)
    ax.spines[:].set_visible(False)


def step1(table):
    data = table[(table.channel == 'acc') & (table.condition == 'eyes_closed') & (table.band == MAIN)].set_index('method')
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 3.55))
    fig.subplots_adjust(left=.216, right=.985, bottom=.04, top=.68, wspace=.14)
    heading(fig, 'Step 1    Baseline accuracy for lumbar AP acceleration', f'Eyes closed   ·   {data.scored.iloc[0]} participants   ·   {MAIN} Hz   ·   Participant medians')
    bar_column(axes[0], data, 'median_rmse', 'RMSE (m/s²)', '.4f', data.median_rmse.max(), True)
    bar_column(axes[1], data, 'median_r', 'Correlation', '.3f', 1.)
    save(fig, 'step1_baselines')


def pitch_audit():
    raw = pd.read_csv(RESULTS / 'pitch_axis.csv')
    table = raw.groupby('site').passed.agg(['sum', 'size']).loc[['lumbar', 'sternum', 'thigh', 'shin']]
    fig, ax = plt.subplots(figsize=(8.8, 3.4))
    fig.subplots_adjust(left=.16, right=.98, top=.73, bottom=.07)
    heading(fig, 'Pitch-axis check on development recordings', f'{raw.passed.sum()} of {len(raw)} sensor–clip pairs passed   ·   Required pass rate 80%')
    for j, row in enumerate(table.itertuples()):
        ax.barh(j, row.size, color='#e6edf1', height=.5)
        ax.barh(j, row.sum, color=TEAL if row.sum >= .8 * row.size else BLUE, height=.5)
        ax.text(10.3, j, f'{row.sum} / {row.size}', va='center')
    ax.axvline(8, color=GOLD, linestyle='--', linewidth=1.5)
    ax.set_yticks(np.arange(len(table)), table.index.str.title())
    ax.set(xlim=(0, 11.7), ylim=(3.45, -.55), xticks=[])
    ax.spines[:].set_visible(False)
    ax.tick_params(axis='y', length=0, pad=9)
    save(fig, 'pitch_axis')


def step2(table):
    data = table[(table.channel == 'acc') & (table.condition == 'eyes_closed') & (table.band == MAIN)].set_index('method')
    fig, axes = plt.subplots(1, 5, figsize=(14.6, 5.15), gridspec_kw={'width_ratios': [1.24, 1., 1.72, 1.12, 1.12]})
    fig.subplots_adjust(left=.147, right=.992, top=.765, bottom=.125, wspace=.15)
    heading(fig, 'Step 2    Accuracy and 95% prediction intervals', f'Lumbar AP acceleration   ·   Eyes closed   ·   {data.scored.iloc[0]} participants   ·   {MAIN} Hz')
    bar_column(axes[0], data, 'median_rmse', 'RMSE (m/s²)', '.4f', data.median_rmse.max(), True)
    bar_column(axes[1], data, 'median_r', 'Correlation', '.3f', 1.)
    bar_column(axes[3], data, 'width', 'Width (m/s²)', '.3f', data.width.max())
    bar_column(axes[4], data, 'interval_score', 'Interval score', '.3f', data.interval_score.max())
    ax = axes[2]
    ax.set_title('Coverage (%)', loc='left', weight='bold', fontsize=15, color=INK, pad=8)
    left = min(85, 5 * np.floor(20 * data.coverage_lower.min()))
    span = 100 - left
    ax.axvspan(90, 98, color='#dcefe8')
    ax.axvline(95, color=TEAL, lw=1.2, ls='--')
    for j, (name, row) in enumerate(data.iterrows()):
        ax.plot([100 * row.coverage_lower, 100 * row.coverage_upper], [j, j], color=COLORS[name], lw=2)
        ax.scatter(100 * row.coverage, j, color=COLORS[name], s=48, zorder=3)
        ax.text(100 + .32 * span, j, f'{100 * row.coverage:.1f}', va='center', ha='right', fontsize=14)
    ax.set(xlim=(left, 100 + .34 * span), ylim=axes[0].get_ylim(), yticks=[], xticks=[left, 90, 95, 100])
    ax.spines[:].set_visible(False)
    ax.tick_params(labelsize=12, length=0)
    fig.text(.015, .01, 'RMSE and correlation are medians. Interval metrics are means. Shading marks the 90–98% target. Lines show 95% bootstrap intervals. Lower scores are better.', fontsize=13, color=MUTED)
    save(fig, 'step2_ablation')


def by_band(first, second, channel):
    data = pd.concat([first[first.method != 'gain'], second])
    data = data[data.channel.eq(channel)]
    label, unit = ('Lumbar AP acceleration', 'm/s²') if channel == 'acc' else ('Lumbar pitch rate', 'rad/s')
    fig, axes = plt.subplots(1, 4, figsize=(14., 6.35))
    fig.subplots_adjust(left=.165, right=.993, bottom=.04, top=.754, wspace=.085)
    heading(fig, label + ' by frequency band', 'Medians   ·   Eyes closed (31) and open (32)   ·   Bands in Hz   ·   Darker green means lower error or higher correlation. Orange marks negative correlation.')
    fields = ['median_rmse', 'median_r']
    for ax, (condition, metric) in zip(axes, [(c, m) for c in ('eyes_closed', 'eyes_open') for m in fields]):
        use = data[data.condition.eq(condition)]
        values = use.pivot(index='method', columns='band', values=metric).loc[list(NAMES), [MAIN, '0.1–1', '1–3.5', '<0.1']]
        rmse = metric == 'median_rmse'
        scale = Normalize(0., data[metric].max() if rmse else 1., clip=True)
        cmap = LinearSegmentedColormap.from_list('value', ['#f7fafb', '#9bccc7', '#095e59'])
        negative = LinearSegmentedColormap.from_list('negative', ['#f7fafb', '#f0c7aa', '#ae4b2a'])
        ax.set_title(condition.replace('_', ' ').capitalize() + '  ·  ' + (f'RMSE ({unit})' if rmse else 'Correlation'), fontsize=14, color=INK, weight='bold', pad=11)
        for j, row in enumerate(values.to_numpy()):
            for k, value in enumerate(row):
                strength = 1 - scale(value) if rmse else scale(abs(value))
                palette = negative if value < 0 else cmap
                face = palette(strength) if pd.notna(value) else '#f3f5f7'
                ax.add_patch(plt.Rectangle((k - .5, j - .5), 1, 1, facecolor=face, ec='white', lw=1.2))
                fmt = '.4f' if rmse and channel == 'pitch' else '.3f' if rmse else '.2f'
                text = format(value, fmt) if pd.notna(value) else '—'
                ax.text(k, j, '0.00' if text == '-0.00' else text, color='white' if strength > .77 else INK, ha='center', va='center', fontsize=12.5)
        ax.set(xlim=(-.5, 3.5), ylim=(len(values) - .5, -.5))
        ax.set_xticks(range(4), values.columns, fontsize=12)
        ax.set_yticks(range(len(values)), list(NAMES.values()) if ax == axes[0] else [])
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=5)
        ax.spines[:].set_visible(False)
    save(fig, 'bands_' + channel)


def coverage_detail():
    data = pd.read_csv(RESULTS / 'clips.csv')
    keep = (data.condition == 'eyes_closed') & (data.channel == 'acc') & (data.band == MAIN)
    data = data[keep & data.method.isin(['gain', 'correlated'])]
    model = data[data.method == 'correlated']
    avg, worst = model.coverage.mean(), model.coverage.min()
    fig, (ax, right) = plt.subplots(1, 2, figsize=(11.6, 4.8), gridspec_kw={'width_ratios': [1.1, 1.]})
    fig.subplots_adjust(left=.08, right=.99, bottom=.17, top=.755, wspace=.17)
    heading(fig, f'Correlated error    {avg:.1%} mean coverage, {worst:.1%} for one participant', f'Eyes closed   ·   Lumbar AP acceleration   ·   {MAIN} Hz   ·   {len(model)} participants')
    ax.axhline(95, color=MUTED, lw=1.1, ls='--', zorder=0)
    ax.set(xlim=(.12, .87), ylim=(0, 106), yticks=[0, 25, 50, 75, 95])
    ax.set_ylabel('Coverage (%)')
    ax.set_xlabel('Mean interval width (m/s²)')
    ax.tick_params(length=3, labelsize=12)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(LINE)
    ax.set_title('Each point is one recording', loc='left', fontsize=15, weight='bold', color=INK, pad=8)
    right.set_title('Mean interval score', loc='left', fontsize=15, weight='bold', color=INK, pad=8)
    for j, key in enumerate(['gain', 'correlated']):
        subset = data[data.method == key]
        color = COLORS[key]
        ax.scatter(subset.width, 100 * subset.coverage, color=color, ec='white', lw=.45, s=45, alpha=.83, label=NAMES[key])
        width, score = subset.width.mean(), subset.interval_score.mean()
        penalty = score - width
        right.barh(j, width, color=color, height=.33)
        right.barh(j, penalty, left=width, color='#e5b28f', height=.33)
        right.text(0, j - .24, NAMES[key], color=color, va='bottom', weight='bold', fontsize=14)
        right.text(width / 2, j, f'{width:.3f}', color='white', ha='center', va='center', fontsize=13)
        right.text(width + penalty / 2, j, f'{penalty:.3f}', ha='center', va='center', fontsize=13)
        right.text(score + .05, j, f'{score:.3f}', weight='bold', va='center')
    ax.legend(loc='center right', frameon=False, fontsize=13, handletextpad=.35)
    right.set(xlim=(0, 1.82), ylim=(1.52, -.62), xticks=[], yticks=[])
    right.spines[:].set_visible(False)
    right.text(.0, .008, 'Score = width + penalty for missed samples', transform=right.transAxes, fontsize=13, color=MUTED)
    save(fig, 'step2_coverage')


def example():
    scores = pd.read_csv(RESULTS / 'clips.csv')
    mask = (scores.condition == 'eyes_closed') & (scores.channel == 'acc') & (scores.band == MAIN)
    final = scores[mask & (scores.method == 'personal')].sort_values('rmse')
    clip = final.iloc[len(final) // 2].clip_id
    comparison = scores[mask & (scores.clip_id == clip)].set_index('method')
    fig, axes = plt.subplots(3, 1, figsize=(11., 7.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.986, top=.804, bottom=.105, hspace=.26)
    heading(fig, 'Lumbar acceleration in a held-out recording', f'Eyes closed   ·   {MAIN} Hz   ·   Recording with median RMSE for the final smoother')
    with np.load(RESULTS / 'waveforms' / (clip + '.npz')) as data:
        t = data['time'] - data['time'][0]
        for ax, key, name in zip(axes, ['gain', 'correlated', 'personal'], ['Tilt + training gain', 'Correlated error', 'Final smoother']):
            x, half = data[key][:, 0, 0], data[key + '_half95'][:, 0, 0]
            ax.fill_between(t, x - half, x + half, color='#cde7e3', linewidth=0, label='95% prediction interval')
            ax.plot(t, data['actual'][:, 0, 0], color=INK, lw=1.25, label='Measured IMU')
            ax.plot(t, x, color=GOLD, lw=1.35, label='Prediction')
            ax.set_title(name, loc='left', color=INK, weight='bold', fontsize=14, pad=4)
            row = comparison.loc[key]
            ax.set_title(f'Coverage {100 * row.coverage:.1f}%     Width {row.width:.3f} m/s²', loc='right', color=MUTED, fontsize=13, pad=4)
            ax.spines[['top', 'right']].set_visible(False)
            ax.spines[['left', 'bottom']].set_color(LINE)
            ax.tick_params(length=3, labelsize=12)
            ax.set_xlim(t[0], t[-1])
    axes[-1].set_xlabel('Time (s)', fontsize=15)
    axes[1].set_ylabel('AP acceleration (m/s²)', fontsize=15)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc='upper center', bbox_to_anchor=(.53, .904), ncol=3, fontsize=13, frameon=False)
    save(fig, 'step2_example')


if __name__ == '__main__':
    first = pd.read_csv(RESULTS / 'step1.csv')
    step1(first)
    pitch_audit()
    if (RESULTS / 'step2.csv').exists():
        second = pd.read_csv(RESULTS / 'step2.csv')
        step2(second)
        example()
        coverage_detail()
        for channel in ['acc', 'pitch']:
            by_band(first, second, channel)
