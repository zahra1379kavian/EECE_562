"""Make PNGs from the verified course tables and the matched tracker comparisons."""

from inputs import ROOT, OUTPUT
import figures as fig
from figures import BLUE, GOLD, INK, LINE, MAIN, MUTED, TEAL, np, pd, plt

RESULTS = OUTPUT['alltracker']
fig.RESULTS = RESULTS
fig.FIGURES = ROOT / 'figures'
fig.FIGURES.mkdir(exist_ok=True)
METHODS = ['gain', 'butter', 'white', 'correlated', 'scale', 'personal', 'forward']
LABELS = [fig.NAMES[key] for key in METHODS]


def tracker_comparison(table):
    primary = table[(table.band == MAIN) & (table.channel == 'acc')]
    chart, axes = plt.subplots(1, 4, figsize=(13.8, 5.55))
    chart.subplots_adjust(left=.16, right=.989, bottom=.148, top=.73, wspace=.155)
    fig.heading(chart, 'Matched trackers    Lumbar AP acceleration', 'Participant medians   ·   0.1–3.5 Hz   ·   Identical camera views, patches, time windows and filters')
    metrics = ['median_rmse', 'median_r']
    for ax, (condition, metric) in zip(axes, [(cond, m) for cond in ['eyes_closed', 'eyes_open'] for m in metrics]):
        part = primary[primary.condition.eq(condition)]
        part = part.pivot(index='method', columns='source', values=metric).loc[METHODS, ['lk', 'alltracker']]
        error = metric == 'median_rmse'
        maximum = primary[primary.source.isin(part.columns) & primary.method.isin(METHODS)][metric].max()
        low = 0 if error else min(0., primary[primary.source.isin(part.columns) & primary.method.isin(METHODS)][metric].min())
        high = maximum * 1.06 if error else 1.
        span = high - low
        ax.set_xlim(low, high + span * .57)
        ax.set_ylim(len(part) - .5, -.5)
        title = ('Closed' if condition == 'eyes_closed' else 'Open') + ('  ·  RMSE (m/s²)' if error else '  ·  Correlation')
        ax.set_title(title, loc='left', color=INK, weight='bold', pad=8, fontsize=14)
        ax.axvline(0., color=LINE, lw=1.)
        for j, (name, color, offset) in enumerate([('alltracker', TEAL, -.17), ('lk', BLUE, .17)]):
            values = part[name].to_numpy()
            ax.barh(np.arange(len(values)) + offset, values, height=.25, color=color, label='AllTracker' if j == 0 else 'Lucas–Kanade')
            for i, val in enumerate(values):
                number = format(val, '.4f' if error else '.3f').replace('-', '−')
                ax.text(high + .55 * span, i + offset, number, va='center', ha='right', color=color, fontsize=12.5)
        ax.set_yticks(range(len(part)), LABELS if ax == axes[0] else [])
        ax.tick_params(length=0, pad=9)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
    chart.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc='lower center', bbox_to_anchor=(.5, -.016), frameon=False)
    fig.save(chart, 'matched_trackers')


def dl_comparison(table):
    data = table[(table.band == MAIN) & (table.channel == 'acc') & table.condition.eq('eyes_closed')]
    keys = [('alltracker', 'frozen'), ('dl', 'router'), ('dl', 'router_corrected'), ('alltracker', 'gain'), ('alltracker', 'correlated'), ('alltracker', 'personal')]
    data = data.set_index(['source', 'method']).loc[keys]
    data.index = data.index.get_level_values('method')
    fig.NAMES.update(router='DL router, as saved', router_corrected='DL router, corrected sign', correlated='Correlated error', personal='Final smoother')
    fig.COLORS.update(router=GOLD, router_corrected=MUTED)
    chart, axes = plt.subplots(1, 2, figsize=(10.8, 4.6))
    chart.subplots_adjust(left=.236, right=.985, bottom=.04, top=.744, wspace=.18)
    fig.heading(chart, 'AllTracker    Earlier virtual IMUs and state-space estimates', 'Lumbar AP acceleration   ·   Eyes closed   ·   31 participants   ·   0.1–3.5 Hz   ·   Medians')
    fig.bar_column(axes[0], data, 'median_rmse', 'RMSE (m/s²)', '.4f', data.median_rmse.max(), True)
    fig.bar_column(axes[1], data, 'median_r', 'Correlation', '.3f', 1.)
    fig.save(chart, 'dl_comparison')


def paired_errors():
    between = pd.read_csv(RESULTS / 'paired_comparisons.csv')
    between = between.query("(reference_source == 'lk' and reference_method == 'personal') or reference_method == 'router_corrected'")
    within = pd.read_csv(RESULTS / 'paired_bootstrap.csv').query("reference == 'gain'")
    within = within.rename(columns={'reference': 'reference_method', 'mean_change': 'mean_difference'})
    table = pd.concat([between, within], ignore_index=True)
    rows = table.query("channel == 'acc' and method == 'personal' and metric == 'rmse' and band == @MAIN")
    keys = ['router_corrected', 'personal', 'gain']
    labels = ['DL router, corrected sign', 'Matched LK smoother', 'AllTracker calibrated tilt']
    chart, ax = plt.subplots(figsize=(12.2, 4.65))
    chart.subplots_adjust(left=.225, right=.705, bottom=.24, top=.694)
    fig.heading(chart, 'AllTracker    Does the final smoother reduce error?', 'Lumbar AP acceleration   ·   0.1–3.5 Hz   ·   Mean paired RMSE difference and 95% participant bootstrap interval')
    ax.axvline(0., color=MUTED, ls='--', lw=1.25)
    for index, (condition, color) in enumerate([('eyes_closed', TEAL), ('eyes_open', BLUE)]):
        part = rows[rows.condition.eq(condition)].set_index('reference_method').loc[keys]
        y = np.arange(len(keys)) + (index - .5) * .34
        label = ('Eyes closed' if index == 0 else 'Eyes open') + f' ({part.n.iloc[0]})'
        ax.hlines(y, part.lower, part.upper, color=color, linewidth=2.)
        ax.scatter(part.mean_difference, y, s=58, color=color, zorder=3, label=label)
        for pos, row in zip(y, part.itertuples()):
            text = f'{row.mean_difference:+.4f}   [{row.lower:+.4f}, {row.upper:+.4f}]'
            ax.text(1.04, pos, text.replace('-', '−'), transform=ax.get_yaxis_transform(), color=color, va='center', fontsize=13.5)
    ax.set_yticks(range(3), labels)
    ax.set(ylim=(2.45, -.45), xlim=(-.035, .015), xticks=[-.03, -.02, -.01, 0., .01])
    ax.set_xlabel('AllTracker smoother RMSE minus reference RMSE (m/s²)', labelpad=7)
    ax.spines[['top', 'left', 'right']].set_visible(False)
    ax.spines['bottom'].set_color(LINE)
    ax.tick_params(length=0, pad=7)
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.), frameon=False, ncol=2, borderaxespad=.1, handletextpad=.1)
    chart.text(.015, .015, 'Negative values favor the AllTracker smoother. Intervals that cross zero leave the direction of the difference uncertain.', fontsize=13, color=MUTED)
    fig.save(chart, 'paired_rmse')


def intervals():
    table = pd.read_csv(RESULTS / 'clips.csv')
    main = table[(table.band == MAIN) & (table.channel == 'acc') & table.condition.eq('eyes_closed')]
    chart, axes = plt.subplots(1, 3, figsize=(14.6, 4.75), sharey=True)
    chart.subplots_adjust(left=.065, right=.986, bottom=.19, top=.74, wspace=.11)
    fig.heading(chart, 'AllTracker    Coverage varies across participants', 'Lumbar AP acceleration   ·   Eyes closed   ·   0.1–3.5 Hz   ·   Each point represents one participant')
    for ax, name in zip(axes, ['correlated', 'personal', 'forward']):
        pair = main[main.method.isin(['gain', name])]
        for person, group in pair.groupby('subject'):
            ax.plot(group.width, group.coverage * 100, color=LINE, lw=.7, zorder=1)
        ax.axhline(95, color=MUTED, linestyle='--', lw=1.)
        model = 'Final smoother' if name == 'personal' else fig.NAMES[name]
        for key, color, label in [('gain', TEAL, 'Calibrated tilt'), (name, fig.COLORS[name], model)]:
            part = pair[pair.method.eq(key)]
            ax.scatter(part.width, part.coverage * 100, color=color, s=40, edgecolor='white', lw=.4, alpha=.87, zorder=3, label=label)
        ax.set_ylim(0, 105)
        ax.set_yticks([0, 25, 50, 75, 95])
        ax.set_xlabel('Mean interval width (m/s²)')
        ax.set_xlim(left=0)
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color(LINE)
        ax.tick_params(labelsize=12)
        ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.), frameon=False, ncol=2, fontsize=13, handletextpad=.2, columnspacing=.85, borderaxespad=.1)
    axes[0].set_ylabel('95% interval coverage (%)')
    chart.text(.015, .01, 'Lines join results for the same participant. The dashed line marks 95% coverage. Width scales differ across panels.', fontsize=13, color=MUTED)
    fig.save(chart, 'step2_coverage')


def main():
    first = pd.read_csv(RESULTS / 'step1.csv')
    second = pd.read_csv(RESULTS / 'step2.csv')
    table = pd.read_csv(RESULTS / 'comparison.csv')
    tracker_comparison(table)
    paired_errors()
    intervals()
    original_heading = fig.heading
    fig.heading = lambda chart, title, note: original_heading(chart, title, 'AllTracker   ·   ' + note)
    fig.step1(first)
    fig.pitch_audit()
    fig.step2(second)
    fig.example()
    for channel in ['acc', 'pitch']:
        fig.by_band(first, second, channel)
    fig.heading = original_heading
    dl_comparison(table)


if __name__ == '__main__':
    main()
