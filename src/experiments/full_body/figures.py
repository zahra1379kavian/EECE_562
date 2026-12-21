"""Render only PNGs. All traces, points, intervals and colored cells come from the saved results."""
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np
import pandas as pd

from evaluate import CHANNELS, COURSE, TASKS
from inputs import HERE, OUT
from spectral import ORIGINAL

FONT = 'Times New Roman'
assert font_manager.FontProperties(fname=font_manager.findfont(FONT, fallback_to_default=False)).get_name() == FONT
INK, BLUE, TEAL, RUST, GRAY = '#182f42', '#015a9b', '#087b72', '#b84719', '#617282'
STYLE = {'font.family':FONT, 'mathtext.fontset':'stix', 'text.color':INK, 'font.size':13, 'axes.labelsize':14, 'axes.titlepad':7, 'axes.titlesize':15, 'xtick.labelsize':12, 'ytick.labelsize':12}
mpl.rcParams.update(STYLE | {'axes.edgecolor':GRAY, 'axes.labelcolor':INK, 'xtick.color':INK, 'ytick.color':INK, 'axes.spines.right':False, 'axes.spines.top':False, 'legend.frameon':False, 'legend.fontsize':12, 'axes.linewidth':.7})
SITES = [7507, 7490, 6360, 7457, 7461, 7468, 7467, 7449, 7445, 6306, 6307, 7450, 7464, 7469, 7452]
LABELS = ['Forehead', 'Sternum', 'Lumbar', 'L upper arm', 'R upper arm', 'L wrist', 'R wrist', 'L hand', 'R hand', 'L thigh', 'R thigh', 'L shank', 'R shank', 'L foot', 'R foot']
TASK_LABELS = ['Walk', '360° turn', 'Chair rise', 'TUG', 'Eyes open', 'Eyes closed']
TRACES = np.load(OUT / 'traces.npz')
FIG = HERE / 'figures'


def save(fig, name):
    fig.savefig(FIG / ('ssm_' + name + '.png'), dpi=320, bbox_inches='tight', pad_inches=.045, facecolor='white')
    plt.close(fig)


def grid(ax, direction='y'):
    ax.grid(axis=direction, lw=.6, color='#dce3e7')
    ax.set_axisbelow(True)
    ax.tick_params(length=3)


def overview():
    fig = plt.figure(figsize=(12, 2.98))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 12), ylim=(0, 3))
    ax.axis('off')
    ax.text(.93, 2.81, '15 IMU sites', ha='center', weight='bold', fontsize=16)
    ax.text(3.18, 2.81, 'Video inputs', ha='center', weight='bold', fontsize=16)
    ax.text(6.15, 2.81, 'State estimation', ha='center', weight='bold', fontsize=16)
    ax.text(9.98, 2.81, 'Six channels · lumbar example', ha='center', weight='bold', fontsize=16)
    ax.add_patch(Circle((.93, 2.39), .155, fc='#e0e8ed', ec=GRAY, lw=1.3))
    ax.plot([.93, .93], [2.22, 1.28], color=GRAY, lw=3)
    dots = [(.93, 2.46), (.93, 1.99), (.93, 1.48)]
    for sign in [-1, 1]:
        limb = np.array([[0, 2.1], [.32, 2.06], [.46, 1.66], [.58, 1.28], [.61, 1.13]])
        leg = np.array([[0, 1.29], [.17, 1.29], [.2, .7], [.23, .15], [.38, .095]])
        for path in (limb, leg):
            ax.plot(.93 + sign * path[:, 0], path[:, 1], lw=3, color=GRAY, solid_capstyle='round')
        dots.extend([(.93 + sign*x, y) for x, y in [(.39, 1.86), (.58, 1.28), (.61, 1.13), (.185, 1.), (.215, .43), (.32, .117)]])
    ax.scatter(*zip(*dots), s=54, edgecolor='white', lw=1., color=BLUE, zorder=3)
    for start, end in [(1.68, 2.04), (4.28, 4.75), (7.54, 8.06)]:
        ax.add_patch(FancyArrowPatch((start, 1.41), (end, 1.41), arrowstyle='-|>', mutation_scale=16, color=GRAY, lw=1.3))
    for y, label, line in [(2.18, 'GVHMR', '3D pose'), (1., 'AllTracker', '2D displacements')]:
        ax.text(3.18, y, label, ha='center', color=BLUE, weight='bold', fontsize=15)
        ax.text(3.18, y - .33, line, ha='center', fontsize=14)
    ax.text(6.15, 2.19, 'Position and derivatives', ha='center', fontsize=14)
    ax.text(6.15, 1.74, r'$\mathbf{x}_s=(\mathbf{p}_s,\mathbf{v}_s,\mathbf{a}_s)$', ha='center', fontsize=19, color=BLUE)
    ax.plot([4.97, 7.33], [1.42, 1.42], lw=.8, color='#b7c7d1')
    ax.text(6.15, .99, 'Segment orientation', ha='center', fontsize=14)
    ax.text(6.15, .51, r'$R_s\in\mathrm{SO}(3)$', ha='center', fontsize=19, color=BLUE)
    t = TRACES['time'] - TRACES['time'][0]
    for index, label in enumerate(['Specific force (m/s²)', 'Angular velocity (rad/s)']):
        y = 1.54 if not index else .205
        a = fig.add_axes([.715, y/3, .274, .245])
        for k, color in enumerate([BLUE, RUST, TEAL]):
            a.plot(t, TRACES['6360'][:, 2, 3*index+k], c=color, lw=1.1, label='xyz'[k])
        a.set_xlim(0, t[-1])
        a.set_xticks([0, 10, 20], [] if not index else ['0', '10', '20 s'])
        a.set_title(label, fontsize=13, loc='left', pad=3)
        a.tick_params(labelsize=11, length=2, pad=2)
        a.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3, symmetric=True))
        if index == 0:
            a.legend(loc='lower right', ncol=3, bbox_to_anchor=(1.04, .95), handlelength=.85, handletextpad=.25, columnspacing=.6, borderpad=0)
    save(fig, 'overview')


def lumbar():
    fig, ax = plt.subplots(figsize=(5.7, 3.25))
    old = pd.read_csv(ORIGINAL / 'frequency.csv').query("condition=='eyes_closed' and method=='personal' and channel=='acc'")
    new = pd.read_csv(OUT / 'lumbar_frequency.csv').query("condition=='eyes_closed' and channel=='ax'")
    ax.plot(old.hz, old.expected, color=GRAY, ls='--', label='Lumbar expected')
    ax.plot(old.hz, old.actual, color=BLUE, label='Lumbar measured')
    ax.plot(new.hz, new.coherence, color=RUST, label='15-site measured')
    ax.axhline(old.max_chance95.iloc[0], color=INK, ls=':', lw=1.5, label='Lumbar timing control')
    ax.set(xlim=(.1, 3.5), ylim=(0, .62), xlabel='Frequency (Hz)', ylabel='Squared coherence')
    ax.legend(loc='upper right', borderpad=.1, labelspacing=.25, handlelength=1.6)
    grid(ax)
    save(fig, 'frequency')
    fig, ax = plt.subplots(figsize=(5.7, 3.05))
    values = pd.read_csv(ORIGINAL / 'rendered_quartiles.csv').query('mm>0 and quantile==0.5')
    for mm, color, symbol in zip([1, 5, 20], [GRAY, TEAL, BLUE], ['o', 's', '^']):
        x = values[values.mm == mm]
        ax.plot(x.hz, 100*x.gain, marker=symbol, color=color, label=f'{mm} mm', ms=5)
    ax.set(xlabel='Frequency (Hz)', ylabel='Recovered amplitude (%)', ylim=(-3, 105), xticks=x.hz)
    ax.set_xticklabels([f'{v:g}' for v in x.hz])
    ax.legend(ncol=3, loc='upper right', handlelength=1.25, borderpad=.1, columnspacing=.9)
    grid(ax)
    save(fig, 'rendered')
    fig, ax = plt.subplots(figsize=(5.7, 3.25))
    old = pd.read_csv(COURSE / 'clips.csv').query("condition=='eyes_closed' and channel=='acc' and band=='0.1–3.5'")
    new = pd.read_csv(OUT / 'intervals_by_person.csv.gz').query("condition=='eyes_closed' and channel=='ax' and sensor==6360")
    for d, name, color, marker in [(old[old.method == 'forward'], 'Lumbar filter', BLUE, 'o'), (old[old.method == 'gain'], 'Calibrated lean', GRAY, 's'), (new, '15-site smoother', RUST, '^')]:
        ax.scatter(d.width, 100*d.coverage, s=32, alpha=.84, marker=marker, lw=.4, ec='white', c=color, label=name)
    ax.axhspan(90, 98, color=TEAL, alpha=.09)
    ax.set(xlim=(.15, 1.9), ylim=(18, 104), xlabel='Mean interval width (m/s²)', ylabel='Coverage (%)', yticks=[20, 40, 60, 80, 100])
    ax.legend(loc='lower right', handletextpad=.35)
    grid(ax)
    save(fig, 'coverage')
    fig, ax = plt.subplots(figsize=(6.2, 3.35))
    t = TRACES['time'] - TRACES['time'][0]
    old, half = TRACES['lumbar'], TRACES['half']
    ax.fill_between(t, old-half, old+half, color=BLUE, alpha=.11)
    for x, label, color in [(TRACES['6360'][:, 0, 0], 'Worn', INK), (old, 'Lumbar', BLUE), (TRACES['6360'][:, 2, 0], '15-site', RUST)]:
        ax.plot(t, x, label=label, color=color, lw=1.45)
    ax.set(xlim=(0, t[-1]), xlabel='Time (s)', ylabel='AP specific force (m/s²)')
    ax.legend(loc='lower center', bbox_to_anchor=(.5, .97), ncol=3, columnspacing=1.15)
    grid(ax)
    save(fig, 'traces')


def heatmap():
    source = pd.read_csv(OUT / 'sway_sites.csv').query("method=='state' and band=='main'")
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 6.4), gridspec_kw=dict(wspace=.075))
    cm = LinearSegmentedColormap.from_list('correlation', ['#b84921', '#fffdf8', '#005594'])
    for j, ax in enumerate(axes):
        cond = ['eyes_closed', 'eyes_open'][j]
        matrix = source[source.condition == cond].pivot(index='sensor', columns='channel', values='r').loc[SITES, CHANNELS].to_numpy()
        ax.imshow(matrix, aspect='auto', cmap=cm, norm=TwoSlopeNorm(0, -.3, .7))
        ax.set_xticks(range(6), [r'$f_x$', r'$f_y$', r'$f_z$', r'$\omega_x$', r'$\omega_y$', r'$\omega_z$'], fontsize=15)
        ax.set_yticks(range(15), LABELS if j == 0 else [])
        ax.xaxis.tick_top()
        ax.set_title(['Eyes closed', 'Eyes open'][j], fontweight='bold', pad=9)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.axvline(2.5, color='white', lw=3)
        for k in [2.5, 8.5]:
            ax.axhline(k, color='white', lw=2)
        for (r, c), v in np.ndenumerate(matrix):
            label = f'{v:.2f}'.replace('-0.00', '0.00').replace('-', '−')
            ax.text(c, r, label, ha='center', va='center', fontsize=12, color='white' if v > .43 or v < -.17 else INK)
    save(fig, 'axes')


def benchmark():
    data = pd.read_csv(OUT / 'benchmark.csv')
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.7), gridspec_kw=dict(hspace=.46, wspace=.14))
    methods = [('body', 'Body', 'o', GRAY), ('routed', 'Router', 'D', BLUE), ('state', '15-site smoother', 's', RUST), ('pose2imu', 'POSE2IMU', '^', TEAL), ('flat', 'Measured RMS', '|', INK)]
    for row, scope in enumerate(['expanded', 'generators']):
        for col, (signal, unit) in enumerate([('Accelerometer', 'm/s²'), ('Gyroscope', '°/s')]):
            ax = axes[row, col]
            g = data[(data.scope == scope) & (data.signal == signal)]
            for j, (method, label, symbol, color) in enumerate(methods):
                frame = g[g.method == method]
                if frame.empty:
                    continue
                frame = frame.set_index('condition').loc[TASKS]
                x = frame['median']
                y = np.arange(6) + .155 * (j - 1.5)
                if method == 'flat':
                    ax.vlines(x, np.arange(6)-.38, np.arange(6)+.38, colors=INK, lw=1.3)
                else:
                    ax.errorbar(x, y, xerr=[x-frame.lower, frame.upper-x], fmt=symbol, color=color, markersize=5.8, lw=1.3, capsize=2)
            ax.set_xscale('log')
            ax.set_yticks(range(6), TASK_LABELS if col == 0 else [])
            ax.set_ylim(5.53, -.58)
            label = 'All clips' if row == 0 else 'Matched windows'
            ax.set_title(f'{label}  ·  {signal} ({unit})')
            ticks = [.03, .1, .3, 1, 3] if not col else [.5, 1, 3, 10, 30, 80]
            ax.set_xticks(ticks, [f'{x:g}' for x in ticks])
            ax.tick_params(which='minor', length=0)
            grid(ax, 'x')
    handles = [Line2D([], [], ls='none', marker=m, color=c, ms=9 if m == '|' else 7, label=l) for _, l, m, c in methods]
    fig.legend(handles=handles, ncol=5, loc='lower center', bbox_to_anchor=(.51, -.005), columnspacing=1.25, handletextpad=.3, fontsize=13)
    save(fig, 'benchmark')


def features():
    data = pd.read_csv(OUT / 'feature_agreement.csv').query('n>=10')
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.2), gridspec_kw=dict(wspace=.13))
    groups = [('Timing', t) for t in TASKS[:4]] + [('Sensor coordination', t) for t in TASKS[:4]] + [(f, t) for f in ['Sway magnitude', 'Sway frequency & shape', 'Sway complexity'] for t in TASKS[4:]]
    labels = [f.replace('Sensor coordination', 'Coordination').replace('Sway frequency & shape', 'Frequency and shape') + ' · ' + TASK_LABELS[TASKS.index(t)] for f, t in groups]
    for j, ax in enumerate(axes):
        for shift, (name, label, symbol, color) in enumerate([('body', 'Body', 'o', GRAY), ('routed', 'Router', 'D', BLUE), ('state', '15-site smoother', 's', RUST)]):
            medians = [data[(data.family == family) & (data.condition == t)][name + ('_r' if j else '')].median() for family, t in groups]
            ax.scatter(medians, np.arange(len(groups)) + (shift-1)*.18, c=color, marker=symbol, s=29, label=label)
        ax.set(xlim=(-.21, 1.02), ylim=(len(groups)-.55, -.55), xticks=[-.2, 0, .25, .5, .75, 1])
        ax.set_yticks(range(len(groups)), [] if j else labels)
        ax.set_title(['Median ICC(A,1)', 'Median Pearson correlation'][j])
        ax.axvline(0, color=GRAY, lw=.9, zorder=0)
        for start in [3.5, 7.5, 9.5, 11.5]:
            ax.axhline(start, color='#d9e2e7', lw=.8)
        grid(ax, 'x')
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc='lower center', bbox_to_anchor=(.5, -.04), handletextpad=.35)
    save(fig, 'features')


def differences():
    table = pd.read_csv(OUT / 'paired_features.csv').query("method=='state'").reset_index(drop=True)
    labels = ['Cadence', 'L stride time', 'R stride time', 'L gait speed', 'L stride time CV', 'L turn duration', 'R turn duration', 'L peak speed', 'R peak speed', 'Five rises', 'TUG turn', 'Sway RMS, open', 'Sway RMS, closed']
    assert len(table) == len(labels)
    fig, ax = plt.subplots(figsize=(5.9, 4.65))
    ax.axvline(0, color=GRAY, lw=1, ls='--')
    x = table.icc_difference
    ax.errorbar(x, np.arange(len(x)), xerr=[x-table.icc_diff_lower, table.icc_diff_upper-x], fmt='o', color=BLUE, ms=4.7, capsize=2, lw=1.2)
    ax.set_yticks(range(len(x)), labels)
    ax.invert_yaxis()
    ax.set_xlabel('ICC change from body alone')
    grid(ax, 'x')
    save(fig, 'differences')
    values = pd.read_csv(OUT / 'ap_values.csv')
    fig, axes = plt.subplots(3, 2, figsize=(6.35, 6.0), gridspec_kw=dict(wspace=.38, hspace=.33), sharey='col', sharex='col')
    for i, metric in enumerate(['RMS', 'Power']):
        g = values[(values.condition == 'eyes_closed') & (values.metric == metric)]
        for j, (key, name) in enumerate([('gain', 'Calibrated lean'), ('personal', 'Lumbar smoother'), ('state', '15-site smoother')]):
            ax = axes[j, i]
            mean = (g[key] + g.actual) / 2
            diff = g[key] - g.actual
            bias, half = diff.mean(), 1.96 * diff.std()
            ax.axhline(0., color='#aab7c0', lw=.8)
            for value in [bias - half, bias + half]:
                ax.axhline(value, color=GRAY, ls='--', lw=1.)
            ax.axhline(bias, color=RUST, lw=1.25)
            ax.scatter(mean, diff, c=BLUE, s=19, lw=.35, edgecolor='white')
            if not j:
                ax.set_title('RMS (m/s²)' if not i else 'Power (m²/s$^4$)')
            if not i:
                ax.set_ylabel(name, fontsize=13)
            if j == 2:
                ax.set_xlabel('Pair mean')
            ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
            ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    save(fig, 'agreement')


if __name__ == '__main__':
    FIG.mkdir(exist_ok=True)
    overview()
    lumbar()
    heatmap()
    benchmark()
    features()
    differences()
