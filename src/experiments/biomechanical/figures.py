"""Render only PNGs. All traces, points, intervals and colored cells come from the saved results."""
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

from evaluate import CHANNELS, COURSE, TASKS
from report_layout import SITES, LABELS
from inputs import HERE, OUT
from spectral import ORIGINAL

FONT = 'Times New Roman'
assert font_manager.FontProperties(fname=font_manager.findfont(FONT, fallback_to_default=False)).get_name() == FONT
INK, BLUE, TEAL, RUST, GRAY = '#182f42', '#015a9b', '#087b72', '#b84719', '#617282'
STYLE = {'font.family':FONT, 'mathtext.fontset':'stix', 'text.color':INK, 'font.size':13, 'axes.labelsize':14, 'axes.titlepad':7, 'axes.titlesize':15, 'xtick.labelsize':12, 'ytick.labelsize':12}
mpl.rcParams.update(STYLE | {'axes.edgecolor':GRAY, 'axes.labelcolor':INK, 'xtick.color':INK, 'ytick.color':INK, 'axes.spines.right':False, 'axes.spines.top':False, 'legend.frameon':False, 'legend.fontsize':12, 'axes.linewidth':.7})
TASK_LABELS = ['Walk', '360° turn', 'Chair rise', 'TUG', 'Eyes open', 'Eyes closed']
TRACES = np.load(OUT / 'traces.npz')
FIG = HERE / 'figures'


def save(fig, name):
    fig.savefig(FIG / ('bayes_' + name + '.png'), dpi=320, bbox_inches='tight', pad_inches=.045, facecolor='white')
    plt.close(fig)


def grid(ax, direction='y'):
    ax.grid(axis=direction, lw=.6, color='#dce3e7')
    ax.set_axisbelow(True)
    ax.tick_params(length=3)


def overview():
    # Each trace is from the same standing trial, with one line per camera for the inputs.
    name = next((OUT / 'grid').glob('Sub017*eyes_closed*')).name
    video = np.load(COURSE / 'inputs' / name)['video'][::3]
    t = TRACES['time'] - TRACES['time'][0]
    half = np.load(OUT / 'intervals' / name)['lumbar_half95']
    traces = TRACES['6360'][:, 2][:, [0, 4]]
    fig = plt.figure(figsize=(13, 3.7))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 13), ylim=(0, 3.7))
    ax.axis('off')
    for x, name in [(.95, 'Video'), (3.29, 'Point tracks'), (6.09, 'Bayesian smoother'), (8.42, '15 sites'), (11.35, 'Lumbar example')]:
        ax.text(x, 3.43, name, ha='center', weight='bold', fontsize=17)
    for x, y in [(1.76, 2.13), (4.36, 4.80), (7.18, 7.56), (9.23, 9.66)]:
        ax.add_patch(FancyArrowPatch((x, 1.72), (y, 1.72), arrowstyle='-|>', mutation_scale=16, color=INK, lw=1.5))
    shades = [BLUE, RUST, TEAL]
    for k in [.20, .10, 0.]:
        ax.add_patch(FancyBboxPatch((.19+k,.51+k), 1.22, 2.40, boxstyle='round,pad=0.03,rounding_size=.08', facecolor='#f2f6f9', ec='#a4b6c5' if k else GRAY, lw=1.1))
    ax.add_patch(Circle((.86, 2.53), .18, fc=GRAY))
    ax.plot([.78,.67,.75,.70,1.00], [2.22,1.66,1.18,.71,.71], color=GRAY, lw=7, solid_capstyle='round')
    ax.plot([.78,1.01,.94], [2.15,1.86,1.5], color='#95a8b8', lw=4, solid_capstyle='round')
    for j, (label, ch, x, y) in enumerate([('Upper trunk',2,.78,2.22), ('Pelvis',1,.67,1.66), ('Shin',0,.72,.94)]):
        ax.scatter(x, y, color=shades[j], s=93, edgecolor='white', linewidth=1.5, zorder=3)
        val = video[:, :, ch]
        level = 2.61 - .97 * j
        ax.text(3.25, level+.30, label, ha='center', fontsize=14)
        ax.plot(np.linspace(2.18, 4.29, len(val)), level + .26 * val / np.nanmax(abs(val)), lw=1.05, color=shades[j], alpha=.87)
    ax.text(.90,.11,'3D pose', ha='center', fontsize=14)
    ax.text(3.25,.11,'Three views', ha='center', fontsize=14)
    ax.add_patch(FancyBboxPatch((4.83,.54),2.32,2.49,boxstyle='round,pad=0.04,rounding_size=.12',facecolor='#eff5fa',ec=BLUE,lw=1.2))
    for y, label in [(2.72,'Segment angles'), (1.58,'Force and rate')]:
        ax.text(6.,y,label,ha='center',fontsize=15)
    ax.text(6.,2.15,r'$\mathbf{q},\ \dot{\mathbf{q}},\ \ddot{\mathbf{q}}$',ha='center',fontsize=23,color=BLUE)
    ax.plot([5.03,6.96],[1.94,1.94],color='#a4b6c5',lw=.85)
    ax.text(6.,1.02,r'$H_s\widehat{\mathbf{x}}$',ha='center',fontsize=22,color=BLUE)
    ax.text(6.,.11,'IMU in training only',ha='center',fontsize=13.5)
    ax.add_patch(Circle((8.42, 2.86), .175, fc='#d7e2ec', ec=GRAY, lw=1.1))
    ax.plot([8.42, 8.42], [2.66, 1.66], color=GRAY, lw=3)
    dots = [(8.42, 2.94), (8.42, 2.39), (8.42, 1.91)]
    for sign in [-1, 1]:
        arm = np.array([[0,2.49],[.33,2.45],[.5,2.02],[.61,1.65],[.69,1.44]])
        leg = np.array([[0,1.66],[.18,1.64],[.22,1.10],[.24,.58],[.43,.53]])
        for path in (arm, leg):
            ax.plot(8.42 + sign*path[:,0], path[:,1], lw=3, color=GRAY, solid_capstyle='round')
        dots.extend([(8.42+sign*x,y) for x, y in [(.415,2.24),(.61,1.65),(.69,1.44),(.2,1.39),(.23,.84),(.36,.55)]])
    ax.scatter(*zip(*dots), s=55, edgecolor='white', lw=1., color=[RUST if i==2 else BLUE for i in range(15)], zorder=3)
    ax.text(8.42,.11,'6 axes each',ha='center',fontsize=13.5)
    for i, (y, label) in enumerate([(2.03, 'AP force (m/s²)'), (.62, 'Pitch rate (rad/s)')]):
        a = fig.add_axes([.79, y/3.7, .204, .235])
        a.fill_between(t, traces[:,i]-half[:,i], traces[:,i]+half[:,i], color='#c3ddef')
        a.plot(t, traces[:,i], color=BLUE, lw=1.35)
        a.set_xlim(0, t[-1])
        a.set_xticks([0,10,20], [] if not i else ['0','10','20 s'])
        a.set_title(label, fontsize=14, pad=2)
        a.tick_params(labelsize=11, length=2, pad=2)
        a.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3, symmetric=True))
    ax.text(11.5,.035,'Shading shows 95% intervals', ha='center', fontsize=12.8)
    save(fig, 'overview')


def frequency():
    fig, ax = plt.subplots(figsize=(5.7, 3.25))
    data = pd.read_csv(ORIGINAL / 'frequency.csv').query("condition=='eyes_closed' and channel=='acc'")
    shared = data.query("method=='personal'")
    scaled = data.query("method=='personal_bend'")
    measured = pd.read_csv(OUT / 'lumbar_frequency.csv').query("condition=='eyes_closed' and channel=='ax'")
    np.testing.assert_allclose(measured.coherence, shared.actual, atol=1e-8)
    np.testing.assert_allclose(scaled[['hz', 'actual']], shared[['hz', 'actual']], atol=1e-8)
    ax.plot(shared.hz, shared.expected, color=GRAY, ls='--', label='Shared bend prior')
    ax.plot(scaled.hz, scaled.expected, color=RUST, ls='-.', label='Scaled bend prior')
    ax.plot(shared.hz, shared.actual, color=BLUE, label='Measured')
    ax.axhline(shared.max_chance95.iloc[0], color=INK, ls=':', lw=1.5, label='Timing control')
    ax.set(xlim=(.1, 3.5), ylim=(0, .62), xlabel='Frequency (Hz)', ylabel='Squared coherence')
    ax.legend(loc='upper right', borderpad=.1, labelspacing=.25, handlelength=1.6)
    grid(ax)
    save(fig, 'frequency')


def lumbar():
    frequency()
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
    for d, name, color, marker in [(old[old.method == 'forward'], 'Kalman filter', BLUE, 'o'), (old[old.method == 'gain'], 'Calibrated lean', GRAY, 's')]:
        ax.scatter(d.width, 100*d.coverage, s=32, alpha=.84, marker=marker, lw=.4, ec='white', c=color, label=name)
    ax.axhspan(90, 98, color=TEAL, alpha=.09)
    ax.set(xlim=(.15, 1.9), ylim=(18, 104), xlabel='Mean interval width (m/s²)', ylabel='Coverage (%)', yticks=[20, 40, 60, 80, 100])
    ax.legend(loc='lower right', handletextpad=.35)
    grid(ax)
    save(fig, 'coverage')
    fig, ax = plt.subplots(figsize=(6.2, 3.35))
    t = TRACES['time'] - TRACES['time'][0]
    half = TRACES['half']
    predicted = TRACES['6360'][:, 2, 0]
    np.testing.assert_allclose(predicted, TRACES['lumbar'], atol=1e-10)
    ax.fill_between(t, predicted-half, predicted+half, color=BLUE, alpha=.11)
    for x, label, color in [(TRACES['6360'][:, 0, 0], 'Worn', INK), (predicted, 'Bayesian smoother', BLUE)]:
        ax.plot(t, x, label=label, color=color, lw=1.45)
    ax.set(xlim=(0, t[-1]), xlabel='Time (s)', ylabel='AP specific force (m/s²)')
    ax.legend(loc='lower center', bbox_to_anchor=(.5, .97), ncol=3, columnspacing=1.15)
    grid(ax)
    save(fig, 'traces')


def heatmap():
    source = pd.read_csv(OUT / 'sway_sites.csv').query("method=='state' and band=='main'")
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.2), gridspec_kw=dict(wspace=.075))
    cm = LinearSegmentedColormap.from_list('correlation', ['#b84921', '#fffdf8', '#005594'])
    for j, ax in enumerate(axes):
        cond = ['eyes_closed', 'eyes_open'][j]
        matrix = source[source.condition == cond].pivot(index='sensor', columns='channel', values='r').loc[SITES, CHANNELS].to_numpy()
        ax.imshow(matrix, aspect='auto', cmap=cm, norm=TwoSlopeNorm(0, -.75, .75))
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
            ax.text(c, r, label, ha='center', va='center', fontsize=12, color='white' if abs(v) > .45 else INK)
    save(fig, 'axes')

    bands = pd.read_csv(OUT / 'sway_bands.csv').query("condition=='eyes_closed' and channel=='ax'")
    block = bands.pivot(index='sensor', columns='band', values='coherence').loc[SITES, bands.band.unique()]
    fig, ax = plt.subplots(figsize=(5.45, 7.1))
    cells = ax.pcolormesh(block.values, cmap='Blues', vmin=0, vmax=.5, edgecolors='white', linewidth=.7)
    ax.invert_yaxis()
    ax.set_yticks(np.arange(len(SITES)) + .5, LABELS)
    ax.set_xticks(np.arange(len(block.columns)) + .5, block.columns)
    ax.set_xlabel('Frequency band (Hz)')
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    for (r, c), v in np.ndenumerate(block.values):
        ax.text(c+.5, r+.5, '<0.001' if v < .001 else f'{v:.3f}', ha='center', va='center',
                fontsize=12, color='white' if v > .30 else INK)
    bar = fig.colorbar(cells, ax=ax, pad=.04, fraction=.05, aspect=28)
    bar.set_label('Squared coherence')
    bar.outline.set_visible(False)
    save(fig, 'coherence')


def benchmark():
    data = pd.read_csv(OUT / 'benchmark.csv')
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.7), gridspec_kw=dict(hspace=.46, wspace=.14))
    methods = [('body', 'Body', 'o', GRAY), ('routed', 'Router', 'D', BLUE), ('state', 'BMIR', 's', RUST), ('pose2imu', 'POSE2IMU', '^', TEAL), ('flat', 'Measured RMS', '|', INK)]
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
        for shift, (name, label, symbol, color) in enumerate([('body', 'Body', 'o', GRAY), ('routed', 'Router', 'D', BLUE), ('state', 'BMIR', 's', RUST)]):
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
    fig, axes = plt.subplots(2, 2, figsize=(6.35, 4.85), gridspec_kw=dict(wspace=.38, hspace=.33), sharey='col', sharex='col')
    for i, metric in enumerate(['RMS', 'Power']):
        g = values[(values.condition == 'eyes_closed') & (values.metric == metric)]
        for j, (key, name) in enumerate([('gain', 'Calibrated lean'), ('state', 'Bayesian model')]):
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
            if j == 1:
                ax.set_xlabel('Pair mean')
            ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
            ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    save(fig, 'agreement')


def uncertainty():
    data = pd.read_csv(OUT / 'intervals_by_person.csv.gz')
    keys = ['condition', 'signal', 'sensor', 'subject']
    means = data.assign(signal=data.channel.str[0]).set_index(keys)[['motion_sd','rmse']]
    stats = np.sqrt((means**2).groupby(level=keys).mean()).groupby(level=keys[:3]).median()
    fig, axes = plt.subplots(1, 4, figsize=(11.7, 5.65), sharey=True, gridspec_kw=dict(wspace=.15))
    for j, (channel, cond) in enumerate([(x, y) for x in ['a', 'g'] for y in ['eyes_closed','eyes_open']]):
        ax = axes[j]
        eye = 'closed' if cond == 'eyes_closed' else 'open'
        title = 'Force' if not j//2 else 'Rate'
        unit = 'm/s²' if not j//2 else 'rad/s'
        ticks = [.01,.03,.1,.3] if not j//2 else [.002,.005,.01,.03,.06]
        subset = stats.loc[(cond, channel)].loc[SITES]
        y = np.arange(len(SITES))
        ax.hlines(y, subset.rmse, subset.motion_sd, color='#acb9c5', lw=1.1)
        ax.scatter(subset.motion_sd, y, s=32, color=BLUE, marker='o', label='Posterior SD of motion')
        ax.scatter(subset.rmse, y, s=28, color=RUST, marker='s', label='RMSE against worn IMU')
        ax.set_xscale('log')
        ax.set_xticks(ticks, [f'{x:g}' for x in ticks], fontsize=11)
        ax.set_yticks(y, LABELS)
        ax.set_ylim(14.6, -.6)
        ax.set_title(title + ', eyes ' + eye, fontsize=14)
        ax.set_xlabel(unit)
        ax.tick_params(which='minor', length=0)
        grid(ax, 'x')
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc='lower center', bbox_to_anchor=(.54,-.085), handletextpad=.35)
    save(fig, 'uncertainty')


if __name__ == '__main__':
    FIG.mkdir(exist_ok=True)
    overview()
    lumbar()
    heatmap()
    uncertainty()
    benchmark()
    features()
    differences()
