"""Create the Step 3 and Step 4 PNG figures from the saved results."""

import cv2
import numpy as np
import pandas as pd

from scenes import FREQS, ROOT, WORK
from models import RESULTS
import figures as fig
from figures import BLUE, GOLD, INK, LINE, MUTED, TEAL, plt

fig.FIGURES = ROOT / 'figures'
fig.FIGURES.mkdir(exist_ok=True)
SHADE = '#d8eae7'
DRIVES = ['tilt', 'translation', 'combined', 'bend', 'still', 'model']
TITLES = ['Pure tilt', 'Pure translation', 'Tilt and translation', 'Hidden bend', 'No motion', 'Model-generated motion']


def clean(ax, title):
    ax.spines[['right', 'top']].set_visible(False)
    ax.spines[['bottom', 'left']].set_color(LINE)
    ax.tick_params(labelsize=12, length=3)
    ax.set_title(title, loc='left', fontsize=15, weight='bold', color=INK, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=LINE, lw=.65, alpha=.75)


def numerical():
    chart, axes = plt.subplots(2, 3, figsize=(13.5, 6.45), sharex=True, sharey=True)
    chart.subplots_adjust(left=.085, right=.985, top=.739, bottom=.145, wspace=.12, hspace=.34)
    fig.heading(chart, 'Step 3    What can the smoother recover from simulated camera tracks?', 'Lumbar AP acceleration   ·   0.1–3.5 Hz   ·   First trial in each condition   ·   Three cameras')
    for ax, key, title in zip(axes.flat, DRIVES, TITLES):
        with np.load(RESULTS / ('simulation_' + key + '.npz')) as data:
            t, x, half = data['time'], data['acc'], data['acc_half']
            ax.fill_between(t, x - half, x + half, color=SHADE, lw=0, label='95% interval for true signal')
            ax.plot(t, data['truth'][:, 0], color=INK, lw=1.7, label='True acceleration')
            ax.plot(t, x, color=GOLD, lw=1.65, label='Smoother')
        clean(ax, title)
        ax.set(xlim=(6, 14), xticks=[6, 8, 10, 12, 14], ylim=(-.26, .26), yticks=[-.2, -.1, 0, .1, .2])
    chart.text(.015, .427, 'AP acceleration (m/s²)', rotation=90, va='center', fontsize=15)
    axes[1, 1].set_xlabel('Time (s)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    chart.legend(handles[::-1], labels[::-1], loc='upper center', bbox_to_anchor=(.5, .87), ncol=3, frameon=False, fontsize=13)
    chart.text(.015, .008, 'Hidden bend and no motion share the same camera observations and produce identical predictions.', fontsize=13, color=MUTED)
    fig.save(chart, 'step3_simulation')


def rendered():
    observations = pd.read_csv(RESULTS / 'rendered.csv').query("channel == 'acc' and method == 'personal' and mm > 0")
    summary = pd.read_csv(RESULTS / 'rendered_quartiles.csv').query("quantile == .5 and mm > 0")
    data = summary.merge(observations[['mm', 'hz', 'pelvis_gain']], on=['mm', 'hz'])
    chart, axes = plt.subplots(1, 3, figsize=(13.6, 4.95), sharey=True)
    chart.subplots_adjust(left=.064, right=.985, bottom=.218, top=.68, wspace=.1)
    fig.heading(chart, 'Step 3    Response to rendered forward–backward sway', 'AllTracker   ·   One oblique camera   ·   18 moving clips   ·   Smoother results show medians over 34 fitted models')
    for ax, key, title in zip(axes, ['pelvis_gain', 'gain', 'coverage'], ['Pelvis track / lumbar motion', 'Recovered AP amplitude', '95% interval coverage']):
        clean(ax, title)
        ax.axhline(95 if key == 'coverage' else 100, ls='--', color=MUTED, lw=1.15)
        for (mm, group), color, marker in zip(data.groupby('mm'), [GOLD, BLUE, TEAL], ['o', 's', '^']):
            ax.plot(group.hz, 100 * group[key], color=color, lw=2., marker=marker, ms=7.5, markeredgecolor='white', markeredgewidth=.5, label=f'{mm} mm')
        ax.set(xticks=FREQS, xticklabels=['0.25', '0.5', '1', '1.5', '2.5', '3.25'], ylim=(-6, 108), yticks=[0, 25, 50, 75, 100])
        ax.set_xlabel('Frequency (Hz)')
    axes[0].set_ylabel('Percent')
    chart.legend(*axes[0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, .83), ncol=3, fontsize=13, frameon=False)
    chart.text(.015, .006, 'Markers indicate peak lumbar displacement. The dashed lines mark equal amplitude or 95% coverage. The pelvis and lower back follow different paths.', fontsize=12.5, color=MUTED)
    fig.save(chart, 'step3_rendered')


def example():
    chart = plt.figure(figsize=(11.8, 5.4))
    grid = chart.add_gridspec(2, 2, width_ratios=(.93, 3.7), left=.02, right=.985, top=.735, bottom=.143, wspace=.28, hspace=.48)
    fig.heading(chart, 'Step 3    Correct timing can hide substantial amplitude loss', 'Rendered sway   ·   5 mm at 1 Hz   ·   One camera   ·   Final smoother   ·   First training fold')
    frame = chart.add_subplot(grid[:, 0])
    cap = cv2.VideoCapture(str(WORK / 'ap5_f1/input.mp4'))
    ok, photo = cap.read()
    cap.release()
    assert ok
    frame.imshow(photo[28:688, 345:616, ::-1])
    frame.axis('off')
    with np.load(RESULTS / 'ap5_f1.npz') as data:
        t = data['time']
        for i, (field, units, title) in enumerate([(2, 'mm', 'Lumbar displacement'), (0, 'm/s²', 'Lumbar AP acceleration')]):
            ax = chart.add_subplot(grid[i, 1])
            scale = 1 if i else 1000
            ax.plot(t, data['target'][:, field] * scale, lw=1.85, color=INK, label='Known motion')
            ax.plot(t, data['personal'][:, field] * scale, lw=2., color=GOLD, label='Smoother')
            ax.set(xlim=(3, 9), ylabel=units)
            clean(ax, title)
            ax.tick_params(labelbottom=bool(i))
            if i:
                ax.set_xlabel('Time (s)')
    table = pd.read_csv(RESULTS / 'rendered.csv')
    row = table.query("scene=='ap5_f1' and method=='personal' and channel=='acc'").iloc[0]
    ax.set_title(f'Correlation {row.r:.2f}     Amplitude recovered {row.gain:.0%}', fontsize=13.5, loc='right', color=MUTED, pad=7)
    chart.legend(*ax.get_legend_handles_labels(), ncol=2, frameon=False, loc='upper center', bbox_to_anchor=(.66, .84), fontsize=13)
    fig.save(chart, 'step3_example')


def agreement(ax, data, title, intervals=True):
    clean(ax, title)
    if intervals:
        for key, color in [('actual', TEAL), ('expected', BLUE)]:
            ax.fill_between(data.hz, data[key + '_lo'], data[key + '_hi'], color=color, alpha=.11, lw=0)
    ax.plot(data.hz, data.actual, color=TEAL, marker='o', ms=4., lw=2., label='Measured')
    ax.plot(data.hz, data.expected, color=BLUE, lw=2.25, label='Expected')
    ax.plot(data.hz, data.chance95, ls='--', lw=1.65, color=GOLD, label='Scrambled, per frequency')
    ax.axhline(data.max_chance95.iloc[0], ls=':', lw=1.9, color=MUTED, label='Scrambled, maximum')
    ax.set(xlim=(.08, 3.52), xticks=[.1, .5, 1, 1.5, 2, 2.5, 3, 3.5], ylim=(-.015, .81), yticks=[0, .2, .4, .6, .8])


def frequency(spectra, bands):
    primary = "method=='personal' and channel=='acc' and condition=='eyes_closed'"
    data = spectra.query(primary)
    table = bands.query(primary).iloc[:4]
    chart = plt.figure(figsize=(13.65, 7.55))
    grid = chart.add_gridspec(2, 2, left=.075, right=.98, top=.779, bottom=.134, wspace=.245, hspace=.39, height_ratios=(1.22, 1.))
    fig.heading(chart, 'Step 4    How much does video reveal about lumbar acceleration?', 'AllTracker   ·   Final smoother   ·   Eyes closed   ·   31 participants   ·   Shading shows pointwise 95% participant bootstrap intervals')
    ax = chart.add_subplot(grid[0, 0])
    agreement(ax, data, 'Agreement by frequency')
    ax.set_ylabel('Squared coherence')
    chart.legend(*ax.get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.49, .873), ncol=4, frameon=False, fontsize=13.5)
    ax.set_xlabel('Frequency (Hz)', labelpad=1)
    ax = chart.add_subplot(grid[0, 1])
    clean(ax, 'Agreement in the four planned bands')
    for j, (col, color) in enumerate([('actual', TEAL), ('expected', BLUE)]):
        x = np.arange(4) + (j - .5) * .35
        ax.bar(x, table[col], width=.31, color=color)
        for xx, yy in zip(x, table[col]):
            ax.text(xx, yy + .014, f'{yy:.2f}', ha='center', color=color, fontsize=13)
    ax.set(xticks=np.arange(4), xticklabels=table.band, ylim=(0., .65), yticks=[0., .2, .4, .6])
    ax.set_ylabel('Squared coherence')
    ax.set_xlabel('Band (Hz)', labelpad=1)
    ax = chart.add_subplot(grid[1, 0])
    clean(ax, 'Median amplitude ratio')
    ax.plot(data.hz, data.amplitude_ratio, color=INK, lw=2, marker='o', ms=4.)
    ax.axhline(1, ls='--', color=MUTED, lw=1.15)
    ax.set(xlabel='Frequency (Hz)', ylabel='Prediction / IMU', ylim=(-.02, 1.09), yticks=[0., .25, .5, .75, 1.])
    ax.set(xlim=(.08, 3.52), xticks=[.1, .5, 1, 1.5, 2, 2.5, 3, 3.5])
    ax = chart.add_subplot(grid[1, 1])
    clean(ax, 'Phase of the prediction relative to the IMU')
    ax.axhline(0., color=MUTED, lw=1.1)
    reliable = data.actual > data.chance95
    ax.scatter(data.hz, data.phase_deg, s=29, color='white', edgecolors=MUTED)
    ax.scatter(data.hz[reliable], data.phase_deg[reliable], color=INK, s=29)
    ax.set(xlabel='Frequency (Hz)', ylabel='Phase (degrees)', ylim=(-195, 195), yticks=[-180, -90, 0, 90, 180])
    ax.set(xlim=(.08, 3.52), xticks=[.1, .5, 1, 1.5, 2, 2.5, 3, 3.5])
    chart.text(.015, .01, 'Scrambled lines show the 95th percentiles of 2,000 timing controls. Open circles fall at or below the per-frequency control. Positive phase indicates a lead.', fontsize=12.5, color=MUTED)
    fig.save(chart, 'step4_frequency')


def secondary(spectra):
    chart, axes = plt.subplots(2, 2, figsize=(12., 7.), sharex=True, sharey=True)
    chart.subplots_adjust(left=.079, right=.985, top=.776, bottom=.11, wspace=.09, hspace=.27)
    fig.heading(chart, 'Step 4    Frequency response by eye condition and signal', 'AllTracker   ·   Final smoother   ·   Eyes closed (31) and open (32)   ·   Pointwise 95% bootstrap intervals')
    for i, channel in enumerate(['acc', 'pitch']):
        for j, condition in enumerate(['eyes_closed', 'eyes_open']):
            data = spectra.query("method=='personal' and channel==@channel and condition==@condition")
            name = 'Lumbar acceleration' if i == 0 else 'Lumbar pitch rate'
            title = name + ('   ·   Eyes closed' if j == 0 else '   ·   Eyes open')
            ax = axes[i, j]
            agreement(ax, data, title)
            if i == 1:
                ax.set_xlabel('Frequency (Hz)')
            if j == 0:
                ax.set_ylabel('Squared coherence')
    chart.legend(*ax.get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, .868), ncol=4, frameon=False, fontsize=13)
    fig.save(chart, 'step4_secondary')


def bend(bands):
    table = bands.query("method=='personal' and channel=='acc' and condition=='eyes_closed'")
    chart, axes = plt.subplots(1, 2, figsize=(12.1, 4.9))
    chart.subplots_adjust(left=.107, right=.97, bottom=.165, top=.695, wspace=.32)
    fig.heading(chart, 'Step 4    Does measured trunk bend account for the remaining error?', 'Lumbar AP acceleration   ·   Eyes closed   ·   31 participants   ·   Median change in error power with 95% bootstrap intervals')
    for ax, field, title in zip(axes, ['raw_bend_reduction', 'bend_reduction'], ['Lumbar minus sternum pitch', 'After removing camera-predicted bend']):
        clean(ax, title)
        y = np.arange(len(table))
        val = 100 * table[field]
        ax.axvline(0., color=MUTED, ls='--', lw=1.1)
        ax.hlines(y, 100 * table[field + '_lo'], 100 * table[field + '_hi'], color=BLUE, lw=2.)
        ax.scatter(val, y, color=BLUE, s=50, zorder=3)
        ax.set(yticks=y, yticklabels=table.band, ylim=(4.55, -.5))
        ax.set_xlabel('Error power reduction (%)')
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0)
    chart.text(.015, .008, 'Bands in Hz. Positive values indicate lower error after adding the gyro estimate. Negative values indicate higher error.', fontsize=13, color=MUTED)
    fig.save(chart, 'step4_bend')


if __name__ == '__main__':
    spectra = pd.read_csv(RESULTS / 'frequency.csv')
    bands = pd.read_csv(RESULTS / 'bands.csv')
    numerical()
    rendered()
    example()
    frequency(spectra, bands)
    secondary(spectra)
    bend(bands)
