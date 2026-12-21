"""AP amplitude recovery and waveform correlation for the sites with nonzero motion."""
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
import pandas as pd

from paths_bmir import TABLES, PAPER_DIR

SITES = ['Forehead', 'Sternum', 'Lumbar', 'L upper arm', 'R upper arm', 'L wrist', 'R wrist',
         'L hand', 'R hand', 'L thigh', 'R thigh', 'L shank', 'R shank']
FONT = 'Times New Roman'
assert font_manager.FontProperties(fname=font_manager.findfont(FONT, fallback_to_default=False)).get_name() == FONT
ink = '#182f42'
mpl.rcParams.update({'font.family': FONT, 'font.size': 13, 'text.color': ink, 'ytick.color': ink, 'xtick.color': ink})
colors = LinearSegmentedColormap.from_list('signed', ['#aa4018', '#f0b28f', '#f6f7f7', '#94bedc', '#01568c'])
norm = Normalize(-1, 1)


def plot():
    d = pd.read_csv(TABLES / 'rendered_sites.csv')
    moving = d[d.ap_gain.notna()]
    assert set(moving.site) == set(SITES) and len(moving) == 18 * len(SITES)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 5.9), sharey=True)
    fig.subplots_adjust(left=.118, right=.997, top=.915, bottom=.198, wspace=.045)
    for ax, mm in zip(axes, [1, 5, 20]):
        subset = moving[moving.mm == mm]
        def grid(key):
            return subset.pivot(index='site', columns='hz', values=key).loc[SITES]
        r, gains = grid('ap_r'), 100*grid('ap_gain')
        assert r.notna().all().all() and gains.notna().all().all()
        ax.imshow(r, norm=norm, cmap=colors, interpolation='nearest', aspect='auto')
        ax.set_yticks(range(len(SITES)), SITES, fontsize=14)
        ax.set_xticks(range(len(r.columns)), [f'{hz:g}' for hz in r.columns], fontsize=13)
        ax.set_title(f'{mm} mm', fontsize=16, weight='bold', pad=6)
        ax.tick_params(axis='both', which='both', length=0, pad=5)
        ax.set_xticks(np.arange(.5, 5.5), minor=True)
        ax.set_yticks(np.arange(.5, 12.5), minor=True)
        ax.grid(which='minor', lw=.65, color='white')
        for line in [.5+2, .5+8]:
            ax.axhline(line, lw=1.8, color='white')
        ax.spines[:].set_visible(False)
        for (i, j), value in np.ndenumerate(gains.values):
            rgb = np.array(colors(norm(r.iat[i, j]))[:3])
            luminance = np.dot(np.where(rgb < .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4), [.2126, .7152, .0722])
            label = '<1' if value < 1 else f'{value:.0f}'
            ax.text(j, i, label, ha='center', va='center', fontsize=13,
                    color='white' if luminance < .205 else '#0e2231')
    fig.text(.557, .113, 'Frequency (Hz)', fontsize=14, va='center', ha='center')
    fig.text(.117, .052, 'AP force amplitude (% of reference)', fontsize=14, va='center')
    fig.text(.515, .052, 'Correlation', fontsize=15, ha='right', va='center')
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=colors),
                       cax=fig.add_axes([.54, .044, .41, .025]), orientation='horizontal',
                       ticks=[-1, -.5, 0, .5, 1])
    bar.ax.tick_params(length=2, pad=2, labelsize=12)
    bar.outline.set_visible(False)
    fig.savefig(PAPER_DIR / 'figures/bmir_rendered_sites.png', dpi=320,
                bbox_inches='tight', pad_inches=.045, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
