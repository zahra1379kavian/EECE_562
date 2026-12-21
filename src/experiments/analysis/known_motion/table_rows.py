"""Print the 15 body rows of tab:known-sites or check them against the manuscript."""
import sys
import pandas as pd

from paths_bmir import TABLES, PAPER_DIR

ORDER = ['Forehead', 'Sternum', 'Lumbar', 'L upper arm', 'R upper arm', 'L wrist', 'R wrist',
         'L hand', 'R hand', 'L thigh', 'R thigh', 'L shank', 'R shank', 'L foot', 'R foot']


def rows():
    sim = pd.read_csv(TABLES / 'simulated_sites.csv').query("case=='combined'").set_index('site')
    video = pd.read_csv(TABLES / 'rendered_sites.csv').query('mm==5 and hz==1').set_index('site')
    for name in ORDER:
        cells = [name]
        for data in [sim, video]:
            for signal in ['force', 'rate']:
                cells.append(f"{data.loc[name, signal+'_rmse']:.4f}")
                r = data.loc[name, signal+'_r']
                if pd.isna(r):
                    assert name.endswith('foot')
                    cells.append('---')
                else:
                    label = f'{r:.3f}'
                    if name in ORDER[:3] and signal == 'force' and data is video:
                        label = r'\mainresult{' + label + '}'
                    cells.append('$' + label + '$')
        yield '    ' + ' & '.join(cells) + r' \\'


if __name__ == '__main__':
    text = '\n'.join(rows())
    if '--check' in sys.argv:
        doc = (PAPER_DIR / 'main.tex').read_text()
        block = doc.split(r'\label{tab:known-sites}')[1].split(r'\end{table*}')[0]
        assert text.strip() == block.split(r'\midrule')[1].split(r'\bottomrule')[0].strip('\n ')
    else:
        print(text)
