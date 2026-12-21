"""Matched standing spectra for all 90 channels. Reproduce the saved lumbar control first."""
import numpy as np
import pandas as pd
from scipy.signal.windows import hann

from evaluate import COURSE, MATCHED, CHANNELS
from inputs import SITES, OUT, p

ORIGINAL = COURSE.parents[0] / 'steps34/results'
BANDS = [('0.2–0.5', 1, 4), ('0.5–1', 4, 9), ('1–2', 9, 19), ('2–3.5', 19, 35)]


def powers(waves):
    n = len(waves)
    starts = np.rint(np.linspace(0, n - 300, 1 + int(np.ceil((n - 300) / 150)))).astype(int)
    windows = np.stack([waves[t:t + 300] for t in starts])
    spectrum = np.fft.rfft(hann(300, sym=False)[None, :, None, None] * windows, axis=1)[:, 1:36]
    y, x = spectrum[:, :, 0], spectrum[:, :, 1]
    return np.stack([(abs(y)**2).mean(0), (abs(x)**2).mean(0), (x * y.conj()).mean(0)])


def coherence(block):
    imu, pred, cross = block.transpose(1, 0, 2, 3)
    ratio = (pred / imu).real
    actual = abs((cross / imu).mean(0))**2 / ratio.mean(0)
    return actual, np.median(np.sqrt(ratio), axis=0)


def main():
    rows, detail = [], []
    for condition, group in MATCHED.sort_values('subject').groupby('condition'):
        data, control = [], []
        for name in group.index:
            traces = p.read(OUT / 'scores' / (name + '.pkl'))['traces']
            data.append(powers(np.concatenate([traces[s][:, [0, 2]] for s in SITES], 2)))
            with np.load(COURSE / 'waveforms' / (name + '.npz')) as f:
                control.append(powers(np.stack([f['actual'][:, 0], f['personal'][:, 0]], 1)))
        block = np.stack(data)
        ref = pd.read_csv(ORIGINAL / 'bands.csv')
        for label, start, end in BANDS:
            band = np.stack(control)[:, :, start:end].sum(2, keepdims=True)
            old = ref[(ref.condition == condition) & (ref.method == 'personal') & (ref.band == label)].sort_values('channel')
            np.testing.assert_allclose(np.stack(coherence(band))[:, 0], old[['actual', 'amplitude_ratio']].values.T, atol=1e-8)
            actual, ratio = coherence(block[:, :, start:end].sum(2, keepdims=True))
            for j, (site, channel) in enumerate((s, c) for s in SITES for c in CHANNELS):
                rows.append(dict(condition=condition, sensor=site, channel=channel, band=label, coherence=actual[0, j], amplitude_ratio=ratio[0, j]))
        n = len(group)
        rng = np.random.default_rng(3419 + n)
        rng.multinomial(n, np.full(n, 1 / n), size=10000)
        phase = np.exp(1j * rng.uniform(-np.pi, np.pi, (2000, n, 35)))
        actual, ratio = coherence(block)
        for j in [0, 4]:
            imu, pred, cross = block[:, :, :, j].transpose(1, 0, 2)
            null = abs((phase * (cross / imu)).mean(1))**2 / (pred / imu).real.mean(0)
            threshold = np.quantile(null.max(1), .95)
            for k in range(35):
                detail.append(dict(condition=condition, channel=CHANNELS[j], hz=(k + 1) / 10, coherence=actual[k, j], amplitude_ratio=ratio[k, j], max_chance95=threshold))
    pd.DataFrame(rows).to_csv(OUT / 'sway_bands.csv', index=False)
    pd.DataFrame(detail).to_csv(OUT / 'lumbar_frequency.csv', index=False)


if __name__ == '__main__':
    main()
