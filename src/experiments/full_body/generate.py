"""Produce and read back all six channels at every site on the native timestamps."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import platform
import time

import h5py
import numpy as np
import pandas as pd
import scipy

from fit import regime
from inputs import OUT, WORKERS, HERE, SITES, archive, catalog, p, digest
from smoother import reconstruct

FILES = ['../imu_kinematics.py', 'inputs.py', 'smoother.py', 'fit.py', 'generate.py']
SETTINGS = json.loads((OUT / 'settings.json').read_text())
VERSION = {k:digest(HERE / k) for k in FILES} | {'settings':digest(OUT / 'settings.json')}
VERSION_ID = sha256(json.dumps(VERSION, sort_keys=True).encode()).hexdigest()


def process(row):
    name = row['clip_id']
    data = p.read(OUT / 'cache' / (name + '.pkl'))
    stamp = VERSION_ID + data['stamp']
    path = OUT / 'virtual_imu' / row['subject'] / row['task'] / row['condition'] / (name + '.h5')
    settings = SETTINGS['selected'][regime(row['task'])]
    body = p.original(row)
    np.testing.assert_array_equal(body['video_t'], data['t'])
    fresh = True
    if path.exists():
        with h5py.File(path) as h:
            fresh = h.attrs.get('run_stamp') != stamp
    if fresh:
        values = reconstruct(data, settings)
        temp = path.with_suffix('.building.h5')
        route = {(s, k):'state_space_3d' for s in SITES for k in archive.SIGNALS}
        archive.write_signal(temp, row, p.replace(body, values), route)
        with h5py.File(temp, 'r+') as h:
            h.attrs.update(imu_source=str(path), reconstruction='15-site 3D state-space smoother', run_stamp=stamp, settings=json.dumps(settings), cohort=row['cohort'])
            for s in SITES:
                h['Native/Sensors/' + s].attrs['track_increments'] = data['info'][s]
        temp.replace(path)
    saved = p.load_paired_clip(row, path)
    assert set(saved['sensors']) == set(SITES)
    np.testing.assert_array_equal(saved['time_us'], body['time_us'])
    np.testing.assert_allclose(saved['video_t'], data['t'], atol=1e-7, rtol=0)
    for site, sensor in saved['sensors'].items():
        arr = sensor['values']
        for key in [*archive.SIGNALS, 'Orientation', 'Angles']:
            shape = (len(data['t']), 3 if key in archive.SIGNALS else 4)
            assert arr[key].shape == shape and np.isfinite(arr[key]).all()
            if fresh:
                np.testing.assert_array_equal(arr[key], values[site][key])
        np.testing.assert_allclose(np.linalg.norm(arr['Orientation'], axis=1), 1., atol=1e-6)
    info = {k:row[k] for k in p.CLIP_KEYS}
    return info | dict(samples=len(data['t']), sites=len(SITES), fs=saved['fs'], virtual_imu=str(path), sha256=digest(path), input_hash=data['stamp'], version=VERSION_ID)


def main():
    rows = catalog()
    dev = set(SETTINGS['development'])
    assert dev == set(rows.loc[rows.cohort == 'development', 'subject'])
    assert not dev.intersection(rows.loc[rows.cohort == 'evaluation', 'subject'])
    records = []
    start = time.monotonic()
    with ProcessPoolExecutor(WORKERS) as pool:
        for item in pool.map(process, rows.to_dict('records')):
            records.append(item)
            if len(records) % 40 == 0:
                print(len(records), round(time.monotonic() - start, 1), item['clip_id'], flush=True)
    manifest = pd.DataFrame(records)
    assert manifest.clip_id.is_unique and manifest.sites.eq(15).all()
    manifest.to_csv(OUT / 'catalog.csv', index=False)
    run = dict(code=VERSION, host=platform.node(), device='CPU', python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, workers=WORKERS, files=len(records), samples=int(manifest.samples.sum()))
    (OUT / 'run.json').write_text(json.dumps(run, indent=2) + '\n')


if __name__ == '__main__':
    main()
