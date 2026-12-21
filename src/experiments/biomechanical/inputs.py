"""Read the shared video cache and add the height-scaled joint positions."""
from hashlib import sha256
from pathlib import Path
import os
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
PROJECT = Path(os.environ.get('FALL_PROJECT', Path.home() / 'fall_project')).expanduser().resolve()
BASE = PROJECT / 'reconstruct_sensors_by_camera/stupid idea/extension_corrected/method1_fixed/paper'
sys.path.insert(0, str(BASE))
import model as archive

p = archive.p
SITES = archive.SITES
FS = 30.
WORKERS = int(os.getenv('WORKERS', 10))


def catalog():
    table = archive.catalog(True)
    ref = pd.read_csv(archive.OUT / 'virtual_imu_catalog.csv')
    table = table.merge(ref[['clip_id', 'samples', 'virtual_imu']], on='clip_id', validate='one_to_one')
    assert len(table) == len(ref) == 1040
    return table.sort_values(['cohort', 'task', 'subject', 'clip_id'])


def digest(file):
    return sha256(Path(file).read_bytes()).hexdigest()


SHARED = HERE.parent / 'full_body/results'
COURSE = HERE.parent / 'alltracker/results'


def load_video(row):
    clip = row['clip_id']
    data = p.read(SHARED / 'cache' / (clip + '.pkl'))
    _, kin = archive.fusion.body(row)
    data['joints'] = p.interp(data['grid'], kin['times'], kin['joints'])
    data['hash'] = sha256(data['joints'].tobytes() + data['stamp'].encode()).hexdigest()
    return data


if __name__ == '__main__':
    rows = catalog()
    info = pd.read_csv(SHARED / 'inputs.csv')
    assert set(rows.clip_id) == set(info.clip_id)
    OUT.mkdir(exist_ok=True)
    info.to_csv(OUT / 'inputs.csv', index=False)
