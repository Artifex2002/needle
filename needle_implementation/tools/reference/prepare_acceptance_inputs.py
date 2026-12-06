"""Pin real ALE gameplay windows and synthetic CPU numerical test inputs."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pyarrow
import pyarrow.parquet as pq

from fixture_io import write_arrays

ROOT = Path(__file__).resolve().parents[3]
REVISION = '3796b13864b097f00a3aef72b7441927af11cdb4'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'docs/diamond/fixtures/acceptance')
    out = parser.parse_args().out
    if out.exists():
        raise ValueError('output directory must be new')
    source = ROOT/'.reference/diamond/real-breakout/recording.parquet'
    if hashlib.sha256(source.read_bytes()).hexdigest() != '0012dc56aecc1a0158e808b6a073049605ed745338cf7e8fd6a3db5f107044ae':
        raise ValueError('pinned dataset shard checksum mismatch')
    rows = pq.read_table(source, columns=['episode_id', 'observations', 'actions', 'terminations', 'truncations']).to_pylist()
    arrays, cases = {}, []
    frames, length = 8, 4
    last = -2000
    for start in range(64, len(rows)-(frames+length)*4-1, 16):
        if start-last < 2000:
            continue
        window = rows[start:start+(frames+length)*4+1]
        if any(r['episode_id'] != window[0]['episode_id'] for r in window):
            continue
        if any(len(r['actions']) != 1 or r['terminations'] or r['truncations'] for r in window[:-1]):
            continue
        acts = [int(window[4*g]['actions'][0]) for g in range(frames+length)]
        if any(any(int(window[4*g+i]['actions'][0]) != acts[g] for i in range(4)) for g in range(frames+length)):
            continue
        observations = []
        for g in range(frames+length):
            pair = [np.array(Image.open(io.BytesIO(window[4*g+i]['observations']['bytes'])).convert('RGB')) for i in (3, 4)]
            pooled = np.maximum(*pair)
            observations.append(cv2.resize(pooled, (64, 64), interpolation=cv2.INTER_AREA).transpose(2, 0, 1))
        obs = np.stack(observations)
        if obs.mean() < 8 or obs.std() < 20:
            continue
        name = f'real{len(cases)}'
        rng = np.random.default_rng(8800+len(cases))
        arrays[name+'/history_uint8'] = obs[:4]
        arrays[name+'/observed_future_uint8'] = obs[4:]
        arrays[name+'/actions'] = np.asarray(acts[1:4]+[0], dtype='float32')
        arrays[name+'/next_actions'] = np.asarray(acts[4:], dtype='float32')
        arrays[name+'/noise'] = rng.normal(size=(frames, 3, 64, 64)).astype('float32')
        cases.append(dict(name=name, kind='real ALE observations', start_row=start, frames=frames,
                          episode_id=window[0]['episode_id'].hex()))
        last = start
        if len(cases) == 2:
            break
    if len(cases) != 2:
        raise ValueError('could not locate two consistent real frame-skip windows')
    for seed in (3301, 3302):
        name = f'synthetic{seed}'
        rng = np.random.default_rng(seed)
        arrays[name+'/history_uint8'] = rng.integers(0, 256, (4, 3, 64, 64), dtype='uint8')
        arrays[name+'/actions'] = rng.integers(0, 4, 4).astype('float32')
        arrays[name+'/next_actions'] = rng.integers(0, 4, frames).astype('float32')
        arrays[name+'/noise'] = rng.normal(size=(frames, 3, 64, 64)).astype('float32')
        cases.append(dict(name=name, kind='synthetic', seed=seed, frames=frames))
    out.mkdir(parents=True)
    manifest = dict(cases=cases, dataset=dict(repository='tsilva/gymrec__BreakoutNoFrameskip_dash_v4',
        revision=REVISION, file='data/train-00000-of-00001.parquet', sha256=hashlib.sha256(source.read_bytes()).hexdigest()),
        preprocessing='four held-action raw steps; max last two RGB observations; OpenCV INTER_AREA to 64x64; CHW uint8',
        preprocessing_source='DIAMOND 5bcd1599755b4f2fae8e5e079e02f0728e174965 src/envs/atari_preprocessing.py',
        numpy=np.__version__, opencv=cv2.__version__, pyarrow=pyarrow.__version__,
        archives={'arrays.npz':write_arrays(out/'arrays.npz', arrays)})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(cases,indent=2))


if __name__ == '__main__':
    main()
