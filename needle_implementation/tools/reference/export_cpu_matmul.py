"""Capture plain-array native CPU regression fixtures before changing its kernel."""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from needle import backend_ndarray as nd
from fixture_io import write_arrays

ROOT = Path(__file__).resolve().parents[3]


def main():
    out = ROOT/'docs/diamond/fixtures/cpu_matmul'
    if out.exists():
        raise ValueError('fixture directory must be new')
    expected_source = subprocess.run(['git', 'show', 'f69bc82:needle_implementation/src/ndarray_backend_cpu.cc'],
        cwd=ROOT, check=True, capture_output=True).stdout
    if (ROOT/'needle_implementation/src/ndarray_backend_cpu.cc').read_bytes() != expected_source:
        raise ValueError('capture requires the original f69bc82 CPU source')
    if not nd.cpu().enabled():
        raise ValueError('native CPU backend is not built')
    rng = np.random.default_rng(41871)
    arrays, cases = {}, []
    for index, shape in enumerate([(8, 8, 8), (16, 24, 32), (24, 40, 24), (8, 576, 64),
                                    (8, 1152, 64), (7, 13, 9), (8, 128, 16)]):
        m, n, p = shape
        a = rng.normal(size=(m, n)).astype('float32')
        b = rng.normal(size=(n, p)).astype('float32')
        if index == 6:
            a *= np.exp2(rng.integers(-12, 9, a.shape)).astype('float32')
            b *= np.exp2(rng.integers(-12, 9, b.shape)).astype('float32')
        name = f'case{index}'
        result = (nd.NDArray(a, device=nd.cpu())@nd.NDArray(b, device=nd.cpu())).numpy().copy()
        arrays.update({name+'/a': a, name+'/b': b, name+'/expected': result})
        cases.append(dict(name=name, shape=shape))
    out.mkdir(parents=True)
    binary = next((ROOT/'needle_implementation/python/needle/backend_ndarray').glob('ndarray_backend_cpu*.so'))
    report = dict(purpose='native CPU regression oracle, not an independent high-precision oracle',
        numpy=np.__version__, cases=cases, source_ref='f69bc82',
        cpp_sha256=hashlib.sha256((ROOT/'needle_implementation/src/ndarray_backend_cpu.cc').read_bytes()).hexdigest(),
        binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        archives={'arrays.npz': write_arrays(out/'arrays.npz', arrays)})
    (out/'manifest.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
