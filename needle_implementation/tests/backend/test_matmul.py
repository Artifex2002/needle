"""CPU tiled matmul preserves the original kernel's reduction results."""
import json
from pathlib import Path

import numpy as np
import pytest

from needle import backend_ndarray as nd

FIXTURES = Path(__file__).resolve().parents[3]/'docs/diamond/fixtures/cpu_matmul'
CASES = json.loads((FIXTURES/'manifest.json').read_text())['cases']
pytestmark = pytest.mark.skipif(not nd.cpu().enabled(), reason='native CPU backend not built')


@pytest.mark.parametrize('case', CASES, ids=lambda value: value['name'])
def test_original_cpu_output_bits(case):
    with np.load(FIXTURES/'arrays.npz') as archive:
        a, b, expected = [archive[case['name']+'/'+key] for key in ('a', 'b', 'expected')]
    actual = (nd.NDArray(a, device=nd.cpu())@nd.NDArray(b, device=nd.cpu())).numpy()
    np.testing.assert_array_equal(actual.view('uint32'), expected.view('uint32'))
