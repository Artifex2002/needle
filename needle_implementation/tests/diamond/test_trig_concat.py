"""CPU array oracles for Needle trigonometry, variable-size concat, and Fourier math."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

import needle as ndl
from needle import ops
from needle.backend_selection import BACKEND, array_api

FIXTURES = Path(__file__).resolve().parents[3] / 'docs/diamond/fixtures/a1_trig_concat'
CASES = json.loads((FIXTURES / 'manifest.json').read_text())['cases']


def devices():
    if BACKEND == 'np':
        return [ndl.cpu()]
    result = [ndl.cpu_numpy()]
    if ndl.cpu().enabled():
        result.append(ndl.cpu())
    return result


@pytest.mark.parametrize('device', devices(), ids=str)
@pytest.mark.parametrize('case', CASES, ids=lambda c: c['name'])
def test_cpu_reference_values_and_gradients(case, device):
    with np.load(FIXTURES / 'arrays.npz', allow_pickle=False) as archive:
        data = {key.split('/', 1)[1]: archive[key].copy() for key in archive.files
                if key.startswith(case['name'] + '/')}
    if case['op'] == 'concat':
        inputs = [ndl.Tensor(data[f'x{i}'], device=device) for i in range(case['inputs'])]
        y = ops.concatenate(inputs, axis=case['axis'])
    else:
        x = ndl.Tensor(data['x'], device=device)
        inputs = [x]
        if case['op'] == 'fourier':
            weight = ndl.Tensor(data['weight'], device=device, requires_grad=False)
            # Upstream scales the noise input before its matmul with the buffer.
            angles = (x.reshape((x.shape[0], 1)) * (2 * math.pi)) @ weight
            y = ops.concatenate([ops.cos(angles), ops.sin(angles)], axis=-1)
        else:
            view = x.transpose((0, 1)) if case['transpose'] else x
            y = getattr(ops, case['op'])(view)
    assert y.device == device
    np.testing.assert_allclose(y.numpy(), data['y'], rtol=1e-5, atol=1e-6)
    (y * ndl.Tensor(data['upstream'], device=device, requires_grad=False)).sum().backward()
    for index, x in enumerate(inputs):
        expected = data[f'x{index}_grad'] if case['op'] == 'concat' else data['x_grad']
        # Fourier input gradients sum 256 terms; different CPU reductions round differently.
        np.testing.assert_allclose(x.grad.numpy(), expected, rtol=1e-5,
                                   atol=1e-4 if case['op'] == 'fourier' else 1e-6)


@pytest.mark.parametrize('device', devices(), ids=str)
def test_shared_concat_inputs_and_second_derivative(device):
    values = np.asarray([[0.25, -2, 3]], dtype='float32')
    x = ndl.Tensor(values, device=device)
    (ops.concatenate([x, x], axis=0) ** 2).sum().backward()
    grad = x.grad
    np.testing.assert_array_equal(grad.numpy(), 4 * values)
    grad.sum().backward()
    np.testing.assert_array_equal(x.grad.numpy(), np.full_like(values, 4))


@pytest.mark.parametrize('device', devices(), ids=str)
@pytest.mark.parametrize('op,second_sign', [('sin', -1), ('cos', -1)])
def test_trig_second_derivative(op, second_sign, device):
    values = np.asarray([-2, -0.1, 0, 0.25, 3], dtype='float32')
    x = ndl.Tensor(values, device=device)
    getattr(ops, op)(x).sum().backward()
    x.grad.sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), second_sign * getattr(np, op)(values), atol=1e-6)


@pytest.mark.parametrize('device', devices(), ids=str)
def test_unequal_splits_and_unused_section_gradient(device):
    values = np.arange(14, dtype='float32').reshape(2, 7)
    x = ndl.Tensor(values, device=device)
    sections = ops.split_sections(x, (1, 4, 2), axis=-1)
    sections[1].sum().backward()
    expected = np.zeros_like(values)
    expected[:, 1:5] = 1
    np.testing.assert_array_equal(x.grad.numpy(), expected)
    np.testing.assert_array_equal(ops.concatenate(tuple(sections), axis=1).numpy(), values)


@pytest.mark.parametrize('device', devices(), ids=str)
def test_raw_noncompact_array_and_no_host_readback(monkeypatch, device):
    values = np.arange(12, dtype='float32').reshape(3, 4)
    if BACKEND == 'np':
        raw = values.T
    else:
        raw = array_api.array(values, device=device).permute((1, 0))
        assert not raw.is_compact()
    x = ndl.Tensor.make_const(raw, requires_grad=True)
    # Trig and concat must stay on their chosen backend, including native CPU.
    with monkeypatch.context() as context:
        def forbidden_numpy(self):
            raise AssertionError('unexpected host readback')
        context.setattr(ndl.Tensor, 'numpy', forbidden_numpy)
        y = ops.concatenate([ops.sin(x), ops.cos(x)], axis=1)
        y.sum().backward()
    expected = np.concatenate([np.sin(values.T), np.cos(values.T)], axis=1)
    np.testing.assert_allclose(y.numpy(), expected, atol=1e-6)
    np.testing.assert_allclose(x.grad.numpy(), np.cos(values.T)-np.sin(values.T), atol=1e-6)


@pytest.mark.parametrize('axis', [2, -3, 0.5, True])
def test_invalid_concat_axis(axis):
    x = ndl.Tensor(np.ones((2, 3), dtype='float32'), device=devices()[0])
    with pytest.raises((ValueError, TypeError)):
        ops.concatenate([x], axis=axis)


def test_invalid_concat_and_split_shapes():
    device = devices()[0]
    x = ndl.Tensor(np.ones((2, 3), dtype='float32'), device=device)
    y = ndl.Tensor(np.ones((4, 2), dtype='float32'), device=device)
    with pytest.raises(ValueError):
        ops.concatenate([])
    with pytest.raises(ValueError):
        ops.concatenate([x, y], axis=0)
    with pytest.raises(ValueError):
        ops.concatenate([x, x.reshape((6,))])
    with pytest.raises(ValueError):
        ops.split_sections(x, [1, 1], axis=1)
    with pytest.raises(ValueError):
        ops.split_sections(x, [0, 3], axis=1)
    with pytest.raises(TypeError):
        ops.concatenate([x, np.ones((2, 3))])


@pytest.mark.skipif(BACKEND == 'np', reason='separate NDArray devices required')
def test_mixed_devices_rejected():
    if not ndl.cpu().enabled():
        pytest.skip('compiled CPU backend unavailable')
    x = ndl.Tensor(np.ones((2, 3), dtype='float32'), device=ndl.cpu())
    y = ndl.Tensor(np.ones((2, 3), dtype='float32'), device=ndl.cpu_numpy())
    with pytest.raises(ValueError):
        ops.concatenate([x, y])


@pytest.mark.skipif(BACKEND != 'np', reason='float64 finite differences require NumPy backend')
@pytest.mark.parametrize('op', ['sin', 'cos'])
def test_trig_finite_differences(op):
    values = np.asarray([-3.1, -0.01, 0, 0.5, 9.3], dtype='float64')
    x = ndl.Tensor(values, dtype='float64')
    getattr(ops, op)(x).sum().backward()
    step = 1e-6
    plus = getattr(ops, op)(ndl.Tensor(values+step, dtype='float64')).numpy()
    minus = getattr(ops, op)(ndl.Tensor(values-step, dtype='float64')).numpy()
    np.testing.assert_allclose(x.grad.numpy(), (plus-minus)/(2*step), rtol=1e-7, atol=1e-8)
