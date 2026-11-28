"""Plain-array CPU oracles for nearest upsample, clamp, floor, and quantization."""
import json
from pathlib import Path

import numpy as np
import pytest

import needle as ndl
from needle import ops
from needle.backend_selection import BACKEND, array_api

FIXTURES = Path(__file__).resolve().parents[3] / 'docs/diamond/fixtures/a1_image'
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
def test_reference_outputs_and_gradients(case, device):
    with np.load(FIXTURES / 'arrays.npz', allow_pickle=False) as archive:
        data = {key.split('/', 1)[1]: archive[key].copy() for key in archive.files
                if key.startswith(case['name']+'/')}
    x = ndl.Tensor(data['x'], device=device)
    if case['op'] == 'upsample':
        view = x.transpose((2, 3)) if case['transpose_hw'] else x
        y = ops.upsample_nearest2d(view, tuple(case['scales']))
    elif case['op'] == 'clamp':
        y = ops.clamp(x, case['lower'], case['upper'])
    elif case['op'] == 'floor':
        y = ops.floor(x)
    else:
        y = ops.quantize_uint8(x)
        assert not y.requires_grad and y.op is None
        codes = ops.floor(((ops.clamp(x.detach(), -1, 1)+1)/2)*255)
        np.testing.assert_array_equal(codes.numpy(), data['codes'].astype('float32'))
    assert y.device == device
    np.testing.assert_array_equal(y.numpy(), data['y'])
    if case['op'] != 'quantize':
        (y * ndl.Tensor(data['upstream'], device=device, requires_grad=False)).sum().backward()
        np.testing.assert_allclose(x.grad.numpy(), data['x_grad'], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize('device', devices(), ids=str)
def test_upsample_second_derivative(device):
    values = np.asarray([[[[-0.25, 0, 2]]]], dtype='float32')
    x = ndl.Tensor(values, device=device)
    (ops.upsample_nearest2d(x, (2, 3)) ** 2).sum().backward()
    grad = x.grad
    np.testing.assert_array_equal(grad.numpy(), 12 * values)
    grad.sum().backward()
    np.testing.assert_array_equal(x.grad.numpy(), np.full_like(values, 12))


@pytest.mark.parametrize('device', devices(), ids=str)
def test_clamp_second_derivative_away_from_boundaries(device):
    values = np.asarray([-2, -0.5, 0, 0.5, 2], dtype='float32')
    x = ndl.Tensor(values, device=device)
    (ops.clamp(x, -1, 1) ** 2).sum().backward()
    grad = x.grad
    np.testing.assert_array_equal(grad.numpy(), np.asarray([0, -1, 0, 1, 0], dtype='float32'))
    grad.sum().backward()
    np.testing.assert_array_equal(x.grad.numpy(), np.asarray([0, 2, 2, 2, 0], dtype='float32'))


@pytest.mark.parametrize('device', devices(), ids=str)
def test_noncompact_image_operations_stay_on_device(monkeypatch, device):
    values = np.linspace(-2, 2, 24, dtype='float32').reshape(1, 2, 3, 4)
    if BACKEND == 'np':
        raw = values.transpose(0, 1, 3, 2)
    else:
        raw = array_api.array(values, device=device).permute((0, 1, 3, 2))
        assert not raw.is_compact()
    x = ndl.Tensor.make_const(raw, requires_grad=True)
    with monkeypatch.context() as context:
        def forbidden(*args):
            raise AssertionError('unexpected host readback')
        context.setattr(ndl.Tensor, 'numpy', forbidden)
        if BACKEND != 'np':
            context.setattr(array_api.NDArray, 'numpy', forbidden)
        up = ops.upsample_nearest2d(x)
        quantized = ops.quantize_uint8(x)
        up.sum().backward()
    assert up.shape == (1, 2, 8, 6)
    assert quantized.device == device
    np.testing.assert_array_equal(x.grad.numpy(), np.full((1, 2, 4, 3), 4, dtype='float32'))


@pytest.mark.parametrize('scale', [0, -1, True, 1.5, (2, 0), (2,), (2, 2, 2)])
def test_invalid_upsample_scale(scale):
    x = ndl.Tensor(np.ones((1, 1, 2, 2), dtype='float32'), device=devices()[0])
    with pytest.raises(ValueError):
        ops.upsample_nearest2d(x, scale)


def test_invalid_image_rank():
    x = ndl.Tensor(np.ones((2, 3), dtype='float32'), device=devices()[0])
    with pytest.raises(ValueError):
        ops.upsample_nearest2d(x)


@pytest.mark.parametrize('lower,upper', [(2, 1), (float('nan'), 1), (-1, float('nan')), (True, 1)])
def test_invalid_clamp_bounds(lower, upper):
    x = ndl.Tensor(np.ones((2, 3), dtype='float32'), device=devices()[0])
    with pytest.raises(ValueError):
        ops.clamp(x, lower, upper)


@pytest.mark.skipif(BACKEND != 'np', reason='NDArray supports float32 only')
def test_quantize_rejects_unsupported_dtype():
    with pytest.raises(ValueError):
        ops.quantize_uint8(ndl.Tensor(np.asarray([0], dtype='float64'), dtype='float64'))


@pytest.mark.skipif(BACKEND != 'np', reason='float64 finite differences use NumPy backend')
@pytest.mark.parametrize('kind', ['upsample', 'clamp'])
def test_input_gradient_finite_differences(kind):
    values = np.asarray([[[[-2.0, -0.2, 0.25, 2.0]]]], dtype='float64')
    fn = (lambda x: ops.upsample_nearest2d(x, (2, 3))) if kind == 'upsample' else (
        lambda x: ops.clamp(x, -1, 1))
    rng = np.random.default_rng(98)
    x = ndl.Tensor(values, dtype='float64')
    upstream = rng.standard_normal(fn(x).shape)
    (fn(x)*ndl.Tensor(upstream, dtype='float64', requires_grad=False)).sum().backward()
    numerical = np.empty_like(values)
    step = 1e-6
    for index in np.ndindex(values.shape):
        plus, minus = values.copy(), values.copy()
        plus[index] += step
        minus[index] -= step
        a = fn(ndl.Tensor(plus, dtype='float64')).numpy()
        b = fn(ndl.Tensor(minus, dtype='float64')).numpy()
        numerical[index] = ((a-b)*upstream).sum()/(2*step)
    np.testing.assert_allclose(x.grad.numpy(), numerical, rtol=1e-6, atol=1e-6)
