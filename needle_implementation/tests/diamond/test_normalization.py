"""Needle implementation checks against plain CPU reference arrays; no PyTorch."""
import json
from pathlib import Path

import numpy as np
import pytest

import needle as ndl
from needle import nn
from needle.backend_selection import BACKEND

FIXTURES = Path(__file__).resolve().parents[3] / 'docs/diamond/fixtures/a1_normalization'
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
def test_reference_forward_and_all_gradients(case, device):
    with np.load(FIXTURES / 'arrays.npz', allow_pickle=False) as archive:
        data = {key.split('/', 1)[1]: archive[key].copy() for key in archive.files
                if key.startswith(case['name'] + '/')}
    x = ndl.Tensor(data['x'], device=device)
    if case['op'] == 'group_norm':
        layer = nn.GroupNorm(case['groups'], case['channels'], eps=case['eps'],
                             affine=case['affine'], device=device)
        if case['affine']:
            layer.weight.data = ndl.Tensor(data['weight'], device=device)
            layer.bias.data = ndl.Tensor(data['bias'], device=device)
        y = layer(x)
        parameters = {'weight': layer.weight, 'bias': layer.bias} if case['affine'] else {}
    elif case['op'] == 'ada_group_norm':
        layer = nn.AdaGroupNorm(case['channels'], case['cond_channels'], device=device)
        layer.linear.weight.data = ndl.Tensor(data['weight'].T.copy(), device=device)
        layer.linear.bias.data = ndl.Tensor(data['bias'], device=device)
        cond = ndl.Tensor(data['cond'], device=device)
        y = layer(x, cond)
        parameters = {'cond': cond, 'weight': layer.linear.weight, 'bias': layer.linear.bias}
    else:
        layer = nn.SiLU()
        y = layer(x)
        parameters = {}
    assert y.device == device
    stress = 'y64' in data
    # Only low-variance stress cases use the high-precision oracle and absolute
    # bounds accounting for float32 reduction error / sqrt(eps). See A1 report.
    expected_y = data['y64'] if stress else data['y']
    np.testing.assert_allclose(y.numpy(), expected_y, rtol=1e-4, atol=5e-5 if stress else 1e-5)
    (y * ndl.Tensor(data['upstream'], device=device, requires_grad=False)).sum().backward()
    expected_x_grad = data['x64_grad'] if stress else data['x_grad']
    np.testing.assert_allclose(x.grad.numpy(), expected_x_grad, rtol=1e-4,
                               atol=2e-4 if stress else 1e-4)
    for name, tensor in parameters.items():
        expected = data[f'{name}64_grad'] if stress else data[f'{name}_grad']
        if case['op'] == 'ada_group_norm' and name == 'weight':
            expected = expected.T
        np.testing.assert_allclose(tensor.grad.numpy(), expected, rtol=1e-4,
                                   atol=2e-4 if stress else 1e-4)
    layer.eval()
    actual = layer(x, cond) if case['op'] == 'ada_group_norm' else layer(x)
    np.testing.assert_array_equal(y.numpy(), actual.numpy())


@pytest.mark.parametrize('device', devices(), ids=str)
def test_groupnorm_keeps_samples_independent(device):
    rng = np.random.default_rng(93)
    first = rng.standard_normal((1, 8, 3, 2)).astype('float32')
    other = rng.standard_normal(first.shape).astype('float32') * 1000
    layer = nn.GroupNorm(2, 8, device=device)
    alone = layer(ndl.Tensor(first, device=device)).numpy()
    batched = layer(ndl.Tensor(np.concatenate([first, other]), device=device)).numpy()[:1]
    np.testing.assert_array_equal(alone, batched)


@pytest.mark.parametrize('device', devices(), ids=str)
def test_zero_adaptive_projection_is_nonaffine_groupnorm(device):
    layer = nn.AdaGroupNorm(64, 7, device=device)
    layer.linear.weight.data = ndl.Tensor(np.zeros((7, 128), dtype='float32'), device=device)
    layer.linear.bias.data = ndl.Tensor(np.zeros(128, dtype='float32'), device=device)
    rng = np.random.default_rng(94)
    x = ndl.Tensor(rng.standard_normal((2, 64, 2, 3)).astype('float32'), device=device)
    cond = ndl.Tensor(rng.standard_normal((2, 7)).astype('float32'), device=device)
    np.testing.assert_array_equal(layer(x, cond).numpy(), layer.norm(x).numpy())
    assert len(layer.parameters()) == 2
    assert len(layer.norm.parameters()) == 0


@pytest.mark.parametrize('groups,channels', [(0, 8), (2, 0), (3, 8), (True, 8)])
def test_invalid_groups_fail_at_construction(groups, channels):
    with pytest.raises(ValueError):
        nn.GroupNorm(groups, channels)


@pytest.mark.parametrize('eps', [0, -1, float('nan'), float('inf')])
def test_invalid_epsilon(eps):
    with pytest.raises(ValueError):
        nn.GroupNorm(2, 8, eps=eps)


def test_invalid_input_and_conditioning_shapes():
    device = devices()[0]
    layer = nn.GroupNorm(2, 8, device=device)
    with pytest.raises(ValueError):
        layer(ndl.Tensor(np.ones((2, 4, 3), dtype='float32'), device=device))
    adaptive = nn.AdaGroupNorm(8, 5, device=device)
    with pytest.raises(ValueError):
        adaptive(ndl.Tensor(np.ones((2, 8, 3), dtype='float32'), device=device),
                 ndl.Tensor(np.ones((1, 5), dtype='float32'), device=device))


@pytest.mark.parametrize('device', devices(), ids=str)
def test_constant_groupnorm_returns_bias_with_zero_weight_gradient(device):
    layer = nn.GroupNorm(2, 8, device=device)
    bias = np.arange(8, dtype='float32') / 8
    layer.bias.data = ndl.Tensor(bias, device=device)
    x = ndl.Tensor(np.full((2, 8, 3, 2), 3.25, dtype='float32'), device=device)
    y = layer(x)
    np.testing.assert_array_equal(y.numpy(), np.broadcast_to(bias.reshape(1, 8, 1, 1), x.shape))
    y.sum().backward()
    np.testing.assert_array_equal(layer.weight.grad.numpy(), np.zeros(8, dtype='float32'))


@pytest.mark.skipif(BACKEND != 'np', reason='float64 finite differences use the NumPy backend')
@pytest.mark.parametrize('kind', ['group_norm', 'silu'])
def test_input_gradient_by_finite_differences(kind):
    rng = np.random.default_rng(95)
    values = rng.standard_normal((1, 4, 2))
    upstream = rng.standard_normal(values.shape)
    layer = nn.GroupNorm(2, 4, dtype='float64') if kind == 'group_norm' else nn.SiLU()
    x = ndl.Tensor(values, dtype='float64')
    (layer(x) * ndl.Tensor(upstream, dtype='float64', requires_grad=False)).sum().backward()
    numerical = np.empty_like(values)
    step = 1e-6
    for index in np.ndindex(values.shape):
        plus, minus = values.copy(), values.copy()
        plus[index] += step
        minus[index] -= step
        a = layer(ndl.Tensor(plus, dtype='float64', requires_grad=False)).numpy()
        b = layer(ndl.Tensor(minus, dtype='float64', requires_grad=False)).numpy()
        numerical[index] = ((a - b) * upstream).sum() / (2 * step)
    np.testing.assert_allclose(x.grad.numpy(), numerical, rtol=1e-6, atol=1e-6)
