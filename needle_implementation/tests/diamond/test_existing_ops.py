"""DIAMOND-specific CPU correctness audits against pinned plain-array oracles."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

import needle as ndl
from needle import nn, ops
from needle.backend_selection import BACKEND

FIXTURES = Path(__file__).resolve().parents[3]/'docs/diamond/fixtures/a1_existing'
CASES = json.loads((FIXTURES/'manifest.json').read_text())['cases']


def devices():
    if BACKEND == 'np':
        return [ndl.cpu()]
    result = [ndl.cpu_numpy()]
    if ndl.cpu().enabled():
        result.append(ndl.cpu())
    return result


def mapped(value, layout):
    if layout == 'conv':
        return value.transpose(2, 3, 1, 0).copy()
    if layout == 'linear':
        return value.T.copy()
    return value


def set_parameters(layer, data, prefix, layout, device, params):
    for field in ('weight', 'bias'):
        name = prefix+field
        if not hasattr(layer, field):
            continue
        tensor = getattr(layer, field)
        transform = layout if field == 'weight' else 'identity'
        tensor.data = ndl.Tensor(mapped(data[name], transform), device=device)
        params[name] = (tensor, transform)


def attention_replay(x, data, device, params):
    # Audit composition, not a registered model. A2 will package this math.
    norm = nn.GroupNorm(2, 64, device=device)
    qkv_projection = nn.Conv(64, 192, 1, device=device)
    output_projection = nn.Conv(64, 64, 1, device=device)
    set_parameters(norm, data, 'norm.norm.', 'identity', device, params)
    set_parameters(qkv_projection, data, 'qkv_proj.', 'conv', device, params)
    set_parameters(output_projection, data, 'out_proj.', 'conv', device, params)
    batch, channels, height, width = x.shape
    heads, head_dim, length = channels//8, 8, height*width
    normalized = norm(x)
    packed = qkv_projection(normalized)
    grouped = packed.reshape((batch, 3*heads, head_dim, length)).transpose((2, 3))
    q, k, v = ops.split_sections(grouped, (heads, heads, heads), axis=1)
    logits = (q @ k.transpose((2, 3)))/math.sqrt(head_dim)
    probabilities = nn.MultiHeadAttention(dropout=0, causal=False).softmax(logits)
    attended = (probabilities @ v).transpose((2, 3)).reshape((batch, channels, height, width))
    intermediates = {'normalized': normalized, 'packed': packed, 'q': q, 'k': k, 'v': v,
                     'logits': logits, 'probabilities': probabilities}
    # The upstream residual uses the normalized input.
    return normalized+output_projection(attended), intermediates


@pytest.mark.parametrize('device', devices(), ids=str)
@pytest.mark.parametrize('case', CASES, ids=lambda c: c['name'])
def test_existing_diamond_paths(case, device):
    with np.load(FIXTURES/'arrays.npz', allow_pickle=False) as archive:
        data = {key.split('/', 1)[1]: archive[key].copy() for key in archive.files
                if key.startswith(case['name']+'/')}
    params, intermediates = {}, {}
    if case['op'] == 'conv':
        x = ndl.Tensor(data['x'], device=device)
        weight = data['weight']
        layer = nn.Conv(weight.shape[1], weight.shape[0], weight.shape[-1],
                        stride=case['stride'], device=device)
        assert layer.padding == case['padding']
        set_parameters(layer, data, '', 'conv', device, params)
        y = layer(x)
    elif case['op'] == 'embedding':
        # NDArray stores float32; the four valid action IDs are exactly representable.
        indices = ndl.Tensor(data['indices'].astype('float32'), device=device, requires_grad=False)
        layer = nn.Embedding(4, 64, device=device)
        set_parameters(layer, data, '', 'identity', device, params)
        y = layer(indices).reshape((indices.shape[0], 256))
        x = None
    elif case['op'] == 'conditioning':
        x = ndl.Tensor(data['x'], device=device)
        first, last = nn.Linear(256, 256, device=device), nn.Linear(256, 256, device=device)
        set_parameters(first, data, '0.', 'linear', device, params)
        set_parameters(last, data, '2.', 'linear', device, params)
        y = last(nn.SiLU()(first(x)))
    elif case['op'] == 'attention':
        x = ndl.Tensor(data['x'], device=device)
        y, intermediates = attention_replay(x, data, device, params)
    else:
        x = ndl.Tensor(data['sigma'], device=device)
        adjusted = (x**2 + case['sigma_offset_noise']**2)**0.5
        denominator = adjusted**2 + case['sigma_data']**2
        c_in = denominator**-0.5
        c_skip = denominator**-1 * case['sigma_data']**2
        c_out = adjusted * (c_skip**0.5)
        c_noise = ops.log(adjusted)/4
        intermediates = {key: value.reshape(tuple(case['shapes'][key])) for key, value in
                         [('c_in', c_in), ('c_out', c_out), ('c_skip', c_skip), ('c_noise', c_noise)]}
        y = ops.concatenate([value.reshape((math.prod(value.shape),))
                             for value in intermediates.values()])
    assert y.device == device
    np.testing.assert_allclose(y.numpy(), data['y'], rtol=1e-4, atol=1e-5)
    for name, value in intermediates.items():
        np.testing.assert_allclose(value.numpy(), data[name], rtol=1e-4, atol=1e-5, err_msg=name)
    (y*ndl.Tensor(data['upstream'], device=device, requires_grad=False)).sum().backward()
    if x is not None:
        expected = data['sigma_grad'] if case['op'] == 'edm' else data['x_grad']
        np.testing.assert_allclose(x.grad.numpy(), expected, rtol=1e-4, atol=1e-4)
    for name, (parameter, layout) in params.items():
        expected = data['weight_grad64'] if name == 'weight' and 'weight_grad64' in data else data[name+'_grad']
        np.testing.assert_allclose(parameter.grad.numpy(), mapped(expected, layout),
                                   rtol=1e-4, atol=1e-4, err_msg=name)
