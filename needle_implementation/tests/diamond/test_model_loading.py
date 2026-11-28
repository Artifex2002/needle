"""Strict DIAMOND loading and device-resident categorical embedding checks."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

import needle as ndl
from needle.backend_selection import BACKEND, array_api
from needle.models.diamond import (Denoiser, DenoiserConfig, InnerModelConfig,
                                   load_weights, named_tensors, validate_actions)
from needle.models.diamond.blocks import ActionEmbedding, UNet
from needle.models.diamond.loading import WeightError


def devices():
    if BACKEND == 'np':
        return [ndl.cpu()]
    result = [ndl.cpu_numpy()]
    if ndl.cpu().enabled():
        result.append(ndl.cpu())
    return result


def tiny(device):
    cfg = InnerModelConfig(img_channels=1, num_steps_conditioning=2, cond_channels=8,
                           depths=(1,), channels=(8,), attn_depths=(0,), image_size=8)
    return Denoiser(DenoiserConfig(cfg), device=device)


def arrays_for(model):
    return {name: np.full(tensor.shape, 0.125, dtype='float32')
            for name, tensor in named_tensors(model).items()}


@pytest.mark.parametrize('device', devices(), ids=str)
def test_all_parameters_and_fourier_buffer_load(tmp_path, device):
    model = tiny(device)
    values = arrays_for(model)
    path = tmp_path/'weights.npz'
    np.savez_compressed(path, **values)
    load_weights(model, path)
    assert model._weights_loaded
    assert len(values) == len(model.parameters())+1
    assert 'inner_model.noise_emb.weight' in values
    assert not any('_labels' in name for name in values)
    for name, tensor in named_tensors(model).items():
        np.testing.assert_array_equal(tensor.numpy(), values[name])


@pytest.mark.parametrize('kind', ['missing', 'extra', 'shape', 'dtype', 'nan'])
def test_bad_archive_cannot_partially_mutate_model(tmp_path, kind):
    model = tiny(devices()[0])
    tensors = named_tensors(model)
    before = {name: value.numpy().copy() for name, value in tensors.items()}
    values = arrays_for(model)
    name = list(values)[-1]
    if kind == 'missing':
        del values[name]
    elif kind == 'extra':
        values['unexpected'] = np.zeros(1, dtype='float32')
    elif kind == 'shape':
        values[name] = np.zeros((29,), dtype='float32')
    elif kind == 'dtype':
        values[name] = values[name].astype('float64')
    else:
        values[name].flat[0] = np.nan
    path = tmp_path/'bad.npz'
    np.savez_compressed(path, **values)
    with pytest.raises(WeightError):
        load_weights(model, path)
    assert not model._weights_loaded
    for name, tensor in tensors.items():
        np.testing.assert_array_equal(tensor.numpy(), before[name])


def test_manifest_detects_same_shape_changed_values(tmp_path):
    model = tiny(devices()[0])
    values = arrays_for(model)
    records = {name: {'shape': list(value.shape), 'dtype': str(value.dtype),
                       'sha256': hashlib.sha256(value.tobytes()).hexdigest()}
               for name, value in values.items()}
    metadata = tmp_path/'manifest.json'
    metadata.write_text(json.dumps({'archives': {'weights.needle.npz': records}}))
    name = list(values)[0]
    values[name].flat[0] += 1
    archive = tmp_path/'changed.npz'
    np.savez_compressed(archive, **values)
    with pytest.raises(WeightError, match='hash'):
        load_weights(model, archive, metadata)


@pytest.mark.parametrize('bad', [[[-1, 0, 1, 2]], [[0, 1, 2, 4]], [[0, 0.5, 1, 2]],
                               [[0, np.nan, 1, 2]], [[0, 1, 2]], [], [[True]*4]])
def test_host_action_validation_rejects_invalid_categories(bad):
    with pytest.raises(ValueError):
        validate_actions(bad)


def test_host_action_validation_keeps_valid_order():
    actions = np.asarray([[0, 1, 2, 3], [3, 3, 1, 0]], dtype='int64')
    result = validate_actions(actions)
    assert result.dtype == 'float32'
    np.testing.assert_array_equal(result, actions)


@pytest.mark.parametrize('device', devices(), ids=str)
def test_action_embedding_reference_and_no_host_readback(monkeypatch, device):
    path = Path(__file__).resolve().parents[3]/'docs/diamond/fixtures/a1_existing/arrays.npz'
    with np.load(path, allow_pickle=False) as archive:
        values = {key.split('/', 1)[1]: archive[key].copy() for key in archive.files
                  if key.startswith('embedding_b2/')}
    layer = ActionEmbedding(4, 64, device)
    layer.weight.data = ndl.Tensor(values['weight'], device=device)
    actions = ndl.Tensor(validate_actions(values['indices']), device=device, requires_grad=False)
    upstream = ndl.Tensor(values['upstream'], device=device, requires_grad=False)
    def forbidden(*args):
        raise AssertionError('embedding attempted a host tensor read')
    with monkeypatch.context() as context:
        context.setattr(ndl.Tensor, 'numpy', forbidden)
        if BACKEND == 'nd':
            context.setattr(array_api.NDArray, 'numpy', forbidden)
        output = layer(actions).reshape((2, 256))
        (output*upstream).sum().backward()
    np.testing.assert_array_equal(output.numpy(), values['y'])
    np.testing.assert_allclose(layer.weight.grad.numpy(), values['weight_grad'], atol=1e-6)


def test_unloaded_denoiser_rejects_execution():
    model = tiny(devices()[0])
    with pytest.raises(RuntimeError, match='checkpoint'):
        model.denoise(None, None, None, None)


def test_reject_nondivisible_image_configuration():
    with pytest.raises(ValueError, match='divisible'):
        InnerModelConfig(image_size=63)
    cfg = InnerModelConfig(cond_channels=8, depths=(1, 1), channels=(8, 8),
                           attn_depths=(0, 0), image_size=8)
    layer = UNet(cfg, devices()[0])
    with pytest.raises(ValueError, match='divisible'):
        layer(ndl.Tensor(np.ones((1, 8, 3, 4), dtype='float32'), device=devices()[0]), None)


def test_no_framework_imported_by_model():
    assert 'torch' not in sys.modules
    assert 'tensorflow' not in sys.modules


@pytest.mark.parametrize('device', devices(), ids=str)
def test_actual_high_resolution_groupnorm_accuracy(device):
    from needle import nn
    path = Path(__file__).resolve().parents[3]/'docs/diamond/fixtures/a2_normalization/arrays.npz'
    with np.load(path, allow_pickle=False) as data:
        layer = nn.AdaGroupNorm(64, 256, device=device)
        layer.linear.weight.data = ndl.Tensor(data['linear.weight'].T.copy(), device=device)
        layer.linear.bias.data = ndl.Tensor(data['linear.bias'], device=device)
        x = ndl.Tensor(data['x'], device=device, requires_grad=False)
        cond = ndl.Tensor(data['cond'], device=device, requires_grad=False)
        expected = data['output'].copy()
    np.testing.assert_allclose(layer(x, cond).numpy(), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize('sigma_data,offset', [(float('nan'), 0.3), (0.5, float('inf')),
                                              (0, 0.3), (0.5, -0.1)])
def test_invalid_sigma_configuration(sigma_data, offset):
    with pytest.raises(ValueError):
        DenoiserConfig(sigma_data=sigma_data, sigma_offset_noise=offset)


@pytest.mark.parametrize('device', devices(), ids=str)
def test_one_node_runtime_adapter_matches_tiny_standalone(tmp_path, device):
    from needle.models.diamond.adapter import DiamondDenoiserModel
    from needle.runtime import InputPart, Request, SerialExecutor
    from needle.runtime.device import inference_mode

    model = tiny(device)
    path = tmp_path/'weights.npz'
    np.savez_compressed(path, **arrays_for(model))
    load_weights(model, path)
    adapter = DiamondDenoiserModel(model)
    noisy = np.full((1, 8, 8), 0.25, dtype='float32')
    history = np.zeros((2, 1, 8, 8), dtype='float32')
    actions = np.asarray([0, 3], dtype='float32')
    request = Request(adapter.model_id, {
        'noisy': InputPart('array', noisy), 'history': InputPart('array', history),
        'actions': InputPart('array', actions), 'sigma': InputPart('scalar', 0.5)})
    executor = SerialExecutor(adapter)
    graph = executor.run(request)
    with inference_mode():
        standalone = model.denoise(
            ndl.Tensor(noisy.reshape(1, 1, 8, 8), device=device, requires_grad=False),
            ndl.Tensor(np.asarray([0.5], dtype='float32'), device=device, requires_grad=False),
            ndl.Tensor(history.reshape(1, 2, 8, 8), device=device, requires_grad=False),
            ndl.Tensor(actions.reshape(1, 2), device=device, requires_grad=False))
    np.testing.assert_array_equal(graph.numpy(), standalone.numpy())
    assert executor.store.build_counts['denoiser'] == 1
    assert adapter.declare_state() == []


@pytest.mark.parametrize('device', devices(), ids=str)
def test_shared_scalar_sigma_matches_repeated_per_row_sigma(tmp_path, device):
    from needle.runtime.device import inference_mode

    model = tiny(device)
    path = tmp_path/'weights.npz'
    np.savez_compressed(path, **arrays_for(model))
    load_weights(model, path)
    rng = np.random.default_rng(103)
    noisy = ndl.Tensor(rng.standard_normal((2, 1, 8, 8)).astype('float32'), device=device, requires_grad=False)
    history = ndl.Tensor(np.zeros((2, 2, 8, 8), dtype='float32'), device=device, requires_grad=False)
    actions = ndl.Tensor(np.asarray([[0, 3], [1, 2]], dtype='float32'), device=device, requires_grad=False)
    shared = ndl.Tensor(np.asarray(0.5, dtype='float32'), device=device, requires_grad=False)
    repeated = ndl.Tensor(np.full(2, 0.5, dtype='float32'), device=device, requires_grad=False)
    with inference_mode():
        a = model.denoise(noisy, shared, history, actions)
        b = model.denoise(noisy, repeated, history, actions)
    np.testing.assert_array_equal(a.numpy(), b.numpy())
