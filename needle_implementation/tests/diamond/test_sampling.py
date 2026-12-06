"""Sampler checks against independent pinned DIAMOND CPU control fixtures."""
import json
from pathlib import Path

import numpy as np
import pytest

from devices import requested_device

import needle as ndl
from needle.models.diamond.sampling import EulerSampler, SamplerConfig, build_sigmas

FIXTURES = Path(__file__).resolve().parents[3]/'docs/diamond/fixtures/a3_sampling'
MANIFEST = json.loads((FIXTURES/'manifest.json').read_text())
DEVICE = requested_device(ndl.cpu())
pytestmark = pytest.mark.skipif(hasattr(DEVICE, 'enabled') and not DEVICE.enabled(),
                                reason='native CPU backend is not built')


def tensor(value):
    return ndl.Tensor(value, device=DEVICE, requires_grad=False)


class Probe:
    def __init__(self):
        self.calls = 0

    def denoise(self, noisy, sigma, history, actions):
        self.calls += 1
        batch = noisy.shape[0]
        mean = history.sum(axes=(1, 2, 3))/int(np.prod(history.shape[1:]))
        mean = mean.reshape((batch, 1, 1, 1)).broadcast_to(noisy.shape)
        action = (actions.sum(axes=(1,))/actions.shape[1]).reshape((batch, 1, 1, 1))
        action = action.broadcast_to(noisy.shape)
        sigma = sigma.reshape((1, 1, 1, 1)).broadcast_to(noisy.shape)
        return noisy*.25+mean*.5+action*.01+sigma*.02


@pytest.mark.parametrize('count', MANIFEST['schedule_step_counts'])
def test_reference_schedule(count):
    with np.load(FIXTURES/'arrays.npz') as arrays:
        actual = build_sigmas(SamplerConfig(num_steps_denoising=count), DEVICE).numpy()
        np.testing.assert_allclose(actual, arrays[f'sigmas/{count}'], rtol=2e-6, atol=1e-8)
        if count == 3:
            np.testing.assert_array_equal(actual, arrays[f'sigmas/{count}'])


@pytest.mark.parametrize('case', MANIFEST['cases'], ids=lambda c: c['name'])
def test_reference_rollout(case, monkeypatch):
    with np.load(FIXTURES/'arrays.npz') as arrays:
        name = case['name']
        host = {key: arrays[f'{name}/{key}'].copy() for key in ('history', 'actions', 'next_actions', 'noises')}
        inputs = {key: tensor(value) for key, value in host.items()}
        probe = Probe()
        sampler = EulerSampler(probe, SamplerConfig(num_steps_denoising=case['steps']), device=DEVICE)
        def forbidden(*args, **kwargs):
            raise AssertionError('host readback inside sampler')
        with monkeypatch.context() as guard:
            guard.setattr(ndl.Tensor, 'numpy', forbidden)
            result = sampler.rollout(**inputs)
        assert probe.calls == case['frames']*case['steps']
        for index, frame in enumerate(result.frames):
            np.testing.assert_allclose(frame.history.numpy(), arrays[f'{name}/{index}/history'], rtol=2e-6, atol=1e-6)
            np.testing.assert_array_equal(frame.actions.numpy(), arrays[f'{name}/{index}/actions'])
            for step, state in enumerate(frame.sample.trajectory):
                assert not state.requires_grad
                np.testing.assert_allclose(state.numpy(), arrays[f'{name}/{index}/trajectory'][step], rtol=2e-6, atol=1e-6)
        np.testing.assert_allclose(result.final_history.numpy(), arrays[f'{name}/final_history'], rtol=2e-6, atol=1e-6)
        np.testing.assert_array_equal(result.final_actions.numpy(), arrays[f'{name}/final_actions'])
        for key, value in inputs.items():
            np.testing.assert_array_equal(value.numpy(), host[key])


@pytest.mark.parametrize('kwargs', [dict(num_steps_denoising=0), dict(rho=0), dict(sigma_min=0),
                                   dict(sigma_max=float('nan')), dict(order=2), dict(s_churn=1)])
def test_reject_unsupported_config(kwargs):
    with pytest.raises(ValueError):
        SamplerConfig(**kwargs)


@pytest.mark.parametrize('sigmas', [[5, .2, 0], [5, .2, .3, 0], [5, .2, .1, .01], [5, float('nan'), .1, 0]])
def test_reject_bad_custom_schedule(sigmas):
    with pytest.raises(ValueError):
        EulerSampler(Probe(), device=DEVICE, sigmas=sigmas)
