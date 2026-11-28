"""Standalone Needle Euler sampler and supplied-action observation rollout.

This is the handwritten inference baseline. Full runtime rollout/denoise loops
will schedule the same per-step equations through graph nodes in Stage 7.
"""
from dataclasses import dataclass
import math

import numpy as np

import needle as ndl
from needle import init, ops
from needle.runtime.device import inference_mode


@dataclass(frozen=True)
class SamplerConfig:
    num_steps_denoising: int = 3
    sigma_min: float = 0.002
    sigma_max: float = 5.0
    rho: int = 7
    order: int = 1
    s_churn: float = 0.0

    def __post_init__(self):
        for name in ('num_steps_denoising', 'rho'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if (not math.isfinite(self.sigma_min) or not math.isfinite(self.sigma_max)
                or not 0 < self.sigma_min <= self.sigma_max):
            raise ValueError('sigma bounds must be finite, positive and ordered')
        if self.order != 1 or self.s_churn != 0:
            raise ValueError('this sampler implements first-order Euler with zero churn only')


def build_sigmas(cfg, device):
    """Karras schedule built once with float32 Needle tensor operations."""
    count = cfg.num_steps_denoising
    ramp = np.asarray([i/(count-1) for i in range(count)] if count > 1 else [0], dtype='float32')
    ramp = ndl.Tensor(ramp, device=device, requires_grad=False)
    lower, upper = cfg.sigma_min**(1/cfg.rho), cfg.sigma_max**(1/cfg.rho)
    sigmas = (upper+ramp*(lower-upper))**cfg.rho
    return ops.concatenate([sigmas, init.zeros(1, device=device, requires_grad=False)])


def _broadcast_sigma(sigma, shape):
    if sigma.shape == ():
        sigma = sigma.reshape((1,)*len(shape))
    elif sigma.shape == (shape[0],):
        sigma = sigma.reshape((shape[0],)+(1,)*(len(shape)-1))
    else:
        raise ValueError('sigma must be scalar or one value per batch row')
    return sigma.broadcast_to(shape)


def euler_step(noisy, denoised, sigma, next_sigma):
    """Preserve reference subtraction/division/multiplication/update order."""
    if noisy.shape != denoised.shape:
        raise ValueError('noisy and denoised frames must have equal shapes')
    derivative = (noisy-denoised)/_broadcast_sigma(sigma, noisy.shape)
    delta = _broadcast_sigma(next_sigma-sigma, noisy.shape)
    return noisy+derivative*delta


@dataclass(frozen=True)
class SampleResult:
    frame: object
    trajectory: tuple
    denoised: tuple


@dataclass(frozen=True)
class FrameResult:
    history: object
    actions: object
    sample: SampleResult


@dataclass(frozen=True)
class RolloutResult:
    frames: tuple
    final_history: object
    final_actions: object
    final_frame: object


class EulerSampler:
    def __init__(self, denoiser, cfg=None, *, device=None, sigmas=None):
        self.denoiser = denoiser
        self.cfg = cfg or SamplerConfig()
        self.device = device if device is not None else denoiser.inner_model.conv_in.weight.device
        if sigmas is None:
            self.sigmas = build_sigmas(self.cfg, self.device)
        else:
            values = np.asarray(sigmas, dtype='float32')
            if (values.shape != (self.cfg.num_steps_denoising+1,) or not np.isfinite(values).all()
                    or values[-1] != 0 or (values[:-1] <= 0).any()
                    or (values[1:]-values[:-1] > 0).any()):
                raise ValueError('supplied sigmas must be a finite descending positive schedule ending at zero')
            self.sigmas = ndl.Tensor(values, device=self.device, requires_grad=False)
        self._steps = tuple(ops.split(self.sigmas, axis=0))

    def _check(self, tensor):
        if tensor.device != self.device or str(tensor.dtype) != 'float32':
            raise ValueError('sampler inputs must be float32 on the sampler device')

    def sample(self, history, actions, noise, *, on_evaluation=None):
        """Generate a frame from supplied unit-normal noise, unscaled at entry.

        History (B,T,C,H,W) and action history (B,T) are immutable within a frame.
        The final Euler result is returned directly, without extra quantization.
        Inputs must be finite and action IDs validated before device ingestion.
        """
        for tensor in (history, actions, noise):
            self._check(tensor)
        if len(history.shape) != 5:
            raise ValueError('history must have shape (B,T,C,H,W)')
        batch, length, channels, height, width = history.shape
        if (noise.shape != (batch, channels, height, width)
                or actions.shape != (batch, length) or min(history.shape) < 1):
            raise ValueError('noise/actions do not match the nonempty frame history')
        with inference_mode():
            fixed_history = history.detach().reshape((batch, length*channels, height, width))
            fixed_actions = actions.detach()
            x = noise.detach()
            trajectory, predictions = [x], []
            for sigma, next_sigma in zip(self._steps[:-1], self._steps[1:]):
                denoised = self.denoiser.denoise(x, sigma, fixed_history, fixed_actions)
                if on_evaluation is not None:
                    on_evaluation(batch)
                x = euler_step(x, denoised, sigma, next_sigma)
                predictions.append(denoised)
                trajectory.append(x)
        return SampleResult(x, tuple(trajectory), tuple(predictions))

    def rollout(self, history, actions, next_actions, noises, *, on_frame=None, retain_frames=True, on_evaluation=None):
        """Observation-only rollout; no reward, termination or policy simulation.

        next_actions is (F,B), noises is (F,B,C,H,W). Match WorldModelEnv.step:
        replace the latest action before sampling, then roll actions and append
        the generated observation only after the complete frame finishes.
        on_frame runs after history commit. retain_frames=False avoids retaining
        full diagnostic trajectories across a timed streamed rollout.
        """
        for tensor in (history, actions, next_actions, noises):
            self._check(tensor)
        if (len(history.shape) != 5 or len(noises.shape) != 5 or len(next_actions.shape) != 2
                or noises.shape[0] < 1):
            raise ValueError('invalid history/noise/action rollout ranks')
        batch, length, channels, height, width = history.shape
        if (noises.shape[1:] != (batch, channels, height, width)
                or actions.shape != (batch, length)
                or next_actions.shape != (noises.shape[0], batch)):
            raise ValueError('rollout batch/frame dimensions differ')
        records = []
        with inference_mode():
            history, actions = history.detach(), actions.detach()
            for action, noise in zip(ops.split(next_actions, axis=0), ops.split(noises, axis=0)):
                latest = action.reshape((batch, 1))
                if length > 1:
                    prefix = ops.split_sections(actions, (length-1, 1), axis=1)[0]
                    frame_actions = ops.concatenate([prefix, latest], axis=1)
                else:
                    frame_actions = latest
                result = self.sample(history, frame_actions, noise, on_evaluation=on_evaluation)
                if retain_frames:
                    records.append(FrameResult(history, frame_actions, result))
                if length > 1:
                    tail = ops.split_sections(history, (1, length-1), axis=1)[1]
                    history = ops.concatenate([tail, result.frame.reshape((batch, 1, channels, height, width))], axis=1)
                    first, tail_actions = ops.split_sections(frame_actions, (1, length-1), axis=1)
                    actions = ops.concatenate([tail_actions, first], axis=1)
                else:
                    history = result.frame.reshape((batch, 1, channels, height, width))
                    actions = frame_actions
                if on_frame is not None:
                    on_frame(result.frame)
        return RolloutResult(tuple(records), history, actions, result.frame)
