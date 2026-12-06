"""Real DIAMOND model spec for the generic correctness/benchmark harnesses."""
from dataclasses import replace

import numpy as np

from needle import ops
from needle.models.diamond.rollout import DiamondRolloutModel
from needle.models.diamond.sampling import EulerSampler, SamplerConfig
from needle.runtime import GenerationSettings, InputPart, Request
from .spec import ModelSpec


def diamond_spec(module, *, max_frames=16, max_denoise_steps=8, default_frames=3,
                 sampler=None, seed=2026):
    """Share loaded weights; create fresh adapters and deterministic host requests.

    The handwritten baseline uses the same Needle module and supplied noise.
    This wires correctness checks; existing benchmark accounting/timing issues
    still need resolving before treating harness output as a performance result.
    """
    sampler = sampler or SamplerConfig()
    prototype = DiamondRolloutModel(module, max_frames=max_frames, max_denoise_steps=max_denoise_steps, sampler=sampler)
    if isinstance(default_frames, bool) or not isinstance(default_frames, int) or not 1 <= default_frames <= max_frames:
        raise ValueError('default_frames must fit the deployment frame bound')
    cfg = module.cfg.inner_model
    device = prototype.config.device
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad = False

    def make_request(index, limits):
        frames = limits['rollout']
        if isinstance(frames, bool) or not isinstance(frames, int) or not 1 <= frames <= max_frames:
            raise ValueError('request frame limit exceeds deployment bounds')
        rng = np.random.default_rng(seed+index)
        image = (cfg.img_channels, cfg.image_size, cfg.image_size)
        values = dict(history=rng.uniform(-1, 1, (cfg.num_steps_conditioning,)+image).astype('float32'),
                      actions=rng.integers(0, cfg.num_actions, cfg.num_steps_conditioning),
                      next_actions=rng.integers(0, cfg.num_actions, frames),
                      noises=rng.normal(size=(frames,)+image).astype('float32'))
        return Request(prototype.model_id, {name: InputPart('array', value) for name, value in values.items()},
                       request_id=f'diamond-{index}', settings=GenerationSettings(loop_limits=dict(limits)))

    def handwritten(request, emit=None, evaluated=None):
        # Validate through the same ingest contract, but execute no graph/runtime.
        prepared = prototype.process_input(request)
        limits = prototype.loop_caps(request)
        frames = limits['rollout']
        def supplied_prefix(value):
            if value.shape[1] != frames:
                value = ops.split_sections(value, (frames, value.shape[1]-frames), axis=1)[0]
            return value.transpose((0, 1))
        result = EulerSampler(module, replace(sampler, num_steps_denoising=limits['denoise'])).rollout(
            prepared['history'], prepared['actions'], supplied_prefix(prepared['next_actions']),
            supplied_prefix(prepared['noises']), on_frame=emit, retain_frames=False, on_evaluation=evaluated)
        return dict(final_frame=result.final_frame,
                    final_history=result.final_history, final_actions=result.final_actions)

    def work_counts(request):
        limits = prototype.loop_caps(request)
        return dict(outputs=limits['rollout'], evals=limits['rollout']*limits['denoise'])

    return ModelSpec(name='diamond_rollout',
        model_factory=lambda: DiamondRolloutModel(module, max_frames=max_frames,
            max_denoise_steps=max_denoise_steps, sampler=sampler),
        make_request=make_request, default_loop_limits={'rollout': default_frames, 'denoise': sampler.num_steps_denoising},
        reference=handwritten, horizon_loop='rollout', budget_loop='denoise', device=str(device), rtol=0, atol=0,
        reference_with_stream=handwritten, work_counts=work_counts, evaluation_nodes=('denoise_step',),
        output_unit='frames', evaluation_unit='denoiser_rows')
