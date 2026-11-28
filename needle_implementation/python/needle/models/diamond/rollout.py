"""DIAMOND observation rollout declared as runtime-owned nested graph loops."""
from dataclasses import replace

import numpy as np

import needle as ndl
from needle import init, ops
from needle.runtime import Component, Graph, GraphNode, Loop, Model, ModelConfig, Sequential, TensorBundle, Walk, WalkStep
from needle.runtime.device import inference_mode
from .loading import validate_actions
from .sampling import SamplerConfig, build_sigmas, euler_step


def shift_first(value):
    """First item and rotated queue, along axis 1, without host reads."""
    if value.shape[1] == 1:
        return value, value
    first, tail = ops.split_sections(value, (1, value.shape[1]-1), axis=1)
    return first, ops.concatenate([tail, first], axis=1)


class InitFrame(Component):
    def forward(self, tensors, metas):
        noise, noises = shift_first(tensors['noises'])
        action, next_actions = shift_first(tensors['next_actions'])
        actions = tensors['actions']
        if actions.shape[1] > 1:
            prefix = ops.split_sections(actions, (actions.shape[1]-1, 1), axis=1)[0]
            actions = ops.concatenate([prefix, action], axis=1)
        else:
            actions = action
        return dict(x=noise.reshape((noise.shape[0],)+tuple(noise.shape[2:])),
                    current_actions=actions, active_schedule=tensors['schedule'],
                    remaining_noises=noises, remaining_actions=next_actions)


class DenoiseStep(Component):
    def __init__(self, module):
        self.module = module

    def forward(self, tensors, metas):
        schedule = tensors['active_schedule']
        columns = ops.split(schedule, axis=1)
        sigma, next_sigma = columns[0], columns[1]
        _, rotated = shift_first(schedule)
        history = tensors['history']
        batch, length, channels, height, width = history.shape
        prediction = self.module.denoise(tensors['x'], sigma,
            history.reshape((batch, length*channels, height, width)), tensors['current_actions'])
        return dict(next_x=euler_step(tensors['x'], prediction, sigma, next_sigma), next_schedule=rotated)


class CommitFrame(Component):
    def forward(self, tensors, metas):
        history, actions, frame = tensors['history'], tensors['current_actions'], tensors['refined']
        batch, length, channels, height, width = history.shape
        last = frame.reshape((batch, 1, channels, height, width))
        if length > 1:
            tail = ops.split_sections(history, (1, length-1), axis=1)[1]
            history = ops.concatenate([tail, last], axis=1)
        else:
            history = last
        _, actions = shift_first(actions)
        return dict(frame=frame, new_history=history, new_actions=actions)


class DiamondRolloutModel(Model):
    """Supplied-action/noise rollout; weights shared, histories are graph edges.

    Host inputs: normalized history (T,C,H,W), actions (T,), next_actions (F,)
    and unit-normal noises (F,C,H,W). Optional loop_limits: rollout, denoise.
    Emit one device tensor per committed frame; final result includes history.
    Queue padding is a bounded baseline for batching different horizons. It is
    not a streaming noise source or a memory/performance optimization.
    """
    def __init__(self, module, *, max_frames=16, max_denoise_steps=8, sampler=None):
        if not module._weights_loaded:
            raise ValueError('load a complete denoiser checkpoint before creating the adapter')
        for value in (max_frames, max_denoise_steps):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError('deployment loop bounds must be positive integers')
        self.sampler = sampler or SamplerConfig()
        if self.sampler.num_steps_denoising > max_denoise_steps:
            raise ValueError('default sampler steps exceed deployment bound')
        self.module = module
        self.max_frames, self.max_denoise_steps = max_frames, max_denoise_steps
        super().__init__(ModelConfig('diamond_rollout', device=module.inner_model.conv_in.weight.device))

    @property
    def nodes(self):
        return ('init_frame', 'denoise_step', 'commit_frame')

    def declare_graph(self):
        initialize = GraphNode('init_frame', ['noises', 'next_actions', 'actions', 'schedule'],
            ['x', 'current_actions', 'active_schedule', 'remaining_noises', 'remaining_actions'])
        denoise = Loop('denoise', GraphNode('denoise_step',
            ['x', 'history', 'current_actions', 'active_schedule'], ['next_x', 'next_schedule']),
            self.max_denoise_steps, carry={'next_x': 'x', 'next_schedule': 'active_schedule'},
            outputs={'refined': 'next_x'})
        commit = GraphNode('commit_frame', ['history', 'current_actions', 'refined'],
                           ['frame', 'new_history', 'new_actions'])
        rollout = Loop('rollout', Sequential([initialize, denoise, commit]), self.max_frames,
            carry={'new_history': 'history', 'new_actions': 'actions',
                   'remaining_noises': 'noises', 'remaining_actions': 'next_actions'},
            outputs={'final_frame': 'frame', 'final_history': 'new_history', 'final_actions': 'new_actions'})
        return Graph([Walk('rollout', rollout,
            {name: name for name in ('final_frame', 'final_history', 'final_actions')})])

    def create_component(self, node, device, dtype):
        if device != self.config.device or dtype != 'float32':
            raise ValueError('invalid rollout device/dtype binding')
        if node == 'init_frame':
            return InitFrame()
        if node == 'denoise_step':
            return DenoiseStep(self.module)
        if node == 'commit_frame':
            return CommitFrame()
        raise ValueError(f'unknown DIAMOND component {node!r}')

    def loop_caps(self, request):
        limits = dict(request.settings.loop_limits)
        if set(limits)-{'rollout', 'denoise'}:
            raise ValueError('unknown DIAMOND loop limit')
        noise_shape = np.asarray(request.input('noises').payload).shape
        if not noise_shape:
            raise ValueError('noise must have a frame axis')
        frames = noise_shape[0]
        caps = dict(rollout=limits.get('rollout', frames),
                    denoise=limits.get('denoise', self.sampler.num_steps_denoising))
        for name, bound in [('rollout', min(frames, self.max_frames)), ('denoise', self.max_denoise_steps)]:
            value = caps[name]
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= bound:
                raise ValueError(f'{name} limit must be an integer in [1,{bound}]')
        return caps

    def process_input(self, request):
        cfg = self.module.cfg.inner_model
        image = (cfg.img_channels, cfg.image_size, cfg.image_size)
        length = cfg.num_steps_conditioning
        history = np.asarray(request.input('history').payload, dtype='float32')
        actions = np.asarray(request.input('actions').payload)
        noises = np.asarray(request.input('noises').payload, dtype='float32')
        next_actions = np.asarray(request.input('next_actions').payload)
        if (history.shape != (length,)+image or actions.shape != (length,)
                or noises.ndim != 4 or noises.shape[1:] != image
                or not 1 <= noises.shape[0] <= self.max_frames
                or next_actions.shape != (noises.shape[0],)):
            raise ValueError('invalid history/action/noise shapes or frame count')
        if (not np.isfinite(history).all() or not np.isfinite(noises).all()
                or (history < -1).any() or (history > 1).any()):
            raise ValueError('history must be normalized and history/noise finite')
        caps = self.loop_caps(request)
        actions = validate_actions(actions.reshape(1, length), cfg.num_actions, length)
        next_actions = validate_actions(next_actions.reshape(1, -1), cfg.num_actions, noises.shape[0])
        padded_noises = np.zeros((1, self.max_frames)+image, dtype='float32')
        padded_actions = np.zeros((1, self.max_frames), dtype='float32')
        padded_noises[0, :noises.shape[0]] = noises
        padded_actions[0, :noises.shape[0]] = next_actions[0]
        arrays = dict(history=history[None], actions=actions, noises=padded_noises, next_actions=padded_actions)
        tensors = {name: ndl.Tensor(value, device=self.config.device, requires_grad=False)
                   for name, value in arrays.items()}
        with inference_mode():
            schedule = build_sigmas(replace(self.sampler, num_steps_denoising=caps['denoise']), self.config.device)
            padding = self.max_denoise_steps-caps['denoise']
            if padding:
                schedule = ops.concatenate([schedule, init.zeros(padding, device=self.config.device, requires_grad=False)])
            tensors['schedule'] = schedule.reshape((1, self.max_denoise_steps+1))
        return TensorBundle(tensors)

    def select_walks(self, request):
        return [WalkStep('rollout')]

    def stream(self, request, node, outputs):
        return outputs['frame'] if node == 'commit_frame' else None

    def postprocess(self, request, outputs):
        return dict(outputs.tensors)
