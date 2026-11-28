"""Early integration checkpoint: one stateless DIAMOND denoiser graph node."""
import numpy as np

import needle as ndl
from needle.runtime import Component, Graph, GraphNode, Model, ModelConfig, TensorBundle, Walk, WalkStep
from .loading import validate_actions


class DenoiseComponent(Component):
    def __init__(self, module):
        self.module = module

    def forward(self, tensors, metas):
        return {'denoised': self.module.denoise(tensors['noisy'], tensors['sigma'],
                                                tensors['history'], tensors['actions'])}


class DiamondDenoiserModel(Model):
    """One validated host request -> one graph-scheduled denoiser call.

    Host inputs: noisy (C,H,W), normalized history (T,C,H,W), actions (T,),
    scalar sigma. Weights are loaded once and shared. No persistent request
    history/state is hidden here; rollout scheduling belongs to the later adapter.
    """
    def __init__(self, module):
        if not module._weights_loaded:
            raise ValueError('load the denoiser before constructing its runtime adapter')
        device = module.inner_model.conv_in.weight.device
        super().__init__(ModelConfig('diamond_denoiser', device=device))
        self.module = module

    @property
    def nodes(self):
        return ('denoiser',)

    def declare_graph(self):
        inputs = ('noisy', 'sigma', 'history', 'actions')
        return Graph([Walk('denoise', GraphNode('denoiser', inputs, ('denoised',)),
                           {'denoised': 'denoised'})])

    def create_component(self, node, device, dtype):
        if node != 'denoiser' or device != self.config.device or dtype != 'float32':
            raise ValueError('invalid denoiser node/device/dtype binding')
        return DenoiseComponent(self.module)

    def process_input(self, request):
        cfg = self.module.cfg.inner_model
        noisy = np.asarray(request.input('noisy').payload, dtype='float32')
        history = np.asarray(request.input('history').payload, dtype='float32')
        actions = np.asarray(request.input('actions').payload)
        sigma = np.asarray(request.input('sigma').payload, dtype='float32')
        if (noisy.shape != (cfg.img_channels, cfg.image_size, cfg.image_size)
                or history.shape != (cfg.num_steps_conditioning, cfg.img_channels, cfg.image_size, cfg.image_size)
                or actions.shape != (cfg.num_steps_conditioning,) or sigma.shape != ()):
            raise ValueError('invalid single-request denoiser input shapes')
        if (not np.isfinite(noisy).all() or not np.isfinite(history).all() or not np.isfinite(sigma)
                or (history < -1).any() or (history > 1).any() or sigma < 0
                or (sigma == 0 and self.module.cfg.sigma_offset_noise == 0)):
            raise ValueError('denoiser needs finite inputs, normalized history and a valid sigma')
        actions = validate_actions(actions.reshape(1, -1), cfg.num_actions, cfg.num_steps_conditioning)
        arrays = {'noisy': noisy.reshape((1,)+noisy.shape), 'sigma': sigma.reshape(1),
                  'history': history.reshape(1, cfg.num_steps_conditioning*cfg.img_channels,
                                              cfg.image_size, cfg.image_size), 'actions': actions}
        return TensorBundle({name: ndl.Tensor(value, device=self.config.device, requires_grad=False)
                             for name, value in arrays.items()})

    def select_walks(self, request):
        return [WalkStep('denoise')]

    def postprocess(self, request, outputs):
        return outputs['denoised']
