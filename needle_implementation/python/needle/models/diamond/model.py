"""Needle implementation of the pinned DIAMOND Atari observation denoiser."""
from dataclasses import dataclass

from needle import nn, ops
from .blocks import ActionEmbedding, FourierFeatures, GroupNorm, UNet
from .config import DenoiserConfig


@dataclass(frozen=True)
class Conditioners:
    c_in: object
    c_out: object
    c_skip: object
    c_noise: object


def _add_dims(tensor, rank):
    return tensor.reshape(tuple(tensor.shape)+(1,)*(rank-len(tensor.shape)))


class InnerModel(nn.Module):
    def __init__(self, cfg, device=None):
        super().__init__()
        self.cfg = cfg
        self.noise_emb = FourierFeatures(cfg.cond_channels, device)
        self.act_emb = nn.Sequential(
            ActionEmbedding(cfg.num_actions, cfg.cond_channels//cfg.num_steps_conditioning, device),
            nn.Flatten())
        self.cond_proj = nn.Sequential(nn.Linear(cfg.cond_channels, cfg.cond_channels, device=device),
                                       nn.SiLU(), nn.Linear(cfg.cond_channels, cfg.cond_channels, device=device))
        self.conv_in = nn.Conv((cfg.num_steps_conditioning+1)*cfg.img_channels,
                               cfg.channels[0], 3, device=device)
        self.unet = UNet(cfg, device)
        self.norm_out = GroupNorm(cfg.channels[0], device)
        self.conv_out = nn.Conv(cfg.channels[0], cfg.img_channels, 3, device=device)
        self._silu = nn.SiLU()

    def forward(self, noisy_next_obs, c_noise, obs, act):
        cond = self.cond_proj(self.noise_emb(c_noise)+self.act_emb(act))
        x = self.conv_in(ops.concatenate([obs, noisy_next_obs], axis=1))
        x, _, _ = self.unet(x, cond)
        return self.conv_out(self._silu(self.norm_out(x)))


class Denoiser(nn.Module):
    """Checkpoint-backed float32 denoiser for fixed, divisible Atari image sizes.

    Tensor inputs must be finite; categorical actions must have been validated
    before device ingestion with validate_actions. No host tensor reads occur
    in forward. Runtime adapters will own request state and frame histories.
    """
    def __init__(self, cfg=None, device=None):
        super().__init__()
        self.cfg = cfg or DenoiserConfig()
        self.inner_model = InnerModel(self.cfg.inner_model, device)
        self._weights_loaded = False

    def compute_conditioners(self, sigma):
        if sigma.shape == ():
            sigma = sigma.reshape((1,))
        adjusted = (sigma**2+self.cfg.sigma_offset_noise**2)**0.5
        denominator = adjusted**2+self.cfg.sigma_data**2
        c_in = denominator**-0.5
        c_skip = denominator**-1*self.cfg.sigma_data**2
        c_out = adjusted*(c_skip**0.5)
        c_noise = ops.log(adjusted)/4
        return Conditioners(*(_add_dims(value, rank) for value, rank in
                               zip((c_in, c_out, c_skip, c_noise), (4, 4, 4, 1))))

    def compute_model_output(self, noisy_next_obs, obs, act, cs):
        rescaled_obs = obs/self.cfg.sigma_data
        rescaled_noise = noisy_next_obs*cs.c_in.broadcast_to(noisy_next_obs.shape)
        noise = cs.c_noise.broadcast_to((noisy_next_obs.shape[0],))
        return self.inner_model(rescaled_noise, noise, rescaled_obs, act)

    def wrap_model_output(self, noisy_next_obs, model_output, cs):
        skip = cs.c_skip.broadcast_to(noisy_next_obs.shape)
        out = cs.c_out.broadcast_to(noisy_next_obs.shape)
        return ops.quantize_uint8(skip*noisy_next_obs+out*model_output)

    def denoise(self, noisy_next_obs, sigma, obs, act):
        if not self._weights_loaded:
            raise RuntimeError('load a complete checkpoint-array archive before denoising')
        cfg = self.cfg.inner_model
        batch = noisy_next_obs.shape[0]
        image_shape = (batch, cfg.img_channels, cfg.image_size, cfg.image_size)
        history_shape = (batch, cfg.img_channels*cfg.num_steps_conditioning, cfg.image_size, cfg.image_size)
        if (noisy_next_obs.shape != image_shape or obs.shape != history_shape
                or act.shape != (batch, cfg.num_steps_conditioning)
                or sigma.shape not in ((), (batch,))):
            raise ValueError('invalid noisy frame, flattened history, action history or sigma shape')
        for value in (noisy_next_obs, sigma, obs, act):
            if str(value.dtype) != 'float32' or value.device != noisy_next_obs.device:
                raise ValueError('denoiser inputs must be float32 on the same device')
        cs = self.compute_conditioners(sigma)
        raw = self.compute_model_output(noisy_next_obs, obs, act, cs)
        return self.wrap_model_output(noisy_next_obs, raw, cs)

    def forward(self, noisy_next_obs, sigma, obs, act):
        return self.denoise(noisy_next_obs, sigma, obs, act)
