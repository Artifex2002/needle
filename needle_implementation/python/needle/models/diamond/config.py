"""Configuration for the pinned Atari DIAMOND observation denoiser."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class InnerModelConfig:
    img_channels: int = 3
    num_steps_conditioning: int = 4
    cond_channels: int = 256
    depths: tuple = (2, 2, 2, 2)
    channels: tuple = (64, 64, 64, 64)
    attn_depths: tuple = (0, 0, 0, 0)
    num_actions: int = 4
    image_size: int = 64

    def __post_init__(self):
        for name in ('depths', 'channels', 'attn_depths'):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not self.channels or not len(self.depths) == len(self.channels) == len(self.attn_depths):
            raise ValueError('depths/channels/attn_depths must have equal nonzero lengths')
        values = (*self.depths, *self.channels, self.img_channels, self.num_steps_conditioning,
                  self.cond_channels, self.num_actions, self.image_size)
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in values):
            raise ValueError('model dimensions must be positive integers')
        if self.cond_channels % 2 or self.cond_channels % self.num_steps_conditioning:
            raise ValueError('conditioning channels must be even and divisible by history length')
        if self.image_size % (2**(len(self.channels)-1)):
            raise ValueError('image_size must be divisible by the U-Net downsampling factor')


@dataclass(frozen=True)
class DenoiserConfig:
    inner_model: InnerModelConfig = InnerModelConfig()
    sigma_data: float = 0.5
    sigma_offset_noise: float = 0.3

    def __post_init__(self):
        if (not math.isfinite(self.sigma_data) or not math.isfinite(self.sigma_offset_noise)
                or self.sigma_data <= 0 or self.sigma_offset_noise < 0):
            raise ValueError('invalid EDM sigma configuration')
