"""DIAMOND blocks implemented using Needle modules and tensor primitives."""
import math

import numpy as np

import needle as ndl
from needle import init, nn, ops


class GroupNorm(nn.Module):
    def __init__(self, channels, device=None):
        super().__init__()
        self.norm = nn.GroupNorm(max(1, channels//32), channels, eps=1e-5, device=device)

    def forward(self, x):
        return self.norm(x)


class FourierFeatures(nn.Module):
    def __init__(self, cond_channels, device=None):
        super().__init__()
        # Saved checkpoint buffer, loaded strictly; never regenerated for inference.
        self.weight = init.zeros(1, cond_channels//2, device=device, requires_grad=False)

    def forward(self, noise):
        angles = (noise.reshape((noise.shape[0], 1))*(2*math.pi)) @ self.weight
        return ops.concatenate([ops.cos(angles), ops.sin(angles)], axis=-1)


class ActionEmbedding(nn.Module):
    """Valid action IDs -> embedding, without an index-to-host conversion.

    Four Atari action IDs are categorical inputs validated at ingestion. A small
    device-resident codebook builds the one-hot mask with backend equality.
    """
    def __init__(self, num_actions, dim, device=None):
        super().__init__()
        self.num_actions, self.dim = num_actions, dim
        self.weight = nn.Parameter(init.randn(num_actions, dim, device=device))
        self._labels = ndl.Tensor(np.arange(num_actions, dtype='float32').reshape(1, num_actions),
                                  device=self.weight.device, requires_grad=False)

    def forward(self, actions):
        batch, history = actions.shape
        shape = (batch*history, self.num_actions)
        ids = actions.reshape((batch*history, 1)).broadcast_to(shape).realize_cached_data()
        labels = self._labels.broadcast_to(shape).realize_cached_data()
        one_hot = ndl.Tensor.make_const(ids == labels)
        return (one_hot @ self.weight).reshape((batch, history, self.dim))


class SelfAttention2d(nn.Module):
    def __init__(self, channels, device=None):
        super().__init__()
        self.heads = max(1, channels//8)
        if channels % self.heads:
            raise ValueError('attention channels must divide into heads')
        self.norm = GroupNorm(channels, device)
        self.qkv_proj = nn.Conv(channels, 3*channels, 1, device=device)
        self.out_proj = nn.Conv(channels, channels, 1, device=device)
        self.out_proj.weight.data = init.zeros(*self.out_proj.weight.shape, device=device)
        self.out_proj.bias.data = init.zeros(channels, device=device)
        self._softmax = nn.MultiHeadAttention(dropout=0, causal=False)

    def forward(self, x):
        batch, channels, height, width = x.shape
        x = self.norm(x)
        head_dim, length = channels//self.heads, height*width
        packed = self.qkv_proj(x).reshape((batch, 3*self.heads, head_dim, length)).transpose((2, 3))
        q, k, v = ops.split_sections(packed, (self.heads,)*3, axis=1)
        probabilities = self._softmax.softmax((q @ k.transpose((2, 3)))/math.sqrt(head_dim))
        y = (probabilities @ v).transpose((2, 3)).reshape((batch, channels, height, width))
        return x + self.out_proj(y)


class Downsample(nn.Module):
    def __init__(self, channels, device=None):
        super().__init__()
        self.conv = nn.Conv(channels, channels, 3, stride=2, device=device)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels, device=None):
        super().__init__()
        self.conv = nn.Conv(channels, channels, 3, device=device)

    def forward(self, x):
        return self.conv(ops.upsample_nearest2d(x, 2))


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, cond_channels, attention, device=None):
        super().__init__()
        self.proj = nn.Conv(in_channels, out_channels, 1, device=device) if in_channels != out_channels else nn.Identity()
        self.norm1 = nn.AdaGroupNorm(in_channels, cond_channels, device=device)
        self.conv1 = nn.Conv(in_channels, out_channels, 3, device=device)
        self.norm2 = nn.AdaGroupNorm(out_channels, cond_channels, device=device)
        self.conv2 = nn.Conv(out_channels, out_channels, 3, device=device)
        self.conv2.weight.data = init.zeros(*self.conv2.weight.shape, device=device)
        self.attn = SelfAttention2d(out_channels, device) if attention else nn.Identity()
        self._silu = nn.SiLU()

    def forward(self, x, cond):
        residual = self.proj(x)
        x = self.conv1(self._silu(self.norm1(x, cond)))
        x = self.conv2(self._silu(self.norm2(x, cond)))
        return self.attn(x + residual)


class ResBlocks(nn.Module):
    def __init__(self, in_channels, out_channels, cond_channels, attention, device=None):
        super().__init__()
        self.resblocks = [ResBlock(i, o, cond_channels, attention, device)
                          for i, o in zip(in_channels, out_channels)]

    def forward(self, x, cond, to_cat=None):
        outputs = []
        for index, block in enumerate(self.resblocks):
            if to_cat is not None:
                x = ops.concatenate([x, to_cat[index]], axis=1)
            x = block(x, cond)
            outputs.append(x)
        return x, outputs


class UNet(nn.Module):
    def __init__(self, cfg, device=None):
        super().__init__()
        down_blocks, up_blocks = [], []
        for index, depth in enumerate(cfg.depths):
            previous, current = cfg.channels[max(0, index-1)], cfg.channels[index]
            down_blocks.append(ResBlocks([previous]+[current]*(depth-1), [current]*depth,
                                         cfg.cond_channels, cfg.attn_depths[index], device))
            up_blocks.append(ResBlocks([2*current]*depth+[previous+current],
                                       [current]*depth+[previous], cfg.cond_channels,
                                       cfg.attn_depths[index], device))
        self.d_blocks, self.u_blocks = down_blocks, list(reversed(up_blocks))
        self.mid_blocks = ResBlocks([cfg.channels[-1]]*2, [cfg.channels[-1]]*2,
                                    cfg.cond_channels, True, device)
        self.downsamples = [nn.Identity()]+[Downsample(c, device) for c in cfg.channels[:-1]]
        self.upsamples = [nn.Identity()]+[Upsample(c, device) for c in reversed(cfg.channels[:-1])]
        self._factor = 2**(len(cfg.channels)-1)

    def forward(self, x, cond):
        if x.shape[2] % self._factor or x.shape[3] % self._factor:
            raise ValueError('this implementation requires spatial dimensions divisible by the downsampling factor')
        down_outputs = []
        for block, down in zip(self.d_blocks, self.downsamples):
            x_down = down(x)
            x, outputs = block(x_down, cond)
            down_outputs.append((x_down, *outputs))
        x, _ = self.mid_blocks(x, cond)
        up_outputs = []
        for block, up, skip in zip(self.u_blocks, self.upsamples, reversed(down_outputs)):
            x_up = up(x)
            x, outputs = block(x_up, cond, skip[::-1])
            up_outputs.append((x_up, *outputs))
        return x, down_outputs, up_outputs
