"""Export small CPU sampler control oracles from the pinned original DIAMOND."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from export_diamond import checked_source
from fixture_io import write_arrays

ROOT = Path(__file__).resolve().parents[3]


def main():
    if torch.__version__.split('+')[0] != '2.4.1' or np.__version__ != '1.26.0':
        raise ValueError('use the pinned reference environment')
    baseline = json.loads((ROOT/'docs/diamond/fixtures/manifest.json').read_text())
    source = ROOT/'.reference/diamond/upstream'
    checked_source(source, baseline['source']['commit'])
    sys.path.insert(0, str(source/'src'))
    from models.diffusion.diffusion_sampler import DiffusionSampler, DiffusionSamplerConfig, build_sigmas

    class Probe:
        device = torch.device('cpu')

        def denoise(self, noisy, sigma, history, actions):
            return (noisy*.25 + history.mean((1, 2, 3), keepdim=True)*.5
                    + actions.float().mean(1).reshape(-1, 1, 1, 1)*.01 + sigma*.02)

    arrays, cases = {}, []
    counts = [1, 2, 3, 4, 5, 7]
    for count in counts:
        arrays[f'sigmas/{count}'] = build_sigmas(count, .002, 5., 7, Probe.device).numpy()
    rng = np.random.default_rng(20261203)
    for batch, length, frames, steps in [(2, 4, 3, 3), (1, 1, 2, 1), (2, 2, 3, 2)]:
        name = f't{length}_b{batch}'
        cases.append(dict(name=name, steps=steps, frames=frames))
        history = torch.tensor(rng.normal(size=(batch, length, 1, 2, 2)).astype('float32'))
        actions = torch.tensor(rng.integers(0, 4, (batch, length)).astype('float32'))
        next_actions = torch.tensor(rng.integers(0, 4, (frames, batch)).astype('float32'))
        noises = torch.tensor(rng.normal(size=(frames, batch, 1, 2, 2)).astype('float32'))
        for key, value in dict(history=history, actions=actions, next_actions=next_actions, noises=noises).items():
            arrays[f'{name}/{key}'] = value.numpy().copy()
        sampler = DiffusionSampler(Probe(), DiffusionSamplerConfig(steps))
        for frame in range(frames):
            actions[:, -1] = next_actions[frame]
            arrays[f'{name}/{frame}/history'] = history.numpy().copy()
            arrays[f'{name}/{frame}/actions'] = actions.numpy().copy()
            with patch('torch.randn', return_value=noises[frame].clone()):
                output, trajectory = sampler.sample(history, actions)
            arrays[f'{name}/{frame}/trajectory'] = torch.stack(trajectory).numpy()
            history = history.roll(-1, dims=1)
            history[:, -1] = output
            actions = actions.roll(-1, dims=1)
        arrays[f'{name}/final_history'] = history.numpy()
        arrays[f'{name}/final_actions'] = actions.numpy()
    out = ROOT/'docs/diamond/fixtures/a3_sampling'
    out.mkdir(parents=True, exist_ok=False)
    records = write_arrays(out/'arrays.npz', arrays)
    manifest = dict(source=baseline['source'], purpose='CPU control oracle; synthetic denoiser, not checkpoint parity',
                    numpy=np.__version__, torch=torch.__version__, cases=cases, schedule_step_counts=counts,
                    archives={'arrays.npz': records})
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    main()
