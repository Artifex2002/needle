"""CPU float32/float64 DIAMOND oracles on identical saved rollout inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from export_diamond import checked_source
from fixture_io import verify_directory, write_arrays

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, choices=[1, 2], default=1)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be new')
    if torch.__version__.split('+')[0] != '2.4.1' or np.__version__ != '1.26.0':
        raise ValueError('use pinned reference environment')
    baseline = verify_directory(ROOT/'docs/diamond/fixtures')
    source = ROOT/'.reference/diamond/upstream'
    checked_source(source, baseline['source']['commit'])
    sys.path.insert(0, str(source/'src'))
    sys.path.insert(0, str(ROOT/'needle_implementation/tools'))
    from models.diffusion import Denoiser, DenoiserConfig, InnerModelConfig
    from diamond_reference import verify
    lock = json.loads((ROOT/'docs/diamond/reference.lock.json').read_text())
    item = next(a for a in lock['artifacts'] if a['cache_path'].endswith('Breakout.pt'))
    checkpoint = ROOT/'.reference/diamond'/item['cache_path']
    verify(checkpoint, item)
    cfg = baseline['denoiser_config']
    model = Denoiser(DenoiserConfig(InnerModelConfig(**cfg['inner_model']), cfg['sigma_data'],
                                    cfg['sigma_offset_noise'])).cpu().float().eval()
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict({k.removeprefix('denoiser.'): v for k, v in state.items()
                           if k.startswith('denoiser.')}, strict=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(ROOT/f'docs/diamond/fixtures/expected.b{args.batch}.npz') as archive:
        expected = {key: archive[key].copy() for key in archive.files}
    arrays = {}
    for phase, dtype in [('float32', torch.float32), ('float64', torch.float64)]:
        model.to(dtype)
        print(f'CPU identical-input oracle: {phase}, batch {args.batch}', flush=True)
        with torch.inference_mode():
            for frame in range(3):
                obs = torch.tensor(expected[f'frame/{frame}/history']).reshape(args.batch, 12, 64, 64).to(dtype)
                acts = torch.tensor(expected[f'frame/{frame}/actions']).long()
                for step in range(3):
                    prefix = f'frame/{frame}/step/{step}'
                    noisy = torch.tensor(expected[f'frame/{frame}/trajectory'][step]).to(dtype)
                    sigma = torch.tensor(expected['sigmas'][step]).to(dtype)
                    cs = model.compute_conditioners(sigma)
                    raw = model.compute_model_output(noisy, obs, acts, cs)
                    combined = cs.c_skip*noisy+cs.c_out*raw
                    quantized = model.wrap_model_output(noisy, raw, cs)
                    if phase == 'float32':
                        np.testing.assert_array_equal(raw.numpy(), expected[prefix+'/raw_model_output'])
                        np.testing.assert_array_equal(quantized.numpy(), expected[prefix+'/denoised'])
                    for name, value in dict(raw=raw, combined=combined, quantized=quantized).items():
                        arrays[f'{phase}/{prefix}/{name}'] = value.numpy().copy()
    args.out.mkdir(parents=True)
    manifest = dict(source=baseline['source'], checkpoint_sha256=item['sha256'], batch=args.batch,
                    input_rule='saved float32 reference states, history, sigma and weights promoted unchanged to float64',
                    original_float32_fixture_reproduced_exactly=True,
                    torch=torch.__version__, numpy=np.__version__, python=sys.version, device='cpu',
                    exporter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    archives={'arrays.npz': write_arrays(args.out/'arrays.npz', arrays)})
    (args.out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    verify_directory(args.out)


if __name__ == '__main__':
    main()
