"""Independent CPU reference replay of saved Needle rollout inputs."""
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
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be new')
    if torch.__version__.split('+')[0] != '2.4.1' or np.__version__ != '1.26.0':
        raise ValueError('use pinned reference environment')
    trace = verify_directory(args.trace)
    baseline = verify_directory(ROOT/'docs/diamond/fixtures')
    inputs = verify_directory(ROOT/'docs/diamond/fixtures/acceptance')
    if trace['source'] != baseline['source'] or trace['checkpoint'] != baseline['checkpoint']:
        raise ValueError('trace provenance mismatch')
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
    model = Denoiser(DenoiserConfig(InnerModelConfig(**cfg['inner_model']), cfg['sigma_data'], cfg['sigma_offset_noise'])).cpu().float().eval()
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict({k.removeprefix('denoiser.'):v for k,v in state.items() if k.startswith('denoiser.')}, strict=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(args.trace/'arrays.npz') as archive:
        own = {k:archive[k].copy() for k in archive.files}
    with np.load(ROOT/'docs/diamond/fixtures/acceptance/arrays.npz') as archive:
        host = {k:archive[k].copy() for k in archive.files}
    arrays = {}
    with torch.inference_mode():
        for phase, dtype in [('float32',torch.float32),('float64',torch.float64)]:
            model.to(dtype)
            for case in inputs['cases']:
                name = case['name']
                print(f'{phase} replay {name}', flush=True)
                for index in range(case['frames']*3):
                    prefix = f'{name}/step{index}'
                    noisy = torch.tensor(own[prefix+'/noisy']).to(dtype)
                    sigma = torch.tensor(own[prefix+'/sigma']).to(dtype)
                    history = torch.tensor(own[prefix+'/history']).to(dtype)
                    actions = torch.tensor(own[prefix+'/actions']).long()
                    cs = model.compute_conditioners(sigma)
                    raw = model.compute_model_output(noisy,history,actions,cs)
                    combined = cs.c_skip*noisy+cs.c_out*raw
                    quantized = model.wrap_model_output(noisy,raw,cs)
                    for key,value in dict(raw=raw,combined=combined,quantized=quantized).items():
                        arrays[f'{phase}/{prefix}/{key}'] = value.numpy().copy()
        model.float()
        for case in inputs['cases']:
            name = case['name']
            print(f'float32 independent free rollout {name}',flush=True)
            history = torch.tensor(host[name+'/history_uint8'].astype('float32')/255*2-1)[None]
            actions = torch.tensor(host[name+'/actions'])[None].long()
            for frame in range(case['frames']):
                actions[:,-1] = int(host[name+'/next_actions'][frame])
                noisy = torch.tensor(host[name+'/noise'][frame])[None]
                # Identical supplied schedule, but no Needle output/state feeds the free rollout.
                for step in range(3):
                    sigma = torch.tensor(own[f'{name}/step{step}/sigma'])
                    next_sigma = torch.tensor(own[f'{name}/step{step+1}/sigma']) if step < 2 else torch.tensor(0.)
                    cs = model.compute_conditioners(sigma)
                    raw = model.compute_model_output(noisy,history.reshape(1,12,64,64),actions,cs)
                    denoised = model.wrap_model_output(noisy,raw,cs)
                    noisy = noisy+(noisy-denoised)/sigma*(next_sigma-sigma)
                arrays[f'free/{name}/frame{frame}'] = noisy.numpy().copy()
                history = torch.cat([history[:,1:],noisy[:,None]],dim=1)
                actions = torch.roll(actions,-1,dims=1)
    args.out.mkdir(parents=True)
    manifest = dict(source=baseline['source'],checkpoint=baseline['checkpoint'],
        trace_manifest_sha256=hashlib.sha256((args.trace/'manifest.json').read_bytes()).hexdigest(),
        input_rule='same float32 inputs and checkpoint promoted unchanged for float64 replay; independent float32 free rollout',
        torch=torch.__version__,numpy=np.__version__,device='cpu',
        exporter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        archives={'arrays.npz':write_arrays(args.out/'arrays.npz',arrays)})
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    verify_directory(args.out)


if __name__ == '__main__':
    main()
