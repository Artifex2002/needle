"""Teacher-force saved rollout states to isolate local Needle numerical error.

CPU correctness diagnostics only; no external ML framework is imported.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import platform
import sys
from unittest.mock import patch

import numpy as np

import needle as ndl
from needle.backend_selection import BACKEND, array_api
from needle.models.diamond import Denoiser, DenoiserConfig, InnerModelConfig, load_weights, validate_actions
from needle.models.diamond.sampling import EulerSampler
from needle.runtime.device import inference_mode
from diamond_parity import comparison
from reference.fixture_io import verify_directory, write_arrays

ROOT = Path(__file__).resolve().parents[2]


def pixel_codes(quantized):
    return np.rint((quantized.astype('float64')+1)*127.5).astype('int16')


def boundary_diagnostic(actual, reference32, reference64, actual_q, reference32_q, reference64_q):
    values = [actual, reference32, reference64, actual_q, reference32_q, reference64_q]
    if any(value.shape != actual.shape or not np.isfinite(value).all() for value in values):
        raise ValueError('boundary diagnostics need finite arrays with identical shapes')
    a, b, c = (pixel_codes(value) for value in (actual_q, reference32_q, reference64_q))
    different = a != b
    unstable = b != c
    records = []
    for location in np.argwhere(different)[:16]:
        index = tuple(int(i) for i in location)
        coord = (float(reference32[index])+1)*127.5
        records.append(dict(index=list(index), needle_prequant=float(actual[index]),
                            reference32_prequant=float(reference32[index]),
                            reference64_prequant=float(reference64[index]),
                            reference32_distance_to_integer_code=abs(coord-round(coord)),
                            needle_code=int(a[index]), reference32_code=int(b[index]), reference64_code=int(c[index])))
    return dict(needle_vs_reference32=int(different.sum()), reference32_vs_reference64=int(unstable.sum()),
                needle_mismatches_agreeing_reference64=int((different & (a == c)).sum()),
                needle_mismatches_also_reference_precision_sensitive=int((different & unstable).sum()),
                maximum_bin_difference=int(np.abs(a-b).max()), examples=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, choices=[1, 2], default=1)
    parser.add_argument('--oracle', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be new')
    baseline = verify_directory(ROOT/'docs/diamond/fixtures')
    oracle = verify_directory(args.oracle)
    if (oracle['batch'] != args.batch or oracle['source'] != baseline['source']
            or not oracle['original_float32_fixture_reproduced_exactly']):
        raise ValueError('oracle batch/source/reproduction contract differs')
    device = ndl.cpu()
    cfg = baseline['denoiser_config']
    model = Denoiser(DenoiserConfig(InnerModelConfig(**cfg['inner_model']), cfg['sigma_data'],
                                   cfg['sigma_offset_noise']), device=device)
    weights = ROOT/'.reference/diamond/fixtures'
    weight_manifest = verify_directory(weights)
    if oracle['checkpoint_sha256'] != weight_manifest['checkpoint_sha256']:
        raise ValueError('oracle checkpoint differs')
    load_weights(model, weights/'weights.needle.npz', weights/'manifest.json')
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    with np.load(ROOT/f'docs/diamond/fixtures/expected.b{args.batch}.npz') as archive:
        expected = {key: archive[key].copy() for key in archive.files}
    with np.load(args.oracle/'arrays.npz') as archive:
        references = {key: archive[key].copy() for key in archive.files}
    arrays, checks = {}, {}
    def tensor(value):
        return ndl.Tensor(value, device=device, requires_grad=False)
    def forbidden(*unused):
        raise AssertionError('host tensor read inside denoiser')
    for frame in range(3):
        history = tensor(expected[f'frame/{frame}/history'].reshape(args.batch, 12, 64, 64))
        actions = tensor(validate_actions(expected[f'frame/{frame}/actions']))
        for step in range(3):
            name = f'frame/{frame}/step/{step}'
            noisy = tensor(expected[f'frame/{frame}/trajectory'][step])
            sigma = tensor(expected['sigmas'][step])
            with ExitStack() as stack:
                stack.enter_context(inference_mode())
                stack.enter_context(patch.object(ndl.Tensor, 'numpy', forbidden))
                if BACKEND == 'nd':
                    stack.enter_context(patch.object(array_api.NDArray, 'numpy', forbidden))
                cs = model.compute_conditioners(sigma)
                raw = model.compute_model_output(noisy, history, actions, cs)
                combined = cs.c_skip.broadcast_to(noisy.shape)*noisy+cs.c_out.broadcast_to(noisy.shape)*raw
                quantized = model.wrap_model_output(noisy, raw, cs)
            for key, value in dict(raw=raw, combined=combined, quantized=quantized).items():
                arrays[name+'/'+key] = value.numpy().copy()
            checks[name] = {
                'raw_strict': comparison(arrays[name+'/raw'], references['float32/'+name+'/raw'], 1e-4, 1e-5),
                'prequant_strict': comparison(arrays[name+'/combined'], references['float32/'+name+'/combined'], 1e-4, 1e-5),
                'quantized_strict': comparison(arrays[name+'/quantized'], references['float32/'+name+'/quantized'], 1e-4, 1e-5),
                'boundary': boundary_diagnostic(arrays[name+'/combined'], references['float32/'+name+'/combined'],
                    references['float64/'+name+'/combined'], arrays[name+'/quantized'],
                    references['float32/'+name+'/quantized'], references['float64/'+name+'/quantized'])}
    # Causal diagnostic only: replace just the known teacher-forced mismatching
    # pixel codes, then rerun freely. This is NOT the production sampler result.
    corrections = []
    corrected_values = 0
    for frame in range(3):
        for step in range(3):
            name = f'frame/{frame}/step/{step}'
            target = references['float32/'+name+'/quantized']
            mask = (pixel_codes(arrays[name+'/quantized']) != pixel_codes(target)).astype('float32')
            corrected_values += int(mask.sum())
            corrections.append((tensor(mask), tensor(1-mask), tensor(target)))

    class Intervention:
        calls = 0

        def denoise(self, *inputs):
            output = model.denoise(*inputs)
            mask, keep, target = corrections[self.calls]
            self.calls += 1
            return output*keep+target*mask

    with np.load(ROOT/'docs/diamond/fixtures/inputs.npz') as archive:
        initial_history = archive['history_uint8'][:args.batch].astype('float32')/255*2-1
        initial_actions = validate_actions(archive['actions'][:args.batch])
        next_actions = validate_actions(archive['next_actions'][:, :args.batch].T, history=3).T.copy()
        noises = archive['frame_noise'][:, :args.batch].copy()
    intervention = EulerSampler(Intervention(), device=device).rollout(
        tensor(initial_history), tensor(initial_actions), tensor(next_actions), tensor(noises))
    intervention_exact = all(np.array_equal(state.numpy(), expected[f'frame/{frame}/trajectory'][step])
                             for frame, record in enumerate(intervention.frames)
                             for step, state in enumerate(record.sample.trajectory))
    report = dict(purpose='CPU identical-input diagnostic, not a benchmark or relaxed parity gate',
                  backend=BACKEND, batch=args.batch, device=str(device), source=baseline['source'],
                  checkpoint_sha256=oracle['checkpoint_sha256'], python=sys.version, numpy=np.__version__,
                  platform=platform.platform(), machine=platform.machine(), host_readback_guard='passed for teacher-forced calls',
                  diagnostic_intervention=dict(corrected_pixel_values=corrected_values,
                    all_free_rollout_states_reference_exact=intervention_exact,
                    scope='diagnostic replacement of known teacher-forced mismatches; not production parity'),
                  input_rule=oracle['input_rule'], checks=checks,
                  raw_strict_pass=all(c['raw_strict']['pass'] for c in checks.values()),
                  quantized_strict_pass=all(c['quantized_strict']['pass'] for c in checks.values()),
                  oracle_manifest_sha256=hashlib.sha256((args.oracle/'manifest.json').read_bytes()).hexdigest(),
                  tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.out.mkdir(parents=True)
    report['arrays'] = write_arrays(args.out/'arrays.npz', arrays)
    (args.out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({key: report[key] for key in ('backend', 'batch', 'raw_strict_pass', 'quantized_strict_pass', 'diagnostic_intervention')}))
    for name, check in checks.items():
        print(name, json.dumps(check['boundary']))
    if not report['raw_strict_pass'] or not report['quantized_strict_pass']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
