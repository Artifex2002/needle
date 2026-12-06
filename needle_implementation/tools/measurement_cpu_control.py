"""Small CPU instrumentation-cost control; no scheduler/GPU speedup claim."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import needle as ndl
from needle.backend_ndarray import ndarray_backend_cpu as native
from needle.harness.bench import BenchConfig, run_benchmark
from needle.harness.diamond import diamond_spec
from needle.harness.workloads import equal
from needle.models.diamond import Denoiser,DenoiserConfig,InnerModelConfig,load_weights
from reference.fixture_io import verify_directory

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():
        parser.error('--out must be new')
    for _ in range(1000):
        value=native.Array(128)
        del value
    micro=[]
    for _ in range(5):
        start=time.perf_counter()
        for _ in range(100000):
            value=native.Array(128)
            del value
        micro.append(time.perf_counter()-start)
    fixture=verify_directory(ROOT/'docs/diamond/fixtures')
    cfg=fixture['denoiser_config']
    module=Denoiser(DenoiserConfig(InnerModelConfig(**cfg['inner_model']),cfg['sigma_data'],cfg['sigma_offset_noise']),ndl.cpu())
    weights=ROOT/'.reference/diamond/fixtures'
    load_weights(module,weights/'weights.needle.npz',weights/'manifest.json')
    spec=diamond_spec(module,max_frames=3,max_denoise_steps=3,default_frames=2)
    benchmark=run_benchmark(spec,[equal(spec,1)],BenchConfig(executors=['handwritten'],warmup=1,repeats=1,memory=False))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    report=dict(purpose=__doc__,binary=str(native.__file__),binary_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
        has_native_counters=hasattr(native,'allocation_stats'),allocation_free_100000_seconds=micro,
        benchmark=asdict(benchmark))
    args.out.write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
