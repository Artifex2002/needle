# diamond_gpu_benchmark — A5000 run, 2026-12-07

Hardware: NVIDIA RTX A5000 (sm_86), driver 530.30.02, CUDA 12.1 (nvcc V12.1.66),
GPU 0 of a shared host. The notebook targets a T4; this is A5000 evidence.

Notebook taken from codex/diamond-reference-pin @ dabef2ba7cfd0f945d90c47f5768ece141139d93.
The notebook fetched its own pinned commit 2fa7e7bc38c2ec8a3e045a87020ef8385519a8ae.

Settings: PROFILE='report', START_CASE=0, STOP_CASE=None, RUN_PROFILING=True.

## Results

| gate | field | value |
|---|---|---|
| correctness | passed | true |
| correctness | cuda_tests_executed | true |
| correctness | missing_required_steps | [] |
| measurement | passed | true |
| measurement | errors | [] |
| matrix | passed | true |
| matrix | complete_matrix | true |
| matrix | profile | report |
| matrix | planned_cases | 12 |

96 jobs recorded, 0 failures. Profiling: host_native_profiles_passed true,
full_profiling_complete true, nsys present at /usr/local/cuda/bin/nsys, so
profiling produced real traces rather than a skip record.

Wall time 2 h 07 min (17:20-19:27 PST).

## Evidence archive

Not committed here: 233,028,436 bytes (223 MB), 584 files, over GitHub's
100 MB file limit and the repo has no git-lfs.

    sha256 10a2ef5f1baee9e907816057ebb08ab4a19fb3b35bdd9fc9ffe426222849acf8
    https://drive.google.com/open?id=1WHG5tKzj8qdnaJz2KDQoBDe_0kmPTkA2

The JSON files beside this note are copied verbatim from that archive.

## One deviation, disclosed

The first attempt failed at the environment cell: astral.sh sits behind
Cloudflare, which returns 403 to the default Python-urllib User-Agent while
curl gets 200, so the pinned uv 0.9.7 installer could not be downloaded. Fixed
by setting a browser User-Agent on urllib's global opener in the external
runner, before any cell executed. No notebook cell was modified, no tolerance
changed, nothing skipped.

Cells were executed in order in a single namespace by an external runner. The
only intentional change is setting PROFILE='report' after the settings cell and
before the matrix cell, re-deriving MATRIX exactly as the settings cell does.
plan.json independently records profile=report, cases=12.

No cmake or pybind11 intervention was needed on this branch: requirements.needle.txt
pins cmake==3.26.4 and the environment cell already sets CMAKE_PREFIX_PATH from
`python -m pybind11 --cmakedir`.

## Timing note

Matrix cadence is not uniform. Cases 000-002 took ~20-25 min each at configs
(1,1) and (4,1); cases 003-011 took ~3 min each once active/batch_cap reached
(4,4) and the same eight requests were served in a few batched passes.
