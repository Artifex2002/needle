# Needle DIAMOND step 4 — CUDA timing and memory validation

Run 2026-12-07 on gpu5, GPU 1, NVIDIA RTX A5000 (sm_86), driver 530.30.02, CUDA 12.1.
Code pinned at commit 6de3d5d1df66a7d730fbe074d2670808a269a70f.

## Result

    correctness   passed: true    cuda_tests_executed: true    15/15 stages PASS
    measurement   passed: true    errors: []

Evidence: needle-step4-evidence.zip (45.8 MB, 59 files) — setup and campaign
logs, test XML, build config, numerical/runtime/lifecycle reports, raw arrays
with manifests, and bundle.manifest.json with sha256 of every file.

## Not a T4

The notebook targets a T4; this ran on an A5000 (sm_86). The build needed no
changes for the arch difference, but the evidence is A5000, not T4.

## Four Colab assumptions that had to be worked around

1. /usr/bin/python3 here is 3.8.10 and get-pip.py now requires >=3.10, so the
   venv --without-pip + get-pip bootstrap fails immediately. Fetched the same
   pinned uv 0.9.7 from its official installer instead; everything downstream
   (managed Python 3.11.11, both venvs) is unchanged.
2. System cmake is 3.16.3 but the build requires 3.18. Installing cmake 4.5.1
   then fails differently: it refuses the system pybind11's pre-3.5
   cmake_minimum_required. cmake 3.31.6 is the working window.
3. cmake resolves /usr/lib/cmake/pybind11 ahead of the pinned pybind11 2.13.6
   in the needle env. Set pybind11_DIR and CMAKE_PREFIX_PATH to the pinned one.
4. /content does not exist, and google.colab.files.download() is unavailable;
   the ZIP is written to disk instead.

## One operator error, for completeness

The export-checkpoint step (upstream diamond clone at
5bcd1599755b4f2fae8e5e079e02f0728e174965 plus export_diamond.py) was initially
skipped, so collect and lifecycle failed on a missing
.reference/diamond/fixtures/manifest.json. Running it produced the fixtures and
both stages passed. The passing run above includes it.

## What is in this repo folder

The full 45.8 MB bundle (`needle-step4-evidence.zip`, sha256 in
`needle-step4-evidence.zip.sha256`) is kept outside git. This folder holds the
small files from it. Left out: the raw arrays (`results/runtime/arrays.npz`,
`results/trace/arrays.npz`, `results/oracle/arrays.npz`, 44 MB), and the
downloaded installer scripts `setup-logs/get-pip.py` and `setup-logs/uv-install.sh`
(their sha256 files are kept). `bundle.manifest.json` still lists the hash of
every file in the full bundle, so the omitted ones can be checked against the
zip. `pinned_inputs/` holds the pinned reference lock and requirements the run
used. The upstream checkpoint fixtures manifest was not copied (it is in the
zip, and `.reference/` is gitignored).
