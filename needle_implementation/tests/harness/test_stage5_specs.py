"""The Stage 5 demos in the gate: validated, benchmarked and driven from the CLI."""
import pytest

from needle.harness import ValidationConfig, validate
from needle.harness.bench import BenchConfig, run_benchmark
from needle.harness.cli import main
from needle.harness.stage5 import STAGE5_SPECS, decoder_spec, fusion_spec, nested_spec
from needle.harness.workloads import bursts, equal

pytest.importorskip("yaml")  # the demos' configs are YAML; the specs themselves do not need it

CFG = ValidationConfig(n_requests=12, memory_waves=4)


@pytest.mark.parametrize("name", sorted(STAGE5_SPECS))
def test_stage5_demo_passes_every_check(name):
    report = validate(STAGE5_SPECS[name](), CFG)
    assert report.passed, report.format()
    assert report.results[0].name == "matches_reference"  # the NumPy recomputation agrees too


def test_fusion_batches_requests_with_different_token_counts():
    report = validate(fusion_spec(), ValidationConfig(n_requests=12, require_batching=True),
                      only=["batched_equals_isolated"])
    assert report.passed, report.format()


def test_decoder_requests_stop_early_and_independently():
    report = validate(decoder_spec(), CFG, only=["mixed_limits_independent", "streamed_outputs_match"])
    assert report.passed, report.format()
    assert "skipped" not in report.results[0].detail


def test_stage5_demos_run_through_every_baseline():
    for make in (fusion_spec, decoder_spec, nested_spec):
        spec = make()
        rep = run_benchmark(spec, [equal(spec, 6), bursts(spec, 2, 3, 0.001)], BenchConfig(warmup=1))
        assert all(r.agree and r.summary["completed"] == r.summary["requests"] for r in rep.runs)


def test_cli_validate_and_bench_on_a_demo(capsys, tmp_path):
    assert main(["validate", "--model", "nested", "--n", "6", "--only", "batched_equals_isolated"]) == 0
    assert "checks passed" in capsys.readouterr().out
    out = tmp_path / "bench"
    assert main(["bench", "--model", "decoder", "--n", "6", "--workloads", "equal", "--ablations",
                 "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "continuous_same_step" in text and (out / "results.json").exists()
