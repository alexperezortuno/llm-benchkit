"""Integration tests for benchmark CLI commands using fake llama-server."""

import json
import tempfile
from pathlib import Path

import pytest
import yaml

from tests.fixtures.fake_llama_server import create_fake_binary_script


@pytest.fixture
def fake_llama_server_binary():
    """Create a fake llama-server binary that succeeds."""
    return create_fake_binary_script("completion_success")


@pytest.fixture
def fake_model_path():
    """Create a fake model file."""
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
        f.write(b"fake model content")
        path = f.name
    yield path
    Path(path).unlink()


@pytest.fixture
def benchmark_config_yaml(fake_llama_server_binary, fake_model_path):
    """Create a benchmark configuration YAML file."""
    config = {
        "runtime": {
            "binary": fake_llama_server_binary,
            "model": fake_model_path,
            "host": "127.0.0.1",
            "port": 18060,
            "context": 4096,
            "parallel": 1,
            "gpu_layers": 0,
            "threads": 4,
            "no_mmap": False,
            "mlock": False,
            "extra_args": [],
        },
        "model": {
            "name": "test-model",
            "path": fake_model_path,
        },
        "parameters": {
            "context": 4096,
            "parallel": 1,
            "gpu_layers": 0,
            "threads": 4,
            "no_mmap": False,
            "mlock": False,
            "batch": 512,
            "ubatch": 512,
        },
        "output": {
            "directory": "/tmp/benchkit-test-output",
        },
        "benchmark": {
            "suite": "performance",
            "mode": "quick",
            "prompt": "Test prompt for benchmark",
            "max_tokens": 128,
            "temperature": 0.2,
            "top_p": 0.95,
            "top_k": 20,
            "repeat_penalty": 1.0,
            "seed": 42,
            "cache_prompt": False,
            "ignore_eos": True,
            "request_timeout": 60.0,
        },
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(config, f)
        path = f.name
    yield path
    Path(path).unlink()


class TestBenchmarkPlanCLI:
    """Test benchmark plan CLI command."""

    def test_benchmark_plan_basic(self, benchmark_config_yaml):
        """Test benchmark plan command with basic config."""
        import subprocess

        result = subprocess.run(
            [
                "uv",
                "run",
                "llm-benchkit",
                "benchmark",
                "plan",
                "-c",
                benchmark_config_yaml,
                "--json",
            ],
            capture_output=True,
            text=True,
            cwd="/media/titan/Workspace/Projects/Python/llm-benchkit",
        )
        assert result.returncode == 0, f"stderr: {result.stderr}"
        plan = json.loads(result.stdout)
        assert plan["suite"] == "performance"
        assert plan["mode"] == "quick"
        assert plan["first_request_count"] == 1
        assert plan["warmup_count"] == 1
        assert plan["measured_repetition_count"] == 2
        assert plan["total_inference_requests"] == 4
        assert plan["fingerprinting_enabled"] is False

    def test_benchmark_plan_mode_override(self, benchmark_config_yaml):
        """Test benchmark plan with mode override."""
        import subprocess

        result = subprocess.run(
            [
                "uv",
                "run",
                "llm-benchkit",
                "benchmark",
                "plan",
                "-c",
                benchmark_config_yaml,
                "--mode",
                "standard",
                "--json",
            ],
            capture_output=True,
            text=True,
            cwd="/media/titan/Workspace/Projects/Python/llm-benchkit",
        )
        assert result.returncode == 0, f"stderr: {result.stderr}"
        plan = json.loads(result.stdout)
        assert plan["mode"] == "standard"
        assert plan["measured_repetition_count"] == 3
        assert plan["effective_benchmark_config"]["mode"] == "standard"

    def test_benchmark_plan_repetitions_override(self, benchmark_config_yaml):
        """Test benchmark plan with repetitions override."""
        import subprocess

        result = subprocess.run(
            [
                "uv",
                "run",
                "llm-benchkit",
                "benchmark",
                "plan",
                "-c",
                benchmark_config_yaml,
                "--repetitions",
                "5",
                "--json",
            ],
            capture_output=True,
            text=True,
            cwd="/media/titan/Workspace/Projects/Python/llm-benchkit",
        )
        assert result.returncode == 0, f"stderr: {result.stderr}"
        plan = json.loads(result.stdout)
        assert plan["measured_repetition_count"] == 5
        assert plan["effective_benchmark_config"]["repetitions"] == 5

    def test_benchmark_plan_output_directory(self, benchmark_config_yaml):
        """Test benchmark plan output directory is correct."""
        import subprocess

        result = subprocess.run(
            [
                "uv",
                "run",
                "llm-benchkit",
                "benchmark",
                "plan",
                "-c",
                benchmark_config_yaml,
                "--json",
            ],
            capture_output=True,
            text=True,
            cwd="/media/titan/Workspace/Projects/Python/llm-benchkit",
        )
        assert result.returncode == 0, f"stderr: {result.stderr}"
        plan = json.loads(result.stdout)
        assert "output_directory" in plan
        assert plan["output_directory"].endswith("/benchmarks")


class TestBenchmarkRunCLI:
    """Test benchmark run CLI command."""

    def test_benchmark_run_basic(self, benchmark_config_yaml):
        """Test benchmark run command completes successfully."""
        import subprocess

        result = subprocess.run(
            [
                "uv",
                "run",
                "llm-benchkit",
                "benchmark",
                "run",
                "-c",
                benchmark_config_yaml,
                "--json",
            ],
            capture_output=True,
            text=True,
            cwd="/media/titan/Workspace/Projects/Python/llm-benchkit",
            timeout=120,
        )
        assert result.returncode == 0, f"stderr: {result.stderr}"
        benchmark_result = json.loads(result.stdout)
        assert benchmark_result["status"] == "SUCCESS"
        assert benchmark_result["runtime_status"] == "SUCCESS"
        assert benchmark_result["suite"] == "performance"
        assert benchmark_result["mode"] == "quick"
        assert "run_id" in benchmark_result

    def test_benchmark_run_evidence_created(self, benchmark_config_yaml):
        """Test that all mandatory evidence artifacts are created."""
        import subprocess

        result = subprocess.run(
            [
                "uv",
                "run",
                "llm-benchkit",
                "benchmark",
                "run",
                "-c",
                benchmark_config_yaml,
                "--json",
            ],
            capture_output=True,
            text=True,
            cwd="/media/titan/Workspace/Projects/Python/llm-benchkit",
            timeout=120,
        )
        assert result.returncode == 0, f"stderr: {result.stderr}"
        benchmark_result = json.loads(result.stdout)

        evidence_paths = benchmark_result["evidence_paths"]
        mandatory_artifacts = [
            "plan",
            "configuration",
            "environment",
            "fingerprints",
            "runtime_reference",
            "samples",
            "statistics",
            "benchmark",
            "report",
        ]
        for artifact in mandatory_artifacts:
            assert artifact in evidence_paths, f"Missing artifact: {artifact}"
            path = Path(evidence_paths[artifact])
            assert path.exists(), f"Artifact file not found: {path}"

    def test_benchmark_run_request_response_persistence(self, benchmark_config_yaml):
        """Test that request and response files are persisted for each sample."""
        import subprocess

        result = subprocess.run(
            [
                "uv",
                "run",
                "llm-benchkit",
                "benchmark",
                "run",
                "-c",
                benchmark_config_yaml,
                "--json",
            ],
            capture_output=True,
            text=True,
            cwd="/media/titan/Workspace/Projects/Python/llm-benchkit",
            timeout=120,
        )
        assert result.returncode == 0, f"stderr: {result.stderr}"
        benchmark_result = json.loads(result.stdout)

        # Check requests
        requests_dir = Path(benchmark_result["evidence_paths"]["configuration"]).parent / "requests"
        request_files = list(requests_dir.glob("*.json"))
        assert len(request_files) == 4, f"Expected 4 request files, got {len(request_files)}"

        # Check responses
        responses_dir = (
            Path(benchmark_result["evidence_paths"]["configuration"]).parent / "responses"
        )
        response_files = list(responses_dir.glob("*.sse"))
        assert len(response_files) == 4, f"Expected 4 response files, got {len(response_files)}"

        # Verify sample references
        assert benchmark_result["first_request"]["request_path"] is not None
        assert benchmark_result["first_request"]["response_path"] is not None
        for sample in benchmark_result["warmup_samples"]:
            assert sample["request_path"] is not None
            assert sample["response_path"] is not None
        for sample in benchmark_result["measured_samples"]:
            assert sample["request_path"] is not None
            assert sample["response_path"] is not None

    def test_benchmark_run_statistics_correct(self, benchmark_config_yaml):
        """Test that statistics are correctly calculated from measured samples only."""
        import subprocess

        result = subprocess.run(
            [
                "uv",
                "run",
                "llm-benchkit",
                "benchmark",
                "run",
                "-c",
                benchmark_config_yaml,
                "--json",
            ],
            capture_output=True,
            text=True,
            cwd="/media/titan/Workspace/Projects/Python/llm-benchkit",
            timeout=120,
        )
        assert result.returncode == 0, f"stderr: {result.stderr}"
        benchmark_result = json.loads(result.stdout)

        stats = benchmark_result["statistics"]
        assert stats["sample_count"] == 2  # 2 measured repetitions
        assert stats["successful_count"] == 2
        assert stats["failed_count"] == 0
        assert stats["mean_decode_tps"] is not None
        assert stats["effective_decode_tps"] is not None
        # Effective should be total_tokens / total_time
        total_tokens = 2 * 128  # 2 measured * 128 tokens
        total_time = stats["total_generation_duration_s"]
        expected_effective = total_tokens / total_time if total_time > 0 else 0
        assert abs(stats["effective_decode_tps"] - expected_effective) < 1.0

    def test_benchmark_run_cleanup_verification(self, benchmark_config_yaml):
        """Test that cleanup verification shows all true after successful run."""
        import subprocess

        result = subprocess.run(
            [
                "uv",
                "run",
                "llm-benchkit",
                "benchmark",
                "run",
                "-c",
                benchmark_config_yaml,
                "--json",
            ],
            capture_output=True,
            text=True,
            cwd="/media/titan/Workspace/Projects/Python/llm-benchkit",
            timeout=120,
        )
        assert result.returncode == 0, f"stderr: {result.stderr}"
        benchmark_result = json.loads(result.stdout)

        cleanup = benchmark_result["cleanup_verification"]
        assert cleanup["process_exit_verified"] is True
        assert cleanup["process_group_cleanup_verified"] is True
        assert cleanup["port_release_verified"] is True

    def test_benchmark_run_reproducibility_metadata(self, benchmark_config_yaml):
        """Test that reproducibility metadata is complete."""
        import subprocess

        result = subprocess.run(
            [
                "uv",
                "run",
                "llm-benchkit",
                "benchmark",
                "run",
                "-c",
                benchmark_config_yaml,
                "--json",
            ],
            capture_output=True,
            text=True,
            cwd="/media/titan/Workspace/Projects/Python/llm-benchkit",
            timeout=120,
        )
        assert result.returncode == 0, f"stderr: {result.stderr}"
        benchmark_result = json.loads(result.stdout)

        repro = benchmark_result["reproducibility"]
        assert repro["benchmark_schema_version"] == "1.0"
        assert repro["benchmark_suite_version"] == "1.0"
        assert repro["run_id"] == benchmark_result["run_id"]
        assert repro["runtime_version"] == "fake-llama-server-1.0"
        assert repro["model"]["name"] == "test-model"
        assert repro["prompt_sha256"] is not None
        assert repro["completed_at"] is not None
        assert repro["started_at"] is not None

    def test_benchmark_run_first_request_excluded_from_stats(self, benchmark_config_yaml):
        """Test that first-request and warmup are excluded from statistics."""
        import subprocess

        result = subprocess.run(
            [
                "uv",
                "run",
                "llm-benchkit",
                "benchmark",
                "run",
                "-c",
                benchmark_config_yaml,
                "--json",
            ],
            capture_output=True,
            text=True,
            cwd="/media/titan/Workspace/Projects/Python/llm-benchkit",
            timeout=120,
        )
        assert result.returncode == 0, f"stderr: {result.stderr}"
        benchmark_result = json.loads(result.stdout)

        stats = benchmark_result["statistics"]
        # Only 2 measured samples should be counted
        assert stats["sample_count"] == 2
        # First-request and warmup should not affect statistics
        assert len(benchmark_result["measured_samples"]) == 2

    def test_benchmark_run_sequential_execution(self, benchmark_config_yaml):
        """Test that requests are executed sequentially."""
        import subprocess

        result = subprocess.run(
            [
                "uv",
                "run",
                "llm-benchkit",
                "benchmark",
                "run",
                "-c",
                benchmark_config_yaml,
                "--json",
            ],
            capture_output=True,
            text=True,
            cwd="/media/titan/Workspace/Projects/Python/llm-benchkit",
            timeout=120,
        )
        assert result.returncode == 0, f"stderr: {result.stderr}"
        benchmark_result = json.loads(result.stdout)

        # Verify sequence numbers are correct
        assert benchmark_result["first_request"]["sequence"] == 0
        assert benchmark_result["first_request"]["phase"] == "first_request"
        assert benchmark_result["warmup_samples"][0]["sequence"] == 1
        assert benchmark_result["warmup_samples"][0]["phase"] == "warmup"
        assert benchmark_result["measured_samples"][0]["sequence"] == 1
        assert benchmark_result["measured_samples"][0]["phase"] == "measured"
        assert benchmark_result["measured_samples"][1]["sequence"] == 2
        assert benchmark_result["measured_samples"][1]["phase"] == "measured"

    def test_benchmark_run_native_timing_fields_used(self, benchmark_config_yaml):
        """Test that native timing fields from llama.cpp are used."""
        import subprocess

        result = subprocess.run(
            [
                "uv",
                "run",
                "llm-benchkit",
                "benchmark",
                "run",
                "-c",
                benchmark_config_yaml,
                "--json",
            ],
            capture_output=True,
            text=True,
            cwd="/media/titan/Workspace/Projects/Python/llm-benchkit",
            timeout=120,
        )
        assert result.returncode == 0, f"stderr: {result.stderr}"
        benchmark_result = json.loads(result.stdout)

        # Check native timings are present
        fr = benchmark_result["first_request"]
        assert fr["native_timings"] is not None
        assert fr["native_timings"]["prompt_n"] is not None
        assert fr["native_timings"]["prompt_ms"] is not None
        assert fr["native_timings"]["predicted_n"] is not None
        assert fr["native_timings"]["predicted_ms"] is not None

        # Verify decode_tps calculated from native timings
        nt = fr["native_timings"]
        expected_decode = nt["predicted_n"] / (nt["predicted_ms"] / 1000)
        assert abs(fr["decode_tps"] - expected_decode) < 0.01


class TestBenchmarkEvidenceReferences:
    """Regression tests for evidence reference completeness (FIX-10, FIX-11)."""

    def test_runtime_reference_includes_all_seven_paths(self, benchmark_config_yaml):
        """FIX-10: runtime-reference.json must reference all 7 mandatory runtime artifacts."""
        import subprocess

        result = subprocess.run(
            [
                "uv",
                "run",
                "llm-benchkit",
                "benchmark",
                "run",
                "-c",
                benchmark_config_yaml,
                "--json",
            ],
            capture_output=True,
            text=True,
            cwd="/media/titan/Workspace/Projects/Python/llm-benchkit",
            timeout=120,
        )
        assert result.returncode == 0, f"stderr: {result.stderr}"
        benchmark_result = json.loads(result.stdout)

        # Load runtime-reference.json
        runtime_ref_path = Path(benchmark_result["evidence_paths"]["runtime_reference"])
        runtime_ref = json.loads(runtime_ref_path.read_text())

        # Check all 7 mandatory runtime evidence paths are referenced
        mandatory_runtime_keys = {
            "arguments",
            "configuration",
            "stdout_log",
            "stderr_log",
            "lifecycle",
            "metadata",
            "report",
        }
        runtime_evidence_paths = runtime_ref["runtime_evidence_paths"]
        for key in mandatory_runtime_keys:
            assert key in runtime_evidence_paths, f"Missing runtime evidence reference: {key}"
            path = Path(runtime_evidence_paths[key])
            assert path.exists(), f"Runtime evidence file not found: {path}"

    def test_benchmark_report_includes_all_nine_references(self, benchmark_config_yaml):
        """FIX-11: report.md must reference all 9 mandatory benchmark artifacts."""
        import subprocess

        result = subprocess.run(
            [
                "uv",
                "run",
                "llm-benchkit",
                "benchmark",
                "run",
                "-c",
                benchmark_config_yaml,
                "--json",
            ],
            capture_output=True,
            text=True,
            cwd="/media/titan/Workspace/Projects/Python/llm-benchkit",
            timeout=120,
        )
        assert result.returncode == 0, f"stderr: {result.stderr}"
        benchmark_result = json.loads(result.stdout)

        # Load report.md
        report_path = Path(benchmark_result["evidence_paths"]["report"])
        report_content = report_path.read_text()

        # Check all 9 mandatory benchmark artifacts are referenced in report
        mandatory_benchmark_keys = {
            "plan",
            "configuration",
            "fingerprints",
            "environment",
            "runtime_reference",
            "samples",
            "statistics",
            "benchmark",
            "report",
        }
        for key in mandatory_benchmark_keys:
            assert f"**{key}:**" in report_content, f"Missing benchmark evidence reference in report: {key}"

    def test_benchmark_json_includes_all_nine_references(self, benchmark_config_yaml):
        """FIX-11: benchmark.json must include all 9 mandatory evidence paths."""
        import subprocess

        result = subprocess.run(
            [
                "uv",
                "run",
                "llm-benchkit",
                "benchmark",
                "run",
                "-c",
                benchmark_config_yaml,
                "--json",
            ],
            capture_output=True,
            text=True,
            cwd="/media/titan/Workspace/Projects/Python/llm-benchkit",
            timeout=120,
        )
        assert result.returncode == 0, f"stderr: {result.stderr}"
        benchmark_result = json.loads(result.stdout)

        # Check all 9 mandatory benchmark artifacts in evidence_paths
        mandatory_benchmark_keys = {
            "plan",
            "configuration",
            "fingerprints",
            "environment",
            "runtime_reference",
            "samples",
            "statistics",
            "benchmark",
            "report",
        }
        evidence_paths = benchmark_result["evidence_paths"]
        for key in mandatory_benchmark_keys:
            assert key in evidence_paths, f"Missing evidence path in benchmark.json: {key}"
            path = Path(evidence_paths[key])
            assert path.exists(), f"Benchmark evidence file not found: {path}"


class TestBenchmarkCLIErrors:
    """Test benchmark CLI error handling."""

    def test_benchmark_run_invalid_config(self):
        """Test benchmark run with invalid config file."""
        import subprocess

        result = subprocess.run(
            [
                "uv",
                "run",
                "llm-benchkit",
                "benchmark",
                "run",
                "-c",
                "/nonexistent/config.yaml",
                "--json",
            ],
            capture_output=True,
            text=True,
            cwd="/media/titan/Workspace/Projects/Python/llm-benchkit",
        )
        assert result.returncode != 0

    def test_benchmark_plan_invalid_config(self):
        """Test benchmark plan with invalid config file."""
        import subprocess

        result = subprocess.run(
            [
                "uv",
                "run",
                "llm-benchkit",
                "benchmark",
                "plan",
                "-c",
                "/nonexistent/config.yaml",
                "--json",
            ],
            capture_output=True,
            text=True,
            cwd="/media/titan/Workspace/Projects/Python/llm-benchkit",
        )
        assert result.returncode != 0
