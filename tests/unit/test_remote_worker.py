# new-file: unit tests for remote GPU worker adapters
"""Unit tests for typed SSH+Docker and Slurm remote lab-GPU worker adapters.

All tests are strictly offline-safe using synthetic hashes, placeholder RFC 2606
example hostnames, and injected mock command runners.
"""

from __future__ import annotations

import hashlib
import socket
import subprocess
from collections.abc import Sequence

import pytest
from pydantic import ValidationError

from nanotox_workbench.schemas.verification import (
    CheckStatus,
    ProvenanceBadge,
    VerificationCheck,
)
from nanotox_workbench.workers.remote import (
    DEFAULT_FOLDING_MIN_VRAM_GB,
    FoldingRuntimeOptions,
    FoldingTool,
    ImplicitSolventModel,
    OpenMMRelaxationConfig,
    RemoteDispatchResult,
    SlurmBatchSpec,
    SlurmConfig,
    SlurmWorkerAdapter,
    SSHDockerConfig,
    SSHDockerExecutionSpec,
    SSHDockerWorkerAdapter,
    VRAMGateError,
    evaluate_vram_gate,
    format_slurm_time,
    parse_folding_tool_name,
)
from nanotox_workbench.workers.spec import WorkerRequest, WorkerResult


def _sha256(seed_text: str) -> str:
    return hashlib.sha256(seed_text.encode("utf-8")).hexdigest()


def _sample_inputs() -> dict[str, str]:
    return {
        "protein_b.fasta": _sha256("synthetic-seq-b"),
        "complex_a.yaml": _sha256("synthetic-complex-a"),
    }


def _ssh_config(**overrides: object) -> SSHDockerConfig:
    payload: dict[str, object] = {
        "host": "gpu-lab.example.org",
        "user": "researcher",
        "port": 2222,
        "remote_work_root": "/srv/nanotox/jobs",
        "gpu_device": "device=0",
        "target_vram_gb": 48.0,
        "gpu_name": "L40S-48GB",
    }
    payload.update(overrides)
    return SSHDockerConfig.model_validate(payload)


def _slurm_config(**overrides: object) -> SlurmConfig:
    payload: dict[str, object] = {
        "host": "slurm-login.example.org",
        "user": "researcher",
        "partition": "gpu-a100",
        "account": "nanotox-alloc",
        "qos": "normal",
        "gres": "gpu:a100:1",
        "cpus_per_task": 8,
        "mem_gb": 64,
        "remote_work_root": "/scratch/nanotox/jobs",
        "target_vram_gb": 80.0,
        "gpu_name": "A100-80GB",
    }
    payload.update(overrides)
    return SlurmConfig.model_validate(payload)


def _forbid_live_io(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail_io(*args: object, **kwargs: object) -> None:
        msg = "live subprocess, SSH, or network I/O is forbidden in dry-run tests"
        raise AssertionError(msg)

    monkeypatch.setattr(subprocess, "run", _fail_io)
    monkeypatch.setattr(subprocess, "Popen", _fail_io)
    monkeypatch.setattr(socket, "create_connection", _fail_io)


@pytest.mark.parametrize(
    ("tool", "expected_binary", "expected_artifact_suffix"),
    [
        (FoldingTool.BOLTZ, "boltz", "boltz_predicted.cif"),
        (FoldingTool.CHAI, "chai-lab", "chai_predicted.cif"),
        (FoldingTool.AF2, "colabfold_batch", "af2_predicted.pdb"),
    ],
)
def test_ssh_docker_adapter_builds_deterministic_specs_for_all_folding_tools(
    tool: FoldingTool,
    expected_binary: str,
    expected_artifact_suffix: str,
) -> None:
    """SSHDockerWorkerAdapter reuses WorkerRequest and emits deterministic specs."""
    adapter = SSHDockerWorkerAdapter(_ssh_config())
    inputs_a = {"b.fasta": _sha256("b"), "a.yaml": _sha256("a")}
    inputs_b = {"a.yaml": _sha256("a").upper(), "b.fasta": _sha256("b")}

    req_a = adapter.build_request(tool, inputs_a, timeout_s=1800)
    req_b = adapter.build_request(tool.value, inputs_b, timeout_s=1800)

    assert isinstance(req_a, WorkerRequest)
    assert req_a.backend == "ssh_docker"
    assert req_a.tool_name == tool.value
    assert req_a.min_vram_gb == pytest.approx(DEFAULT_FOLDING_MIN_VRAM_GB[tool])
    assert req_a == req_b

    spec_a = adapter.build_spec(req_a)
    spec_b = adapter.build_spec(req_b)

    assert isinstance(spec_a, SSHDockerExecutionSpec)
    assert spec_a == spec_b
    assert spec_a.spec_sha256 == spec_b.spec_sha256
    assert spec_a.job_id == spec_b.job_id
    assert spec_a.relaxation_enabled is False
    assert len(spec_a.docker_commands) == 1
    assert expected_binary in spec_a.docker_commands[0]
    assert "--gpus" in spec_a.docker_commands[0]
    assert "device=0" in spec_a.docker_commands[0]
    assert spec_a.ssh_command[0] == "ssh"
    assert "BatchMode=yes" in spec_a.ssh_command
    assert "researcher@gpu-lab.example.org" in spec_a.ssh_command
    assert any(path.endswith(expected_artifact_suffix) for path in spec_a.expected_artifacts)
    assert spec_a.vram_check.status is CheckStatus.PASS


@pytest.mark.parametrize(
    ("tool", "expected_binary", "expected_artifact_suffix"),
    [
        (FoldingTool.BOLTZ, "boltz", "boltz_predicted.cif"),
        (FoldingTool.CHAI, "chai-lab", "chai_predicted.cif"),
        (FoldingTool.AF2, "colabfold_batch", "af2_predicted.pdb"),
    ],
)
def test_slurm_adapter_builds_deterministic_batch_scripts_for_all_folding_tools(
    tool: FoldingTool,
    expected_binary: str,
    expected_artifact_suffix: str,
) -> None:
    """SlurmWorkerAdapter reuses WorkerRequest and generates deterministic sbatch scripts."""
    adapter = SlurmWorkerAdapter(_slurm_config())
    req_a = adapter.build_request(tool, _sample_inputs(), timeout_s=5400)
    req_b = adapter.build_request(
        tool,
        dict(reversed(list(_sample_inputs().items()))),
        timeout_s=5400,
    )

    assert isinstance(req_a, WorkerRequest)
    assert req_a.backend == "slurm"
    assert req_a == req_b

    spec_a = adapter.build_spec(req_a)
    spec_b = adapter.build_spec(req_b)

    assert isinstance(spec_a, SlurmBatchSpec)
    assert spec_a == spec_b
    assert spec_a.sbatch_script == spec_b.sbatch_script
    assert spec_a.spec_sha256 == spec_b.spec_sha256
    assert "#!/usr/bin/env bash" in spec_a.sbatch_script
    assert "#SBATCH --partition=gpu-a100" in spec_a.sbatch_script
    assert "#SBATCH --gres=gpu:a100:1" in spec_a.sbatch_script
    assert "#SBATCH --account=nanotox-alloc" in spec_a.sbatch_script
    assert "#SBATCH --qos=normal" in spec_a.sbatch_script
    assert "#SBATCH --mem=64G" in spec_a.sbatch_script
    assert "#SBATCH --time=01:30:00" in spec_a.sbatch_script
    assert "apptainer exec --nv" in spec_a.sbatch_script
    assert expected_binary in spec_a.sbatch_script
    assert any(path.endswith(expected_artifact_suffix) for path in spec_a.expected_artifacts)
    assert spec_a.submit_command[0] == "ssh"
    assert "researcher@slurm-login.example.org" in spec_a.submit_command
    assert spec_a.vram_check.status is CheckStatus.PASS


def test_openmm_implicit_solvent_delta_rmsd_relaxation_stage_in_both_adapters() -> None:
    """Optional OpenMM implicit-solvent relaxation chains after folding in both adapters."""
    relax = OpenMMRelaxationConfig(
        enabled=True,
        implicit_solvent=ImplicitSolventModel.GBN2,
        force_field="amber14-all.xml",
        temperature_k=310.0,
        duration_ps=250.0,
        max_minimize_iterations=1000,
        backbone_restraint_kj_mol_nm2=50.0,
        seed=7,
        compute_delta_rmsd=True,
    )

    ssh_adapter = SSHDockerWorkerAdapter(_ssh_config())
    ssh_req = ssh_adapter.build_request(FoldingTool.BOLTZ, _sample_inputs(), relaxation=relax)
    assert ssh_req.tool_name == "boltz+openmm_relax"
    assert parse_folding_tool_name(ssh_req.tool_name) == (FoldingTool.BOLTZ, True)

    ssh_spec = ssh_adapter.build_spec(ssh_req, relaxation=relax)
    assert ssh_spec.relaxation_enabled is True
    assert len(ssh_spec.docker_commands) == 2
    relax_argv = ssh_spec.docker_commands[1]
    assert "nanotox_openmm_relax" in relax_argv
    assert "--implicit-solvent" in relax_argv
    assert "GBn2" in relax_argv
    assert "--duration-ps" in relax_argv
    assert "250.00" in relax_argv
    assert "--compute-delta-rmsd" in relax_argv
    assert any(p.endswith("openmm_delta_rmsd.json") for p in ssh_spec.expected_artifacts)
    assert any(p.endswith("relaxed_structure.pdb") for p in ssh_spec.expected_artifacts)

    slurm_adapter = SlurmWorkerAdapter(
        _slurm_config(host=None, user=None, container_runtime="module")
    )
    slurm_req = slurm_adapter.build_request(FoldingTool.CHAI, _sample_inputs(), relaxation=relax)
    slurm_spec = slurm_adapter.build_spec(slurm_req, relaxation=relax)
    assert slurm_spec.relaxation_enabled is True
    assert "nanotox_openmm_relax" in slurm_spec.sbatch_script
    assert "--implicit-solvent GBn2" in slurm_spec.sbatch_script
    assert "--compute-delta-rmsd" in slurm_spec.sbatch_script
    assert slurm_spec.submit_command == ("sbatch", slurm_spec.remote_script_path)
    assert any(p.endswith("openmm_delta_rmsd.json") for p in slurm_spec.expected_artifacts)


def test_vram_gate_returns_structured_verification_check_for_pass_warn_fail() -> None:
    """VRAM gate classifies sufficient, boundary, unverified, and insufficient GPU memory."""
    passed = evaluate_vram_gate(24.0, 24.0, tool_name="boltz")
    assert isinstance(passed, VerificationCheck)
    assert passed.check_name == "gpu_vram_gate"
    assert passed.status is CheckStatus.PASS
    assert "24.0 GB" in passed.measured_vs_threshold

    zero_req = evaluate_vram_gate(0.0, None, tool_name="cpu_helper")
    assert zero_req.status is CheckStatus.PASS

    unverified = evaluate_vram_gate(24.0, None, tool_name="chai")
    assert unverified.status is CheckStatus.WARN
    assert "unverified" in unverified.measured_vs_threshold

    failed = evaluate_vram_gate(24.0, 8.0, tool_name="af2")
    assert failed.status is CheckStatus.FAIL
    assert "8.0 GB" in failed.measured_vs_threshold
    assert "24.0 GB" in failed.measured_vs_threshold

    with pytest.raises(ValueError, match="required_vram_gb"):
        evaluate_vram_gate(-1.0, 24.0)
    with pytest.raises(ValueError, match="available_vram_gb"):
        evaluate_vram_gate(24.0, float("nan"))


def test_dry_run_makes_zero_live_ssh_subprocess_or_socket_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dry-run mode must never invoke subprocess, socket, or the injected command runner."""
    _forbid_live_io(monkeypatch)
    runner_calls: list[tuple[Sequence[str], int]] = []

    def _spy_runner(argv: Sequence[str], timeout_s: int) -> tuple[int, str, str]:
        runner_calls.append((argv, timeout_s))
        msg = "command_runner must not be called in dry_run mode"
        raise AssertionError(msg)

    ssh_adapter = SSHDockerWorkerAdapter(
        _ssh_config(target_vram_gb=8.0), command_runner=_spy_runner
    )
    ssh_req = ssh_adapter.build_request(FoldingTool.BOLTZ, _sample_inputs())
    ssh_res = ssh_adapter.run(ssh_req, dry_run=True)

    assert isinstance(ssh_res, RemoteDispatchResult)
    assert ssh_res.dry_run is True
    assert ssh_res.executed is False
    assert ssh_res.worker_result is None
    assert ssh_res.provenance_badge is ProvenanceBadge.UNAVAILABLE
    assert ssh_res.vram_check.status is CheckStatus.FAIL
    assert ssh_res.blocked_reason is not None

    slurm_adapter = SlurmWorkerAdapter(
        _slurm_config(target_vram_gb=None), command_runner=_spy_runner
    )
    slurm_req = slurm_adapter.build_request(FoldingTool.AF2, _sample_inputs())
    slurm_res = slurm_adapter.run(slurm_req, dry_run=True)

    assert slurm_res.dry_run is True
    assert slurm_res.executed is False
    assert slurm_res.worker_result is None
    assert slurm_res.vram_check.status is CheckStatus.WARN
    assert slurm_res.blocked_reason is not None
    assert runner_calls == []


def test_live_dispatch_enforces_vram_gate_before_calling_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live dispatch raises VRAMGateError and never calls SSH when VRAM gate fails or warns."""
    _forbid_live_io(monkeypatch)
    called = False

    def _runner(argv: Sequence[str], timeout_s: int) -> tuple[int, str, str]:
        nonlocal called
        called = True
        return (0, "ok", "")

    low_vram_ssh = SSHDockerWorkerAdapter(_ssh_config(target_vram_gb=8.0), command_runner=_runner)
    req = low_vram_ssh.build_request(FoldingTool.BOLTZ, _sample_inputs(), min_vram_gb=24.0)
    with pytest.raises(VRAMGateError) as exc_info:
        low_vram_ssh.run(req, dry_run=False)
    assert exc_info.value.check.status is CheckStatus.FAIL
    assert called is False

    unverified_slurm = SlurmWorkerAdapter(
        _slurm_config(target_vram_gb=None), command_runner=_runner
    )
    slurm_req = unverified_slurm.build_request(FoldingTool.CHAI, _sample_inputs(), min_vram_gb=24.0)
    with pytest.raises(VRAMGateError) as slurm_exc:
        unverified_slurm.run(slurm_req, dry_run=False)
    assert slurm_exc.value.check.status is CheckStatus.WARN
    assert called is False


def test_live_dispatch_with_mocked_runner_returns_provenance_worker_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When VRAM gate passes, live run invokes injected runner and returns WorkerResult."""
    _forbid_live_io(monkeypatch)
    recorded: list[tuple[tuple[str, ...], int]] = []

    def _ok_runner(argv: Sequence[str], timeout_s: int) -> tuple[int, str, str]:
        recorded.append((tuple(argv), timeout_s))
        return (0, "Submitted batch job 12345\n", "")

    adapter = SlurmWorkerAdapter(_slurm_config(target_vram_gb=80.0), command_runner=_ok_runner)
    req = adapter.build_request(
        FoldingTool.BOLTZ,
        _sample_inputs(),
        timeout_s=7200,
        relaxation=OpenMMRelaxationConfig(enabled=True),
    )
    result = adapter.run(
        req,
        dry_run=False,
        folding_options=FoldingRuntimeOptions(
            seed=11, num_recycles=4, primary_input="complex_a.yaml"
        ),
    )

    assert len(recorded) == 1
    assert recorded[0][1] == 7200
    assert result.dry_run is False
    assert result.executed is True
    assert result.vram_check.status is CheckStatus.PASS
    assert result.provenance_badge is ProvenanceBadge.UNAVAILABLE
    assert isinstance(result.worker_result, WorkerResult)
    assert result.worker_result.status == "ok"
    assert result.worker_result.artifact_sha256 == {}
    assert result.worker_result.stdout_log_sha256 == _sha256("Submitted batch job 12345\n")
    assert result.worker_result.stderr_log_sha256 == _sha256("")
    assert result.worker_result.artifact_paths == list(result.spec.expected_artifacts)
    assert result.worker_result.gpu_info is not None
    assert "A100-80GB" in result.worker_result.gpu_info


def test_live_dispatch_handles_nonzero_exit_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-zero exit and subprocess timeout map cleanly to WorkerResult statuses."""
    _forbid_live_io(monkeypatch)

    def _fail_runner(argv: Sequence[str], timeout_s: int) -> tuple[int, str, str]:
        return (137, "", "CUDA out of memory")

    def _timeout_runner(argv: Sequence[str], timeout_s: int) -> tuple[int, str, str]:
        raise subprocess.TimeoutExpired(
            cmd=list(argv), timeout=timeout_s, output="", stderr="timed out"
        )

    ssh_fail = SSHDockerWorkerAdapter(_ssh_config(target_vram_gb=48.0), command_runner=_fail_runner)
    req = ssh_fail.build_request(FoldingTool.AF2, _sample_inputs(), timeout_s=600)
    failed = ssh_fail.run(req, dry_run=False)
    assert failed.worker_result is not None
    assert failed.worker_result.status == "failed"
    assert failed.worker_result.artifact_paths == []
    assert failed.provenance_badge is ProvenanceBadge.UNAVAILABLE

    ssh_timeout = SSHDockerWorkerAdapter(
        _ssh_config(target_vram_gb=48.0), command_runner=_timeout_runner
    )
    timed_out = ssh_timeout.run(req, dry_run=False)
    assert timed_out.worker_result is not None
    assert timed_out.worker_result.status == "timeout"
    assert timed_out.provenance_badge is ProvenanceBadge.UNAVAILABLE


def test_default_subprocess_runner_and_require_verified_vram_warn() -> None:
    """Exercise _default_subprocess_runner directly and require_verified_vram blocking WARN."""
    import sys

    from nanotox_workbench.workers.remote import _default_subprocess_runner

    rc, out, err = _default_subprocess_runner([sys.executable, "-c", "print('ok')"], timeout_s=10)
    assert rc == 0
    assert out.strip() == "ok"
    assert err == ""

    adapter = SlurmWorkerAdapter(_slurm_config(target_vram_gb=None))
    req = adapter.build_request(FoldingTool.BOLTZ, _sample_inputs())
    dry_warn = adapter.run(req, dry_run=True, require_verified_vram=True)
    assert dry_warn.vram_check.status is CheckStatus.WARN
    assert dry_warn.blocked_reason is not None
    assert "unverified" in dry_warn.blocked_reason


def test_validation_rejects_backend_mismatch_injection_and_bad_configs() -> None:
    """Adapters reject mismatched backends, path traversal, and shell/SBATCH injection."""
    ssh_adapter = SSHDockerWorkerAdapter(_ssh_config())
    slurm_adapter = SlurmWorkerAdapter(_slurm_config())

    slurm_req = slurm_adapter.build_request(FoldingTool.BOLTZ, _sample_inputs())
    with pytest.raises(ValueError, match="ssh_docker"):
        ssh_adapter.build_spec(slurm_req)

    ssh_req = ssh_adapter.build_request(FoldingTool.BOLTZ, _sample_inputs())
    with pytest.raises(ValueError, match="slurm"):
        slurm_adapter.build_spec(ssh_req)

    with pytest.raises(ValueError, match="unsafe input filename"):
        ssh_adapter.build_request(FoldingTool.BOLTZ, {"../escape.fasta": _sha256("x")})

    with pytest.raises(ValueError, match="unsupported folding tool_name"):
        parse_folding_tool_name("unknown_tool")

    with pytest.raises(ValueError, match="relaxation.enabled is False"):
        relax_req = ssh_adapter.build_request(
            FoldingTool.BOLTZ,
            _sample_inputs(),
            relaxation=OpenMMRelaxationConfig(enabled=True),
        )
        ssh_adapter.build_spec(relax_req, relaxation=OpenMMRelaxationConfig(enabled=False))

    with pytest.raises(ValidationError):
        SSHDockerConfig(host="gpu.example.org; rm -rf /", user="researcher")

    with pytest.raises(ValidationError):
        SlurmConfig(host="slurm.example.org", user=None)

    with pytest.raises(ValidationError):
        SlurmConfig(partition="gpu\n#SBATCH --account=evil")

    with pytest.raises(ValidationError):
        SSHDockerConfig(host="gpu.example.org", user="researcher", remote_work_root="/srv/../etc")

    assert format_slurm_time(3600) == "01:00:00"
    assert format_slurm_time(90061) == "1-01:01:01"
