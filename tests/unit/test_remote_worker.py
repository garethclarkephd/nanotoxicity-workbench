# new-file: unit tests for remote GPU worker adapters
"""Unit tests for typed SSH+Docker and Slurm remote lab-GPU worker adapters.

All tests are strictly offline-safe using synthetic hashes, placeholder RFC 2606
example hostnames, and injected mock command runners.
"""

from __future__ import annotations

import hashlib
import json
import shlex
import socket
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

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
    InputChecksumMismatchError,
    OpenMMRelaxationConfig,
    OpenMMRelaxationMetrics,
    RemoteDispatchResult,
    SlurmBatchSpec,
    SlurmConfig,
    SlurmWorkerAdapter,
    SSHDockerConfig,
    SSHDockerExecutionSpec,
    SSHDockerWorkerAdapter,
    VRAMGateError,
    compute_file_sha256,
    evaluate_vram_gate,
    format_slurm_time,
    parse_folding_tool_name,
    parse_openmm_relaxation_metrics,
    parse_sbatch_job_id,
    parse_sha256sum_output,
    verify_local_inputs,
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


# ---------------------------------------------------------------------------
# Opt-in live lifecycle: input staging, Slurm polling, artifact verification,
# and OpenMM relaxation metrics (all through a mocked CommandRunner).
# ---------------------------------------------------------------------------

RunnerResponse = tuple[int, str, str]
ScriptedResponse = list[RunnerResponse] | Callable[[Sequence[str]], RunnerResponse]


def _classify_command(argv: Sequence[str]) -> str:
    """Classify a recorded CommandRunner argv into a lifecycle stage label."""
    if argv[0] in {"scp", "cp"}:
        return "copy"
    joined = " ".join(argv)
    for token, label in (
        ("docker run", "docker"),
        ("printf", "stage_script"),
        ("sbatch ", "sbatch"),
        ("sacct", "sacct"),
        ("sha256sum", "sha256sum"),
        ("cat ", "cat"),
        ("mkdir -p", "mkdir"),
    ):
        if token in joined:
            return label
    return "sbatch" if argv[0] == "sbatch" else "unknown"


def _inner_argv(argv: Sequence[str]) -> list[str]:
    """Return the remote argv (unwrapping an ``ssh ... -- <cmd>`` prefix)."""
    if argv[0] == "ssh":
        return shlex.split(argv[-1])
    return list(argv)


def _sha256sum_ok(argv: Sequence[str], omit: frozenset[str] = frozenset()) -> RunnerResponse:
    paths = [tok for tok in _inner_argv(argv)[1:] if tok != "--"]
    lines = [f"{_sha256(path)}  {path}" for path in paths if path not in omit]
    return (1 if omit else 0, "\n".join(lines) + "\n", "")


class _ScriptedRunner:
    """Mock CommandRunner returning scripted responses per lifecycle stage."""

    def __init__(self, responses: dict[str, ScriptedResponse] | None = None) -> None:
        self.responses = dict(responses or {})
        self.calls: list[tuple[str, tuple[str, ...], int]] = []

    @property
    def kinds(self) -> list[str]:
        return [kind for kind, _, _ in self.calls]

    def __call__(self, argv: Sequence[str], timeout_s: int) -> RunnerResponse:
        kind = _classify_command(argv)
        self.calls.append((kind, tuple(argv), timeout_s))
        scripted = self.responses.get(kind)
        if scripted is None:
            if kind == "sbatch":
                return (0, "Submitted batch job 424242\n", "")
            if kind == "sha256sum":
                return _sha256sum_ok(argv)
            return (0, "", "")
        if callable(scripted):
            return scripted(argv)
        if len(scripted) > 1:
            return scripted.pop(0)
        return scripted[0]


def _write_inputs(tmp_path: Path) -> tuple[dict[str, str], dict[str, Path]]:
    contents = {
        "complex_a.yaml": b"sequences:\n  - protein: {id: A}\n",
        "protein_b.fasta": b">B\nMKTAYIAKQR\n",
    }
    hashes: dict[str, str] = {}
    paths: dict[str, Path] = {}
    for name, payload in contents.items():
        path = tmp_path / name
        path.write_bytes(payload)
        hashes[name] = hashlib.sha256(payload).hexdigest()
        paths[name] = path
    return hashes, paths


_VALID_METRICS_JSON = json.dumps(
    {
        "delta_rmsd_angstrom": 0.84,
        "delta_potential_energy_kj_mol": -1532.5,
        "implicit_solvent": "OBC2",
    }
)


def test_input_sha_mismatch_rejected_before_any_remote_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Local input checksum, name, or existence mismatches raise before any runner call."""
    _forbid_live_io(monkeypatch)
    hashes, paths = _write_inputs(tmp_path)
    runner = _ScriptedRunner()

    ssh = SSHDockerWorkerAdapter(_ssh_config(), command_runner=runner)
    slurm = SlurmWorkerAdapter(_slurm_config(), command_runner=runner)
    ssh_req = ssh.build_request(FoldingTool.BOLTZ, hashes)
    slurm_req = slurm.build_request(FoldingTool.BOLTZ, hashes)

    tampered = dict(paths)
    (tmp_path / "tampered.fasta").write_bytes(b">B\nMKTAYIAKQX\n")
    tampered["protein_b.fasta"] = tmp_path / "tampered.fasta"

    with pytest.raises(InputChecksumMismatchError, match=r"protein_b\.fasta"):
        ssh.run(ssh_req, dry_run=False, local_input_paths=tampered)
    with pytest.raises(InputChecksumMismatchError, match="SHA-256"):
        slurm.run(slurm_req, dry_run=False, local_input_paths=tampered, stage_script=True)

    renamed = {"complex_a.yaml": paths["complex_a.yaml"], "other.fasta": paths["protein_b.fasta"]}
    with pytest.raises(InputChecksumMismatchError, match=r"other\.fasta"):
        ssh.run(ssh_req, dry_run=False, local_input_paths=renamed)

    missing = dict(paths)
    missing["complex_a.yaml"] = tmp_path / "does_not_exist.yaml"
    with pytest.raises(InputChecksumMismatchError, match="does not exist"):
        slurm.run(slurm_req, dry_run=False, local_input_paths=missing)

    assert issubclass(InputChecksumMismatchError, ValueError)
    assert runner.calls == []

    verified = verify_local_inputs(ssh_req, paths)
    assert list(verified) == sorted(hashes)
    assert all(path.is_absolute() for path in verified.values())
    assert compute_file_sha256(paths["protein_b.fasta"]) == hashes["protein_b.fasta"]


def test_ssh_docker_stages_inputs_runs_and_verifies_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SSH+Docker live run: mkdir, scp uploads, docker run, then sha256sum verification."""
    _forbid_live_io(monkeypatch)
    hashes, paths = _write_inputs(tmp_path)
    runner = _ScriptedRunner()
    adapter = SSHDockerWorkerAdapter(_ssh_config(), command_runner=runner)
    req = adapter.build_request(FoldingTool.BOLTZ, hashes, timeout_s=900)

    result = adapter.run(req, dry_run=False, local_input_paths=paths, verify_artifacts=True)

    assert runner.kinds == ["mkdir", "copy", "copy", "docker", "sha256sum"]
    remote_inputs = f"{result.spec.remote_work_dir}/inputs"
    mkdir_inner = _inner_argv(runner.calls[0][1])
    assert mkdir_inner[:2] == ["mkdir", "-p"]
    assert remote_inputs in mkdir_inner

    for (_, scp_argv, timeout_s), name in zip(runner.calls[1:3], sorted(hashes), strict=True):
        assert scp_argv[0] == "scp"
        assert "BatchMode=yes" in scp_argv
        assert scp_argv[scp_argv.index("-P") + 1] == "2222"
        assert scp_argv[-3] == "--"
        local_token = scp_argv[-2]
        colon_tail = (
            local_token[2:]
            if len(local_token) >= 3 and local_token[0].isalpha() and local_token[1:3] == ":/"
            else local_token
        )
        assert ":" not in colon_tail
        assert Path(local_token).resolve() == paths[name].resolve()
        assert scp_argv[-1] == f"researcher@gpu-lab.example.org:{remote_inputs}/{name}"
        assert timeout_s == 900

    assert runner.calls[3][1] == result.spec.ssh_command
    sha_inner = _inner_argv(runner.calls[4][1])
    assert sha_inner == ["sha256sum", "--", *result.spec.expected_artifacts]

    assert result.worker_result is not None
    assert result.worker_result.status == "ok"
    assert result.worker_result.artifact_sha256 == {
        path: _sha256(path) for path in result.spec.expected_artifacts
    }
    assert result.provenance_badge is ProvenanceBadge.MECHANISTIC_MODEL
    assert result.relaxation_metrics is None
    assert result.slurm_job_id is None


def test_copy_to_remote_handles_windows_cross_drive_and_rejects_extra_colons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cross-drive Windows drive paths ('C:/...') stage cleanly while other colons fail."""
    import os

    from nanotox_workbench.workers.remote import _RemoteTarget

    target = _RemoteTarget(
        ssh_prefix=("ssh",),
        scp_prefix=("scp", "-P", "22"),
        destination="researcher@gpu-lab.example.org",
    )

    def _cross_drive_relpath(_path: object, _start: object = None) -> str:
        msg = "path is on mount 'C:', start on mount 'D:'"
        raise ValueError(msg)

    monkeypatch.setattr(os.path, "relpath", _cross_drive_relpath)

    class _FakeWinDrivePath:
        def __str__(self) -> str:
            return r"C:\Temp\pytest-0\complex_a.yaml"

        def as_posix(self) -> str:
            return "C:/Temp/pytest-0/complex_a.yaml"

    argv = target.copy_to_remote(_FakeWinDrivePath(), "/srv/nanotox/jobs/inputs/complex_a.yaml")  # type: ignore[arg-type]
    assert argv == (
        "scp",
        "-P",
        "22",
        "--",
        "C:/Temp/pytest-0/complex_a.yaml",
        "researcher@gpu-lab.example.org:/srv/nanotox/jobs/inputs/complex_a.yaml",
    )

    for bad_posix in (
        "C:/Temp/pytest-0/complex_a.yaml:ads_stream",
        "/var/tmp/host:injected.yaml",
        "c:relative_without_slash.yaml",
    ):

        class _BadPath:
            def __init__(self, p: str) -> None:
                self._p = p

            def __str__(self) -> str:
                return self._p

            def as_posix(self) -> str:
                return self._p

        with pytest.raises(ValueError, match="must not contain ':'"):
            target.copy_to_remote(_BadPath(bad_posix), "/srv/nanotox/jobs/inputs/complex_a.yaml")  # type: ignore[arg-type]


def test_slurm_stages_inputs_and_script_before_sbatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Slurm live run stages inputs, then the sbatch script, then submits via sbatch."""
    _forbid_live_io(monkeypatch)
    hashes, paths = _write_inputs(tmp_path)
    runner = _ScriptedRunner()
    adapter = SlurmWorkerAdapter(_slurm_config(), command_runner=runner)
    req = adapter.build_request(FoldingTool.CHAI, hashes)

    result = adapter.run(req, dry_run=False, local_input_paths=paths)

    assert runner.kinds == ["mkdir", "copy", "copy", "stage_script", "sbatch"]
    stage_argv = runner.calls[3][1]
    assert stage_argv[0] == "ssh"
    assert isinstance(result.spec, SlurmBatchSpec)
    tokens = shlex.split(stage_argv[-1])
    assert result.spec.sbatch_script in tokens
    assert tokens[-2:] == [">", result.spec.remote_script_path]
    assert runner.calls[4][1] == result.spec.submit_command
    assert result.slurm_job_id == "424242"
    assert result.worker_result is not None
    assert result.worker_result.status == "ok"
    assert result.provenance_badge is ProvenanceBadge.UNAVAILABLE

    script_only = _ScriptedRunner()
    local_slurm = SlurmWorkerAdapter(
        _slurm_config(host=None, user=None), command_runner=script_only
    )
    local_req = local_slurm.build_request(FoldingTool.CHAI, hashes)
    local_res = local_slurm.run(local_req, dry_run=False, stage_script=True)
    assert script_only.kinds == ["stage_script", "sbatch"]
    assert script_only.calls[0][1][:2] == ("sh", "-c")
    assert local_res.slurm_job_id == "424242"


def test_slurm_staging_failure_skips_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed upload marks the run failed and never calls sbatch."""
    _forbid_live_io(monkeypatch)
    hashes, paths = _write_inputs(tmp_path)
    runner = _ScriptedRunner({"copy": [(1, "", "scp: permission denied")]})
    adapter = SlurmWorkerAdapter(_slurm_config(), command_runner=runner)
    req = adapter.build_request(FoldingTool.BOLTZ, hashes)

    result = adapter.run(req, dry_run=False, local_input_paths=paths)
    assert "sbatch" not in runner.kinds
    assert result.worker_result is not None
    assert result.worker_result.status == "failed"
    assert result.worker_result.stderr_log_sha256 == _sha256("scp: permission denied")
    assert result.provenance_badge is ProvenanceBadge.UNAVAILABLE
    assert result.slurm_job_id is None


@pytest.mark.parametrize(
    ("stdout", "expected"),
    [
        ("Submitted batch job 12345\n", "12345"),
        ("Submitted batch job 7", "7"),
        ("sbatch: note: GPU partition\nSubmitted batch job 991\n", "991"),
    ],
)
def test_parse_sbatch_job_id_accepts_canonical_output(stdout: str, expected: str) -> None:
    assert parse_sbatch_job_id(stdout) == expected


@pytest.mark.parametrize(
    "stdout",
    [
        "",
        "Submitted batch job abc\n",
        "Submitted batch job 12;rm -rf /\n",
        "Job 12345 submitted\n",
        "xSubmitted batch job 12345\n",
        "Submitted batch job 1\nSubmitted batch job 2\n",
    ],
)
def test_parse_sbatch_job_id_rejects_malformed_output(stdout: str) -> None:
    with pytest.raises(ValueError, match="sbatch"):
        parse_sbatch_job_id(stdout)


@pytest.mark.parametrize(
    ("terminal_state", "expected_status"),
    [
        ("COMPLETED", "ok"),
        ("FAILED", "failed"),
        ("TIMEOUT", "timeout"),
        ("CANCELLED by 1001", "failed"),
        ("NODE_FAIL", "failed"),
        ("OUT_OF_MEMORY", "failed"),
    ],
)
def test_slurm_sacct_polling_maps_terminal_states(
    terminal_state: str, expected_status: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sacct polling sleeps between non-terminal polls and maps terminal states."""
    _forbid_live_io(monkeypatch)
    runner = _ScriptedRunner(
        {
            "sacct": [
                (0, "", ""),
                (0, "PENDING\n", ""),
                (0, "RUNNING\nRUNNING\n", ""),
                (0, f"{terminal_state}\n{terminal_state}\n", ""),
            ]
        }
    )
    sleeps: list[float] = []
    adapter = SlurmWorkerAdapter(_slurm_config(), command_runner=runner)
    req = adapter.build_request(FoldingTool.BOLTZ, _sample_inputs(), timeout_s=3600)

    result = adapter.run(
        req,
        dry_run=False,
        poll_completion=True,
        poll_interval_s=2.5,
        sleep_fn=sleeps.append,
    )

    assert runner.kinds == ["sbatch", "sacct", "sacct", "sacct", "sacct"]
    sacct_inner = _inner_argv(runner.calls[1][1])
    assert sacct_inner == [
        "sacct",
        "-X",
        "-j",
        "424242",
        "--format=State",
        "--noheader",
        "--parsable2",
    ]
    assert sleeps == [2.5, 2.5, 2.5]
    assert result.slurm_job_id == "424242"
    assert result.worker_result is not None
    assert result.worker_result.status == expected_status
    assert result.provenance_badge is ProvenanceBadge.UNAVAILABLE
    if expected_status != "ok":
        assert result.worker_result.artifact_paths == []


def test_slurm_polling_exhausts_timeout_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """A job that never reaches a terminal state within timeout_s maps to 'timeout'."""
    _forbid_live_io(monkeypatch)
    runner = _ScriptedRunner({"sacct": [(0, "RUNNING\n", "")]})
    sleeps: list[float] = []
    adapter = SlurmWorkerAdapter(_slurm_config(), command_runner=runner)
    req = adapter.build_request(FoldingTool.AF2, _sample_inputs(), timeout_s=10)

    result = adapter.run(
        req, dry_run=False, poll_completion=True, poll_interval_s=5.0, sleep_fn=sleeps.append
    )
    assert runner.kinds == ["sbatch", "sacct", "sacct", "unknown"]
    assert _inner_argv(runner.calls[-1][1]) == ["scancel", "424242"]
    assert sleeps == [5.0]
    assert result.worker_result is not None
    assert result.worker_result.status == "timeout"

    state = adapter.poll_job_state(
        "31337", timeout_s=5, poll_interval_s=5.0, sleep_fn=sleeps.append
    )
    assert state == "timeout"
    assert sleeps == [5.0]


def test_slurm_polling_requires_parseable_job_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """Polling with unparseable sbatch stdout fails without issuing sacct."""
    _forbid_live_io(monkeypatch)
    runner = _ScriptedRunner({"sbatch": [(0, "Job queued somewhere\n", "")]})
    adapter = SlurmWorkerAdapter(_slurm_config(), command_runner=runner)
    req = adapter.build_request(FoldingTool.BOLTZ, _sample_inputs())

    result = adapter.run(req, dry_run=False, poll_completion=True, sleep_fn=lambda _s: None)
    assert runner.kinds == ["sbatch"]
    assert result.worker_result is not None
    assert result.worker_result.status == "failed"
    assert result.slurm_job_id is None


def test_slurm_full_lifecycle_verifies_artifacts_and_relaxation_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Staging -> sbatch -> sacct -> sha256sum -> metrics yields a verified mechanistic result."""
    _forbid_live_io(monkeypatch)
    hashes, paths = _write_inputs(tmp_path)
    runner = _ScriptedRunner(
        {"sacct": [(0, "COMPLETED\n", "")], "cat": [(0, _VALID_METRICS_JSON, "")]}
    )
    relax = OpenMMRelaxationConfig(enabled=True)
    adapter = SlurmWorkerAdapter(_slurm_config(), command_runner=runner)
    req = adapter.build_request(FoldingTool.BOLTZ, hashes, relaxation=relax)

    result = adapter.run(
        req,
        dry_run=False,
        relaxation=relax,
        local_input_paths=paths,
        poll_completion=True,
        sleep_fn=lambda _s: None,
        verify_artifacts=True,
    )

    assert runner.kinds == [
        "mkdir",
        "copy",
        "copy",
        "stage_script",
        "sbatch",
        "sacct",
        "sha256sum",
        "cat",
    ]
    cat_inner = _inner_argv(runner.calls[-1][1])
    assert cat_inner[0] == "cat"
    assert cat_inner[-1].endswith("/outputs/openmm_delta_rmsd.json")
    assert result.worker_result is not None
    assert result.worker_result.status == "ok"
    assert set(result.worker_result.artifact_sha256) == set(result.spec.expected_artifacts)
    assert result.provenance_badge is ProvenanceBadge.MECHANISTIC_MODEL
    assert isinstance(result.relaxation_metrics, OpenMMRelaxationMetrics)
    assert result.relaxation_metrics.delta_rmsd_angstrom == pytest.approx(0.84)
    assert result.relaxation_metrics.delta_potential_energy_kj_mol == pytest.approx(-1532.5)


def test_artifact_verification_missing_or_malformed_digest_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing artifacts or malformed sha256sum output yield 'failed' + UNAVAILABLE."""
    _forbid_live_io(monkeypatch)
    probe = SSHDockerWorkerAdapter(_ssh_config())
    req = probe.build_request(FoldingTool.CHAI, _sample_inputs())
    missing_path = probe.build_spec(req).expected_artifacts[-1]

    def _missing(argv: Sequence[str]) -> RunnerResponse:
        return _sha256sum_ok(argv, frozenset({missing_path}))

    missing_runner = _ScriptedRunner({"sha256sum": _missing})
    missing = SSHDockerWorkerAdapter(_ssh_config(), command_runner=missing_runner).run(
        req, dry_run=False, verify_artifacts=True
    )
    assert missing_runner.kinds == ["docker", "sha256sum"]
    assert missing.worker_result is not None
    assert missing.worker_result.status == "failed"
    assert missing.worker_result.artifact_sha256 == {}
    assert missing.worker_result.artifact_paths == []
    assert missing.provenance_badge is ProvenanceBadge.UNAVAILABLE

    def _malformed(argv: Sequence[str]) -> RunnerResponse:
        lines = [f"{'z' * 64}  {path}" for path in _inner_argv(argv)[1:]]
        return (0, "\n".join(lines), "")

    malformed_runner = _ScriptedRunner({"sha256sum": _malformed})
    malformed = SSHDockerWorkerAdapter(_ssh_config(), command_runner=malformed_runner).run(
        req, dry_run=False, verify_artifacts=True
    )
    assert malformed.worker_result is not None
    assert malformed.worker_result.status == "failed"
    assert malformed.provenance_badge is ProvenanceBadge.UNAVAILABLE

    expected = ("/w/outputs/a.cif", "/w/outputs/b.json")
    good = "\n".join(f"{_sha256(p).upper()} *{p}" for p in expected)
    assert parse_sha256sum_output(good, expected) == {p: _sha256(p) for p in expected}
    with pytest.raises(ValueError, match="missing"):
        parse_sha256sum_output(f"{_sha256('a')}  {expected[0]}\n", expected)
    with pytest.raises(ValueError, match="malformed"):
        parse_sha256sum_output("not-a-digest  /w/outputs/a.cif\n", expected)


def test_invalid_relaxation_metrics_mark_run_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    """NaN metrics from the remote OpenMM stage fail the run and keep metrics None."""
    _forbid_live_io(monkeypatch)
    nan_json = '{"delta_rmsd_angstrom": NaN, "delta_potential_energy_kj_mol": 1.0}'
    runner = _ScriptedRunner({"cat": [(0, nan_json, "")]})
    relax = OpenMMRelaxationConfig(enabled=True)
    adapter = SSHDockerWorkerAdapter(_ssh_config(), command_runner=runner)
    req = adapter.build_request(FoldingTool.BOLTZ, _sample_inputs(), relaxation=relax)

    result = adapter.run(req, dry_run=False, relaxation=relax, verify_artifacts=True)
    assert runner.kinds == ["docker", "sha256sum", "cat"]
    assert result.worker_result is not None
    assert result.worker_result.status == "failed"
    assert result.relaxation_metrics is None
    assert result.provenance_badge is ProvenanceBadge.UNAVAILABLE

    plain_runner = _ScriptedRunner()
    plain = SSHDockerWorkerAdapter(_ssh_config(), command_runner=plain_runner)
    plain_req = plain.build_request(FoldingTool.BOLTZ, _sample_inputs())
    plain_res = plain.run(plain_req, dry_run=False, verify_artifacts=True)
    assert "cat" not in plain_runner.kinds
    assert plain_res.relaxation_metrics is None


def test_parse_openmm_relaxation_metrics_valid_and_invalid() -> None:
    """Metrics parser enforces finite non-negative RMSD and finite energy deltas."""
    metrics = parse_openmm_relaxation_metrics(_VALID_METRICS_JSON)
    assert metrics.delta_rmsd_angstrom == pytest.approx(0.84)
    assert metrics.delta_potential_energy_kj_mol == pytest.approx(-1532.5)
    zero = parse_openmm_relaxation_metrics(
        '{"delta_rmsd_angstrom": 0, "delta_potential_energy_kj_mol": 0}'
    )
    assert zero.delta_rmsd_angstrom == 0.0

    invalid_payloads = [
        '{"delta_rmsd_angstrom": -0.1, "delta_potential_energy_kj_mol": -10.0}',
        '{"delta_rmsd_angstrom": NaN, "delta_potential_energy_kj_mol": -10.0}',
        '{"delta_rmsd_angstrom": 0.5, "delta_potential_energy_kj_mol": Infinity}',
        '{"delta_rmsd_angstrom": 0.5, "delta_potential_energy_kj_mol": 1e400}',
        '{"delta_rmsd_angstrom": "0.5", "delta_potential_energy_kj_mol": -10.0}',
        '{"delta_rmsd_angstrom": true, "delta_potential_energy_kj_mol": -10.0}',
        '{"delta_rmsd_angstrom": 0.5}',
        "[0.5, -10.0]",
        "not json",
    ]
    for raw in invalid_payloads:
        with pytest.raises(ValueError):
            parse_openmm_relaxation_metrics(raw)


def test_relaxation_metrics_forbidden_on_dry_run_or_failed_result() -> None:
    """RemoteDispatchResult rejects relaxation metrics or job IDs on dry-run results."""
    adapter = SSHDockerWorkerAdapter(_ssh_config())
    req = adapter.build_request(FoldingTool.BOLTZ, _sample_inputs())
    dry = adapter.run(req)
    metrics = parse_openmm_relaxation_metrics(_VALID_METRICS_JSON)
    payload = dry.model_dump()
    payload["relaxation_metrics"] = metrics.model_dump()
    with pytest.raises(ValidationError, match="relaxation_metrics"):
        RemoteDispatchResult.model_validate(payload)

    payload["relaxation_metrics"] = None
    payload["slurm_job_id"] = "123"
    with pytest.raises(ValidationError, match="slurm_job_id"):
        RemoteDispatchResult.model_validate(payload)


def test_lifecycle_flags_are_validated_and_inert_in_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """dry_run=True stays zero-subprocess and identical to a plain plan with all flags set."""
    _forbid_live_io(monkeypatch)
    hashes, paths = _write_inputs(tmp_path)

    def _spy_runner(argv: Sequence[str], timeout_s: int) -> RunnerResponse:
        msg = "command_runner must not be called in dry_run mode"
        raise AssertionError(msg)

    relax = OpenMMRelaxationConfig(enabled=True)
    ssh = SSHDockerWorkerAdapter(_ssh_config(), command_runner=_spy_runner)
    ssh_req = ssh.build_request(FoldingTool.BOLTZ, hashes, relaxation=relax)
    ssh_plain = ssh.run(ssh_req, relaxation=relax)
    ssh_flagged = ssh.run(ssh_req, relaxation=relax, local_input_paths=paths, verify_artifacts=True)
    assert ssh_flagged == ssh_plain
    assert ssh_flagged.relaxation_metrics is None

    slurm = SlurmWorkerAdapter(_slurm_config(), command_runner=_spy_runner)
    slurm_req = slurm.build_request(FoldingTool.CHAI, hashes, relaxation=relax)
    slurm_plain = slurm.run(slurm_req, relaxation=relax)
    slurm_flagged = slurm.run(
        slurm_req,
        relaxation=relax,
        local_input_paths=paths,
        stage_script=True,
        poll_completion=True,
        poll_interval_s=1.0,
        sleep_fn=lambda _s: None,
        verify_artifacts=True,
    )
    assert slurm_flagged == slurm_plain
    assert slurm_flagged.slurm_job_id is None
    assert slurm_flagged.relaxation_metrics is None

    with pytest.raises(ValueError, match="poll_completion"):
        slurm.run(slurm_req, verify_artifacts=True)
    with pytest.raises(ValueError, match="poll_interval_s"):
        slurm.run(slurm_req, poll_completion=True, poll_interval_s=0.0)
    with pytest.raises(ValueError, match="poll_interval_s"):
        slurm.run(slurm_req, poll_completion=True, poll_interval_s=float("nan"))


def test_audit_fixes_job_id_cluster_suffix_duplicates_and_spec_path_validation() -> None:
    """Federated sbatch output parses, job id 0 is rejected, and bad paths cannot enter specs."""
    assert parse_sbatch_job_id("Submitted batch job 12 on cluster gpu1\n") == "12"
    with pytest.raises(ValueError):
        parse_sbatch_job_id("Submitted batch job 0\n")

    digest = "a" * 64
    with pytest.raises(ValueError, match="duplicate"):
        parse_sha256sum_output(f"{digest}  /w/a\n{digest}  /w/a\n", ["/w/a"])
    with pytest.raises(ValueError, match="unexpected"):
        parse_sha256sum_output(f"{digest}  /w/a\n{digest}  /w/b\n", ["/w/a"])

    adapter = SlurmWorkerAdapter(_slurm_config())
    req = adapter.build_request(FoldingTool.BOLTZ, _sample_inputs())
    spec = adapter.run(req, dry_run=True).spec
    with pytest.raises(ValueError):
        type(spec).model_validate({**spec.model_dump(), "expected_artifacts": ("/w/../etc/x",)})
    with pytest.raises(ValueError):
        type(spec).model_validate({**spec.model_dump(), "remote_work_dir": "-rf"})
