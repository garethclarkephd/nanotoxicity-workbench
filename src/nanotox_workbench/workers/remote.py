"""Typed remote lab-GPU worker adapters for SSH+Docker and Slurm backends.

Builds deterministic ``WorkerRequest`` execution and batch specifications for
Boltz, Chai, and AF2 structure prediction with an optional short implicit-solvent
OpenMM delta-RMSD relaxation stage, guarded by a VRAM ``VerificationCheck``.

Dry-run mode is the default and guarantees zero live SSH, subprocess, or network
calls.
"""

from __future__ import annotations

import hashlib
import json
import math
import posixpath
import re
import shlex
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from nanotox_workbench.schemas.verification import (
    CheckStatus,
    ProvenanceBadge,
    VerificationCheck,
)
from nanotox_workbench.workers.spec import (
    NonEmptyStr,
    Sha256Hex,
    WorkerBackend,
    WorkerRequest,
    WorkerResult,
    WorkerStatus,
)

CommandRunner = Callable[[Sequence[str], int], tuple[int, str, str]]

_SAFE_HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,252}$")
_SAFE_IDENT_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,63}$")
_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_GPU_DEVICE_RE = re.compile(r"^(all|device=[0-9]+(,[0-9]+)*)$")
_SAFE_SLURM_GRES_RE = re.compile(r"^[A-Za-z0-9:._-]+$")
_SAFE_IMAGE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@-]{0,255}$")
_SAFE_POSIX_PATH_RE = re.compile(r"^/[A-Za-z0-9._/-]*$")
_SAFE_FORCE_FIELD_RE = re.compile(r"^[A-Za-z0-9._/-]{1,128}$")
_OPENMM_RELAX_SUFFIX = "+openmm_relax"

SafeHostStr = Annotated[str, StringConstraints(pattern=_SAFE_HOST_RE.pattern)]
SafeIdentStr = Annotated[str, StringConstraints(pattern=_SAFE_IDENT_RE.pattern)]
SafeJobIdStr = Annotated[str, StringConstraints(pattern=_SAFE_JOB_ID_RE.pattern)]
SafeGpuDeviceStr = Annotated[str, StringConstraints(pattern=_SAFE_GPU_DEVICE_RE.pattern)]
SafeSlurmGresStr = Annotated[str, StringConstraints(pattern=_SAFE_SLURM_GRES_RE.pattern)]
SafeImageRef = Annotated[str, StringConstraints(pattern=_SAFE_IMAGE_RE.pattern)]
SafeForceFieldStr = Annotated[str, StringConstraints(pattern=_SAFE_FORCE_FIELD_RE.pattern)]


class FoldingTool(StrEnum):
    """Supported remote GPU structure-prediction backends."""

    BOLTZ = "boltz"
    CHAI = "chai"
    AF2 = "af2"


class ImplicitSolventModel(StrEnum):
    """Supported OpenMM generalized-Born implicit solvent models for short relaxation."""

    OBC2 = "OBC2"
    GBN2 = "GBn2"
    HCT = "HCT"


DEFAULT_FOLDING_MIN_VRAM_GB: dict[FoldingTool, float] = {
    FoldingTool.BOLTZ: 24.0,
    FoldingTool.CHAI: 24.0,
    FoldingTool.AF2: 24.0,
}

DEFAULT_OPENMM_RELAX_MIN_VRAM_GB: float = 8.0

DEFAULT_DOCKER_FOLDING_IMAGES: dict[FoldingTool, str] = {
    FoldingTool.BOLTZ: "ghcr.io/nanotoxicity-workbench/folding-boltz:v1",
    FoldingTool.CHAI: "ghcr.io/nanotoxicity-workbench/folding-chai:v1",
    FoldingTool.AF2: "ghcr.io/nanotoxicity-workbench/folding-af2:v1",
}

DEFAULT_SLURM_FOLDING_IMAGES: dict[FoldingTool, str] = {
    FoldingTool.BOLTZ: "docker://ghcr.io/nanotoxicity-workbench/folding-boltz:v1",
    FoldingTool.CHAI: "docker://ghcr.io/nanotoxicity-workbench/folding-chai:v1",
    FoldingTool.AF2: "docker://ghcr.io/nanotoxicity-workbench/folding-af2:v1",
}

DEFAULT_DOCKER_OPENMM_IMAGE: str = "ghcr.io/nanotoxicity-workbench/openmm-relax:v1"
DEFAULT_SLURM_OPENMM_IMAGE: str = "docker://ghcr.io/nanotoxicity-workbench/openmm-relax:v1"


def _validate_posix_work_root(value: str) -> str:
    """Validate an absolute POSIX remote root directory without path traversal."""
    if not _SAFE_POSIX_PATH_RE.match(value):
        msg = f"remote_work_root must be a clean absolute POSIX path, got {value!r}"
        raise ValueError(msg)
    parts = [part for part in value.split("/") if part]
    if any(part in {".", ".."} for part in parts):
        msg = f"remote_work_root must not contain '.' or '..' segments: {value!r}"
        raise ValueError(msg)
    normalized = posixpath.normpath(value)
    if not normalized.startswith("/"):
        msg = f"remote_work_root must start with '/': {value!r}"
        raise ValueError(msg)
    return normalized


def _validate_safe_filename(name: str) -> str:
    """Ensure input file names are clean relative file names without traversal tokens."""
    if not _SAFE_FILENAME_RE.match(name) or name in {".", ".."} or ".." in name:
        msg = f"unsafe input filename {name!r}: must be a simple relative filename"
        raise ValueError(msg)
    return name


class VRAMGateError(RuntimeError):
    """Raised when live dispatch is blocked by the GPU VRAM verification gate."""

    def __init__(self, check: VerificationCheck) -> None:
        self.check = check
        super().__init__(
            f"VRAM gate blocked dispatch ({check.status.value}): {check.measured_vs_threshold}"
        )


class FoldingRuntimeOptions(BaseModel):
    """Deterministic inference hyperparameters for Boltz, Chai, and AF2 jobs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: Annotated[int, Field(ge=0, le=2**31 - 1)] = 42
    num_recycles: Annotated[int, Field(ge=1, le=20)] = 3
    num_samples: Annotated[int, Field(ge=1, le=25)] = 1
    primary_input: NonEmptyStr | None = None

    @field_validator("primary_input")
    @classmethod
    def _check_primary_input(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_safe_filename(value)


class OpenMMRelaxationConfig(BaseModel):
    """Optional short implicit-solvent OpenMM delta-RMSD relaxation configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = True
    implicit_solvent: ImplicitSolventModel = ImplicitSolventModel.OBC2
    force_field: SafeForceFieldStr = "amber14-all.xml"
    temperature_k: Annotated[float, Field(gt=0.0, le=500.0, allow_inf_nan=False)] = 300.0
    duration_ps: Annotated[float, Field(gt=0.0, le=10000.0, allow_inf_nan=False)] = 100.0
    max_minimize_iterations: Annotated[int, Field(ge=1, le=50000)] = 500
    backbone_restraint_kj_mol_nm2: Annotated[
        float, Field(ge=0.0, le=10000.0, allow_inf_nan=False)
    ] = 100.0
    seed: Annotated[int, Field(ge=0, le=2**31 - 1)] = 42
    compute_delta_rmsd: bool = True
    min_vram_gb: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] = (
        DEFAULT_OPENMM_RELAX_MIN_VRAM_GB
    )


class SSHDockerConfig(BaseModel):
    """Configuration for dispatching GPU containers to a remote lab host via SSH."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    host: SafeHostStr
    user: SafeIdentStr
    port: Annotated[int, Field(ge=1, le=65535)] = 22
    remote_work_root: NonEmptyStr = "/var/tmp/nanotox-workers"
    gpu_device: SafeGpuDeviceStr = "all"
    target_vram_gb: Annotated[float | None, Field(ge=0.0, allow_inf_nan=False)] = None
    gpu_name: NonEmptyStr | None = None
    folding_images: dict[FoldingTool, SafeImageRef] = Field(
        default_factory=lambda: dict(DEFAULT_DOCKER_FOLDING_IMAGES)
    )
    openmm_image: SafeImageRef = DEFAULT_DOCKER_OPENMM_IMAGE
    ssh_connect_timeout_s: Annotated[int, Field(gt=0, le=300)] = 15
    strict_host_key_checking: bool = True
    identity_file: NonEmptyStr | None = None

    @field_validator("remote_work_root")
    @classmethod
    def _check_work_root(cls, value: str) -> str:
        return _validate_posix_work_root(value)

    @field_validator("identity_file")
    @classmethod
    def _check_identity_file(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if any(ch in value for ch in ("\n", "\r", "\x00", ";", "|", "&", "`", "$")):
            msg = "identity_file contains forbidden control or shell characters"
            raise ValueError(msg)
        return value


class SlurmConfig(BaseModel):
    """Configuration for generating and submitting Slurm GPU batch jobs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    host: SafeHostStr | None = None
    user: SafeIdentStr | None = None
    port: Annotated[int, Field(ge=1, le=65535)] = 22
    partition: SafeIdentStr = "gpu"
    account: SafeIdentStr | None = None
    qos: SafeIdentStr | None = None
    gres: SafeSlurmGresStr = "gpu:1"
    cpus_per_task: Annotated[int, Field(ge=1, le=256)] = 8
    mem_gb: Annotated[int, Field(ge=1, le=2048)] = 32
    remote_work_root: NonEmptyStr = "/scratch/nanotox-workers"
    target_vram_gb: Annotated[float | None, Field(ge=0.0, allow_inf_nan=False)] = None
    gpu_name: NonEmptyStr | None = None
    container_runtime: Literal["apptainer", "singularity", "module"] = "apptainer"
    folding_images: dict[FoldingTool, SafeImageRef] = Field(
        default_factory=lambda: dict(DEFAULT_SLURM_FOLDING_IMAGES)
    )
    openmm_image: SafeImageRef = DEFAULT_SLURM_OPENMM_IMAGE
    ssh_connect_timeout_s: Annotated[int, Field(gt=0, le=300)] = 15
    strict_host_key_checking: bool = True

    @field_validator("remote_work_root")
    @classmethod
    def _check_work_root(cls, value: str) -> str:
        return _validate_posix_work_root(value)

    @model_validator(mode="after")
    def _check_ssh_pair(self) -> SlurmConfig:
        if self.host is not None and self.user is None:
            msg = "SlurmConfig.user is required when SlurmConfig.host is specified"
            raise ValueError(msg)
        if self.user is not None and self.host is None:
            msg = "SlurmConfig.host is required when SlurmConfig.user is specified"
            raise ValueError(msg)
        return self


class SSHDockerExecutionSpec(BaseModel):
    """Deterministic SSH+Docker execution plan paired with a WorkerRequest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request: WorkerRequest
    job_id: SafeJobIdStr
    folding_tool: FoldingTool
    relaxation_enabled: bool
    remote_work_dir: NonEmptyStr
    docker_commands: tuple[tuple[str, ...], ...]
    remote_shell_command: NonEmptyStr
    ssh_command: tuple[str, ...]
    expected_artifacts: tuple[NonEmptyStr, ...]
    spec_sha256: Sha256Hex
    vram_check: VerificationCheck
    dry_run: bool


class SlurmBatchSpec(BaseModel):
    """Deterministic Slurm sbatch script and submission plan paired with a WorkerRequest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request: WorkerRequest
    job_id: SafeJobIdStr
    folding_tool: FoldingTool
    relaxation_enabled: bool
    remote_work_dir: NonEmptyStr
    remote_script_path: NonEmptyStr
    sbatch_script: NonEmptyStr
    submit_command: tuple[str, ...]
    expected_artifacts: tuple[NonEmptyStr, ...]
    spec_sha256: Sha256Hex
    vram_check: VerificationCheck
    dry_run: bool


class RemoteDispatchResult(BaseModel):
    """Structured result of planning (dry-run) or dispatching a remote GPU worker."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request: WorkerRequest
    spec: SSHDockerExecutionSpec | SlurmBatchSpec
    vram_check: VerificationCheck
    dry_run: bool
    executed: bool
    provenance_badge: ProvenanceBadge
    worker_result: WorkerResult | None = None
    blocked_reason: NonEmptyStr | None = None


def evaluate_vram_gate(
    required_vram_gb: float,
    available_vram_gb: float | None,
    *,
    tool_name: str = "remote_gpu_worker",
) -> VerificationCheck:
    """Evaluate a deterministic GPU VRAM capacity gate returning a ``VerificationCheck``.

    - ``PASS`` when ``required_vram_gb == 0.0`` or ``available_vram_gb >= required_vram_gb``.
    - ``WARN`` when ``required_vram_gb > 0.0`` and ``available_vram_gb is None`` (unverified).
    - ``FAIL`` when ``available_vram_gb < required_vram_gb``.
    """
    if not math.isfinite(required_vram_gb) or required_vram_gb < 0.0:
        msg = f"required_vram_gb must be finite and >= 0.0, got {required_vram_gb!r}"
        raise ValueError(msg)
    if available_vram_gb is not None and (
        not math.isfinite(available_vram_gb) or available_vram_gb < 0.0
    ):
        msg = f"available_vram_gb must be finite and >= 0.0, got {available_vram_gb!r}"
        raise ValueError(msg)

    clean_tool = tool_name.strip() or "remote_gpu_worker"
    mechanism = (
        "Static GPU VRAM capacity gate comparing target accelerator memory against "
        "WorkerRequest.min_vram_gb"
    )
    trigger_condition = (
        f"available_vram_gb < min_vram_gb ({required_vram_gb:.1f} GB) or unverified "
        f"target GPU VRAM for {clean_tool}"
    )
    rationale = (
        "Structure prediction (Boltz/Chai/AF2) and implicit-solvent OpenMM relaxation fail "
        "with OOM or silently truncate MSA/batch settings when target GPU VRAM falls below "
        "the required threshold, compromising structural fidelity and delta-RMSD estimates."
    )

    if required_vram_gb == 0.0:
        avail_text = (
            f"{available_vram_gb:.1f} GB" if available_vram_gb is not None else "not_required"
        )
        return VerificationCheck(
            check_name="gpu_vram_gate",
            status=CheckStatus.PASS,
            mechanism=mechanism,
            trigger_condition=trigger_condition,
            scientific_rationale=rationale,
            measured_vs_threshold=(
                f"available_vram_gb = {avail_text} (required min_vram_gb = 0.0 GB)"
            ),
        )

    if available_vram_gb is None:
        return VerificationCheck(
            check_name="gpu_vram_gate",
            status=CheckStatus.WARN,
            mechanism=mechanism,
            trigger_condition=trigger_condition,
            scientific_rationale=rationale,
            measured_vs_threshold=(
                "available_vram_gb = unverified "
                f"(required min_vram_gb >= {required_vram_gb:.1f} GB)"
            ),
        )

    status = CheckStatus.PASS if available_vram_gb >= required_vram_gb else CheckStatus.FAIL
    return VerificationCheck(
        check_name="gpu_vram_gate",
        status=status,
        mechanism=mechanism,
        trigger_condition=trigger_condition,
        scientific_rationale=rationale,
        measured_vs_threshold=(
            f"available_vram_gb = {available_vram_gb:.1f} GB "
            f"(required min_vram_gb >= {required_vram_gb:.1f} GB)"
        ),
    )


def parse_folding_tool_name(tool_name: str) -> tuple[FoldingTool, bool]:
    """Parse ``WorkerRequest.tool_name`` into ``(FoldingTool, includes_openmm_relax)``."""
    normalized = tool_name.strip()
    includes_relax = False
    if normalized.endswith(_OPENMM_RELAX_SUFFIX):
        includes_relax = True
        normalized = normalized[: -len(_OPENMM_RELAX_SUFFIX)]
    try:
        tool = FoldingTool(normalized)
    except ValueError as exc:
        valid = ", ".join(member.value for member in FoldingTool)
        msg = (
            f"unsupported folding tool_name {tool_name!r}; expected one of {{{valid}}} "
            f"optionally suffixed with {_OPENMM_RELAX_SUFFIX!r}"
        )
        raise ValueError(msg) from exc
    return tool, includes_relax


def format_slurm_time(timeout_s: int) -> str:
    """Format a positive timeout in seconds as a deterministic Slurm ``--time`` value."""
    if timeout_s <= 0:
        msg = f"timeout_s must be > 0, got {timeout_s!r}"
        raise ValueError(msg)
    days, rem = divmod(timeout_s, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, seconds = divmod(rem, 60)
    if days > 0:
        return f"{days}-{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _canonical_input_hashes(input_sha256: Mapping[str, str]) -> dict[str, str]:
    """Validate and deterministically sort input filename -> SHA-256 mappings."""
    if not input_sha256:
        msg = "input_sha256 must contain at least one input file hash"
        raise ValueError(msg)
    sorted_items: dict[str, str] = {}
    for filename in sorted(input_sha256):
        safe_name = _validate_safe_filename(filename)
        sorted_items[safe_name] = input_sha256[filename].lower()
    return sorted_items


def _resolve_relaxation(
    request: WorkerRequest,
    relaxation: OpenMMRelaxationConfig | None,
) -> tuple[FoldingTool, OpenMMRelaxationConfig | None]:
    """Resolve folding tool and effective OpenMM relaxation config from request + overrides."""
    folding_tool, name_requests_relax = parse_folding_tool_name(request.tool_name)
    if relaxation is None:
        if name_requests_relax:
            return folding_tool, OpenMMRelaxationConfig(enabled=True)
        return folding_tool, None
    if name_requests_relax and not relaxation.enabled:
        msg = (
            f"WorkerRequest.tool_name {request.tool_name!r} specifies OpenMM relaxation, "
            "but relaxation.enabled is False"
        )
        raise ValueError(msg)
    return folding_tool, relaxation if relaxation.enabled else None


def _resolve_primary_input(
    sorted_inputs: Mapping[str, str],
    options: FoldingRuntimeOptions,
) -> str:
    """Choose the deterministic primary input filename for the folding stage."""
    if options.primary_input is not None:
        if options.primary_input not in sorted_inputs:
            msg = (
                f"primary_input {options.primary_input!r} is not present in "
                f"WorkerRequest.input_sha256 keys {sorted(sorted_inputs)!r}"
            )
            raise ValueError(msg)
        return options.primary_input
    return next(iter(sorted_inputs))


def _derive_deterministic_job_id(
    request: WorkerRequest,
    options: FoldingRuntimeOptions,
    relaxation: OpenMMRelaxationConfig | None,
) -> str:
    """Derive a stable slug job identifier from canonical request and option fields."""
    payload = {
        "backend": request.backend,
        "tool_name": request.tool_name,
        "input_sha256": {k: request.input_sha256[k].lower() for k in sorted(request.input_sha256)},
        "min_vram_gb": request.min_vram_gb,
        "timeout_s": request.timeout_s,
        "folding_options": options.model_dump(mode="json"),
        "relaxation": relaxation.model_dump(mode="json") if relaxation is not None else None,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return f"nanotox-{digest[:12]}"


def _build_folding_stage_command(
    folding_tool: FoldingTool,
    primary_input_path: str,
    output_dir: str,
    options: FoldingRuntimeOptions,
) -> tuple[tuple[str, ...], str, tuple[str, ...]]:
    """Build deterministic argv, primary predicted structure path, and artifact paths."""
    if folding_tool is FoldingTool.BOLTZ:
        predicted = posixpath.join(output_dir, "boltz_predicted.cif")
        confidence = posixpath.join(output_dir, "boltz_confidence.json")
        cmd = (
            "boltz",
            "predict",
            primary_input_path,
            "--out_dir",
            output_dir,
            "--recycling_steps",
            str(options.num_recycles),
            "--diffusion_samples",
            str(options.num_samples),
            "--seed",
            str(options.seed),
            "--output_format",
            "mmcif",
        )
        return cmd, predicted, (predicted, confidence)

    if folding_tool is FoldingTool.CHAI:
        predicted = posixpath.join(output_dir, "chai_predicted.cif")
        scores = posixpath.join(output_dir, "chai_scores.json")
        cmd = (
            "chai-lab",
            "fold",
            "--fasta",
            primary_input_path,
            "--output-dir",
            output_dir,
            "--num-trunk-recycles",
            str(options.num_recycles),
            "--num-diffn-samples",
            str(options.num_samples),
            "--seed",
            str(options.seed),
        )
        return cmd, predicted, (predicted, scores)

    predicted = posixpath.join(output_dir, "af2_predicted.pdb")
    scores = posixpath.join(output_dir, "af2_scores.json")
    cmd = (
        "colabfold_batch",
        primary_input_path,
        output_dir,
        "--num-recycle",
        str(options.num_recycles),
        "--num-models",
        str(options.num_samples),
        "--random-seed",
        str(options.seed),
        "--model-type",
        "alphafold2_ptm",
    )
    return cmd, predicted, (predicted, scores)


def _build_openmm_relax_command(
    predicted_structure_path: str,
    output_dir: str,
    relaxation: OpenMMRelaxationConfig,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Build deterministic argv and artifact paths for implicit-solvent OpenMM delta-RMSD."""
    relaxed_path = posixpath.join(output_dir, "relaxed_structure.pdb")
    metrics_path = posixpath.join(output_dir, "openmm_delta_rmsd.json")
    cmd: list[str] = [
        "python",
        "-m",
        "nanotox_openmm_relax",
        "--input-structure",
        predicted_structure_path,
        "--output-structure",
        relaxed_path,
        "--metrics-json",
        metrics_path,
        "--force-field",
        relaxation.force_field,
        "--implicit-solvent",
        relaxation.implicit_solvent.value,
        "--temperature-k",
        f"{relaxation.temperature_k:.2f}",
        "--duration-ps",
        f"{relaxation.duration_ps:.2f}",
        "--max-minimize-iterations",
        str(relaxation.max_minimize_iterations),
        "--restraint-k",
        f"{relaxation.backbone_restraint_kj_mol_nm2:.2f}",
        "--seed",
        str(relaxation.seed),
    ]
    if relaxation.compute_delta_rmsd:
        cmd.append("--compute-delta-rmsd")
    return tuple(cmd), (relaxed_path, metrics_path)


def _build_ssh_prefix(
    *,
    host: str,
    user: str,
    port: int,
    connect_timeout_s: int,
    strict_host_key_checking: bool,
    identity_file: str | None = None,
) -> tuple[str, ...]:
    """Build a non-interactive SSH argv prefix using ``BatchMode=yes``."""
    argv: list[str] = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={connect_timeout_s}",
        "-o",
        f"StrictHostKeyChecking={'yes' if strict_host_key_checking else 'accept-new'}",
        "-p",
        str(port),
    ]
    if identity_file is not None:
        argv.extend(["-i", identity_file])
    argv.append(f"{user}@{host}")
    return tuple(argv)


def _default_subprocess_runner(argv: Sequence[str], timeout_s: int) -> tuple[int, str, str]:
    """Execute a live remote command without invoking a local shell."""
    completed = subprocess.run(
        list(argv),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    return completed.returncode, completed.stdout, completed.stderr


def _sha256_text(text: str) -> str:
    """Compute SHA-256 hex digest of UTF-8 encoded log text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _format_gpu_info(
    *,
    gpu_name: str | None,
    target_vram_gb: float | None,
    selector: str,
) -> str:
    """Build a concise provenance label for target GPU hardware."""
    parts: list[str] = []
    if gpu_name is not None:
        parts.append(gpu_name)
    if target_vram_gb is not None:
        parts.append(f"{target_vram_gb:.1f}GB")
    parts.append(selector)
    return " | ".join(parts)


def _build_worker_request(
    *,
    backend: WorkerBackend,
    folding_tool: FoldingTool | str,
    input_sha256: Mapping[str, str],
    timeout_s: int = 3600,
    min_vram_gb: float | None = None,
    relaxation: OpenMMRelaxationConfig | None = None,
) -> WorkerRequest:
    """Construct a validated, deterministic ``WorkerRequest`` from M1 worker contracts."""
    tool = FoldingTool(folding_tool)
    sorted_hashes = _canonical_input_hashes(input_sha256)
    relax_active = relaxation is not None and relaxation.enabled
    tool_name = f"{tool.value}{_OPENMM_RELAX_SUFFIX}" if relax_active else tool.value

    if min_vram_gb is None:
        required_vram = DEFAULT_FOLDING_MIN_VRAM_GB[tool]
        if relax_active and relaxation is not None:
            required_vram = max(required_vram, relaxation.min_vram_gb)
    else:
        required_vram = min_vram_gb

    return WorkerRequest(
        tool_name=tool_name,
        input_sha256=sorted_hashes,
        min_vram_gb=required_vram,
        timeout_s=timeout_s,
        backend=backend,
    )


class SSHDockerWorkerAdapter:
    """Typed adapter for dispatching GPU Docker containers over SSH to a lab server."""

    backend: Literal["ssh_docker"] = "ssh_docker"

    def __init__(
        self,
        config: SSHDockerConfig,
        *,
        command_runner: CommandRunner | None = None,
    ) -> None:
        self.config = config
        self._command_runner = command_runner

    def build_request(
        self,
        folding_tool: FoldingTool | str,
        input_sha256: Mapping[str, str],
        *,
        timeout_s: int = 3600,
        min_vram_gb: float | None = None,
        relaxation: OpenMMRelaxationConfig | None = None,
    ) -> WorkerRequest:
        """Build a canonical M1 ``WorkerRequest`` targeting the ``ssh_docker`` backend."""
        return _build_worker_request(
            backend=self.backend,
            folding_tool=folding_tool,
            input_sha256=input_sha256,
            timeout_s=timeout_s,
            min_vram_gb=min_vram_gb,
            relaxation=relaxation,
        )

    def check_vram(
        self,
        request: WorkerRequest,
        *,
        available_vram_gb: float | None = None,
    ) -> VerificationCheck:
        """Evaluate the GPU VRAM gate for ``request`` against configured or supplied VRAM."""
        effective_vram = (
            self.config.target_vram_gb if available_vram_gb is None else available_vram_gb
        )
        return evaluate_vram_gate(
            required_vram_gb=request.min_vram_gb,
            available_vram_gb=effective_vram,
            tool_name=request.tool_name,
        )

    def build_spec(
        self,
        request: WorkerRequest,
        *,
        job_id: str | None = None,
        folding_options: FoldingRuntimeOptions | None = None,
        relaxation: OpenMMRelaxationConfig | None = None,
        available_vram_gb: float | None = None,
        dry_run: bool = True,
    ) -> SSHDockerExecutionSpec:
        """Build a deterministic SSH+Docker command specification without live SSH I/O."""
        if request.backend != self.backend:
            msg = (
                f"SSHDockerWorkerAdapter requires WorkerRequest.backend == 'ssh_docker', "
                f"got {request.backend!r}"
            )
            raise ValueError(msg)

        sorted_inputs = _canonical_input_hashes(request.input_sha256)
        options = folding_options or FoldingRuntimeOptions()
        folding_tool, effective_relax = _resolve_relaxation(request, relaxation)
        primary_input = _resolve_primary_input(sorted_inputs, options)

        resolved_job_id = (
            job_id
            if job_id is not None
            else _derive_deterministic_job_id(request, options, effective_relax)
        )
        if not _SAFE_JOB_ID_RE.match(resolved_job_id):
            msg = f"invalid job_id {resolved_job_id!r}"
            raise ValueError(msg)

        remote_work_dir = posixpath.join(self.config.remote_work_root, resolved_job_id)
        remote_input_dir = posixpath.join(remote_work_dir, "inputs")
        remote_output_dir = posixpath.join(remote_work_dir, "outputs")

        container_work_dir = "/work"
        container_input_path = posixpath.join(container_work_dir, "inputs", primary_input)
        container_output_dir = posixpath.join(container_work_dir, "outputs")

        folding_cmd, container_predicted, container_fold_artifacts = _build_folding_stage_command(
            folding_tool=folding_tool,
            primary_input_path=container_input_path,
            output_dir=container_output_dir,
            options=options,
        )

        folding_image = self.config.folding_images[folding_tool]
        docker_commands: list[tuple[str, ...]] = [
            (
                "docker",
                "run",
                "--rm",
                "--gpus",
                self.config.gpu_device,
                "-v",
                f"{remote_work_dir}:{container_work_dir}",
                "-w",
                container_work_dir,
                folding_image,
                *folding_cmd,
            )
        ]

        artifact_rel_names = [
            posixpath.relpath(path, container_output_dir) for path in container_fold_artifacts
        ]

        if effective_relax is not None:
            relax_cmd, container_relax_artifacts = _build_openmm_relax_command(
                predicted_structure_path=container_predicted,
                output_dir=container_output_dir,
                relaxation=effective_relax,
            )
            docker_commands.append(
                (
                    "docker",
                    "run",
                    "--rm",
                    "--gpus",
                    self.config.gpu_device,
                    "-v",
                    f"{remote_work_dir}:{container_work_dir}",
                    "-w",
                    container_work_dir,
                    self.config.openmm_image,
                    *relax_cmd,
                )
            )
            artifact_rel_names.extend(
                posixpath.relpath(path, container_output_dir) for path in container_relax_artifacts
            )

        expected_artifacts = tuple(
            posixpath.join(remote_output_dir, rel_name) for rel_name in artifact_rel_names
        )

        shell_steps = [
            "set -euo pipefail",
            f"mkdir -p {shlex.quote(remote_input_dir)} {shlex.quote(remote_output_dir)}",
            *(shlex.join(cmd) for cmd in docker_commands),
        ]
        remote_shell_command = " && ".join(shell_steps)

        ssh_prefix = _build_ssh_prefix(
            host=self.config.host,
            user=self.config.user,
            port=self.config.port,
            connect_timeout_s=self.config.ssh_connect_timeout_s,
            strict_host_key_checking=self.config.strict_host_key_checking,
            identity_file=self.config.identity_file,
        )
        ssh_command = (*ssh_prefix, "--", remote_shell_command)

        vram_check = self.check_vram(request, available_vram_gb=available_vram_gb)

        canonical_payload = {
            "backend": self.backend,
            "job_id": resolved_job_id,
            "ssh_command": list(ssh_command),
            "expected_artifacts": list(expected_artifacts),
            "input_sha256": sorted_inputs,
        }
        spec_sha256 = hashlib.sha256(
            json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        return SSHDockerExecutionSpec(
            request=request,
            job_id=resolved_job_id,
            folding_tool=folding_tool,
            relaxation_enabled=effective_relax is not None,
            remote_work_dir=remote_work_dir,
            docker_commands=tuple(docker_commands),
            remote_shell_command=remote_shell_command,
            ssh_command=ssh_command,
            expected_artifacts=expected_artifacts,
            spec_sha256=spec_sha256,
            vram_check=vram_check,
            dry_run=dry_run,
        )

    def run(
        self,
        request: WorkerRequest,
        *,
        dry_run: bool = True,
        job_id: str | None = None,
        folding_options: FoldingRuntimeOptions | None = None,
        relaxation: OpenMMRelaxationConfig | None = None,
        available_vram_gb: float | None = None,
        require_verified_vram: bool = True,
    ) -> RemoteDispatchResult:
        """Plan (when ``dry_run=True``) or execute the SSH+Docker worker job.

        In dry-run mode, makes ZERO live SSH or subprocess calls. In live mode,
        enforces the VRAM gate before executing ``ssh_command``.
        """
        spec = self.build_spec(
            request,
            job_id=job_id,
            folding_options=folding_options,
            relaxation=relaxation,
            available_vram_gb=available_vram_gb,
            dry_run=dry_run,
        )
        vram_check = spec.vram_check

        blocked_reason: str | None = None
        if vram_check.status is CheckStatus.FAIL:
            blocked_reason = f"VRAM gate failed: {vram_check.measured_vs_threshold}"
        elif require_verified_vram and vram_check.status is CheckStatus.WARN:
            blocked_reason = f"VRAM gate unverified: {vram_check.measured_vs_threshold}"

        if dry_run:
            return RemoteDispatchResult(
                request=request,
                spec=spec,
                vram_check=vram_check,
                dry_run=True,
                executed=False,
                provenance_badge=ProvenanceBadge.UNAVAILABLE,
                worker_result=None,
                blocked_reason=blocked_reason,
            )

        if blocked_reason is not None:
            raise VRAMGateError(vram_check)

        runner = self._command_runner or _default_subprocess_runner
        effective_vram = (
            self.config.target_vram_gb if available_vram_gb is None else available_vram_gb
        )
        gpu_info = _format_gpu_info(
            gpu_name=self.config.gpu_name,
            target_vram_gb=effective_vram,
            selector=f"docker:--gpus={self.config.gpu_device}",
        )

        started = time.monotonic()
        status: WorkerStatus
        stdout_text = ""
        stderr_text = ""
        try:
            returncode, stdout_text, stderr_text = runner(spec.ssh_command, request.timeout_s)
            status = "ok" if returncode == 0 else "failed"
        except subprocess.TimeoutExpired as exc:
            stdout_text = exc.stdout if isinstance(exc.stdout, str) else ""
            stderr_text = exc.stderr if isinstance(exc.stderr, str) else ""
            status = "timeout"
        elapsed_s = max(0.0, time.monotonic() - started)

        worker_result = WorkerResult(
            artifact_paths=list(spec.expected_artifacts) if status == "ok" else [],
            artifact_sha256={},
            stdout_log_sha256=_sha256_text(stdout_text),
            stderr_log_sha256=_sha256_text(stderr_text),
            wall_time_s=elapsed_s,
            gpu_info=gpu_info,
            status=status,
        )
        # Only assign MECHANISTIC_MODEL once output artifacts carry verified SHA-256 digests.
        badge = (
            ProvenanceBadge.MECHANISTIC_MODEL
            if status == "ok" and worker_result.artifact_sha256
            else ProvenanceBadge.UNAVAILABLE
        )
        return RemoteDispatchResult(
            request=request,
            spec=spec,
            vram_check=vram_check,
            dry_run=False,
            executed=True,
            provenance_badge=badge,
            worker_result=worker_result,
            blocked_reason=None,
        )


class SlurmWorkerAdapter:
    """Typed adapter for generating and submitting deterministic Slurm GPU batch specs."""

    backend: Literal["slurm"] = "slurm"

    def __init__(
        self,
        config: SlurmConfig,
        *,
        command_runner: CommandRunner | None = None,
    ) -> None:
        self.config = config
        self._command_runner = command_runner

    def build_request(
        self,
        folding_tool: FoldingTool | str,
        input_sha256: Mapping[str, str],
        *,
        timeout_s: int = 3600,
        min_vram_gb: float | None = None,
        relaxation: OpenMMRelaxationConfig | None = None,
    ) -> WorkerRequest:
        """Build a canonical M1 ``WorkerRequest`` targeting the ``slurm`` backend."""
        return _build_worker_request(
            backend=self.backend,
            folding_tool=folding_tool,
            input_sha256=input_sha256,
            timeout_s=timeout_s,
            min_vram_gb=min_vram_gb,
            relaxation=relaxation,
        )

    def check_vram(
        self,
        request: WorkerRequest,
        *,
        available_vram_gb: float | None = None,
    ) -> VerificationCheck:
        """Evaluate the GPU VRAM gate for ``request`` against configured or supplied VRAM."""
        effective_vram = (
            self.config.target_vram_gb if available_vram_gb is None else available_vram_gb
        )
        return evaluate_vram_gate(
            required_vram_gb=request.min_vram_gb,
            available_vram_gb=effective_vram,
            tool_name=request.tool_name,
        )

    def _wrap_container_command(
        self,
        image: str,
        inner_cmd: tuple[str, ...],
        remote_work_dir: str,
    ) -> tuple[str, ...]:
        """Wrap an inner command with Apptainer, Singularity, or direct module invocation."""
        if self.config.container_runtime == "module":
            return inner_cmd
        return (
            self.config.container_runtime,
            "exec",
            "--nv",
            "--bind",
            f"{remote_work_dir}:/work",
            image,
            *inner_cmd,
        )

    def build_spec(
        self,
        request: WorkerRequest,
        *,
        job_id: str | None = None,
        folding_options: FoldingRuntimeOptions | None = None,
        relaxation: OpenMMRelaxationConfig | None = None,
        available_vram_gb: float | None = None,
        dry_run: bool = True,
    ) -> SlurmBatchSpec:
        """Build a deterministic Slurm ``sbatch`` script and submission command."""
        if request.backend != self.backend:
            msg = (
                f"SlurmWorkerAdapter requires WorkerRequest.backend == 'slurm', "
                f"got {request.backend!r}"
            )
            raise ValueError(msg)

        sorted_inputs = _canonical_input_hashes(request.input_sha256)
        options = folding_options or FoldingRuntimeOptions()
        folding_tool, effective_relax = _resolve_relaxation(request, relaxation)
        primary_input = _resolve_primary_input(sorted_inputs, options)

        resolved_job_id = (
            job_id
            if job_id is not None
            else _derive_deterministic_job_id(request, options, effective_relax)
        )
        if not _SAFE_JOB_ID_RE.match(resolved_job_id):
            msg = f"invalid job_id {resolved_job_id!r}"
            raise ValueError(msg)

        remote_work_dir = posixpath.join(self.config.remote_work_root, resolved_job_id)
        remote_input_dir = posixpath.join(remote_work_dir, "inputs")
        remote_output_dir = posixpath.join(remote_work_dir, "outputs")
        remote_script_path = posixpath.join(remote_work_dir, f"{resolved_job_id}.sbatch")

        if self.config.container_runtime == "module":
            exec_input_path = posixpath.join(remote_input_dir, primary_input)
            exec_output_dir = remote_output_dir
        else:
            exec_input_path = posixpath.join("/work/inputs", primary_input)
            exec_output_dir = "/work/outputs"

        folding_cmd, exec_predicted, exec_fold_artifacts = _build_folding_stage_command(
            folding_tool=folding_tool,
            primary_input_path=exec_input_path,
            output_dir=exec_output_dir,
            options=options,
        )
        wrapped_folding = self._wrap_container_command(
            image=self.config.folding_images[folding_tool],
            inner_cmd=folding_cmd,
            remote_work_dir=remote_work_dir,
        )

        artifact_rel_names = [
            posixpath.relpath(path, exec_output_dir) for path in exec_fold_artifacts
        ]
        stage_commands: list[tuple[str, ...]] = [wrapped_folding]

        if effective_relax is not None:
            relax_cmd, exec_relax_artifacts = _build_openmm_relax_command(
                predicted_structure_path=exec_predicted,
                output_dir=exec_output_dir,
                relaxation=effective_relax,
            )
            stage_commands.append(
                self._wrap_container_command(
                    image=self.config.openmm_image,
                    inner_cmd=relax_cmd,
                    remote_work_dir=remote_work_dir,
                )
            )
            artifact_rel_names.extend(
                posixpath.relpath(path, exec_output_dir) for path in exec_relax_artifacts
            )

        expected_artifacts = tuple(
            posixpath.join(remote_output_dir, rel_name) for rel_name in artifact_rel_names
        )

        sbatch_lines = [
            "#!/usr/bin/env bash",
            f"#SBATCH --job-name={resolved_job_id}",
            f"#SBATCH --partition={self.config.partition}",
            f"#SBATCH --gres={self.config.gres}",
            f"#SBATCH --cpus-per-task={self.config.cpus_per_task}",
            f"#SBATCH --mem={self.config.mem_gb}G",
            f"#SBATCH --time={format_slurm_time(request.timeout_s)}",
            f"#SBATCH --output={posixpath.join(remote_work_dir, 'slurm-%j.out')}",
            f"#SBATCH --error={posixpath.join(remote_work_dir, 'slurm-%j.err')}",
        ]
        if self.config.account is not None:
            sbatch_lines.append(f"#SBATCH --account={self.config.account}")
        if self.config.qos is not None:
            sbatch_lines.append(f"#SBATCH --qos={self.config.qos}")

        sbatch_lines.extend(
            [
                "",
                f"# tool_name: {request.tool_name}",
                f"# min_vram_gb: {request.min_vram_gb:.1f}",
                *(f"# input_sha256[{name}]: {digest}" for name, digest in sorted_inputs.items()),
                "",
                "set -euo pipefail",
                f"mkdir -p {shlex.quote(remote_input_dir)} {shlex.quote(remote_output_dir)}",
                *(shlex.join(cmd) for cmd in stage_commands),
                "",
            ]
        )
        sbatch_script = "\n".join(sbatch_lines)

        if self.config.host is not None and self.config.user is not None:
            ssh_prefix = _build_ssh_prefix(
                host=self.config.host,
                user=self.config.user,
                port=self.config.port,
                connect_timeout_s=self.config.ssh_connect_timeout_s,
                strict_host_key_checking=self.config.strict_host_key_checking,
            )
            submit_command = (*ssh_prefix, "--", f"sbatch {shlex.quote(remote_script_path)}")
        else:
            submit_command = ("sbatch", remote_script_path)

        vram_check = self.check_vram(request, available_vram_gb=available_vram_gb)

        canonical_payload = {
            "backend": self.backend,
            "job_id": resolved_job_id,
            "sbatch_script": sbatch_script,
            "submit_command": list(submit_command),
            "expected_artifacts": list(expected_artifacts),
        }
        spec_sha256 = hashlib.sha256(
            json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        return SlurmBatchSpec(
            request=request,
            job_id=resolved_job_id,
            folding_tool=folding_tool,
            relaxation_enabled=effective_relax is not None,
            remote_work_dir=remote_work_dir,
            remote_script_path=remote_script_path,
            sbatch_script=sbatch_script,
            submit_command=submit_command,
            expected_artifacts=expected_artifacts,
            spec_sha256=spec_sha256,
            vram_check=vram_check,
            dry_run=dry_run,
        )

    def run(
        self,
        request: WorkerRequest,
        *,
        dry_run: bool = True,
        job_id: str | None = None,
        folding_options: FoldingRuntimeOptions | None = None,
        relaxation: OpenMMRelaxationConfig | None = None,
        available_vram_gb: float | None = None,
        require_verified_vram: bool = True,
    ) -> RemoteDispatchResult:
        """Plan (when ``dry_run=True``) or submit the Slurm GPU batch job.

        In dry-run mode, makes ZERO live SSH or subprocess calls. In live mode,
        enforces the VRAM gate before executing ``submit_command``.
        """
        spec = self.build_spec(
            request,
            job_id=job_id,
            folding_options=folding_options,
            relaxation=relaxation,
            available_vram_gb=available_vram_gb,
            dry_run=dry_run,
        )
        vram_check = spec.vram_check

        blocked_reason: str | None = None
        if vram_check.status is CheckStatus.FAIL:
            blocked_reason = f"VRAM gate failed: {vram_check.measured_vs_threshold}"
        elif require_verified_vram and vram_check.status is CheckStatus.WARN:
            blocked_reason = f"VRAM gate unverified: {vram_check.measured_vs_threshold}"

        if dry_run:
            return RemoteDispatchResult(
                request=request,
                spec=spec,
                vram_check=vram_check,
                dry_run=True,
                executed=False,
                provenance_badge=ProvenanceBadge.UNAVAILABLE,
                worker_result=None,
                blocked_reason=blocked_reason,
            )

        if blocked_reason is not None:
            raise VRAMGateError(vram_check)

        runner = self._command_runner or _default_subprocess_runner
        effective_vram = (
            self.config.target_vram_gb if available_vram_gb is None else available_vram_gb
        )
        gpu_info = _format_gpu_info(
            gpu_name=self.config.gpu_name,
            target_vram_gb=effective_vram,
            selector=f"slurm:{self.config.partition}/{self.config.gres}",
        )

        started = time.monotonic()
        status: WorkerStatus
        stdout_text = ""
        stderr_text = ""
        try:
            returncode, stdout_text, stderr_text = runner(spec.submit_command, request.timeout_s)
            status = "ok" if returncode == 0 else "failed"
        except subprocess.TimeoutExpired as exc:
            stdout_text = exc.stdout if isinstance(exc.stdout, str) else ""
            stderr_text = exc.stderr if isinstance(exc.stderr, str) else ""
            status = "timeout"
        elapsed_s = max(0.0, time.monotonic() - started)

        worker_result = WorkerResult(
            artifact_paths=list(spec.expected_artifacts) if status == "ok" else [],
            artifact_sha256={},
            stdout_log_sha256=_sha256_text(stdout_text),
            stderr_log_sha256=_sha256_text(stderr_text),
            wall_time_s=elapsed_s,
            gpu_info=gpu_info,
            status=status,
        )
        # Only assign MECHANISTIC_MODEL once output artifacts carry verified SHA-256 digests.
        badge = (
            ProvenanceBadge.MECHANISTIC_MODEL
            if status == "ok" and worker_result.artifact_sha256
            else ProvenanceBadge.UNAVAILABLE
        )
        return RemoteDispatchResult(
            request=request,
            spec=spec,
            vram_check=vram_check,
            dry_run=False,
            executed=True,
            provenance_badge=badge,
            worker_result=worker_result,
            blocked_reason=None,
        )


__all__ = [
    "DEFAULT_DOCKER_FOLDING_IMAGES",
    "DEFAULT_DOCKER_OPENMM_IMAGE",
    "DEFAULT_FOLDING_MIN_VRAM_GB",
    "DEFAULT_OPENMM_RELAX_MIN_VRAM_GB",
    "DEFAULT_SLURM_FOLDING_IMAGES",
    "DEFAULT_SLURM_OPENMM_IMAGE",
    "CommandRunner",
    "FoldingRuntimeOptions",
    "FoldingTool",
    "ImplicitSolventModel",
    "OpenMMRelaxationConfig",
    "RemoteDispatchResult",
    "SSHDockerConfig",
    "SSHDockerExecutionSpec",
    "SSHDockerWorkerAdapter",
    "SlurmBatchSpec",
    "SlurmConfig",
    "SlurmWorkerAdapter",
    "VRAMGateError",
    "evaluate_vram_gate",
    "format_slurm_time",
    "parse_folding_tool_name",
]
