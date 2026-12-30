"""Typed job request and result contracts for isolated CPU and GPU workers."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

NonEmptyStr = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]
Sha256Hex = Annotated[str, Field(pattern=r"^[0-9a-fA-F]{64}$")]
WorkerBackend = Literal["cache", "local_subprocess", "ssh_docker", "slurm"]
WorkerStatus = Literal["ok", "failed", "timeout"]


class WorkerRequest(BaseModel):
    """Immutable job specification dispatched to a cache or isolated compute backend."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool_name: NonEmptyStr
    input_sha256: dict[NonEmptyStr, Sha256Hex]
    min_vram_gb: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] = 0.0
    timeout_s: Annotated[int, Field(gt=0)]
    backend: WorkerBackend


class WorkerResult(BaseModel):
    """Provenance-tracked execution outcome returned by an isolated compute worker."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    artifact_paths: list[NonEmptyStr]
    artifact_sha256: dict[NonEmptyStr, Sha256Hex]
    stdout_log_sha256: Sha256Hex | None = None
    stderr_log_sha256: Sha256Hex | None = None
    wall_time_s: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    gpu_info: str | None = None
    status: WorkerStatus


__all__ = [
    "WorkerBackend",
    "WorkerRequest",
    "WorkerResult",
    "WorkerStatus",
]
