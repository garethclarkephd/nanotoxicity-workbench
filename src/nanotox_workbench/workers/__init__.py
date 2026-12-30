"""Isolated compute worker job contracts and remote GPU worker adapters."""

from nanotox_workbench.workers.remote import (
    FoldingRuntimeOptions,
    FoldingTool,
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
)
from nanotox_workbench.workers.spec import WorkerRequest, WorkerResult

__all__ = [
    "FoldingRuntimeOptions",
    "FoldingTool",
    "OpenMMRelaxationConfig",
    "RemoteDispatchResult",
    "SSHDockerConfig",
    "SSHDockerExecutionSpec",
    "SSHDockerWorkerAdapter",
    "SlurmBatchSpec",
    "SlurmConfig",
    "SlurmWorkerAdapter",
    "VRAMGateError",
    "WorkerRequest",
    "WorkerResult",
    "evaluate_vram_gate",
]
