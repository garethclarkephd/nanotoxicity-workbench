"""Strict Pydantic v2 schemas for OECD Adverse Outcome Pathway (AOP) graphs."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from nanotox_workbench.schemas.verification import ProvenanceBadge, VerificationCheck

NonEmptyStr = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]
NodeId = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$")]

_UNMODELED_BADGES: frozenset[ProvenanceBadge] = frozenset(
    {ProvenanceBadge.NOT_MODELED, ProvenanceBadge.UNAVAILABLE}
)


class AOPStage(StrEnum):
    """Canonical stage within an OECD Adverse Outcome Pathway."""

    MIE = "MIE"
    KE = "KE"
    AO = "AO"


class AOPNode(BaseModel):
    """Single MIE, KE, or AO node carrying a mandatory provenance badge."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    node_id: NodeId
    label: NonEmptyStr
    stage: AOPStage
    pathway: NonEmptyStr
    provenance: ProvenanceBadge
    endpoint: str | None = None
    metric_name: str | None = None
    value: float | None = Field(default=None, allow_inf_nan=False)
    unit: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    evidence_summary: str | None = None
    status_note: str | None = None

    @model_validator(mode="after")
    def _validate_unmodeled_fields(self) -> AOPNode:
        if self.provenance in _UNMODELED_BADGES:
            if self.value is not None:
                msg = (
                    f"node {self.node_id!r} has provenance {self.provenance.value!r}: "
                    "value must be None rather than an invented placeholder"
                )
                raise ValueError(msg)
            if self.confidence is not None:
                msg = (
                    f"node {self.node_id!r} has provenance {self.provenance.value!r}: "
                    "confidence must be None"
                )
                raise ValueError(msg)
        return self


class AOPEdge(BaseModel):
    """Directed key-event relationship (KER) carrying a mandatory provenance badge."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: NodeId
    target_id: NodeId
    relationship: NonEmptyStr
    provenance: ProvenanceBadge
    evidence_weight: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    mechanism_note: str | None = None

    @model_validator(mode="after")
    def _validate_edge_invariants(self) -> AOPEdge:
        if self.source_id == self.target_id:
            msg = f"edge self-loop is not allowed for node {self.source_id!r}"
            raise ValueError(msg)
        if self.provenance in _UNMODELED_BADGES and self.evidence_weight is not None:
            msg = (
                f"edge {self.source_id!r}->{self.target_id!r} has provenance "
                f"{self.provenance.value!r}: evidence_weight must be None"
            )
            raise ValueError(msg)
        return self


class AOPGraph(BaseModel):
    """Complete OECD AOP graph with structural validation and OOD refusal metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: NonEmptyStr
    nodes: tuple[AOPNode, ...]
    edges: tuple[AOPEdge, ...]
    checks: tuple[VerificationCheck, ...] = ()
    out_of_domain: bool = False
    refused: bool = False
    refusal_reason: str | None = None

    @model_validator(mode="after")
    def _validate_graph_structure(self) -> AOPGraph:
        node_ids: set[str] = set()
        for node in self.nodes:
            if node.node_id in node_ids:
                msg = f"duplicate AOP node_id: {node.node_id!r}"
                raise ValueError(msg)
            node_ids.add(node.node_id)

        edge_pairs: set[tuple[str, str]] = set()
        for edge in self.edges:
            if edge.source_id not in node_ids:
                msg = f"edge source_id {edge.source_id!r} does not match any node"
                raise ValueError(msg)
            if edge.target_id not in node_ids:
                msg = f"edge target_id {edge.target_id!r} does not match any node"
                raise ValueError(msg)
            pair = (edge.source_id, edge.target_id)
            if pair in edge_pairs:
                msg = f"duplicate AOP edge: {edge.source_id!r}->{edge.target_id!r}"
                raise ValueError(msg)
            edge_pairs.add(pair)
        return self


__all__ = [
    "AOPEdge",
    "AOPGraph",
    "AOPNode",
    "AOPStage",
]
