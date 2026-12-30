"""Strict Pydantic v2 schemas for OECD Adverse Outcome Pathway (AOP) graphs."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from nanotox_workbench.schemas.verification import ProvenanceBadge, VerificationCheck

NonEmptyStr = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]
NodeId = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$")]
AOPWikiRefId = Annotated[str, Field(pattern=r"^(?:AOP|Event):[1-9]\d*$")]

_UNMODELED_BADGES: frozenset[ProvenanceBadge] = frozenset(
    {
        ProvenanceBadge.NOT_MODELED,
        ProvenanceBadge.UNAVAILABLE,
        ProvenanceBadge.OUT_OF_DOMAIN,
    }
)

# Identifiers that would terminate or hijack Mermaid syntax when used as ids.
_MERMAID_RESERVED: frozenset[str] = frozenset(
    {
        "end",
        "graph",
        "subgraph",
        "flowchart",
        "class",
        "classdef",
        "style",
        "click",
        "linkstyle",
        "default",
        "direction",
    }
)


def _find_cycle(node_ids: set[str], edge_pairs: set[tuple[str, str]]) -> list[str] | None:
    """Return one directed cycle as a node-id path, or ``None`` if the graph is a DAG."""
    adjacency: dict[str, list[str]] = {n: [] for n in sorted(node_ids)}
    for src, dst in sorted(edge_pairs):
        adjacency[src].append(dst)
    state: dict[str, int] = {}  # 1 = on stack, 2 = done
    stack: list[str] = []

    def visit(node: str) -> list[str] | None:
        state[node] = 1
        stack.append(node)
        for nxt in adjacency[node]:
            if state.get(nxt) == 1:
                return [*stack[stack.index(nxt) :], nxt]
            if nxt not in state:
                found = visit(nxt)
                if found is not None:
                    return found
        stack.pop()
        state[node] = 2
        return None

    for start in adjacency:
        if start not in state:
            found = visit(start)
            if found is not None:
                return found
    return None


class AOPStage(StrEnum):
    """Canonical stage within an OECD Adverse Outcome Pathway."""

    MIE = "MIE"
    KE = "KE"
    AO = "AO"


class AOPWikiMappingType(StrEnum):
    """Granularity of a verified mapping to an AOP-Wiki entry."""

    EXACT = "exact"
    PARTIAL = "partial"


class AOPWikiRef(BaseModel):
    """Verified factual metadata reference to an AOP-Wiki AOP or Key Event."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ref_id: AOPWikiRefId
    title: NonEmptyStr
    url: NonEmptyStr
    oecd_status: str | None = None
    license: str | None = None
    mapping_type: AOPWikiMappingType
    verified_on: NonEmptyStr

    @model_validator(mode="after")
    def _validate_aop_wiki_ref(self) -> AOPWikiRef:
        if self.license is not None and "all rights reserved" in self.license.strip().lower():
            msg = (
                f"AOP-Wiki entry {self.ref_id!r} carries an excluded 'All Rights Reserved' licence"
            )
            raise ValueError(msg)
        expected_prefix = (
            "https://aopwiki.org/aops/"
            if self.ref_id.startswith("AOP:")
            else "https://aopwiki.org/events/"
        )
        numeric_id = self.ref_id.split(":", 1)[1]
        expected_url = f"{expected_prefix}{numeric_id}"
        if self.url != expected_url:
            msg = f"URL {self.url!r} for {self.ref_id!r} must equal {expected_url!r}"
            raise ValueError(msg)
        return self


class AOPNode(BaseModel):
    """Single MIE, KE, or AO node carrying a mandatory provenance badge."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    node_id: NodeId
    label: NonEmptyStr
    stage: AOPStage
    pathway: NodeId
    provenance: ProvenanceBadge
    endpoint: str | None = None
    metric_name: str | None = None
    value: float | None = Field(default=None, allow_inf_nan=False)
    unit: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    evidence_summary: str | None = None
    status_note: str | None = None
    aop_wiki_refs: tuple[AOPWikiRef, ...] = ()

    @model_validator(mode="after")
    def _validate_unmodeled_fields(self) -> AOPNode:
        for ident in (self.node_id, self.pathway):
            if ident in _MERMAID_RESERVED:
                msg = f"identifier {ident!r} is a reserved Mermaid keyword"
                raise ValueError(msg)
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
    pathway_refs: dict[str, tuple[AOPWikiRef, ...]] = Field(default_factory=dict)
    aop_wiki_verified_on: str | None = None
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

        cycle = _find_cycle(node_ids, edge_pairs)
        if cycle is not None:
            msg = f"AOP graph contains a cycle: {'->'.join(cycle)}"
            raise ValueError(msg)

        if self.refused != self.out_of_domain:
            msg = "refused and out_of_domain must agree"
            raise ValueError(msg)
        if self.refused and not (self.refusal_reason and self.refusal_reason.strip()):
            msg = "a refused graph requires a non-empty refusal_reason"
            raise ValueError(msg)
        return self


__all__ = [
    "AOPEdge",
    "AOPGraph",
    "AOPNode",
    "AOPStage",
    "AOPWikiMappingType",
    "AOPWikiRef",
]
