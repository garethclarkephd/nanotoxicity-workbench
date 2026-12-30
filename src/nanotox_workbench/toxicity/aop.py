"""OECD Adverse Outcome Pathway (AOP) graph builder and provenance-badged renderers."""

from __future__ import annotations

import functools
import importlib.resources
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import yaml

from nanotox_workbench.schemas.aop import (
    AOPEdge,
    AOPGraph,
    AOPNode,
    AOPStage,
    AOPWikiMappingType,
    AOPWikiRef,
)
from nanotox_workbench.schemas.verification import (
    CheckStatus,
    ProvenanceBadge,
    VerificationCheck,
)
from nanotox_workbench.toxicity.scorecard import (
    EndpointAssessment,
    EndpointScorecard,
    RiskLevel,
    ScorecardMetric,
)

if TYPE_CHECKING:
    from nanotox_workbench.mva import ApplicabilityDomainResult

_PROVENANCE_STRENGTH: dict[ProvenanceBadge, int] = {
    ProvenanceBadge.OUT_OF_DOMAIN: 0,
    ProvenanceBadge.UNAVAILABLE: 1,
    ProvenanceBadge.NOT_MODELED: 2,
    ProvenanceBadge.CALIBRATED_ML: 3,
    ProvenanceBadge.MECHANISTIC_MODEL: 4,
    ProvenanceBadge.MEASURED: 5,
}

_UNMODELED_BADGES: frozenset[ProvenanceBadge] = frozenset(
    {ProvenanceBadge.NOT_MODELED, ProvenanceBadge.UNAVAILABLE}
)

_PATHWAY_TITLES: dict[str, str] = {
    "fenton_ros_cytotoxicity": "Fenton/ROS -> Lipid Peroxidation -> Cytotoxicity",
    "lysosomal_inflammation": "Lysosomal Overload -> Inflammation",
    "corona_immunotoxicity": "Corona Unfolding -> Complement / Immunotoxicity",
    "colloidal_aggregation": "Colloidal Aggregation",
    "hyperthermia_safety": "Hyperthermia SAR/CEM43 (not_modeled)",
}


@dataclass(frozen=True)
class AOPWikiCatalog:
    """Validated, immutable lookup of verified AOP-Wiki pathway and event references."""

    verified_on: str
    citation_format: str
    pathway_mapping_types: Mapping[str, AOPWikiMappingType | None]
    pathway_refs: Mapping[str, tuple[AOPWikiRef, ...]]
    node_refs: Mapping[str, tuple[AOPWikiRef, ...]]


def _default_aop_wiki_refs_path() -> Path:
    repo_candidate = (
        Path(__file__).resolve().parents[3] / "data" / "manifests" / "aop_wiki_refs.yaml"
    )
    if repo_candidate.is_file():
        return repo_candidate
    cwd_candidate = Path("data/manifests/aop_wiki_refs.yaml")
    if cwd_candidate.is_file():
        return cwd_candidate
    bundled_candidate = Path(
        str(importlib.resources.files("nanotox_workbench").joinpath("_data", "aop_wiki_refs.yaml"))
    )
    if bundled_candidate.is_file():
        return bundled_candidate
    return repo_candidate


@functools.lru_cache(maxsize=4)
def _load_aop_wiki_refs_cached(resolved_path: Path) -> AOPWikiCatalog:
    if not resolved_path.is_file():
        msg = f"verified AOP-Wiki reference manifest not found: {resolved_path}"
        raise FileNotFoundError(msg)

    try:
        raw: Any = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        msg = f"invalid YAML in AOP-Wiki reference manifest {resolved_path.name}: {exc}"
        raise ValueError(msg) from exc

    if not isinstance(raw, dict):
        msg = f"AOP-Wiki reference manifest {resolved_path.name} must be a YAML mapping"
        raise TypeError(msg)

    verified_on = raw.get("verified_on")
    if not isinstance(verified_on, str) or not verified_on.strip():
        msg = "AOP-Wiki reference manifest requires a non-empty 'verified_on' date string"
        raise ValueError(msg)
    verified_on = verified_on.strip()

    source = raw.get("source")
    if not isinstance(source, dict):
        msg = "AOP-Wiki reference manifest requires a 'source' mapping"
        raise TypeError(msg)
    citation_format = source.get("citation_format")
    if not isinstance(citation_format, str) or not citation_format.strip():
        msg = "AOP-Wiki reference manifest requires a non-empty 'source.citation_format'"
        raise ValueError(msg)

    policy = raw.get("citation_policy") or {}
    if not isinstance(policy, dict):
        msg = "AOP-Wiki reference manifest 'citation_policy' must be a mapping"
        raise TypeError(msg)
    raw_allowed = policy.get("allowed_licenses")
    if raw_allowed is not None and not isinstance(raw_allowed, list):
        msg = "AOP-Wiki reference manifest 'citation_policy.allowed_licenses' must be a list"
        raise TypeError(msg)
    raw_excluded = policy.get("excluded_licenses")
    if raw_excluded is not None and not isinstance(raw_excluded, list):
        msg = "AOP-Wiki reference manifest 'citation_policy.excluded_licenses' must be a list"
        raise TypeError(msg)
    allowed_licenses = {str(lic).strip() for lic in (raw_allowed or [])}
    excluded_licenses = {str(lic).strip().lower() for lic in (raw_excluded or [])}

    pathways_raw = raw.get("pathways")
    if not isinstance(pathways_raw, dict) or not pathways_raw:
        msg = "AOP-Wiki reference manifest requires a non-empty 'pathways' mapping"
        raise ValueError(msg)

    pathway_mapping_types: dict[str, AOPWikiMappingType | None] = {}
    pathway_refs: dict[str, tuple[AOPWikiRef, ...]] = {}
    node_refs_acc: dict[str, list[AOPWikiRef]] = {}

    for pathway_name, entry in pathways_raw.items():
        if not isinstance(entry, dict):
            msg = f"pathway {pathway_name!r} in AOP-Wiki manifest must be a mapping"
            raise TypeError(msg)
        raw_mapping = entry.get("mapping_type")
        raw_aops = entry.get("aops")
        raw_events = entry.get("events")
        if not isinstance(raw_aops, list) or not isinstance(raw_events, list):
            msg = f"pathway {pathway_name!r} requires list fields 'aops' and 'events'"
            raise TypeError(msg)

        if raw_mapping is None:
            if raw_aops or raw_events:
                msg = f"pathway {pathway_name!r} has mapping_type=null but lists AOP or Event refs"
                raise ValueError(msg)
            pathway_mapping_types[pathway_name] = None
            pathway_refs[pathway_name] = ()
            continue

        mapping_type = AOPWikiMappingType(raw_mapping)
        pathway_mapping_types[pathway_name] = mapping_type

        validated_aops: list[AOPWikiRef] = []
        pathway_licenses: set[str] = set()
        for aop in raw_aops:
            if not isinstance(aop, dict):
                msg = f"AOP entry in pathway {pathway_name!r} must be a mapping"
                raise TypeError(msg)
            aop_id = aop.get("aop_id")
            if isinstance(aop_id, bool) or not isinstance(aop_id, int):
                msg = f"AOP entry in pathway {pathway_name!r} requires integer 'aop_id'"
                raise TypeError(msg)
            lic = aop.get("license")
            if isinstance(lic, str) and lic.strip():
                lic_clean = lic.strip()
                if lic_clean.lower() in excluded_licenses:
                    msg = f"AOP:{aop_id} uses excluded licence {lic!r}"
                    raise ValueError(msg)
                if allowed_licenses and lic_clean not in allowed_licenses:
                    msg = f"AOP:{aop_id} licence {lic!r} is not in allowed_licenses"
                    raise ValueError(msg)
                pathway_licenses.add(lic_clean)
            elif allowed_licenses:
                msg = f"AOP:{aop_id} must declare a licence in allowed_licenses"
                raise ValueError(msg)
            validated_aops.append(
                AOPWikiRef(
                    ref_id=f"AOP:{aop_id}",
                    title=aop.get("title"),
                    url=aop.get("url"),
                    oecd_status=aop.get("oecd_status"),
                    license=lic,
                    mapping_type=mapping_type,
                    verified_on=verified_on,
                )
            )
        pathway_refs[pathway_name] = tuple(validated_aops)

        event_license = next(iter(pathway_licenses)) if len(pathway_licenses) == 1 else None
        for ev in raw_events:
            if not isinstance(ev, dict):
                msg = f"Event entry in pathway {pathway_name!r} must be a mapping"
                raise TypeError(msg)
            event_id = ev.get("event_id")
            if isinstance(event_id, bool) or not isinstance(event_id, int):
                msg = f"Event entry in pathway {pathway_name!r} requires integer 'event_id'"
                raise TypeError(msg)
            node_id = ev.get("maps_to_node_id")
            if not isinstance(node_id, str) or not node_id.strip():
                msg = f"Event:{event_id} in pathway {pathway_name!r} requires 'maps_to_node_id'"
                raise ValueError(msg)
            ev_lic_raw = ev.get("license")
            if ev_lic_raw is not None:
                if isinstance(ev_lic_raw, str) and ev_lic_raw.strip():
                    ev_lic_clean = ev_lic_raw.strip()
                    if ev_lic_clean.lower() in excluded_licenses:
                        msg = f"Event:{event_id} uses excluded licence {ev_lic_raw!r}"
                        raise ValueError(msg)
                    if allowed_licenses and ev_lic_clean not in allowed_licenses:
                        msg = f"Event:{event_id} licence {ev_lic_raw!r} is not in allowed_licenses"
                        raise ValueError(msg)
                    resolved_ev_license: str | None = ev_lic_clean
                else:
                    msg = f"Event:{event_id} licence must be a non-empty string"
                    raise ValueError(msg)
            else:
                resolved_ev_license = event_license
            ev_ref = AOPWikiRef(
                ref_id=f"Event:{event_id}",
                title=ev.get("title"),
                url=ev.get("url"),
                oecd_status=None,
                license=resolved_ev_license,
                mapping_type=mapping_type,
                verified_on=verified_on,
            )
            node_refs_acc.setdefault(node_id.strip(), []).append(ev_ref)

    return AOPWikiCatalog(
        verified_on=verified_on,
        citation_format=citation_format.strip(),
        pathway_mapping_types=MappingProxyType(pathway_mapping_types),
        pathway_refs=MappingProxyType(pathway_refs),
        node_refs=MappingProxyType({k: tuple(v) for k, v in node_refs_acc.items()}),
    )


def load_aop_wiki_refs(manifest_path: str | Path | None = None) -> AOPWikiCatalog:
    """Load and validate verified AOP-Wiki references from ``data/manifests/aop_wiki_refs.yaml``."""
    target = Path(manifest_path) if manifest_path is not None else _default_aop_wiki_refs_path()
    return _load_aop_wiki_refs_cached(target.resolve())


def _is_ad_check(check: VerificationCheck) -> bool:
    name = check.check_name.lower()
    return (
        name == "applicability_domain_hotelling_t2"
        or "applicability_domain" in name
        or "ood" in re.split(r"[^a-z0-9]+", name)
    )


def _metric_numeric_value(metric: ScorecardMetric | None) -> float | None:
    if metric is None or isinstance(metric.value, bool) or metric.value is None:
        return None
    if isinstance(metric.value, int | float):
        fval = float(metric.value)
        if math.isfinite(fval):
            return fval
    return None


def _find_metric(
    scorecard: EndpointScorecard | None,
    endpoint_name: str,
    candidate_names: tuple[str, ...],
) -> ScorecardMetric | None:
    if scorecard is None:
        return None
    endpoint = scorecard.endpoints.get(endpoint_name)
    if endpoint is None:
        return None
    by_name = {m.name: m for m in endpoint.metrics}
    for name in candidate_names:
        metric = by_name.get(name)
        if metric is not None and metric.provenance not in _UNMODELED_BADGES:
            return metric
    return None


def _endpoint_provenance(
    endpoint: EndpointAssessment | None,
    *,
    fallback: ProvenanceBadge = ProvenanceBadge.NOT_MODELED,
) -> ProvenanceBadge:
    if endpoint is None:
        return fallback
    return endpoint.provenance


def _weaker_provenance(a: ProvenanceBadge, b: ProvenanceBadge) -> ProvenanceBadge:
    if _PROVENANCE_STRENGTH[a] <= _PROVENANCE_STRENGTH[b]:
        return a
    return b


def _node_from_metric(
    *,
    node_id: str,
    label: str,
    stage: AOPStage,
    pathway: str,
    endpoint: str,
    metric: ScorecardMetric | None,
    fallback_provenance: ProvenanceBadge = ProvenanceBadge.NOT_MODELED,
    evidence_summary: str,
    out_of_domain: bool,
    aop_wiki_refs: tuple[AOPWikiRef, ...] = (),
) -> AOPNode:
    if out_of_domain:
        return AOPNode(
            node_id=node_id,
            label=label,
            stage=stage,
            pathway=pathway,
            provenance=ProvenanceBadge.OUT_OF_DOMAIN,
            endpoint=endpoint,
            metric_name=metric.name if metric is not None else None,
            value=None,
            unit=metric.unit if metric is not None else None,
            confidence=None,
            evidence_summary="Refused: input lies outside applicability domain.",
            status_note="out_of_domain_refusal",
            aop_wiki_refs=aop_wiki_refs,
        )

    if metric is not None and metric.provenance not in _UNMODELED_BADGES:
        return AOPNode(
            node_id=node_id,
            label=label,
            stage=stage,
            pathway=pathway,
            provenance=metric.provenance,
            endpoint=endpoint,
            metric_name=metric.name,
            value=_metric_numeric_value(metric),
            unit=metric.unit,
            confidence=None,
            evidence_summary=evidence_summary,
            aop_wiki_refs=aop_wiki_refs,
        )

    if metric is None and fallback_provenance not in _UNMODELED_BADGES:
        # A modelled badge with no value behind it would read as evidence.
        return AOPNode(
            node_id=node_id,
            label=label,
            stage=stage,
            pathway=pathway,
            provenance=ProvenanceBadge.NOT_MODELED,
            endpoint=endpoint,
            metric_name=None,
            value=None,
            unit=None,
            confidence=None,
            evidence_summary=evidence_summary,
            status_note="no_metric_for_node",
            aop_wiki_refs=aop_wiki_refs,
        )

    return AOPNode(
        node_id=node_id,
        label=label,
        stage=stage,
        pathway=pathway,
        provenance=fallback_provenance,
        endpoint=endpoint,
        metric_name=metric.name if metric is not None else None,
        value=None,
        unit=metric.unit if metric is not None else None,
        confidence=None,
        evidence_summary=evidence_summary,
        status_note=("input_not_provided" if fallback_provenance in _UNMODELED_BADGES else None),
        aop_wiki_refs=aop_wiki_refs,
    )


def _edge_between(
    nodes_by_id: dict[str, AOPNode],
    source_id: str,
    target_id: str,
    relationship: str,
    mechanism_note: str,
    *,
    force_not_modeled: bool = False,
    out_of_domain: bool = False,
) -> AOPEdge:
    if force_not_modeled:
        return AOPEdge(
            source_id=source_id,
            target_id=target_id,
            relationship=relationship,
            provenance=ProvenanceBadge.NOT_MODELED,
            evidence_weight=None,
            mechanism_note=mechanism_note,
        )
    if out_of_domain:
        return AOPEdge(
            source_id=source_id,
            target_id=target_id,
            relationship=relationship,
            provenance=ProvenanceBadge.OUT_OF_DOMAIN,
            evidence_weight=None,
            mechanism_note="Refused: input lies outside applicability domain.",
        )

    src = nodes_by_id[source_id]
    dst = nodes_by_id[target_id]
    if src.provenance in _UNMODELED_BADGES or dst.provenance in _UNMODELED_BADGES:
        prov = ProvenanceBadge.NOT_MODELED
    else:
        prov = _weaker_provenance(src.provenance, dst.provenance)
        if prov is ProvenanceBadge.MEASURED:
            # A KER is a literature-asserted relationship, never itself "measured".
            prov = ProvenanceBadge.MECHANISTIC_MODEL

    return AOPEdge(
        source_id=source_id,
        target_id=target_id,
        relationship=relationship,
        provenance=prov,
        evidence_weight=None,
        mechanism_note=mechanism_note,
    )


def _detect_ood(
    *,
    scorecard: EndpointScorecard | None,
    applicability_domain: ApplicabilityDomainResult | None,
    checks: Sequence[VerificationCheck],
    explicit_ood: bool,
    explicit_reason: str | None,
) -> tuple[bool, str | None]:
    reasons: list[str] = []
    if explicit_ood:
        reasons.append(
            explicit_reason.strip()
            if isinstance(explicit_reason, str) and explicit_reason.strip()
            else "Input explicitly flagged outside applicability domain."
        )
    if applicability_domain is not None and (
        applicability_domain.n_ood > 0
        or any(applicability_domain.ood_flags)
        or applicability_domain.check.status is CheckStatus.FAIL
        or applicability_domain.provenance is ProvenanceBadge.OUT_OF_DOMAIN
    ):
        reasons.append(
            f"Applicability domain exceeded ({applicability_domain.n_ood}/"
            f"{len(applicability_domain.ood_flags)} OOD; "
            f"{applicability_domain.check.measured_vs_threshold})."
        )
    if scorecard is not None:
        if scorecard.modality_provenance.get("mva_ad") is ProvenanceBadge.OUT_OF_DOMAIN:
            reasons.append("Scorecard MVA/AD modality flagged out_of_domain.")
        if any(
            ep.provenance is ProvenanceBadge.OUT_OF_DOMAIN
            or ep.risk_level is RiskLevel.OUT_OF_DOMAIN
            for ep in scorecard.endpoints.values()
        ):
            reasons.append("One or more scorecard endpoints flagged out_of_domain.")

    for chk in checks:
        if _is_ad_check(chk) and chk.status is CheckStatus.FAIL:
            reasons.append(
                f"Applicability domain check '{chk.check_name}' failed: {chk.measured_vs_threshold}"
            )

    if not reasons:
        return False, None
    # Deduplicate while preserving order.
    unique_reasons = list(dict.fromkeys(reasons))
    return True, "; ".join(unique_reasons)


def build_oecd_aop_graph(
    *,
    scorecard: EndpointScorecard | None = None,
    sample_id: str | None = None,
    applicability_domain: ApplicabilityDomainResult | None = None,
    qc_checks: Sequence[VerificationCheck] | None = None,
    out_of_domain: bool = False,
    refusal_reason: str | None = None,
) -> AOPGraph:
    """Build a provenance-badged OECD AOP graph with an OOD refusal guardrail.

    Pathways mapped (only verified AOP-Wiki metadata from
    ``data/manifests/aop_wiki_refs.yaml`` are cited; no unverified or fabricated IDs):
    1. Fenton/ROS generation -> lipid peroxidation -> cytotoxicity (``partial``)
    2. Lysosomal overload -> lysosomal membrane disruption -> inflammation (``partial``)
    3. Corona unfolding -> complement activation -> immunotoxicity (unmapped / ``null``)
    4. Colloidal destabilization -> aggregation -> altered biodistribution (unmapped / ``null``)
    5. Hyperthermia SAR -> CEM43 -> thermal tissue injury (always ``not_modeled``; ``null``)

    When inputs lie outside the applicability domain, a ``WARN`` guardrail
    ``VerificationCheck`` is emitted, ``refused=True`` is set, and affected
    mechanistic/ML nodes and edges are downgraded to ``out_of_domain`` with no
    numeric values or confident claims.
    """
    catalog = load_aop_wiki_refs()

    resolved_sample_id = (
        sample_id.strip()
        if isinstance(sample_id, str) and sample_id.strip()
        else (scorecard.sample_id if scorecard is not None else "unspecified_sample")
    )

    checks: list[VerificationCheck] = []
    if scorecard is not None:
        checks.extend(scorecard.checks)
    if qc_checks is not None:
        checks.extend(qc_checks)
    if applicability_domain is not None:
        checks.append(applicability_domain.check)

    is_ood, resolved_refusal_reason = _detect_ood(
        scorecard=scorecard,
        applicability_domain=applicability_domain,
        checks=checks,
        explicit_ood=out_of_domain,
        explicit_reason=refusal_reason,
    )

    fenton_ep = scorecard.endpoints.get("fenton_ros_risk") if scorecard else None
    membrane_ep = scorecard.endpoints.get("membrane_disruption") if scorecard else None
    cyto_ep = scorecard.endpoints.get("cytotoxicity") if scorecard else None
    corona_ep = scorecard.endpoints.get("corona_immune_activation") if scorecard else None
    colloidal_ep = scorecard.endpoints.get("colloidal_aggregation_risk") if scorecard else None

    # Pathway 1: Fenton/ROS -> lipid peroxidation -> cytotoxicity
    fenton_metric = _find_metric(
        scorecard,
        "fenton_ros_risk",
        ("ros_fold_change", "exposed_core_fraction", "sa_to_volume_per_nm"),
    )
    ros_metric = _find_metric(scorecard, "fenton_ros_risk", ("ros_fold_change",))
    cyto_metric = _find_metric(
        scorecard,
        "cytotoxicity",
        ("cytotoxicity_ic50_measured", "cytotoxicity_predicted"),
    )

    fenton_node = _node_from_metric(
        node_id="fenton_ros_generation",
        label="Fenton / Surface ROS Generation",
        stage=AOPStage.MIE,
        pathway="fenton_ros_cytotoxicity",
        endpoint="fenton_ros_risk",
        metric=fenton_metric,
        fallback_provenance=_endpoint_provenance(fenton_ep),
        evidence_summary=(
            "Catalytic surface reactivity or exposed redox-active core drives "
            "reactive oxygen species (ROS) generation."
        ),
        out_of_domain=is_ood,
        aop_wiki_refs=catalog.node_refs.get("fenton_ros_generation", ()),
    )
    lipid_node = _node_from_metric(
        node_id="lipid_peroxidation",
        label="Lipid Peroxidation & Oxidative Stress",
        stage=AOPStage.KE,
        pathway="fenton_ros_cytotoxicity",
        endpoint="fenton_ros_risk",
        metric=ros_metric,
        fallback_provenance=(
            ProvenanceBadge.MECHANISTIC_MODEL
            if fenton_metric is not None
            else ProvenanceBadge.NOT_MODELED
        ),
        evidence_summary=(
            "Excess ROS oxidizes polyunsaturated membrane lipids, impairing membrane integrity."
        ),
        out_of_domain=is_ood,
        aop_wiki_refs=catalog.node_refs.get("lipid_peroxidation", ()),
    )
    cyto_node = _node_from_metric(
        node_id="cytotoxicity_ao",
        label="Cytotoxicity / Cell Viability Loss",
        stage=AOPStage.AO,
        pathway="fenton_ros_cytotoxicity",
        endpoint="cytotoxicity",
        metric=cyto_metric,
        fallback_provenance=_endpoint_provenance(cyto_ep),
        evidence_summary=("Sustained oxidative damage and membrane failure result in cell death."),
        out_of_domain=is_ood,
        aop_wiki_refs=catalog.node_refs.get("cytotoxicity_ao", ()),
    )

    # Pathway 2: Lysosomal overload -> inflammation
    lyso_metric = _find_metric(
        scorecard,
        "membrane_disruption",
        ("max_ligand_charge_ph50",),
    )
    hemo_metric = _find_metric(
        scorecard,
        "membrane_disruption",
        ("hemolysis_percent",),
    )
    lyso_node = _node_from_metric(
        node_id="lysosomal_overload",
        label="Lysosomal Overload & Acidification",
        stage=AOPStage.MIE,
        pathway="lysosomal_inflammation",
        endpoint="membrane_disruption",
        metric=lyso_metric,
        fallback_provenance=_endpoint_provenance(membrane_ep),
        evidence_summary=(
            "Endosomal/lysosomal accumulation and low-pH surface protonation stress "
            "vesicular homeostasis."
        ),
        out_of_domain=is_ood,
        aop_wiki_refs=catalog.node_refs.get("lysosomal_overload", ()),
    )
    lmp_node = _node_from_metric(
        node_id="lysosomal_membrane_disruption",
        label="Lysosomal Membrane Disruption",
        stage=AOPStage.KE,
        pathway="lysosomal_inflammation",
        endpoint="membrane_disruption",
        metric=hemo_metric,
        fallback_provenance=_endpoint_provenance(membrane_ep),
        evidence_summary=(
            "Membrane destabilization releases lysosomal enzymes and triggers "
            "innate inflammasome signaling."
        ),
        out_of_domain=is_ood,
        aop_wiki_refs=catalog.node_refs.get("lysosomal_membrane_disruption", ()),
    )
    inflam_node = _node_from_metric(
        node_id="inflammation_ao",
        label="Pro-Inflammatory Response",
        stage=AOPStage.AO,
        pathway="lysosomal_inflammation",
        endpoint="membrane_disruption",
        metric=None,
        fallback_provenance=ProvenanceBadge.NOT_MODELED,
        evidence_summary=(
            "No direct cytokine or in vivo inflammation measurement supplied; "
            "reported explicitly as not_modeled."
        ),
        out_of_domain=is_ood,
        aop_wiki_refs=catalog.node_refs.get("inflammation_ao", ()),
    )

    # Pathway 3: Corona unfolding -> complement / immunotoxicity
    unfold_metric = _find_metric(
        scorecard,
        "corona_immune_activation",
        ("corona_unfolding_risk",),
    )
    comp_metric = _find_metric(
        scorecard,
        "corona_immune_activation",
        ("corona_complement_activation_risk",),
    )
    corona_node = _node_from_metric(
        node_id="corona_unfolding",
        label="Protein Corona Unfolding",
        stage=AOPStage.MIE,
        pathway="corona_immunotoxicity",
        endpoint="corona_immune_activation",
        metric=unfold_metric,
        fallback_provenance=ProvenanceBadge.NOT_MODELED,
        evidence_summary=(
            "Adsorption onto nanoparticle surfaces can perturb native protein conformation; "
            "requires explicit unfolding/delta-RMSD input rather than electrostatic binding proxies."
        ),
        out_of_domain=is_ood,
        aop_wiki_refs=catalog.node_refs.get("corona_unfolding", ()),
    )
    complement_node = _node_from_metric(
        node_id="complement_activation",
        label="Complement Activation & Opsonization",
        stage=AOPStage.KE,
        pathway="corona_immunotoxicity",
        endpoint="corona_immune_activation",
        metric=comp_metric,
        fallback_provenance=_endpoint_provenance(corona_ep),
        evidence_summary=(
            "Exposed neo-epitopes on unfolded corona proteins promote complement activation."
        ),
        out_of_domain=is_ood,
        aop_wiki_refs=catalog.node_refs.get("complement_activation", ()),
    )
    immuno_node = _node_from_metric(
        node_id="immunotoxicity_ao",
        label="Complement-Mediated Immunotoxicity",
        stage=AOPStage.AO,
        pathway="corona_immunotoxicity",
        endpoint="corona_immune_activation",
        metric=None,
        fallback_provenance=_endpoint_provenance(corona_ep),
        evidence_summary=(
            "Sustained complement activation drives opsonization and innate immune clearance."
        ),
        out_of_domain=is_ood,
        aop_wiki_refs=catalog.node_refs.get("immunotoxicity_ao", ()),
    )

    # Pathway 4: Colloidal aggregation
    destab_metric = _find_metric(
        scorecard,
        "colloidal_aggregation_risk",
        ("zeta_potential_mv",),
    )
    if destab_metric is None:
        destab_metric = _find_metric(
            scorecard,
            "membrane_disruption",
            ("flory_ratio_d_over_rf",),
        )
    agg_metric = _find_metric(
        scorecard,
        "colloidal_aggregation_risk",
        ("dls_to_tem_ratio", "hydrodynamic_diameter_nm"),
    )
    destab_node = _node_from_metric(
        node_id="colloidal_destabilization",
        label="Loss of Colloidal Stabilization",
        stage=AOPStage.MIE,
        pathway="colloidal_aggregation",
        endpoint="colloidal_aggregation_risk",
        metric=destab_metric,
        fallback_provenance=_endpoint_provenance(colloidal_ep),
        evidence_summary=(
            "Weak zeta potential, ionic screening, or insufficient steric brush coverage "
            "reduces inter-particle repulsion."
        ),
        out_of_domain=is_ood,
        aop_wiki_refs=catalog.node_refs.get("colloidal_destabilization", ()),
    )
    agg_node = _node_from_metric(
        node_id="colloidal_aggregation",
        label="Colloidal Aggregation & Sedimentation",
        stage=AOPStage.KE,
        pathway="colloidal_aggregation",
        endpoint="colloidal_aggregation_risk",
        metric=agg_metric,
        fallback_provenance=_endpoint_provenance(colloidal_ep),
        evidence_summary=(
            "Particle clustering increases effective hydrodynamic diameter and sedimentation rate."
        ),
        out_of_domain=is_ood,
        aop_wiki_refs=catalog.node_refs.get("colloidal_aggregation", ()),
    )
    biodist_node = _node_from_metric(
        node_id="altered_biodistribution_ao",
        label="Altered Biodistribution & Effective Dose",
        stage=AOPStage.AO,
        pathway="colloidal_aggregation",
        endpoint="colloidal_aggregation_risk",
        metric=None,
        fallback_provenance=_endpoint_provenance(colloidal_ep),
        evidence_summary=(
            "Aggregates alter cellular uptake, dosimetry, and mononuclear phagocyte clearance."
        ),
        out_of_domain=is_ood,
        aop_wiki_refs=catalog.node_refs.get("altered_biodistribution_ao", ()),
    )

    # Pathway 5: Hyperthermia SAR/CEM43 slot (explicitly always not_modeled; no invented values)
    sar_node = AOPNode(
        node_id="hyperthermia_sar",
        label="Hyperthermia SAR Slot",
        stage=AOPStage.MIE,
        pathway="hyperthermia_safety",
        provenance=ProvenanceBadge.NOT_MODELED,
        endpoint="hyperthermia_safety",
        metric_name="hyperthermia_sar_w_per_g",
        value=None,
        unit="W/g",
        confidence=None,
        evidence_summary="Reserved SAR slot; never imputed or fabricated.",
        status_note="requires_hyperthermia_data",
        aop_wiki_refs=catalog.node_refs.get("hyperthermia_sar", ()),
    )
    cem43_node = AOPNode(
        node_id="hyperthermia_cem43",
        label="Hyperthermia CEM43 Slot",
        stage=AOPStage.KE,
        pathway="hyperthermia_safety",
        provenance=ProvenanceBadge.NOT_MODELED,
        endpoint="hyperthermia_safety",
        metric_name="hyperthermia_cem43_min",
        value=None,
        unit="min",
        confidence=None,
        evidence_summary="Reserved CEM43 thermal-dose slot; never imputed or fabricated.",
        status_note="requires_hyperthermia_data",
        aop_wiki_refs=catalog.node_refs.get("hyperthermia_cem43", ()),
    )
    thermal_ao_node = AOPNode(
        node_id="thermal_tissue_injury_ao",
        label="Thermal Tissue Injury",
        stage=AOPStage.AO,
        pathway="hyperthermia_safety",
        provenance=ProvenanceBadge.NOT_MODELED,
        endpoint="hyperthermia_safety",
        metric_name=None,
        value=None,
        unit=None,
        confidence=None,
        evidence_summary="Thermal safety outcome not modeled without hyperthermia data.",
        status_note="requires_hyperthermia_data",
        aop_wiki_refs=catalog.node_refs.get("thermal_tissue_injury_ao", ()),
    )

    nodes: tuple[AOPNode, ...] = (
        fenton_node,
        lipid_node,
        cyto_node,
        lyso_node,
        lmp_node,
        inflam_node,
        corona_node,
        complement_node,
        immuno_node,
        destab_node,
        agg_node,
        biodist_node,
        sar_node,
        cem43_node,
        thermal_ao_node,
    )
    nodes_by_id = {node.node_id: node for node in nodes}

    edges: tuple[AOPEdge, ...] = (
        _edge_between(
            nodes_by_id,
            "fenton_ros_generation",
            "lipid_peroxidation",
            "induces",
            "ROS initiates oxidative attack on membrane lipids.",
            out_of_domain=is_ood,
        ),
        _edge_between(
            nodes_by_id,
            "lipid_peroxidation",
            "cytotoxicity_ao",
            "leads_to",
            "Oxidative membrane damage drives loss of cell viability.",
            out_of_domain=is_ood,
        ),
        _edge_between(
            nodes_by_id,
            "lysosomal_overload",
            "lysosomal_membrane_disruption",
            "triggers",
            "Lysosomal accumulation and acidification destabilize vesicle membranes.",
            out_of_domain=is_ood,
        ),
        _edge_between(
            nodes_by_id,
            "lysosomal_membrane_disruption",
            "inflammation_ao",
            "leads_to",
            "Membrane disruption promotes inflammasome and pro-inflammatory signaling.",
            out_of_domain=is_ood,
        ),
        _edge_between(
            nodes_by_id,
            "corona_unfolding",
            "complement_activation",
            "promotes",
            "Unfolded corona conformations expose complement-activating surfaces.",
            out_of_domain=is_ood,
        ),
        _edge_between(
            nodes_by_id,
            "complement_activation",
            "immunotoxicity_ao",
            "leads_to",
            "Complement cascade activation drives innate immune responses.",
            out_of_domain=is_ood,
        ),
        _edge_between(
            nodes_by_id,
            "colloidal_destabilization",
            "colloidal_aggregation",
            "drives",
            "Reduced electrostatic or steric repulsion induces clustering.",
            out_of_domain=is_ood,
        ),
        _edge_between(
            nodes_by_id,
            "colloidal_aggregation",
            "altered_biodistribution_ao",
            "leads_to",
            "Aggregation changes effective dosimetry and clearance pathways.",
            out_of_domain=is_ood,
        ),
        _edge_between(
            nodes_by_id,
            "hyperthermia_sar",
            "hyperthermia_cem43",
            "not_modeled_link",
            "requires_hyperthermia_data",
            force_not_modeled=True,
        ),
        _edge_between(
            nodes_by_id,
            "hyperthermia_cem43",
            "thermal_tissue_injury_ao",
            "not_modeled_link",
            "requires_hyperthermia_data",
            force_not_modeled=True,
        ),
    )

    if is_ood:
        guardrail_check = VerificationCheck(
            check_name="aop_ood_refusal_guardrail",
            status=CheckStatus.WARN,
            mechanism=("Applicability-domain refusal gate on OECD AOP pathway synthesis."),
            trigger_condition=(
                "WARN and refuse confident mechanistic claims when inputs fall outside "
                "the applicability domain."
            ),
            scientific_rationale=(
                "Mechanistic AOP attributions extrapolated outside the applicability "
                "domain risk misleading causal claims."
            ),
            measured_vs_threshold=(f"out_of_domain=True, refused=True; {resolved_refusal_reason}"),
        )
    else:
        guardrail_check = VerificationCheck(
            check_name="aop_ood_refusal_guardrail",
            status=CheckStatus.PASS,
            mechanism=("Applicability-domain refusal gate on OECD AOP pathway synthesis."),
            trigger_condition=(
                "WARN and refuse confident mechanistic claims when inputs fall outside "
                "the applicability domain."
            ),
            scientific_rationale=(
                "Mechanistic AOP attributions extrapolated outside the applicability "
                "domain risk misleading causal claims."
            ),
            measured_vs_threshold="out_of_domain=False, refused=False",
        )
    checks.append(guardrail_check)

    # Deduplicate exact VerificationCheck objects while preserving order.
    unique_checks: list[VerificationCheck] = []
    seen_checks: set[VerificationCheck] = set()
    for chk in checks:
        if chk not in seen_checks:
            seen_checks.add(chk)
            unique_checks.append(chk)

    return AOPGraph(
        sample_id=resolved_sample_id,
        nodes=nodes,
        edges=edges,
        checks=tuple(unique_checks),
        pathway_refs={pw: catalog.pathway_refs.get(pw, ()) for pw in _PATHWAY_TITLES},
        aop_wiki_verified_on=catalog.verified_on,
        out_of_domain=is_ood,
        refused=is_ood,
        refusal_reason=resolved_refusal_reason,
    )


def _format_node_value(node: AOPNode) -> str:
    if node.value is None:
        return node.provenance.value
    unit_suffix = f" {node.unit}" if node.unit else ""
    return f"{node.value:.4g}{unit_suffix}"


def _mermaid_escape(text: str) -> str:
    out = text.replace('"', "'").replace("\r", " ").replace("\n", " ")
    for ch, ent in (
        ("#", "#35;"),
        ("%", "#37;"),
        ("&", "#38;"),
        ("<", "#lt;"),
        (">", "#gt;"),
        ("`", "#96;"),
        ("[", "#91;"),
        ("]", "#93;"),
        ("|", "#124;"),
    ):
        out = out.replace(ch, ent)
    return out.strip()


def _md_code_span(text: object) -> str:
    """Wrap arbitrary text in a CommonMark code span safe inside a Markdown table cell."""
    cleaned = " ".join(str(text).split()).replace("|", "\\|")
    longest = max((len(m.group(0)) for m in re.finditer(r"`+", cleaned)), default=0)
    fence = "`" * (longest + 1)
    if cleaned.startswith("`") or cleaned.endswith("`"):
        return f"{fence} {cleaned} {fence}"
    return f"{fence}{cleaned}{fence}"


def _md_escape(text: object) -> str:
    """Make arbitrary text safe inside one Markdown table cell or blockquote line."""
    out = " ".join(str(text).split())
    for ch, repl in (
        ("&", "&amp;"),
        ("<", "&lt;"),
        (">", "&gt;"),
        ("|", "\\|"),
        ("`", "\\`"),
    ):
        out = out.replace(ch, repl)
    return out


def render_aop_markdown(graph: AOPGraph) -> str:
    """Render an ``AOPGraph`` as Markdown with a ProvenanceBadge on every node and edge."""
    heading_id = " ".join(str(graph.sample_id).split())
    lines: list[str] = [
        f"# OECD AOP Graph: {heading_id}",
        "",
    ]

    if graph.out_of_domain or graph.refused:
        reason = _md_escape(graph.refusal_reason or "Input lies outside the applicability domain.")
        lines.extend(
            [
                "> [!WARNING]",
                (
                    f"> **Out-of-Domain Refusal:** {reason} "
                    "No confident mechanistic claim is issued for affected pathways."
                ),
                "",
            ]
        )

    lines.extend(
        [
            "## Nodes",
            "",
            "| ID | Stage | Pathway | Label | Value | Provenance | Note |",
            "| :--- | :---: | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for node in graph.nodes:
        note_parts = [p for p in (node.status_note, node.endpoint) if p]
        note = _md_escape("; ".join(note_parts)) if note_parts else "-"
        lines.append(
            f"| `{node.node_id}` | {node.stage.value} | `{node.pathway}` | "
            f"{_md_escape(node.label)} | {_md_escape(_format_node_value(node))} | "
            f"`{node.provenance.value}` | {note} |"
        )

    lines.extend(
        [
            "",
            "## Key-Event Relationships",
            "",
            "| Source | Relationship | Target | Provenance | Mechanism Note |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for edge in graph.edges:
        note = _md_escape(edge.mechanism_note) if edge.mechanism_note else "-"
        lines.append(
            f"| `{edge.source_id}` | {_md_code_span(edge.relationship)} | `{edge.target_id}` | "
            f"`{edge.provenance.value}` | {note} |"
        )

    if graph.checks:
        lines.extend(
            [
                "",
                "## Verification Checks",
                "",
                "| Check | Status | Measured vs. Threshold |",
                "| :--- | :---: | :--- |",
            ]
        )
        for chk in graph.checks:
            lines.append(
                f"| {_md_escape(chk.check_name)} | `{chk.status.value}` | "
                f"{_md_escape(chk.measured_vs_threshold)} |"
            )

    if graph.pathway_refs:
        verified_suffix = (
            f"; verified {_md_escape(graph.aop_wiki_verified_on)}"
            if graph.aop_wiki_verified_on
            else ""
        )
        lines.extend(
            [
                "",
                f"## Verified AOP-Wiki References (CC BY-SA metadata only{verified_suffix})",
                "",
                "| Pathway | Mapping | Reference | OECD Status | Licence |",
                "| :--- | :---: | :--- | :--- | :--- |",
            ]
        )
        for pathway, refs in graph.pathway_refs.items():
            if not refs:
                lines.append(
                    f"| `{_md_escape(pathway)}` | `null` | no verified AOP-Wiki match | - | - |"
                )
                continue
            for ref in refs:
                link = f"[`{_md_escape(ref.ref_id)}`]({ref.url})"
                title = _md_escape(ref.title)
                status = _md_escape(ref.oecd_status) if ref.oecd_status else "-"
                lic = _md_escape(ref.license) if ref.license else "-"
                lines.append(
                    f"| `{_md_escape(pathway)}` | `{ref.mapping_type.value}` | "
                    f"{link} — {title} | {status} | {lic} |"
                )

        mapped_nodes = [n for n in graph.nodes if n.aop_wiki_refs]
        if mapped_nodes:
            lines.extend(["", "**Verified node-level Event links:**", ""])
            for node in mapped_nodes:
                ev_links = ", ".join(
                    f"[`{_md_escape(ref.ref_id)}`]({ref.url}) ({_md_escape(ref.title)})"
                    for ref in node.aop_wiki_refs
                )
                lines.append(f"- `{node.node_id}`: {ev_links}")

    lines.extend(
        [
            "",
            (
                "_Note: Hyperthermia SAR/CEM43 slots remain explicitly `not_modeled` "
                "(`requires_hyperthermia_data`). Reports follow the OECD AOP framework "
                "structure, are not endorsed by the OECD, and cite only verified AOP-Wiki "
                "metadata entries from `data/manifests/aop_wiki_refs.yaml`; no unverified "
                "AOP-Wiki IDs are cited._"
            ),
        ]
    )
    return "\n".join(lines)


def render_aop_mermaid(graph: AOPGraph) -> str:
    """Render an ``AOPGraph`` as a valid Mermaid ``flowchart LR`` with badges on every item."""
    lines: list[str] = ["flowchart LR"]
    if graph.out_of_domain or graph.refused:
        lines.append("    %% OUT_OF_DOMAIN REFUSAL: no confident mechanistic claims issued")
    if graph.pathway_refs:
        grouped_mapped: dict[str, list[str]] = {}
        unmapped_parts: list[str] = []
        for pw, refs in graph.pathway_refs.items():
            if not refs:
                unmapped_parts.append(pw)
                continue
            by_kind: dict[str, list[str]] = {}
            for ref in refs:
                by_kind.setdefault(ref.mapping_type.value, []).append(ref.ref_id)
            for kind, ref_ids in by_kind.items():
                grouped_mapped.setdefault(kind, []).append(f"{pw}={','.join(ref_ids)}")
        verified_tag = (
            f"verified {graph.aop_wiki_verified_on}; " if graph.aop_wiki_verified_on else ""
        )
        summary_bits = [f"{kind}: " + "; ".join(parts) for kind, parts in grouped_mapped.items()]
        if unmapped_parts:
            summary_bits.append("unmapped: " + ", ".join(unmapped_parts))
        if summary_bits:
            comment = " ".join(
                f"Verified AOP-Wiki metadata ({verified_tag}{'; '.join(summary_bits)})".split()
            )
            lines.append(f"    %% {comment}")

    by_pathway: dict[str, list[AOPNode]] = {}
    for node in graph.nodes:
        by_pathway.setdefault(node.pathway, []).append(node)

    for pathway, pathway_nodes in by_pathway.items():
        title = _mermaid_escape(_PATHWAY_TITLES.get(pathway, pathway))
        # Prefix so a subgraph id can never collide with a node id.
        lines.append(f'    subgraph pw_{pathway}["{title}"]')
        for node in pathway_nodes:
            val_part = f" ({_format_node_value(node)})" if node.value is not None else ""
            label = (
                f"{_mermaid_escape(node.label + val_part)} "
                f"[{node.stage.value} | {node.provenance.value}]"
            )
            lines.append(f'        {node.node_id}["{label}"]')
        lines.append("    end")

    for edge in graph.edges:
        edge_label = f"{_mermaid_escape(edge.relationship)} [{edge.provenance.value}]"
        lines.append(f'    {edge.source_id} -->|"{edge_label}"| {edge.target_id}')

    not_modeled_ids = [n.node_id for n in graph.nodes if n.provenance in _UNMODELED_BADGES]
    ood_ids = [n.node_id for n in graph.nodes if n.provenance is ProvenanceBadge.OUT_OF_DOMAIN]
    if not_modeled_ids:
        lines.append(
            "    classDef notModeled fill:#f3f4f6,stroke:#6b7280,stroke-dasharray:5 5,color:#374151"
        )
        lines.append(f"    class {','.join(not_modeled_ids)} notModeled")
    if ood_ids:
        lines.append(
            "    classDef outOfDomain fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f"
        )
        lines.append(f"    class {','.join(ood_ids)} outOfDomain")

    return "\n".join(lines)


__all__ = [
    "AOPWikiCatalog",
    "build_oecd_aop_graph",
    "load_aop_wiki_refs",
    "render_aop_markdown",
    "render_aop_mermaid",
]
