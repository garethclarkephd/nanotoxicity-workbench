# new-file: unit tests for OECD AOP graph builder
"""Unit tests for the OECD AOP schemas, graph builder, renderers, and OOD refusal."""

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from nanotox_workbench.mva import evaluate_applicability_domain
from nanotox_workbench.schemas.aop import (
    AOPEdge,
    AOPGraph,
    AOPNode,
    AOPStage,
    AOPWikiMappingType,
    AOPWikiRef,
)
from nanotox_workbench.schemas.characterization import (
    DLSAnalysisMethod,
    DLSZetaRecord,
    TEMRecord,
)
from nanotox_workbench.schemas.nanoparticle import (
    AnchorType,
    CoreDistribution,
    DistributionKind,
    LayerSpec,
    LigandSpec,
    NanoparticleSpec,
)
from nanotox_workbench.schemas.verification import (
    CheckStatus,
    DataOrigin,
    ProvenanceBadge,
    VerificationCheck,
)
from nanotox_workbench.toxicity.aop import (
    build_oecd_aop_graph,
    load_aop_wiki_refs,
    render_aop_markdown,
    render_aop_mermaid,
)
from nanotox_workbench.toxicity.scorecard import build_endpoint_scorecard


def _synthetic_np() -> NanoparticleSpec:
    return NanoparticleSpec(
        name="synthetic-aop-np",
        core_material="SyntheticOxide",
        core_density_g_cm3=5.0,
        core=CoreDistribution(
            distribution=DistributionKind.LOGNORMAL,
            radius_nm=5.0,
            sigma_ln=0.2,
            min_radius_nm=2.0,
            max_radius_nm=12.0,
        ),
        layers=(
            LayerSpec(
                material="SyntheticSilica",
                density_g_cm3=2.1,
                thickness_nm=3.0,
                thickness_sd_nm=0.3,
                porosity=0.05,
                eccentricity_offset_nm=(0.2, 0.0, 0.0),
                coverage_fraction=0.95,
                data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
            ),
        ),
        ligands=(
            LigandSpec(
                name="synthetic-spacer",
                smiles="COCCOCCOCCO",
                mw_da=164.2,
                anchor_type=AnchorType.COVALENT_CONJUGATE,
                grafting_density_per_nm2=1.5,
            ),
        ),
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
    )


def _synthetic_dls() -> DLSZetaRecord:
    return DLSZetaRecord(
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
        solvent="PBS",
        viscosity_mPa_s=0.89,
        refractive_index=1.333,
        temperature_C=25.0,
        pH=7.4,
        ionic_strength_mM=150.0,
        scattering_angle_deg=173.0,
        analysis_method=DLSAnalysisMethod.CUMULANT,
        Dh_nm=22.0,
        PDI=0.18,
        zeta_mV=-28.0,
    )


def _synthetic_tem() -> TEMRecord:
    return TEMRecord(
        data_origin=DataOrigin.UNIT_TEST_SYNTHETIC,
        accelerating_voltage_kV=200.0,
        pixel_calibration_nm_per_px=0.25,
        stained=False,
        n_particles_counted=120,
        d_TEM_nm=10.0,
        shell_thickness_nm=3.0,
    )


def test_aop_graph_structure_and_pathways() -> None:
    """Graph maps all required pathways with MIE/KE/AO stages and valid badges."""
    scorecard = build_endpoint_scorecard(
        nanoparticle=_synthetic_np(),
        dls_record=_synthetic_dls(),
        tem_record=_synthetic_tem(),
        measured_ros_fold_change=2.2,
        measured_ic50=45.0,
        corona_result={
            "debye_length_nm": 0.78,
            "binding_risk": 0.4,
            "unfolding_risk": 0.55,
            "complement_activation_risk": 0.45,
        },
    )
    graph = build_oecd_aop_graph(scorecard=scorecard)

    assert isinstance(graph, AOPGraph)
    assert graph.sample_id == "synthetic-aop-np"
    assert graph.out_of_domain is False
    assert graph.refused is False

    node_by_id = {n.node_id: n for n in graph.nodes}
    assert {n.stage for n in graph.nodes} == {AOPStage.MIE, AOPStage.KE, AOPStage.AO}
    assert all(isinstance(n.provenance, ProvenanceBadge) for n in graph.nodes)
    assert all(isinstance(e.provenance, ProvenanceBadge) for e in graph.edges)

    expected_pathways = {
        "fenton_ros_cytotoxicity",
        "lysosomal_inflammation",
        "corona_immunotoxicity",
        "colloidal_aggregation",
        "hyperthermia_safety",
    }
    assert {n.pathway for n in graph.nodes} == expected_pathways

    edge_pairs = {(e.source_id, e.target_id) for e in graph.edges}
    assert ("fenton_ros_generation", "lipid_peroxidation") in edge_pairs
    assert ("lipid_peroxidation", "cytotoxicity_ao") in edge_pairs
    assert ("lysosomal_overload", "lysosomal_membrane_disruption") in edge_pairs
    assert ("lysosomal_membrane_disruption", "inflammation_ao") in edge_pairs
    assert ("corona_unfolding", "complement_activation") in edge_pairs
    assert ("complement_activation", "immunotoxicity_ao") in edge_pairs
    assert ("colloidal_destabilization", "colloidal_aggregation") in edge_pairs
    assert ("colloidal_aggregation", "altered_biodistribution_ao") in edge_pairs
    assert ("hyperthermia_sar", "hyperthermia_cem43") in edge_pairs
    assert ("hyperthermia_cem43", "thermal_tissue_injury_ao") in edge_pairs

    assert node_by_id["fenton_ros_generation"].provenance is ProvenanceBadge.MEASURED
    assert node_by_id["lipid_peroxidation"].provenance is ProvenanceBadge.MEASURED
    assert node_by_id["cytotoxicity_ao"].provenance is ProvenanceBadge.MEASURED
    assert node_by_id["corona_unfolding"].provenance is ProvenanceBadge.MECHANISTIC_MODEL
    assert node_by_id["complement_activation"].provenance is ProvenanceBadge.MECHANISTIC_MODEL
    assert node_by_id["colloidal_aggregation"].provenance is ProvenanceBadge.MEASURED

    # Only verified AOP-Wiki IDs from data/manifests/aop_wiki_refs.yaml may appear.
    catalog = load_aop_wiki_refs()
    verified_ids = {ref.ref_id for refs in catalog.pathway_refs.values() for ref in refs} | {
        ref.ref_id for refs in catalog.node_refs.values() for ref in refs
    }
    md = render_aop_markdown(graph)
    cited_ids = set(re.findall(r"\b(?:AOP|Event):\d+\b", md))
    assert cited_ids
    assert cited_ids <= verified_ids
    assert "AOP:648" not in md


def test_hyperthermia_slot_always_not_modeled_without_values() -> None:
    """Hyperthermia SAR/CEM43 nodes and edges stay NOT_MODELED with value=None."""
    scorecard = build_endpoint_scorecard(
        nanoparticle=_synthetic_np(),
        hyperthermia_data={"sar_w_per_g": 150.0, "cem43_min": 30.0},
    )
    graph_with_data = build_oecd_aop_graph(scorecard=scorecard)
    graph_empty = build_oecd_aop_graph()

    for graph in (graph_with_data, graph_empty):
        hyp_nodes = [n for n in graph.nodes if n.pathway == "hyperthermia_safety"]
        assert len(hyp_nodes) == 3
        for node in hyp_nodes:
            assert node.provenance is ProvenanceBadge.NOT_MODELED
            assert node.value is None
            assert node.confidence is None
            assert node.status_note == "requires_hyperthermia_data"

        hyp_edges = [
            e
            for e in graph.edges
            if e.source_id in {n.node_id for n in hyp_nodes}
            or e.target_id in {n.node_id for n in hyp_nodes}
        ]
        assert len(hyp_edges) == 2
        for edge in hyp_edges:
            assert edge.provenance is ProvenanceBadge.NOT_MODELED
            assert edge.evidence_weight is None


def test_markdown_and_mermaid_renders_include_badges_for_every_node_and_edge() -> None:
    """Every node and edge carries its provenance badge in both Markdown and Mermaid renders."""
    scorecard = build_endpoint_scorecard(
        nanoparticle=_synthetic_np(),
        dls_record=_synthetic_dls(),
        tem_record=_synthetic_tem(),
        corona_result={"unfolding_risk": 0.42, "complement_activation_risk": 0.38},
    )
    graph = build_oecd_aop_graph(scorecard=scorecard)

    md = render_aop_markdown(graph)
    mermaid = render_aop_mermaid(graph)

    assert mermaid.startswith("flowchart LR")
    assert "```" not in mermaid
    assert "<br" not in mermaid.lower()

    md_lines = md.splitlines()
    mermaid_lines = mermaid.splitlines()

    for node in graph.nodes:
        badge = node.provenance.value
        matching_md = [
            line
            for line in md_lines
            if line.startswith(f"| `{node.node_id}` | {node.stage.value} |")
        ]
        assert len(matching_md) == 1
        assert f"`{badge}`" in matching_md[0]

        matching_mm = [
            line for line in mermaid_lines if line.strip().startswith(f'{node.node_id}["')
        ]
        assert len(matching_mm) == 1
        assert f"| {badge}]" in matching_mm[0]

    for edge in graph.edges:
        badge = edge.provenance.value
        matching_md = [
            line
            for line in md_lines
            if line.startswith(
                f"| `{edge.source_id}` | `{edge.relationship}` | `{edge.target_id}` |"
            )
        ]
        assert len(matching_md) == 1
        assert f"`{badge}`" in matching_md[0]

        matching_mm = [
            line
            for line in mermaid_lines
            if f"{edge.source_id} -->|" in line and line.strip().endswith(f"| {edge.target_id}")
        ]
        assert len(matching_mm) == 1
        assert f"[{badge}]" in matching_mm[0]


def test_ood_refusal_guardrail_blocks_confident_claims() -> None:
    """OOD applicability domain emits WARN refusal check and downgrades nodes/edges."""
    rng = np.random.default_rng(13)
    x_train = rng.normal(loc=0.0, scale=1.0, size=(30, 4))
    x_ood = np.array([[25.0, -25.0, 20.0, -30.0]])
    ad_result = evaluate_applicability_domain(x_train, x_ood, n_components=2, alpha=0.05)

    scorecard = build_endpoint_scorecard(
        nanoparticle=_synthetic_np(),
        dls_record=_synthetic_dls(),
        tem_record=_synthetic_tem(),
        applicability_domain=ad_result,
        cytotoxicity_prediction=120.0,
        corona_result={"unfolding_risk": 0.6, "complement_activation_risk": 0.5},
    )
    graph = build_oecd_aop_graph(scorecard=scorecard)

    assert graph.out_of_domain is True
    assert graph.refused is True
    assert graph.refusal_reason is not None
    assert "domain" in graph.refusal_reason.lower()

    warn_checks = [
        c
        for c in graph.checks
        if c.check_name == "aop_ood_refusal_guardrail" and c.status is CheckStatus.WARN
    ]
    assert len(warn_checks) == 1
    assert "out_of_domain=True" in warn_checks[0].measured_vs_threshold

    for node in graph.nodes:
        if node.pathway == "hyperthermia_safety":
            assert node.provenance is ProvenanceBadge.NOT_MODELED
        else:
            assert node.provenance is ProvenanceBadge.OUT_OF_DOMAIN
        assert node.value is None
        assert node.confidence is None

    for edge in graph.edges:
        if edge.source_id.startswith("hyperthermia_") or edge.target_id.startswith("thermal_"):
            assert edge.provenance is ProvenanceBadge.NOT_MODELED
        else:
            assert edge.provenance is ProvenanceBadge.OUT_OF_DOMAIN
        assert edge.evidence_weight is None

    md = render_aop_markdown(graph)
    mermaid = render_aop_mermaid(graph)
    assert "Out-of-Domain Refusal" in md
    assert "OUT_OF_DOMAIN REFUSAL" in mermaid


def test_ood_via_explicit_flag_and_check() -> None:
    """Explicit out_of_domain flag or FAIL AD check triggers refusal guardrail."""
    graph_flag = build_oecd_aop_graph(sample_id="ood-flag-sample", out_of_domain=True)
    assert graph_flag.out_of_domain is True
    assert graph_flag.refused is True
    assert any(
        c.check_name == "aop_ood_refusal_guardrail" and c.status is CheckStatus.WARN
        for c in graph_flag.checks
    )

    fail_check = VerificationCheck(
        check_name="applicability_domain_hotelling_t2",
        status=CheckStatus.FAIL,
        mechanism="PCA Hotelling T2 check",
        trigger_condition="FAIL if T2 exceeds limit",
        scientific_rationale="Extrapolation invalidates mechanistic attribution.",
        measured_vs_threshold="n_ood=1/1",
    )
    graph_check = build_oecd_aop_graph(sample_id="ood-chk-sample", qc_checks=[fail_check])
    assert graph_check.out_of_domain is True
    assert graph_check.refused is True


@pytest.mark.parametrize("bad_float", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_floats_rejected(bad_float: float) -> None:
    """AOPNode and AOPEdge reject NaN, +Inf, and -Inf on every float field."""
    with pytest.raises(ValidationError):
        AOPNode(
            node_id="ros_node",
            label="ROS",
            stage=AOPStage.MIE,
            pathway="fenton_ros_cytotoxicity",
            provenance=ProvenanceBadge.MEASURED,
            value=bad_float,
        )

    with pytest.raises(ValidationError):
        AOPNode(
            node_id="ros_node",
            label="ROS",
            stage=AOPStage.MIE,
            pathway="fenton_ros_cytotoxicity",
            provenance=ProvenanceBadge.MEASURED,
            confidence=bad_float,
        )

    with pytest.raises(ValidationError):
        AOPEdge(
            source_id="src_node",
            target_id="dst_node",
            relationship="induces",
            provenance=ProvenanceBadge.MECHANISTIC_MODEL,
            evidence_weight=bad_float,
        )


def test_schema_rejects_unmodeled_values_extra_fields_and_bad_edges() -> None:
    """Strict schema rejects invented NOT_MODELED values, extras, self-loops, and dangling edges."""
    with pytest.raises(ValidationError, match="value must be None"):
        AOPNode(
            node_id="sar_slot",
            label="SAR",
            stage=AOPStage.MIE,
            pathway="hyperthermia_safety",
            provenance=ProvenanceBadge.NOT_MODELED,
            value=0.0,
        )

    with pytest.raises(ValidationError):
        AOPNode(
            node_id="ros_node",
            label="ROS",
            stage=AOPStage.MIE,
            pathway="fenton_ros_cytotoxicity",
            provenance=ProvenanceBadge.MEASURED,
            extra_field="forbidden",  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError, match="self-loop"):
        AOPEdge(
            source_id="ros_node",
            target_id="ros_node",
            relationship="induces",
            provenance=ProvenanceBadge.MEASURED,
        )

    node = AOPNode(
        node_id="ros_node",
        label="ROS",
        stage=AOPStage.MIE,
        pathway="fenton_ros_cytotoxicity",
        provenance=ProvenanceBadge.MEASURED,
    )
    with pytest.raises(ValidationError, match="does not match any node"):
        AOPGraph(
            sample_id="bad-graph",
            nodes=(node,),
            edges=(
                AOPEdge(
                    source_id="ros_node",
                    target_id="missing_node",
                    relationship="induces",
                    provenance=ProvenanceBadge.MEASURED,
                ),
            ),
        )


def _n(node_id: str, pathway: str = "p1", label: str | None = None) -> AOPNode:
    return AOPNode(
        node_id=node_id,
        label=label or node_id,
        stage=AOPStage.KE,
        pathway=pathway,
        provenance=ProvenanceBadge.NOT_MODELED,
    )


def _e(src: str, dst: str) -> AOPEdge:
    return AOPEdge(
        source_id=src,
        target_id=dst,
        relationship="leads_to",
        provenance=ProvenanceBadge.NOT_MODELED,
    )


@pytest.mark.parametrize(
    "pairs",
    [[("a", "b"), ("b", "a")], [("a", "b"), ("b", "c"), ("c", "a")]],
)
def test_graph_rejects_cycles_but_accepts_diamond(pairs: list[tuple[str, str]]) -> None:
    nodes = tuple(_n(i) for i in "abc")
    with pytest.raises(ValidationError, match="cycle"):
        AOPGraph(sample_id="s", nodes=nodes, edges=tuple(_e(s, d) for s, d in pairs))
    diamond = [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")]
    ok = AOPGraph(
        sample_id="s",
        nodes=tuple(_n(i) for i in "abcd"),
        edges=tuple(_e(s, d) for s, d in diamond),
    )
    assert len(ok.edges) == 4


def test_schema_rejects_reserved_ids_and_inconsistent_refusal() -> None:
    with pytest.raises(ValidationError, match="reserved"):
        _n("end")
    with pytest.raises(ValidationError, match="reserved"):
        _n("a", pathway="subgraph")
    with pytest.raises(ValidationError):
        AOPNode(
            node_id="a",
            label="a",
            stage=AOPStage.KE,
            pathway="p1",
            provenance=ProvenanceBadge.OUT_OF_DOMAIN,
            value=1.0,
        )
    with pytest.raises(ValidationError, match="agree"):
        AOPGraph(sample_id="s", nodes=(_n("a"),), edges=(), out_of_domain=True)
    with pytest.raises(ValidationError, match="refusal_reason"):
        AOPGraph(sample_id="s", nodes=(_n("a"),), edges=(), out_of_domain=True, refused=True)


def test_renderers_escape_hostile_strings() -> None:
    hostile = 'a|b\nc <img src=x onerror=1> ]" %% drop `x` --> d'
    edge = AOPEdge(
        source_id="a",
        target_id="b",
        relationship="rel `with` %% comment",
        provenance=ProvenanceBadge.MECHANISTIC_MODEL,
    )
    exact_ref = AOPWikiRef(
        ref_id="AOP:331",
        title="Demo exact",
        url="https://aopwiki.org/aops/331",
        oecd_status="Under Review",
        license="CC BY-SA",
        mapping_type=AOPWikiMappingType.EXACT,
        verified_on="2026-12-30",
    )
    graph = AOPGraph(
        sample_id="s\n# injected heading",
        nodes=(_n("a", label=hostile), _n("b", label="ok")),
        edges=(edge,),
        pathway_refs={"p1\nmalicious": (exact_ref,)},
        aop_wiki_verified_on="2026-12-30\nnewline",
    )
    md = render_aop_markdown(graph)
    assert md.splitlines()[0] == "# OECD AOP Graph: s # injected heading"
    row = next(ln for ln in md.splitlines() if ln.startswith("| `a` |"))
    assert "<img" not in row
    assert row.replace(chr(92) + "|", "").count("|") == 8
    assert "``rel `with` %% comment``" in md
    mm = render_aop_mermaid(graph)
    assert "<img" not in mm
    assert "subgraph pw_p1" in mm
    assert "#37;#37;" in mm
    assert "exact: p1 malicious=AOP:331" in mm
    assert "malicious" not in "\n".join(
        ln for ln in mm.splitlines() if not ln.strip().startswith("%%")
    )


def test_corona_unfolding_does_not_fallback_to_binding_proxy() -> None:
    """Electrostatic binding scores must not populate the Protein Corona Unfolding MIE node."""
    scorecard = build_endpoint_scorecard(
        nanoparticle=_synthetic_np(),
        corona_result={"debye_length_nm": 0.78, "electrostatic_attraction_score": 1.4},
    )
    graph = build_oecd_aop_graph(scorecard=scorecard)
    by_id = {n.node_id: n for n in graph.nodes}
    assert by_id["corona_unfolding"].provenance is ProvenanceBadge.NOT_MODELED
    assert by_id["corona_unfolding"].value is None


def test_ood_check_matching_is_token_based_and_edges_never_measured() -> None:
    chk = VerificationCheck(
        check_name="blood_compat",
        status=CheckStatus.FAIL,
        mechanism="synthetic",
        trigger_condition="synthetic",
        scientific_rationale="synthetic",
        measured_vs_threshold="x",
    )
    graph = build_oecd_aop_graph(qc_checks=[chk])
    assert graph.refused is False
    for node in graph.nodes:
        assert node.provenance is ProvenanceBadge.NOT_MODELED
        assert node.value is None
    for edge in graph.edges:
        assert edge.provenance is not ProvenanceBadge.MEASURED


def test_aop_wiki_refs_manifest_loads_cleanly_and_excludes_restricted_entries() -> None:
    """Verified AOP-Wiki manifest loads with expected partial/null mappings and no ARR entries."""
    import yaml

    raw_manifest = yaml.safe_load(
        Path("data/manifests/aop_wiki_refs.yaml").read_text(encoding="utf-8")
    )
    catalog = load_aop_wiki_refs()
    assert catalog.verified_on == raw_manifest["verified_on"]
    assert "AOP-Wiki" in catalog.citation_format

    assert catalog.pathway_mapping_types == {
        "fenton_ros_cytotoxicity": AOPWikiMappingType.PARTIAL,
        "lysosomal_inflammation": AOPWikiMappingType.PARTIAL,
        "corona_immunotoxicity": None,
        "colloidal_aggregation": None,
        "hyperthermia_safety": None,
    }

    assert [r.ref_id for r in catalog.pathway_refs["fenton_ros_cytotoxicity"]] == [
        "AOP:331",
        "AOP:326",
    ]
    assert [r.ref_id for r in catalog.pathway_refs["lysosomal_inflammation"]] == [
        "AOP:144",
        "AOP:173",
        "AOP:257",
    ]
    for unmapped in ("corona_immunotoxicity", "colloidal_aggregation", "hyperthermia_safety"):
        assert catalog.pathway_refs[unmapped] == ()

    expected_node_events = {
        "fenton_ros_generation": ["Event:1115"],
        "lipid_peroxidation": ["Event:1392", "Event:1445"],
        "cytotoxicity_ao": ["Event:55"],
        "lysosomal_overload": ["Event:1539", "Event:831"],
        "lysosomal_membrane_disruption": ["Event:898"],
        "inflammation_ao": ["Event:1493", "Event:1494", "Event:1496", "Event:1497"],
    }
    assert {k: [r.ref_id for r in v] for k, v in catalog.node_refs.items()} == expected_node_events

    all_refs = [r for refs in catalog.pathway_refs.values() for r in refs] + [
        r for refs in catalog.node_refs.values() for r in refs
    ]
    assert all(r.ref_id != "AOP:648" for r in all_refs)
    assert all(
        r.license is None or "all rights reserved" not in r.license.lower() for r in all_refs
    )
    assert all(r.mapping_type is AOPWikiMappingType.PARTIAL for r in all_refs)


def test_aop_graph_attaches_verified_pathway_and_node_refs() -> None:
    """Built graphs attach partial AOP/Event refs to mapped pathways and empty tuples elsewhere."""
    catalog = load_aop_wiki_refs()
    graph = build_oecd_aop_graph()
    assert graph.aop_wiki_verified_on == catalog.verified_on
    assert [r.ref_id for r in graph.pathway_refs["fenton_ros_cytotoxicity"]] == [
        "AOP:331",
        "AOP:326",
    ]
    assert [r.ref_id for r in graph.pathway_refs["lysosomal_inflammation"]] == [
        "AOP:144",
        "AOP:173",
        "AOP:257",
    ]
    assert graph.pathway_refs["corona_immunotoxicity"] == ()
    assert graph.pathway_refs["colloidal_aggregation"] == ()
    assert graph.pathway_refs["hyperthermia_safety"] == ()

    by_id = {n.node_id: n for n in graph.nodes}
    assert [r.ref_id for r in by_id["fenton_ros_generation"].aop_wiki_refs] == ["Event:1115"]
    assert [r.ref_id for r in by_id["lipid_peroxidation"].aop_wiki_refs] == [
        "Event:1392",
        "Event:1445",
    ]
    assert [r.ref_id for r in by_id["cytotoxicity_ao"].aop_wiki_refs] == ["Event:55"]
    assert [r.ref_id for r in by_id["lysosomal_overload"].aop_wiki_refs] == [
        "Event:1539",
        "Event:831",
    ]
    assert [r.ref_id for r in by_id["lysosomal_membrane_disruption"].aop_wiki_refs] == ["Event:898"]
    assert [r.ref_id for r in by_id["inflammation_ao"].aop_wiki_refs] == [
        "Event:1493",
        "Event:1494",
        "Event:1496",
        "Event:1497",
    ]
    for unmapped_node_id in (
        "corona_unfolding",
        "complement_activation",
        "immunotoxicity_ao",
        "colloidal_destabilization",
        "colloidal_aggregation",
        "altered_biodistribution_ao",
        "hyperthermia_sar",
        "hyperthermia_cem43",
        "thermal_tissue_injury_ao",
    ):
        assert by_id[unmapped_node_id].aop_wiki_refs == ()


def test_aop_wiki_ref_rejects_all_rights_reserved_and_malformed_ids(tmp_path: Path) -> None:
    """AOPWikiRef rejects excluded licences, malformed IDs, and bad URLs; loader fails loudly."""
    with pytest.raises(ValidationError, match="All Rights Reserved"):
        AOPWikiRef(
            ref_id="AOP:648",
            title="Restricted entry",
            url="https://aopwiki.org/aops/648",
            oecd_status="Under Development",
            license="All Rights Reserved",
            mapping_type=AOPWikiMappingType.PARTIAL,
            verified_on="2026-12-30",
        )

    for bad_id in ("AOP:abc", "KE:1115", "331", "Event:", "AOP:-1", "AOP:0", "AOP:0331"):
        with pytest.raises(ValidationError):
            AOPWikiRef(
                ref_id=bad_id,
                title="Malformed",
                url="https://aopwiki.org/aops/331",
                license="CC BY-SA",
                mapping_type=AOPWikiMappingType.PARTIAL,
                verified_on="2026-12-30",
            )

    for bad_url in (
        "https://aopwiki.org/events/331",
        "https://aopwiki.org/aops/999",
        "https://aopwiki.org/aops/331/",
        "http://aopwiki.org/aops/331",
    ):
        with pytest.raises(ValidationError, match="must equal"):
            AOPWikiRef(
                ref_id="AOP:331",
                title="Bad URL",
                url=bad_url,
                license="CC BY-SA",
                mapping_type=AOPWikiMappingType.PARTIAL,
                verified_on="2026-12-30",
            )

    with pytest.raises(ValidationError):
        AOPWikiRef(
            ref_id="AOP:331",
            title="Extra field",
            url="https://aopwiki.org/aops/331",
            license="CC BY-SA",
            mapping_type=AOPWikiMappingType.PARTIAL,
            verified_on="2026-12-30",
            unexpected="boom",  # type: ignore[call-arg]
        )

    valid_ref = AOPWikiRef(
        ref_id="AOP:331",
        title="Valid",
        url="https://aopwiki.org/aops/331",
        license="CC BY-SA",
        mapping_type=AOPWikiMappingType.PARTIAL,
        verified_on="2026-12-30",
    )
    with pytest.raises(ValidationError):
        valid_ref.title = "mutated"  # type: ignore[misc]

    with pytest.raises(FileNotFoundError):
        load_aop_wiki_refs(tmp_path / "missing_aop_wiki_refs.yaml")

    bad_manifest = tmp_path / "bad_arr.yaml"
    bad_manifest.write_text(
        """
schema_version: 1
verified_on: "2026-12-30"
source:
  citation_format: "AOP-Wiki"
citation_policy:
  allowed_licenses: ["CC BY-SA"]
  excluded_licenses: ["All Rights Reserved"]
pathways:
  demo:
    mapping_type: partial
    aops:
      - aop_id: 648
        title: "Restricted"
        url: "https://aopwiki.org/aops/648"
        oecd_status: "Under Development"
        license: "All Rights Reserved"
    events: []
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="excluded licence"):
        load_aop_wiki_refs(bad_manifest)

    missing_lic_manifest = tmp_path / "missing_lic.yaml"
    missing_lic_manifest.write_text(
        """
schema_version: 1
verified_on: "2026-12-30"
source:
  citation_format: "AOP-Wiki"
citation_policy:
  allowed_licenses: ["CC BY-SA"]
  excluded_licenses: ["All Rights Reserved"]
pathways:
  demo:
    mapping_type: partial
    aops:
      - aop_id: 331
        title: "Missing licence"
        url: "https://aopwiki.org/aops/331"
        oecd_status: "Under Review"
        license: null
    events: []
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must declare a licence"):
        load_aop_wiki_refs(missing_lic_manifest)

    def _write_manifest(name: str, body: str) -> Path:
        p = tmp_path / name
        p.write_text(body.strip() + "\n", encoding="utf-8")
        return p

    with pytest.raises(ValueError, match="invalid YAML"):
        load_aop_wiki_refs(_write_manifest("broken.yaml", "pathways: [unclosed"))

    with pytest.raises(ValueError, match="mapping_type=null"):
        load_aop_wiki_refs(
            _write_manifest(
                "null_with_ref.yaml",
                """
schema_version: 1
verified_on: "2026-12-30"
source: {citation_format: "AOP-Wiki"}
pathways:
  demo:
    mapping_type: null
    aops: [{aop_id: 331, title: "X", url: "https://aopwiki.org/aops/331"}]
    events: []
""",
            )
        )

    with pytest.raises(TypeError, match="integer 'aop_id'"):
        load_aop_wiki_refs(
            _write_manifest(
                "bool_id.yaml",
                """
schema_version: 1
verified_on: "2026-12-30"
source: {citation_format: "AOP-Wiki"}
pathways:
  demo:
    mapping_type: partial
    aops: [{aop_id: true, title: "X", url: "https://aopwiki.org/aops/1"}]
    events: []
""",
            )
        )

    with pytest.raises(TypeError, match="allowed_licenses"):
        load_aop_wiki_refs(
            _write_manifest(
                "scalar_policy.yaml",
                """
schema_version: 1
verified_on: "2026-12-30"
source: {citation_format: "AOP-Wiki"}
citation_policy:
  allowed_licenses: "CC BY-SA"
pathways:
  demo: {mapping_type: null, aops: [], events: []}
""",
            )
        )

    with pytest.raises(ValueError, match="not in allowed_licenses"):
        load_aop_wiki_refs(
            _write_manifest(
                "unlisted_lic.yaml",
                """
schema_version: 1
verified_on: "2026-12-30"
source: {citation_format: "AOP-Wiki"}
citation_policy:
  allowed_licenses: ["CC BY-SA"]
pathways:
  demo:
    mapping_type: partial
    aops: [{aop_id: 331, title: "X", url: "https://aopwiki.org/aops/331", license: "Proprietary"}]
    events: []
""",
            )
        )

    with pytest.raises(ValueError, match="excluded licence"):
        load_aop_wiki_refs(
            _write_manifest(
                "excluded_ev_lic.yaml",
                """
schema_version: 1
verified_on: "2026-12-30"
source: {citation_format: "AOP-Wiki"}
citation_policy:
  allowed_licenses: ["CC BY-SA"]
  excluded_licenses: ["All Rights Reserved"]
pathways:
  demo:
    mapping_type: partial
    aops: [{aop_id: 331, title: "X", url: "https://aopwiki.org/aops/331", license: "CC BY-SA"}]
    events:
      - event_id: 1115
        title: "Restricted event"
        url: "https://aopwiki.org/events/1115"
        maps_to_node_id: "fenton_ros_generation"
        license: "All Rights Reserved"
""",
            )
        )


def test_markdown_and_mermaid_render_verified_aop_wiki_section() -> None:
    """Markdown lists verified AOPs/statuses/unmapped pathways; Mermaid stays clean and valid."""
    catalog = load_aop_wiki_refs()
    graph = build_oecd_aop_graph()
    md = render_aop_markdown(graph)
    mermaid = render_aop_mermaid(graph)

    assert (
        f"## Verified AOP-Wiki References (CC BY-SA metadata only; verified {catalog.verified_on})"
        in md
    )
    for aop_id in ("AOP:331", "AOP:326", "AOP:144", "AOP:173", "AOP:257"):
        assert f"[`{aop_id}`]" in md
    for status in ("Under Review", "WPHA/WNT Endorsed", "Under Development"):
        assert status in md
    assert "CC BY-SA" in md
    assert "| `fenton_ros_cytotoxicity` | `partial` |" in md
    assert "| `lysosomal_inflammation` | `partial` |" in md
    for unmapped in ("corona_immunotoxicity", "colloidal_aggregation", "hyperthermia_safety"):
        assert f"| `{unmapped}` | `null` | no verified AOP-Wiki match | - | - |" in md
    assert "not endorsed by the OECD" in md
    assert "no unverified AOP-Wiki IDs" in md
    assert "AOP:648" not in md

    assert mermaid.startswith("flowchart LR")
    assert "https://" not in mermaid
    assert "AOP:648" not in mermaid


def test_toxicity_aop_has_no_heavy_scientific_imports() -> None:
    """Importing and running toxicity.aop loads none of numpy/scipy/sklearn/shap/rdkit."""
    code = (
        "import json, sys; "
        "from nanotox_workbench.toxicity import aop; "
        "g = aop.build_oecd_aop_graph(); "
        "aop.render_aop_markdown(g); "
        "aop.render_aop_mermaid(g); "
        "heavy = [m for m in ('numpy', 'scipy', 'sklearn', 'shap', 'rdkit') if m in sys.modules]; "
        "print(json.dumps({'heavy': heavy, 'verified_on': g.aop_wiki_verified_on}))"
    )
    import os

    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    sub_env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, [src_dir, os.environ.get("PYTHONPATH", "")])),
    }
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=sub_env,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["heavy"] == []
    assert payload["verified_on"] == load_aop_wiki_refs().verified_on


def test_default_aop_wiki_refs_path_uses_bundled_resource_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When repo/CWD manifests are absent, _default_aop_wiki_refs_path resolves wheel resource."""
    import importlib.resources

    from nanotox_workbench.toxicity import aop as aop_mod

    fake_data = tmp_path / "_data"
    fake_data.mkdir()
    fake_manifest = fake_data / "aop_wiki_refs.yaml"
    fake_manifest.write_text("schema_version: 1\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(aop_mod, "__file__", str(tmp_path / "pkg" / "toxicity" / "aop.py"))
    monkeypatch.setattr(importlib.resources, "files", lambda pkg: tmp_path)
    assert aop_mod._default_aop_wiki_refs_path() == fake_manifest


@pytest.mark.parametrize(
    ("body", "exc_type", "pattern"),
    [
        ("- just_a_list", TypeError, "YAML mapping"),
        (
            "verified_on: ''\nsource: {citation_format: x}\npathways: {d: {mapping_type: null, aops: [], events: []}}",
            ValueError,
            "verified_on",
        ),
        ("verified_on: '2026-12-30'\nsource: bad\npathways: {}", TypeError, "source"),
        (
            "verified_on: '2026-12-30'\nsource: {citation_format: ''}\npathways: {}",
            ValueError,
            "citation_format",
        ),
        (
            "verified_on: '2026-12-30'\nsource: {citation_format: x}\ncitation_policy: bad\npathways: {}",
            TypeError,
            "citation_policy",
        ),
        (
            "verified_on: '2026-12-30'\nsource: {citation_format: x}\ncitation_policy: {excluded_licenses: bad}\npathways: {}",
            TypeError,
            "excluded_licenses",
        ),
        (
            "verified_on: '2026-12-30'\nsource: {citation_format: x}\npathways: {}",
            ValueError,
            "non-empty 'pathways'",
        ),
        (
            "verified_on: '2026-12-30'\nsource: {citation_format: x}\npathways: {d: bad}",
            TypeError,
            "mapping",
        ),
        (
            "verified_on: '2026-12-30'\nsource: {citation_format: x}\npathways: {d: {mapping_type: null, aops: bad, events: []}}",
            TypeError,
            "list fields",
        ),
        (
            "verified_on: '2026-12-30'\nsource: {citation_format: x}\npathways: {d: {mapping_type: partial, aops: [bad], events: []}}",
            TypeError,
            "AOP entry",
        ),
        (
            "verified_on: '2026-12-30'\nsource: {citation_format: x}\npathways: {d: {mapping_type: partial, aops: [], events: [bad]}}",
            TypeError,
            "Event entry",
        ),
        (
            "verified_on: '2026-12-30'\nsource: {citation_format: x}\npathways: {d: {mapping_type: partial, aops: [], events: [{event_id: true, title: x, url: 'https://aopwiki.org/events/1', maps_to_node_id: a}]}}",
            TypeError,
            "integer 'event_id'",
        ),
        (
            "verified_on: '2026-12-30'\nsource: {citation_format: x}\npathways: {d: {mapping_type: partial, aops: [], events: [{event_id: 1, title: x, url: 'https://aopwiki.org/events/1', maps_to_node_id: ''}]}}",
            ValueError,
            "maps_to_node_id",
        ),
        (
            "verified_on: '2026-12-30'\nsource: {citation_format: x}\npathways: {d: {mapping_type: partial, aops: [], events: [{event_id: 1, title: x, url: 'https://aopwiki.org/events/1', maps_to_node_id: a, license: 123}]}}",
            ValueError,
            "non-empty string",
        ),
    ],
)
def test_aop_wiki_loader_rejects_malformed_manifests(
    tmp_path: Path, body: str, exc_type: type[Exception], pattern: str
) -> None:
    p = tmp_path / "bad_manifest.yaml"
    p.write_text(body + "\n", encoding="utf-8")
    with pytest.raises(exc_type, match=pattern):
        load_aop_wiki_refs(p)
