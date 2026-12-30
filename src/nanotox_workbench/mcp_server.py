"""MCP server exposing the nanotoxicity-workbench tools as typed JSON endpoints.

Heavy scientific dependencies (NumPy, SciPy, scikit-learn, RDKit, SHAP) and
domain submodules are imported lazily inside each tool handler so the MCP stdio
``initialize`` handshake stays well under client startup timeouts.
"""

import dataclasses
import functools
import importlib
import sys
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel, ValidationError

try:
    from mcp.server.mcpserver import MCPServer
except ModuleNotFoundError:  # mcp 1.x fallback before FastMCP -> MCPServer rename in 2.0
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]

SERVER_NAME = "nanotoxicity-workbench"
TOOL_NAMES: tuple[str, ...] = (
    "analyze_np_geometry",
    "analyze_ligand_sterics",
    "qc_characterization_bundle",
    "run_leakage_safe_mva",
    "screen_corona_interface",
    "generate_toxicity_scorecard",
    "qc_xps_ftir",
    "qc_vsm_magnetometry",
    "plan_remote_gpu_worker",
    "generate_oecd_aop_report",
)


def _jsonable(obj: Any) -> Any:
    """Recursively convert models, dataclasses, enums and numpy values to JSON types."""
    if isinstance(obj, BaseModel):
        return _jsonable(obj.model_dump(mode="json"))
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _jsonable(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple | set | frozenset):
        return [_jsonable(v) for v in obj]
    np_mod = sys.modules.get("numpy")
    if np_mod is not None:
        if isinstance(obj, np_mod.ndarray):
            return _jsonable(obj.tolist())
        if isinstance(obj, np_mod.generic):
            return _jsonable(obj.item())
    if hasattr(obj, "value") and not isinstance(obj, str | int | float | bool):
        return _jsonable(obj.value)
    return obj


def _resolve(module: str, names: Sequence[str]) -> Callable[..., Any]:
    """Lazily import ``module`` and return the first callable present in ``names``."""
    mod = importlib.import_module(module)
    for name in names:
        func = getattr(mod, name, None)
        if callable(func):
            return func
    msg = f"{module} exposes none of {list(names)}"
    raise AttributeError(msg)


def _structured_errors(func: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """Return invalid input as a structured error payload instead of raising."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return func(*args, **kwargs)
        except ValidationError as exc:
            details = [
                {"loc": [str(p) for p in err["loc"]], "msg": err["msg"], "type": err["type"]}
                for err in exc.errors()
            ]
            return {"error": {"type": "invalid_input", "message": str(exc), "details": details}}
        except (ValueError, TypeError, KeyError, AttributeError, RuntimeError, OSError) as exc:
            return {"error": {"type": "invalid_input", "message": str(exc), "details": []}}

    return wrapper


def analyze_np_geometry(
    core_radii_nm: list[float],
    weights: list[float] | None = None,
    density_g_cm3: float | None = None,
    layers: list[dict[str, Any]] | None = None,
    pinhole_threshold_nm: float | None = None,
    core_radius_nm: float | None = None,
    open_porosity_fraction: float = 1.0,
) -> dict[str, Any]:
    """Polydisperse surface-to-volume ratio and, optionally, the exposed core fraction."""
    from nanotox_workbench.geometry import (
        compute_exposed_core_fraction,
        compute_sav_polydisperse,
    )
    from nanotox_workbench.schemas.nanoparticle import LayerSpec

    sav = compute_sav_polydisperse(core_radii_nm, weights=weights, density_g_cm3=density_g_cm3)
    result: dict[str, Any] = {"sav": _jsonable(sav), "exposed_core_fraction": None}
    if layers is not None and pinhole_threshold_nm is not None:
        layer_specs = [LayerSpec.model_validate(layer) for layer in layers]
        result["exposed_core_fraction"] = float(
            compute_exposed_core_fraction(
                layer_specs,
                pinhole_threshold_nm=pinhole_threshold_nm,
                core_radius_nm=core_radius_nm,
                open_porosity_fraction=open_porosity_fraction,
            )
        )
    return result


def analyze_ligand_sterics(
    ligand: dict[str, Any],
    n_conformers: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Conformer, Flory-regime and charge analysis for a LigandSpec payload."""
    from nanotox_workbench.ligands.sterics import analyze_ligand_spec
    from nanotox_workbench.schemas.nanoparticle import LigandSpec

    spec = LigandSpec.model_validate(ligand)
    return _jsonable(analyze_ligand_spec(spec, n_conformers=n_conformers, seed=seed))


def qc_characterization_bundle(
    xrd_observed_two_theta_deg: float | None = None,
    xrd_declared_source: str | None = None,
    dls_record: dict[str, Any] | None = None,
    tem_record: dict[str, Any] | None = None,
    bioassay_record: dict[str, Any] | None = None,
    has_absorbance_control: bool = False,
    has_fluorescence_control: bool = False,
) -> dict[str, Any]:
    """Run the applicable characterization QC checks; skipped modalities are listed."""
    from nanotox_workbench.characterization.qc import (
        check_bioassay_interference,
        check_dls_vs_tem_delta,
        check_xrd_wavelength_consistency,
    )
    from nanotox_workbench.schemas.characterization import (
        BioassayRecord,
        DLSZetaRecord,
        TEMRecord,
    )

    checks: list[Any] = []
    skipped: list[str] = []
    if xrd_observed_two_theta_deg is not None and xrd_declared_source is not None:
        checks.append(
            check_xrd_wavelength_consistency(xrd_observed_two_theta_deg, xrd_declared_source)
        )
    else:
        skipped.append("xrd_wavelength_consistency")
    if dls_record is not None and tem_record is not None:
        checks.append(
            check_dls_vs_tem_delta(
                DLSZetaRecord.model_validate(dls_record),
                TEMRecord.model_validate(tem_record),
            )
        )
    else:
        skipped.append("dls_vs_tem_delta")
    if bioassay_record is not None:
        checks.append(
            check_bioassay_interference(
                BioassayRecord.model_validate(bioassay_record),
                has_absorbance_control=has_absorbance_control,
                has_fluorescence_control=has_fluorescence_control,
            )
        )
    else:
        skipped.append("bioassay_interference")
    return {"checks": _jsonable(checks), "skipped": skipped}


def run_leakage_safe_mva(
    X: list[list[float]],
    y: list[float],
    groups: list[str],
    n_components: int = 2,
    n_splits: int = 5,
    n_permutations: int = 100,
    seed: int = 42,
    feature_names: list[str] | None = None,
    sample_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Grouped-CV PLS with in-fold scaling, VIP, permutation test and a leakage audit."""
    import numpy as np

    from nanotox_workbench.mva.modeling import audit_replicate_leakage, fit_leakage_safe_pls

    result = fit_leakage_safe_pls(
        np.asarray(X, dtype=float),
        np.asarray(y, dtype=float),
        groups,
        n_components=n_components,
        n_splits=n_splits,
        n_permutations=n_permutations,
        seed=seed,
        feature_names=feature_names,
        sample_ids=sample_ids,
    )
    ids = sample_ids if sample_ids is not None else [f"s{i}" for i in range(len(y))]
    audits = [
        audit_replicate_leakage(ids, groups, train_idx, val_idx)
        for train_idx, val_idx in zip(
            result.fold_train_indices, result.fold_val_indices, strict=True
        )
    ]
    return {"model": _jsonable(result), "fold_leakage_audits": _jsonable(audits)}


def screen_corona_interface(payload: dict[str, Any]) -> dict[str, Any]:
    """Protein-corona interface screening (module imported lazily)."""
    func = _resolve(
        "nanotox_workbench.corona.interface",
        ("screen_corona_interface", "screen_interface", "screen_corona"),
    )
    return _jsonable(func(**payload))


def generate_toxicity_scorecard(payload: dict[str, Any]) -> dict[str, Any]:
    """Endpoint toxicity scorecard with provenance badges (module imported lazily)."""
    func = _resolve("nanotox_workbench.toxicity.scorecard", ("build_endpoint_scorecard",))
    return _jsonable(func(**payload))


@_structured_errors
def qc_xps_ftir(
    xps_record: dict[str, Any] | None = None,
    reference_shell_thickness_nm: float | None = None,
    expected_fe2_fe3_ratio: float | None = None,
    ftir_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """XPS shell-attenuation, Fe 2p oxidation, C 1s calibration and FTIR ligand-binding QC."""
    from nanotox_workbench.characterization.xps_ftir import (
        check_ftir_ligand_binding,
        check_xps_c1s_calibration,
        check_xps_fe_oxidation_ratio,
        check_xps_shell_attenuation,
    )
    from nanotox_workbench.schemas.surface_spectroscopy import FTIRRecord, XPSRecord
    from nanotox_workbench.schemas.verification import ProvenanceBadge

    checks: list[Any] = []
    skipped: list[str] = []
    if xps_record is not None:
        xps = XPSRecord.model_validate(xps_record)
        if reference_shell_thickness_nm is not None:
            checks.append(check_xps_shell_attenuation(xps, reference_shell_thickness_nm))
        else:
            skipped.append("xps_shell_attenuation")
        if expected_fe2_fe3_ratio is not None:
            checks.append(check_xps_fe_oxidation_ratio(xps, expected_ratio=expected_fe2_fe3_ratio))
        else:
            checks.append(check_xps_fe_oxidation_ratio(xps))
        checks.append(check_xps_c1s_calibration(xps))
    else:
        skipped.extend(["xps_shell_attenuation", "xps_fe_oxidation_ratio", "xps_c1s_calibration"])
    if ftir_record is not None:
        checks.append(check_ftir_ligand_binding(FTIRRecord.model_validate(ftir_record)))
    else:
        skipped.append("ftir_ligand_binding")
    return {
        "checks": _jsonable(checks),
        "skipped": skipped,
        "provenance_badge": ProvenanceBadge.MEASURED.value,
    }


@_structured_errors
def qc_vsm_magnetometry(
    vsm_record: dict[str, Any],
    core_diameter_nm: float | None = None,
    shell_thickness_nm: float | None = None,
    shell_material: str | None = None,
) -> dict[str, Any]:
    """VSM hysteresis (Mr/Ms, superparamagnetism) and optional core-mass dilution QC."""
    from nanotox_workbench.characterization.vsm import (
        analyze_vsm_hysteresis,
        check_vsm_core_mass_dilution,
    )
    from nanotox_workbench.schemas.magnetometry import VSMRecord
    from nanotox_workbench.schemas.verification import ProvenanceBadge

    record = VSMRecord.model_validate(vsm_record)
    analysis = analyze_vsm_hysteresis(record)
    checks: list[Any] = [analysis.check]
    skipped: list[str] = []
    if core_diameter_nm is not None and shell_thickness_nm is not None and shell_material:
        checks.append(
            check_vsm_core_mass_dilution(
                record,
                core_diameter_nm=core_diameter_nm,
                shell_thickness_nm=shell_thickness_nm,
                shell_material=shell_material,
            )
        )
    else:
        skipped.append("vsm_core_mass_dilution")
    return {
        "remanence_ratio": analysis.remanence_ratio,
        "superparamagnetic": analysis.superparamagnetic,
        "checks": _jsonable(checks),
        "skipped": skipped,
        "provenance_badge": ProvenanceBadge.MEASURED.value,
    }


@_structured_errors
def plan_remote_gpu_worker(
    backend: str,
    config: dict[str, Any],
    folding_tool: str,
    input_sha256: dict[str, str],
    timeout_s: int = 3600,
    min_vram_gb: float | None = None,
    available_vram_gb: float | None = None,
    folding_options: dict[str, Any] | None = None,
    relaxation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Dry-run plan for an SSH+Docker or Slurm GPU job; never opens a connection."""
    from nanotox_workbench.schemas.verification import ProvenanceBadge
    from nanotox_workbench.workers.remote import (
        FoldingRuntimeOptions,
        OpenMMRelaxationConfig,
        SlurmConfig,
        SlurmWorkerAdapter,
        SSHDockerConfig,
        SSHDockerWorkerAdapter,
    )

    relax = OpenMMRelaxationConfig.model_validate(relaxation) if relaxation else None
    options = FoldingRuntimeOptions.model_validate(folding_options) if folding_options else None
    adapter: SSHDockerWorkerAdapter | SlurmWorkerAdapter
    if backend == "ssh_docker":
        adapter = SSHDockerWorkerAdapter(SSHDockerConfig.model_validate(config))
    elif backend == "slurm":
        adapter = SlurmWorkerAdapter(SlurmConfig.model_validate(config))
    else:
        msg = f"backend must be 'ssh_docker' or 'slurm', got {backend!r}"
        raise ValueError(msg)
    request = adapter.build_request(
        folding_tool,
        input_sha256,
        timeout_s=timeout_s,
        min_vram_gb=min_vram_gb,
        relaxation=relax,
    )
    spec = adapter.build_spec(
        request,
        folding_options=options,
        relaxation=relax,
        available_vram_gb=available_vram_gb,
        dry_run=True,
    )
    return {
        "dry_run": True,
        "backend": backend,
        "spec": _jsonable(spec),
        "checks": _jsonable([spec.vram_check]),
        "provenance_badge": ProvenanceBadge.UNAVAILABLE.value,
    }


@_structured_errors
def generate_oecd_aop_report(
    payload: dict[str, Any] | None = None,
    sample_id: str | None = None,
    out_of_domain: bool = False,
    refusal_reason: str | None = None,
) -> dict[str, Any]:
    """OECD AOP graph with provenance badges, Markdown/Mermaid renders and an OOD refusal guard."""
    from nanotox_workbench.toxicity.aop import (
        build_oecd_aop_graph,
        render_aop_markdown,
        render_aop_mermaid,
    )
    from nanotox_workbench.toxicity.scorecard import build_endpoint_scorecard

    scorecard = build_endpoint_scorecard(**payload) if payload else None
    graph = build_oecd_aop_graph(
        scorecard=scorecard,
        sample_id=sample_id,
        out_of_domain=out_of_domain,
        refusal_reason=refusal_reason,
    )
    return {
        "graph": _jsonable(graph),
        "checks": _jsonable(graph.checks),
        "refused": graph.refused,
        "node_provenance": {node.node_id: node.provenance.value for node in graph.nodes},
        "markdown": render_aop_markdown(graph),
        "mermaid": render_aop_mermaid(graph),
    }


_TOOL_FUNCS: tuple[Callable[..., dict[str, Any]], ...] = (
    analyze_np_geometry,
    analyze_ligand_sterics,
    qc_characterization_bundle,
    run_leakage_safe_mva,
    screen_corona_interface,
    generate_toxicity_scorecard,
    qc_xps_ftir,
    qc_vsm_magnetometry,
    plan_remote_gpu_worker,
    generate_oecd_aop_report,
)


def build_server() -> MCPServer:
    """Create an MCPServer with the ten tools registered."""
    server = MCPServer(SERVER_NAME)
    for func in _TOOL_FUNCS:
        server.tool(name=func.__name__)(func)
    return server


def main() -> None:
    """Run the MCP server over stdio."""
    build_server().run()


if __name__ == "__main__":
    main()
