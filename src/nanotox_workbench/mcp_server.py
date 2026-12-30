"""MCP server exposing the v0.1 nanotoxicity-workbench tools as typed JSON endpoints."""

import dataclasses
import importlib
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel

from nanotox_workbench.characterization.qc import (
    check_bioassay_interference,
    check_dls_vs_tem_delta,
    check_xrd_wavelength_consistency,
)
from nanotox_workbench.geometry import (
    compute_exposed_core_fraction,
    compute_sav_polydisperse,
)
from nanotox_workbench.ligands.sterics import analyze_ligand_spec
from nanotox_workbench.mva.modeling import audit_replicate_leakage, fit_leakage_safe_pls
from nanotox_workbench.schemas.characterization import (
    BioassayRecord,
    DLSZetaRecord,
    TEMRecord,
)
from nanotox_workbench.schemas.nanoparticle import LayerSpec, LigandSpec

SERVER_NAME = "nanotoxicity-workbench"
TOOL_NAMES: tuple[str, ...] = (
    "analyze_np_geometry",
    "analyze_ligand_sterics",
    "qc_characterization_bundle",
    "run_leakage_safe_mva",
    "screen_corona_interface",
    "generate_toxicity_scorecard",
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
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.generic):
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


_TOOL_FUNCS: tuple[Callable[..., dict[str, Any]], ...] = (
    analyze_np_geometry,
    analyze_ligand_sterics,
    qc_characterization_bundle,
    run_leakage_safe_mva,
    screen_corona_interface,
    generate_toxicity_scorecard,
)


def build_server() -> MCPServer:
    """Create an MCPServer with the six v0.1 tools registered."""
    server = MCPServer(SERVER_NAME)
    for func in _TOOL_FUNCS:
        server.tool(name=func.__name__)(func)
    return server


def main() -> None:
    """Run the MCP server over stdio."""
    build_server().run()


if __name__ == "__main__":
    main()
