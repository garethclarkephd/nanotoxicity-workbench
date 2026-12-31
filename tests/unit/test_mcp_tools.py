# new-file: mcp server has no existing tests
"""Smoke tests for the MCP server tool registry and plugin manifest."""

import asyncio
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from nanotox_workbench.mcp_server import build_server

EXPECTED_TOOLS = {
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
}
PLUGIN_PATH = Path(__file__).resolve().parents[2] / "plugin.json"
_SUBPROC_ENV = {
    **os.environ,
    "PYTHONPATH": os.pathsep.join(
        filter(None, [str(PLUGIN_PATH.parent / "src"), os.environ.get("PYTHONPATH", "")])
    ),
}


def test_build_server_registers_exactly_ten_tools() -> None:
    tools = asyncio.run(build_server().list_tools())
    assert {tool.name for tool in tools} == EXPECTED_TOOLS
    assert len(tools) == len(EXPECTED_TOOLS) == 10


def test_plugin_manifest_and_mcp_config() -> None:
    from nanotox_workbench import __version__

    manifest = json.loads(PLUGIN_PATH.read_text(encoding="utf-8"))
    assert manifest["name"] == "nanotoxicity-workbench"
    assert manifest["version"] == __version__
    assert manifest["license"] == "Apache-2.0"
    # Antigravity ignores unknown manifest fields, so a server declared here would never load.
    assert not {"server", "tools"} & set(manifest)
    assert (PLUGIN_PATH.parent / manifest["logo"]).is_file()
    assert len(list(PLUGIN_PATH.parent.glob("skills/*/SKILL.md"))) == 6
    config = json.loads((PLUGIN_PATH.parent / "mcp_config.json").read_text(encoding="utf-8"))
    server = config["mcpServers"]["nanotox"]
    assert server["args"][-1] == "nanotox_workbench.mcp_server"
    assert "${PLUGIN_ROOT}" in server["args"]


def _unwrap_structured(result: object) -> dict:
    """Extract structured dict payload across both mcp 2.x and mcp 1.x call_tool outputs."""
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        return structured
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
        return result[1]
    if isinstance(result, list) and result and hasattr(result[0], "text"):
        parsed = json.loads(result[0].text)
        if isinstance(parsed, dict):
            return parsed
    raise AssertionError(f"unexpected call_tool return shape: {result!r}")


def test_analyze_np_geometry_end_to_end() -> None:
    payload = {
        "core_radii_nm": [4.0, 5.0, 6.0, 5.5, 4.5],
        "density_g_cm3": 5.2,
    }
    result = asyncio.run(build_server().call_tool("analyze_np_geometry", payload))
    data = _unwrap_structured(result)
    assert isinstance(data, dict)
    sav = data["sav"]["sa_to_volume_per_nm"]
    assert isinstance(sav, float)
    assert math.isfinite(sav)
    assert sav > 0.0
    json.dumps(data)


def _call(name: str, payload: dict) -> dict:
    result = asyncio.run(build_server().call_tool(name, payload))
    data = _unwrap_structured(result)
    assert isinstance(data, dict)
    json.dumps(data)
    return data


_XPS = {
    "data_origin": "unit_test_synthetic",
    "pass_energy_eV": 20.0,
    "sampling_depth_nm": 6.0,
    "imfp_nm": 2.0,
    "c1s_observed_eV": 284.8,
    "core_peak_area": 100.0 * math.exp(-1.0),
    "core_reference_peak_area": 100.0,
    "fe2_peak_area": 50.0,
    "fe3_peak_area": 100.0,
}
_VSM = {
    "data_origin": "unit_test_synthetic",
    "temperature_K": 300.0,
    "max_field_T": 2.0,
    "mass_normalization_basis": "total_np_mass",
    "Ms_emu_per_g": 60.0,
    "Mr_emu_per_g": 0.5,
    "Hc_Oe": 5.0,
}


def test_qc_xps_ftir_happy_path() -> None:
    data = _call("qc_xps_ftir", {"xps_record": _XPS, "reference_shell_thickness_nm": 2.0})
    assert data["provenance_badge"] == "measured"
    names = {c["check_name"] for c in data["checks"]}
    assert len(names) == 3
    assert all(c["status"] in {"pass", "warn", "fail"} for c in data["checks"])
    assert data["skipped"] == ["ftir_ligand_binding"]


def test_qc_xps_ftir_invalid_input_is_structured_error() -> None:
    data = _call("qc_xps_ftir", {"xps_record": {"pass_energy_eV": -1}})
    assert data["error"]["type"] == "invalid_input"
    assert data["error"]["details"]


def test_qc_vsm_magnetometry_happy_path() -> None:
    data = _call(
        "qc_vsm_magnetometry",
        {
            "vsm_record": _VSM,
            "core_diameter_nm": 10.0,
            "shell_thickness_nm": 5.0,
            "shell_material": "SiO2",
        },
    )
    assert data["provenance_badge"] == "measured"
    assert data["superparamagnetic"] is True
    assert len(data["checks"]) == 2
    assert data["skipped"] == []


def test_qc_vsm_magnetometry_invalid_input_is_structured_error() -> None:
    data = _call("qc_vsm_magnetometry", {"vsm_record": {**_VSM, "Mr_emu_per_g": 999.0}})
    assert data["error"]["type"] == "invalid_input"


def test_plan_remote_gpu_worker_happy_path_is_dry_run() -> None:
    data = _call(
        "plan_remote_gpu_worker",
        {
            "backend": "ssh_docker",
            "config": {"host": "gpu.example.org", "user": "researcher"},
            "folding_tool": "boltz",
            "input_sha256": {"corona.fasta": "a" * 64},
            "available_vram_gb": 80.0,
        },
    )
    assert data["dry_run"] is True
    assert data["spec"]["dry_run"] is True
    assert data["checks"][0]["status"] in {"pass", "warn", "fail"}
    assert data["provenance_badge"] == "unavailable"


def test_plan_remote_gpu_worker_invalid_input_is_structured_error() -> None:
    bad_host = _call(
        "plan_remote_gpu_worker",
        {
            "backend": "ssh_docker",
            "config": {"host": "gpu.example.org; rm -rf /", "user": "researcher"},
            "folding_tool": "boltz",
            "input_sha256": {"corona.fasta": "a" * 64},
        },
    )
    assert bad_host["error"]["type"] == "invalid_input"
    bad_backend = _call(
        "plan_remote_gpu_worker",
        {"backend": "ftp", "config": {}, "folding_tool": "boltz", "input_sha256": {}},
    )
    assert bad_backend["error"]["type"] == "invalid_input"


def test_generate_oecd_aop_report_happy_path() -> None:
    data = _call("generate_oecd_aop_report", {"sample_id": "mcp-sample"})
    assert data["graph"]["sample_id"] == "mcp-sample"
    assert data["node_provenance"]
    assert data["refused"] is False
    assert "flowchart" in data["mermaid"] or "graph" in data["mermaid"]
    assert data["markdown"]


def test_generate_oecd_aop_report_invalid_input_is_structured_error() -> None:
    data = _call("generate_oecd_aop_report", {"payload": {"not_a_param": 1}})
    assert data["error"]["type"] == "invalid_input"


def test_mcp_server_import_defers_heavy_scientific_modules() -> None:
    """Importing mcp_server and building the server must not eagerly load heavy deps."""
    probe = (
        "import json, sys; "
        "import nanotox_workbench.mcp_server as m; "
        "m.build_server(); "
        "heavy = ["
        "'numpy', 'scipy', 'sklearn', 'rdkit', 'shap', "
        "'nanotox_workbench.geometry', 'nanotox_workbench.ligands', "
        "'nanotox_workbench.mva', 'nanotox_workbench.characterization', "
        "'nanotox_workbench.corona', 'nanotox_workbench.toxicity', "
        "'nanotox_workbench.workers'"
        "]; "
        "loaded = [mod for mod in heavy if mod in sys.modules]; "
        "print(json.dumps(loaded))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
        env=_SUBPROC_ENV,
    )
    assert json.loads(proc.stdout.strip()) == []


def test_mcp_stdio_handshake_lists_ten_tools() -> None:
    """Stdio initialize + tools/list handshake must work without loading heavy modules."""
    proc = subprocess.Popen(
        [sys.executable, "-m", "nanotox_workbench.mcp_server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_SUBPROC_ENV,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        init_req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "pytest", "version": "0.1"},
            },
        }
        proc.stdin.write(json.dumps(init_req) + "\n")
        proc.stdin.flush()
        init_resp = json.loads(proc.stdout.readline())
        assert init_resp["id"] == 1
        assert "result" in init_resp

        proc.stdin.write(
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
        )
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}) + "\n")
        proc.stdin.flush()
        list_resp = json.loads(proc.stdout.readline())
        tools = list_resp["result"]["tools"]
        assert {tool["name"] for tool in tools} == EXPECTED_TOOLS
    finally:
        proc.stdin.close()
        proc.wait(timeout=10)
    assert proc.returncode == 0


def test_lazy_loaded_handlers_work_end_to_end() -> None:
    """Exercise lazy imports in sterics, characterization QC, and MVA handlers."""
    sterics = _call(
        "analyze_ligand_sterics",
        {
            "ligand": {
                "name": "ethanol",
                "smiles": "CCO",
                "mw_da": 46.07,
                "anchor_type": "physisorbed",
                "grafting_density_per_nm2": 0.5,
            },
            "n_conformers": 3,
            "seed": 42,
        },
    )
    assert sterics["ligand"]["name"] == "ethanol"

    qc = _call(
        "qc_characterization_bundle",
        {"xrd_observed_two_theta_deg": 41.38, "xrd_declared_source": "co_kalpha"},
    )
    assert len(qc["checks"]) == 1
    assert qc["checks"][0]["status"] == "pass"

    mva = _call(
        "run_leakage_safe_mva",
        {
            "X": [
                [1.0, 2.0],
                [1.1, 2.1],
                [2.0, 1.0],
                [2.1, 1.1],
                [3.0, 0.5],
                [3.1, 0.4],
                [4.0, 0.1],
                [4.1, 0.2],
            ],
            "y": [1.0, 1.05, 2.0, 2.05, 3.0, 3.05, 4.0, 4.05],
            "groups": ["g1", "g1", "g2", "g2", "g3", "g3", "g4", "g4"],
            "n_components": 1,
            "n_splits": 4,
            "n_permutations": 10,
            "seed": 42,
        },
    )
    assert len(mva["fold_leakage_audits"]) == 4
    assert all(audit["status"] == "pass" for audit in mva["fold_leakage_audits"])


def test_generate_oecd_aop_report_stays_lightweight() -> None:
    """Building a minimal AOP report must not eagerly import heavy scientific stacks."""
    probe = (
        "import json, sys; "
        "from nanotox_workbench.mcp_server import generate_oecd_aop_report; "
        "res = generate_oecd_aop_report(sample_id='lazy-check'); "
        "assert res['refused'] is False; "
        "heavy = ['numpy', 'scipy', 'sklearn', 'rdkit', 'shap']; "
        "print(json.dumps([mod for mod in heavy if mod in sys.modules]))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
        env=_SUBPROC_ENV,
    )
    assert json.loads(proc.stdout.strip()) == []


def test_structured_errors_wraps_os_error() -> None:
    """_structured_errors must convert FileNotFoundError/OSError into structured payloads."""
    from nanotox_workbench.mcp_server import _structured_errors

    @_structured_errors
    def _boom() -> dict[str, object]:
        raise FileNotFoundError("manifest missing")

    result = _boom()
    assert result["error"]["type"] == "invalid_input"
    assert "manifest missing" in result["error"]["message"]
