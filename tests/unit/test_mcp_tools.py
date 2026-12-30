# new-file: mcp server has no existing tests
"""Smoke tests for the MCP server tool registry and plugin manifest."""

import asyncio
import json
import math
from pathlib import Path

from nanotox_workbench.mcp_server import build_server

EXPECTED_TOOLS = {
    "analyze_np_geometry",
    "analyze_ligand_sterics",
    "qc_characterization_bundle",
    "run_leakage_safe_mva",
    "screen_corona_interface",
    "generate_toxicity_scorecard",
}
PLUGIN_PATH = Path(__file__).resolve().parents[2] / "plugin.json"


def test_build_server_registers_exactly_six_tools() -> None:
    tools = asyncio.run(build_server().list_tools())
    assert {tool.name for tool in tools} == EXPECTED_TOOLS
    assert len(tools) == len(EXPECTED_TOOLS)


def test_plugin_manifest_lists_same_tools() -> None:
    manifest = json.loads(PLUGIN_PATH.read_text(encoding="utf-8"))
    assert manifest["name"] == "nanotoxicity-workbench"
    assert manifest["version"] == "0.0.1"
    assert manifest["license"] == "Apache-2.0"
    assert set(manifest["tools"]) == EXPECTED_TOOLS
    assert len(manifest["tools"]) == len(EXPECTED_TOOLS)
    assert "nanotox_workbench.mcp_server" in " ".join(
        [manifest["server"]["command"], *manifest["server"]["args"]]
    )


def test_analyze_np_geometry_end_to_end() -> None:
    payload = {
        "core_radii_nm": [4.0, 5.0, 6.0, 5.5, 4.5],
        "density_g_cm3": 5.2,
    }
    result = asyncio.run(build_server().call_tool("analyze_np_geometry", payload))
    data = result.structured_content
    assert isinstance(data, dict)
    sav = data["sav"]["sa_to_volume_per_nm"]
    assert isinstance(sav, float)
    assert math.isfinite(sav)
    assert sav > 0.0
    json.dumps(data)
