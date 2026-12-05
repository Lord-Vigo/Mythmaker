"""Thin pytest wrapper around the existing standalone test scripts.

The project's tests are plain ``assert`` scripts under ``scripts/``. This
wrapper runs each one in a subprocess so pytest gives us discovery, one
summary, and a single CI entry point. Migrate individual scripts to native
pytest functions over time; this file should shrink as that happens.
"""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((ROOT / "scripts").glob("test_*.py"))


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.name)
def test_script(script: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"{script.name} failed\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def test_dashboard_charts_js(tmp_path: Path) -> None:
    if shutil.which("node") is None:
        pytest.skip("node is not installed")

    dashboard = importlib.import_module("scripts.dashboard")
    page = dashboard.PAGE
    script_start = page.index("<script>\nconst BP_UI_NODE_LIMIT")
    script_end = page.index("</script>", script_start)
    dash_js = tmp_path / "dash.js"
    dash_js.write_text(page[script_start + len("<script>") : script_end])

    metrics = ROOT / "tests" / "fixtures" / "dashboard_metrics.jsonl"
    env = {**os.environ, "DASH_JS": str(dash_js)}
    proc = subprocess.run(
        ["node", str(ROOT / "scripts" / "test_dashboard_charts.js"), str(metrics)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"dashboard charts harness failed\n"
        f"STDOUT:\n{proc.stdout}\n"
        f"STDERR:\n{proc.stderr}"
    )
