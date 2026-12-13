"""G0 parity/compat harness for Blueprint migration (ticket #62).

Single command (from repo root, with project venv):
  .venv/bin/python -m pytest -q tests/test_blueprint_parity_harness.py

This is additive/no-behavior-change: it captures current baseline behavior so
later migration slices can prove no breakage.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "models"))

import blueprint  # noqa: E402
import presets  # noqa: E402
from exporters.registry import check_target  # noqa: E402
from moe_gpt import MoEGPT, config_dict  # noqa: E402
from run_launch import build_run_argv, normalize_graph_plan, normalize_settings  # noqa: E402
from train import CHECKPOINT_SCHEMA_VERSION, configure_optimizer, load_optimizer_state  # noqa: E402

GOLDEN = json.loads((ROOT / "tests/fixtures/blueprint_parity_golden.json").read_text())


def _compile(name: str):
    bp = blueprint.new_blueprint(f"{name}-bp", name)
    return bp, blueprint.compile_blueprint(bp)


@pytest.mark.parametrize("preset", sorted(presets.PRESETS.keys()))
def test_preset_compile_matches_golden(preset):
    bp, result = _compile(preset)
    expected = GOLDEN["presets"][preset]
    compiled = result["compiled"]
    assert result["ok"] is expected["ok"]
    assert result["errors"] == expected["errors"]
    assert compiled["fingerprint"] == expected["fingerprint"]
    assert compiled.get("graph_plan") == expected["graph_plan"]
    assert compiled.get("arch_overrides") == expected["arch_overrides"]
    assert compiled.get("train_settings") == expected["train_settings"]
    assert compiled.get("export_capabilities") == expected["export_capabilities"]


@pytest.mark.parametrize("preset", sorted(presets.PRESETS.keys()))
def test_preset_compile_is_deterministic(preset):
    _, r1 = _compile(preset)
    _, r2 = _compile(preset)
    c1, c2 = r1["compiled"], r2["compiled"]
    assert c1 == c2
    assert c1["fingerprint"] == c2["fingerprint"]


@pytest.mark.parametrize("name,case", sorted(GOLDEN["legacy_v1_blueprints"].items()))
def test_legacy_v1_blueprint_compat(name, case):
    result = blueprint.compile_blueprint(case["blueprint"])
    compiled = result["compiled"]
    assert result["ok"] is case["ok"]
    assert result["errors"] == case["errors"]
    assert compiled["fingerprint"] == case["fingerprint"]
    assert compiled["graph"]["ir_version"] == case["graph_ir_version"]
    if "arch_overrides" in case:
        assert compiled["arch_overrides"] == case["arch_overrides"]
    if "train_settings" in case:
        assert compiled["train_settings"] == case["train_settings"]
    if "export_capabilities" in case:
        assert compiled["export_capabilities"] == case["export_capabilities"]


@pytest.mark.parametrize("name,case", sorted(GOLDEN["quick_tuning_parity"].items()))
def test_quick_tuning_form_matches_manual_compile(name, case):
    form = {"name": f"qt-{name}", **case["form"]}
    from_form = blueprint.blueprint_from_form(form)
    r_form = blueprint.compile_blueprint(from_form)
    manual = blueprint.new_blueprint(f"qt-manual-{name}", case["form"]["preset"])
    # manual equivalent uses same normalized config shape as form compiler
    core = dict(r_form["compiled"]["arch_overrides"])
    for node in manual["nodes"]:
        if node["type"] == "Core":
            node["config"] = core
    if "block_size" in case["form"]:
        manual["train_settings"] = {"block_size": case["form"]["block_size"]}
    r_manual = blueprint.compile_blueprint(manual)

    assert r_form["ok"] == case["ok"]
    assert r_form["compiled"]["fingerprint"] == case["fingerprint"]
    assert case["matches_manual"] is True
    assert r_form["compiled"]["fingerprint"] == r_manual["compiled"]["fingerprint"]
    assert r_form["compiled"]["arch_overrides"] == case["arch_overrides"]
    assert r_form["compiled"]["train_settings"] == case["train_settings"]
    assert r_form["compiled"]["export_capabilities"] == case["export_capabilities"]


def test_quick_tuning_compile_deterministic():
    form = {
        "name": "qt-det",
        "preset": "ssd",
        "d_model": 512,
        "n_layer": 4,
        "n_heads": 8,
        "head_dim": 64,
        "rms_norm": 1,
        "block_size": 128,
    }
    fps = []
    for _ in range(3):
        bp = blueprint.blueprint_from_form(form)
        fps.append(blueprint.compile_blueprint(bp)["compiled"]["fingerprint"])
    assert len(set(fps)) == 1


def test_run_config_smoke_and_argv_stability():
    settings = {
        "preset": "demo",
        "steps": 5,
        "batch_size": 1,
        "block_size": 64,
        "lr": 1e-3,
        "eval_every": 0,
        "dataset": "processed",
        "device": "cpu",
        "adam_states": "int8",
        "save": True,
    }
    norm = normalize_settings(settings)
    assert norm["preset"] == "demo"
    assert norm["device"] == "cpu"
    cmd = build_run_argv(
        python_exe="python",
        train_script=Path("/tmp/train.py"),
        settings=norm,
        run_name="parity-smoke",
        resume=None,
    )
    # stable key flags present
    assert cmd[:4] == ["python", "-u", "-B", "/tmp/train.py"]
    for flag in (
        "--preset",
        "--steps",
        "--batch-size",
        "--block-size",
        "--device",
        "--run-name",
    ):
        assert flag in cmd
    assert "--int8-states" in cmd
    assert "--save" in cmd

    # graph plan normalization path
    gp = normalize_graph_plan(
        {"version": 1, "layers": [{"mixer": "attention"}] * 4}, n_layer=4
    )
    cmd2 = build_run_argv(
        python_exe="python",
        train_script=Path("/tmp/train.py"),
        settings=norm | {"graph_plan": gp},
        run_name="g",
        resume=None,
    )
    assert "--graph-plan" in cmd2


def test_checkpoint_resume_smoke(tmp_path):
    cfg = presets.build_config("demo")
    cfg.block_size = 32
    cfg.vocab_size = 256
    torch.manual_seed(0)
    model = MoEGPT(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (1, 8))
    opt = configure_optimizer(model, lr=1e-3)
    # one toy step so optimizer state exists and weights change
    model.train()
    x = torch.randint(0, cfg.vocab_size, (1, 8))
    y = torch.randint(0, cfg.vocab_size, (1, 8))
    loss, aux, z, sticky, sticky_anchor, prerouter = model(x, y)
    total = loss + aux + z + sticky + sticky_anchor + prerouter
    total.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    model.eval()
    with torch.no_grad():
        before = model(idx)[0].detach().clone()

    ckpt = {
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model_state": model.state_dict(),
        "config": config_dict(cfg),
        "optimizer_state": opt.state_dict(),
        "step": 7,
        "losses": {"train": 1.0},
    }
    path = tmp_path / "demo.pt"
    torch.save(ckpt, path)

    loaded = torch.load(path, map_location="cpu", weights_only=False)
    assert loaded["checkpoint_schema_version"] == CHECKPOINT_SCHEMA_VERSION
    cfg2 = presets.MoEConfig(**loaded["config"])
    m2 = MoEGPT(cfg2).eval()
    m2.load_state_dict(loaded["model_state"], strict=True)
    opt2 = configure_optimizer(m2, lr=1e-3)
    load_optimizer_state(opt2, loaded["optimizer_state"])
    with torch.no_grad():
        after = m2(idx)[0]
    diff = (before - after).abs().max().item()
    assert diff < 1e-5, diff
    assert loaded["step"] == 7
    # config round-trips through build_config path
    cfg3 = presets.build_config("demo")
    cfg3.block_size = 32
    cfg3.vocab_size = 256
    assert config_dict(cfg3) == config_dict(cfg2)


def test_export_capability_blocker_expectations():
    # Supported targets present and blocked targets have reasons (golden-backed).
    for preset_name, expected in GOLDEN["presets"].items():
        cfg = presets.build_config(preset_name)
        caps = expected["export_capabilities"]
        for target in (
            "checkpoint_pt",
            "gguf_qwen2moe",
            "gguf_gpt",
            "gguf_qwen2_dense",
            "gguf_gpt2moe",
            "hf_safetensors",
        ):
            reasons = check_target(target, cfg)
            assert (len(reasons) == 0) is caps[target], (
                preset_name,
                target,
                reasons,
                caps[target],
            )
            assert reasons == caps["reasons"][target], (preset_name, target)

    # explicit known-supported smoke
    assert check_target("gguf_qwen2moe", presets.build_config("ssd")) == []
    assert check_target("hf_safetensors", presets.build_config("ssd")) == []
    assert check_target("gguf_gpt", presets.build_config("dense-gpt2-demo")) == []
    assert (
        check_target("gguf_qwen2_dense", presets.build_config("dense-qwen2-demo")) == []
    )
    assert (
        check_target("hf_safetensors", presets.build_config("dense-qwen2-demo")) == []
    )


@pytest.mark.parametrize(
    "script",
    [
        "scripts/test_gguf_parity.py",
        "scripts/test_hf_parity.py",
    ],
)
def test_selected_export_parity_scripts(script):
    # Selected parity checks for supported targets (real export+roundtrip).
    proc = subprocess.run(
        [sys.executable, str(ROOT / script)], cwd=ROOT, capture_output=True, text=True
    )
    assert proc.returncode == 0, (
        f"{script} failed\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
    )
