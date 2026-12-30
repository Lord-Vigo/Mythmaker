"""Compiler-owned Runnable Spec and Module Plan normalization (ticket #64).

These tests pin the public seams introduced by the Runnable Spec handoff:
``compile_blueprint`` emits a spec, the spec normalizes trivial and graph
module plans, and the dashboard/train/export adapters obtain the same resolved
model from the same spec builder instead of re-resolving it themselves.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "models"))

import blueprint  # noqa: E402
import run_launch  # noqa: E402
import runnable_spec  # noqa: E402
from exporters.registry import capabilities, check_target  # noqa: E402
from graph_plan import GRAPH_PLAN_VERSION, apply_graph_plan  # noqa: E402
from moe_gpt import MoEConfig, config_dict, resolve_mixer_plan  # noqa: E402
from presets import (
    PRESETS,
    build_config,
    summarize_config,  # noqa: E402
    validate_arch,
)

GOLDEN = json.loads((ROOT / "tests/fixtures/blueprint_parity_golden.json").read_text())


def _graph_blueprint():
    bp = blueprint.new_blueprint("spec-graph", "demo")
    bp["nodes"][1]["config"]["n_layer"] = 4
    bp["nodes"].extend(
        [
            {"id": "attn", "type": "Attention Mixer", "config": {}},
            {"id": "mamba", "type": "Mamba Mixer", "config": {}},
            {"id": "par", "type": "Parallel Mixer", "config": {"combine": "gate"}},
            {"id": "b0", "type": "Transformer Block", "config": {"index": 0}},
            {"id": "b1", "type": "Transformer Block", "config": {"index": 1}},
            {"id": "b2", "type": "Transformer Block", "config": {"index": 2}},
            {"id": "b3", "type": "Transformer Block", "config": {"index": 3}},
            {"id": "stack", "type": "Block Stack", "config": {}},
        ]
    )

    def edge(source, source_port, target, target_port):
        return {
            "from_node": source,
            "from_port": source_port,
            "to_node": target,
            "to_port": target_port,
        }

    bp["edges"] = [
        edge("attn", "mixer", "b0", "mixer"),
        edge("mamba", "mixer", "b1", "mixer"),
        edge("attn", "mixer", "par", "attention"),
        edge("mamba", "mixer", "par", "mamba"),
        edge("par", "mixer", "b2", "mixer"),
        edge("attn", "mixer", "b3", "mixer"),
    ] + [edge(f"b{i}", "block", "stack", "blocks") for i in range(4)]
    return bp


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_compiled_cache_derives_from_runnable_spec(preset):
    bp = blueprint.new_blueprint(f"spec-{preset}", preset)
    result = blueprint.compile_blueprint(bp)
    assert result["ok"], result["errors"]
    compiled = result["compiled"]
    spec = compiled["runnable_spec"]

    assert spec["version"] == runnable_spec.RUNNABLE_SPEC_VERSION
    assert spec["versions"] == {
        "blueprint": blueprint.BLUEPRINT_VERSION,
        "ir": blueprint.IR_VERSION,
        "compiler": blueprint.COMPILER_VERSION,
        "graph_plan": GRAPH_PLAN_VERSION,
    }
    assert spec["config"] == compiled["config"]
    assert spec["summary"] == compiled["summary"]
    assert spec["capabilities"] == compiled["export_capabilities"]
    assert spec["fingerprint"] == compiled["fingerprint"]
    assert spec["errors"] == compiled["errors"]
    assert spec["warnings"] == compiled["warnings"]
    assert spec["module_plan"]["version"] == GRAPH_PLAN_VERSION
    assert (
        spec["effective_layout"]["mixer_plan"]
        == spec["summary"]["effective_mixer_plan"]
    )
    # no graph plan authored: the trivial lowerings do not gate export
    assert spec["blockers"] == []
    assert compiled["graph_plan"] is None


def test_trivial_homogeneous_module_plan_normalizes_from_preset():
    spec = runnable_spec.runnable_spec_from_preset("mamba-demo")
    summary = spec["summary"]
    assert spec["module_plan"] == {
        "version": GRAPH_PLAN_VERSION,
        "layers": [{"mixer": "mamba"}] * summary["n_layer"],
    }
    assert spec["effective_layout"]["layers"] == spec["module_plan"]["layers"]
    assert spec["effective_layout"]["mixer_type"] == "mamba"

    parallel = runnable_spec.runnable_spec_from_preset("parallel-demo")
    layers = parallel["module_plan"]["layers"]
    assert len(layers) == parallel["summary"]["n_layer"]
    assert all(layer["mixer"] == "parallel" for layer in layers)
    assert all(
        layer["combine"] == parallel["summary"]["mamba_parallel_combine"]
        for layer in layers
    )


def test_graph_module_plan_is_normalized_and_gates_export():
    bp = _graph_blueprint()
    result = blueprint.compile_blueprint(bp)
    assert result["ok"], result["errors"]
    compiled = result["compiled"]
    spec = compiled["runnable_spec"]

    assert spec["module_plan"] == compiled["graph_plan"]
    assert spec["module_plan"]["layers"] == [
        {"mixer": "attention"},
        {"mixer": "mamba"},
        {"mixer": "parallel", "combine": "gate"},
        {"mixer": "attention"},
    ]
    assert spec["blockers"] == []
    assert any(
        "graph-defined" in reason.lower() or "checkpoint-only" in reason.lower()
        for reason in compiled["export_capabilities"]["reasons"]["gguf_gpt"]
    )

    cfg = MoEConfig(**spec["config"])
    for target in (
        "gguf_qwen2moe",
        "gguf_gpt",
        "gguf_qwen2_dense",
        "gguf_gpt2moe",
        "hf_safetensors",
    ):
        assert check_target(target, spec=spec) == check_target(target, cfg)
        assert (
            capabilities(spec=spec)["reasons"][target]
            == capabilities(cfg)["reasons"][target]
        )


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_spec_fingerprint_has_no_parity_drift(preset):
    _, result = (lambda bp: (bp, blueprint.compile_blueprint(bp)))(
        blueprint.new_blueprint(f"parity-{preset}", preset)
    )
    expected = GOLDEN["presets"][preset]
    spec = result["compiled"]["runnable_spec"]
    assert spec["fingerprint"] == expected["fingerprint"]
    assert result["compiled"]["fingerprint"] == expected["fingerprint"]


def test_spec_from_preset_settings_and_checkpoint_config_agree():
    overrides = {"n_layer": 4, "n_heads": 8, "d_model": 512, "head_dim": 64}
    arch = validate_arch(overrides)
    module_plan = {
        "version": 1,
        "layers": [
            {"mixer": "attention"},
            {"mixer": "mamba"},
            {"mixer": "attention"},
            {"mixer": "mamba"},
        ],
    }

    from_preset = runnable_spec.runnable_spec_from_preset(
        "demo", overrides=arch, block_size=256, module_plan=module_plan
    )
    from_settings = runnable_spec.runnable_spec_from_settings(
        {
            "preset": "demo",
            "arch": arch,
            "block_size": 256,
            "graph_plan": module_plan,
        }
    )
    checkpoint_config = dict(from_settings["summary"]["config"])
    from_checkpoint = runnable_spec.runnable_spec_from_config(checkpoint_config)

    for spec in (from_preset, from_settings, from_checkpoint):
        assert spec["config"] == from_settings["config"]
        assert spec["module_plan"] == from_settings["module_plan"]
        assert spec["effective_layout"] == from_settings["effective_layout"]
        assert spec["capabilities"] == from_settings["capabilities"]
        assert spec["blockers"] == from_settings["blockers"]


def test_normalize_runnable_spec_accepts_spec_and_bare_config():
    spec = runnable_spec.runnable_spec_from_preset("demo", block_size=64)

    round_tripped = runnable_spec.normalize_runnable_spec(spec)
    assert round_tripped["config"] == spec["config"]
    assert round_tripped["module_plan"] == spec["module_plan"]
    assert round_tripped["versions"] == spec["versions"]
    assert round_tripped["fingerprint"] == spec["fingerprint"]

    upgraded = runnable_spec.normalize_runnable_spec(dict(spec["config"]))
    assert upgraded["config"] == spec["config"]
    assert upgraded["module_plan"] == spec["module_plan"]
    assert upgraded["summary"] == spec["summary"]


def test_run_launch_normalization_delegates_to_module_plan_normalizer():
    plan = {"version": 1, "layers": [{"mixer": "attention"}] * 4}
    assert run_launch.normalize_graph_plan(
        plan, n_layer=4
    ) == runnable_spec.normalize_module_plan(plan, n_layer=4)
    with pytest.raises(ValueError):
        run_launch.normalize_graph_plan({}, n_layer=4)


def test_train_plan_application_matches_baseline_config():
    plan = {
        "version": 1,
        "layers": [
            {"mixer": "attention"},
            {"mixer": "mamba"},
            {"mixer": "parallel", "combine": "gate"},
            {"mixer": "attention"},
        ],
    }
    baseline = build_config(
        "demo",
        block_size=64,
        overrides={"n_layer": 4, "n_heads": 8, "d_model": 512, "head_dim": 64},
    )
    apply_graph_plan(
        baseline, run_launch.normalize_graph_plan(plan, n_layer=baseline.n_layer)
    )
    resolve_mixer_plan(baseline)

    via_spec = build_config(
        "demo",
        block_size=64,
        overrides={"n_layer": 4, "n_heads": 8, "d_model": 512, "head_dim": 64},
    )
    runnable_spec.apply_module_plan(via_spec, plan)
    resolve_mixer_plan(via_spec)

    assert config_dict(via_spec) == config_dict(baseline)
    assert via_spec.graph_plan == baseline.graph_plan


def test_dashboard_summary_spec_matches_direct_resolution():
    overrides = {"n_layer": 4, "n_heads": 8, "d_model": 512, "head_dim": 64}
    plan = {"version": 1, "layers": [{"mixer": "attention"}] * 4}

    cfg = build_config("demo", block_size=256, overrides=overrides)
    apply_graph_plan(cfg, run_launch.normalize_graph_plan(plan, n_layer=4))
    resolve_mixer_plan(cfg)
    expected_summary = summarize_config(cfg, None)
    expected_caps = capabilities(cfg)

    spec = runnable_spec.runnable_spec_from_preset(
        "demo", overrides=overrides, block_size=256, module_plan=plan
    )
    assert spec["summary"] == expected_summary
    assert spec["capabilities"] == expected_caps

    # start_run path: normalized settings feed the same builder
    from run_launch import normalize_settings

    settings = {
        "preset": "demo",
        "steps": 5,
        "batch_size": 1,
        "block_size": 256,
        "lr": 1e-3,
        "eval_every": 0,
        "dataset": "processed",
        "device": "cpu",
        "graph_plan": plan,
        **overrides,
    }
    norm = normalize_settings(settings)
    from_settings = runnable_spec.runnable_spec_from_settings(norm)
    assert from_settings["summary"] == expected_summary
    assert from_settings["capabilities"] == expected_caps
