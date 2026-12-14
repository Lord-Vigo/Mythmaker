"""Additive checkpoint runtime metadata + resume/export refusal (ticket #69).

New checkpoints carry the resolved Module/component plan, compiler versions and
the Runnable Spec fingerprint. Old checkpoints without the new key keep
loading; a present-but-mismatched metadata block is refused.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "models"))

import blueprint  # noqa: E402
import component_runtime  # noqa: E402
import runnable_spec  # noqa: E402
import train  # noqa: E402
from moe_gpt import MoEConfig  # noqa: E402

TINY = dict(
    n_layer=2,
    d_model=32,
    n_heads=4,
    head_dim=8,
    n_experts=4,
    top_k=2,
    expert_d_ff=16,
    n_shared_experts=1,
    shared_d_ff=32,
    vocab_size=64,
)


def _config(**overrides):
    return MoEConfig(**{**TINY, **overrides})


def _spec(**overrides):
    return runnable_spec.runnable_spec_from_config(_config(**overrides))


def _component_spec():
    bp = blueprint.new_blueprint("ckpt-runtime", "demo")
    bp["nodes"][1]["config"] = dict(TINY)
    bp["train_settings"] = {"block_size": 16}
    bp["nodes"].extend(
        [
            {"id": "tokens", "type": "Boundary Input", "config": {}},
            {"id": "embed", "type": "Embedding", "config": {}},
            {"id": "moe", "type": "Routed MoE FFN", "config": {}},
            {"id": "head", "type": "LM Head", "config": {}},
            {"id": "out", "type": "Boundary Output", "config": {}},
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
        edge("tokens", "tokens", "embed", "tokens"),
        edge("embed", "hidden", "moe", "hidden"),
        edge("moe", "hidden", "head", "hidden"),
        edge("head", "logits", "out", "logits"),
        edge("moe", "aux", "out", "aux"),
    ]
    result = blueprint.compile_blueprint(bp)
    assert result["ok"], result["errors"]
    return result["compiled"]["runnable_spec"]


def test_checkpoint_payload_round_trips_additive_metadata(tmp_path):
    spec = _spec()
    model = component_runtime.build_model_from_spec(spec)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    payload = train.checkpoint_payload(
        cfg=model.cfg,
        spec=spec,
        model=model,
        optimizer=opt,
        step=5,
        losses=[1.0, 0.9],
    )
    assert payload["checkpoint_schema_version"] == train.CHECKPOINT_SCHEMA_VERSION
    assert payload["step"] == 5
    assert payload["losses"] == [1.0, 0.9]
    metadata = payload[runnable_spec.CHECKPOINT_METADATA_KEY]
    assert metadata["module_plan"] == spec["module_plan"]
    assert metadata["versions"] == spec["versions"]
    assert metadata["fingerprint"] == spec["fingerprint"]
    assert metadata["component_plan"] is None

    path = tmp_path / "runtime.pt"
    torch.save(payload, path)
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    assert loaded[runnable_spec.CHECKPOINT_METADATA_KEY] == metadata
    assert runnable_spec.checkpoint_resume_errors(loaded) == []
    assert runnable_spec.checkpoint_export_errors(loaded) == []


def test_legacy_checkpoint_without_metadata_still_loads():
    legacy = {"config": dict(TINY), "step": 1}
    assert runnable_spec.checkpoint_resume_errors(legacy) == []
    assert runnable_spec.checkpoint_export_errors(legacy) == []


def test_present_but_mismatched_metadata_is_refused():
    trained = _spec()
    metadata = runnable_spec.checkpoint_metadata_from_spec(trained)
    ckpt = {
        "config": dict(TINY),
        "step": 1,
        runnable_spec.CHECKPOINT_METADATA_KEY: metadata,
    }

    # Same resolved plan/versions/fingerprint: allowed.
    assert runnable_spec.checkpoint_resume_errors(ckpt) == []
    assert runnable_spec.checkpoint_export_errors(ckpt) == []

    # A different resolved plan/fingerprint must be refused.
    changed = _spec(n_experts=8)
    mismatched = dict(metadata)
    mismatched["module_plan"] = changed["module_plan"]
    mismatched["fingerprint"] = changed["fingerprint"]
    ckpt[runnable_spec.CHECKPOINT_METADATA_KEY] = mismatched
    resume_errors = runnable_spec.checkpoint_resume_errors(ckpt)
    assert resume_errors
    assert any("fingerprint" in error or "plan" in error for error in resume_errors)
    with pytest.raises(ValueError):
        runnable_spec.require_checkpoint_compatible(ckpt, action="resume")

    # A compiler version bump is refused as well.
    ckpt[runnable_spec.CHECKPOINT_METADATA_KEY] = {
        **metadata,
        "versions": {**metadata["versions"], "compiler": 9999},
    }
    version_errors = runnable_spec.checkpoint_export_errors(ckpt)
    assert any("version" in error for error in version_errors)


def test_component_plan_checkpoints_are_refused_for_export():
    spec = _component_spec()
    metadata = runnable_spec.checkpoint_metadata_from_spec(spec)
    ckpt = {
        "config": spec["config"],
        "step": 0,
        runnable_spec.CHECKPOINT_METADATA_KEY: metadata,
    }
    assert metadata["component_plan"] is not None
    errors = runnable_spec.checkpoint_export_errors(ckpt)
    assert errors and any("checkpoint-only" in error for error in errors)
    # Resume is still allowed for the same graph-defined runtime.
    assert runnable_spec.checkpoint_resume_errors(ckpt) == []


def test_component_checkpoint_payload_round_trips():
    spec = _component_spec()
    torch.manual_seed(0)
    model = component_runtime.build_model_from_spec(spec)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    payload = train.checkpoint_payload(
        cfg=model.cfg,
        spec=spec,
        model=model,
        optimizer=opt,
        step=2,
        losses=[2.0],
    )
    metadata = payload[runnable_spec.CHECKPOINT_METADATA_KEY]
    assert metadata["component_plan"] == spec["component_plan"]
    assert runnable_spec.checkpoint_resume_errors(payload) == []
    errors = runnable_spec.checkpoint_export_errors(payload)
    assert errors and any("checkpoint-only" in error for error in errors)
