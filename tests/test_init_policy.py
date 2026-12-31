from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "models"))

import component_runtime  # noqa: E402
import runnable_spec  # noqa: E402
from moe_gpt import MoEConfig, MoEGPT  # noqa: E402


def _cfg(**overrides):
    base = dict(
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
    base.update(overrides)
    return MoEConfig(**base)


def test_init_policy_default_matches_legacy_behavior():
    cfg = _cfg()
    spec = runnable_spec.runnable_spec_from_config(cfg)
    init = spec["init_policy"]
    assert init["version"] == runnable_spec.INIT_POLICY_VERSION
    assert init["tie_weights"] is True
    assert init["default"]["kind"] == "normal"
    assert init["default"]["std"] == 0.02
    # deterministic/lowered: per-module entries present
    assert any(e["kind"] == "embedding" for e in init["modules"])
    assert any(
        e["kind"] == "lm_head" and e.get("tied_to") == "token_embedding"
        for e in init["modules"]
    )


def test_tie_weights_and_init_applied_on_fresh_build_only():
    spec = runnable_spec.runnable_spec_from_config(_cfg())
    m = component_runtime.build_model_from_spec(spec, init_weights=True)
    assert m.lm_head.weight is m.wte.weight

    spec2 = copy.deepcopy(spec)
    spec2["config"]["tie_weights"] = False
    spec2["init_policy"]["tie_weights"] = False
    for e in spec2["init_policy"]["modules"]:
        if e.get("kind") == "lm_head":
            e.pop("tied_to", None)
    m2 = component_runtime.build_model_from_spec(spec2, init_weights=True)
    assert m2.lm_head.weight is not m2.wte.weight

    # init_weights=False means no re-init / no tying side effects beyond structure? weights loaded later.
    spec3 = copy.deepcopy(spec)
    m3 = component_runtime.build_model_from_spec(spec3, init_weights=False)
    # still constructed; but load_state_dict path is used by resume/export and should not reinit.
    # ensure no NaNs and parameters exist.
    for p in m3.parameters():
        assert torch.isfinite(p).all()


def test_checkpoint_metadata_includes_training_plan_and_init_policy():
    cfg = _cfg()
    spec = runnable_spec.runnable_spec_from_config(cfg)
    meta = runnable_spec.checkpoint_metadata_from_spec(spec)
    assert "training_plan" in meta
    assert "init_policy" in meta
    assert meta["training_plan"] == spec["training_plan"]
    assert meta["init_policy"] == spec["init_policy"]
