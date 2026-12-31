from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "models"))

import component_runtime  # noqa: E402
import runnable_spec  # noqa: E402
import train  # noqa: E402
from moe_gpt import MoEConfig, MoEGPT  # noqa: E402


def _tiny(**overrides):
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


def test_absent_training_plan_defaults_match_legacy():
    cfg = _tiny()
    spec = runnable_spec.runnable_spec_from_config(cfg)
    plan = spec["training_plan"]
    assert plan["version"] == runnable_spec.TRAINING_PLAN_VERSION
    assert plan["phase"] == "b"
    assert plan["loss"]["kind"] == "cross_entropy"
    assert (
        plan["total_loss"]["expr"]
        == "ce + aux_coef * aux + z_coef * z + sticky_coef * sticky + anchor_coef * anchor + prerouter_coef * prerouter"
    )
    assert plan["total_loss"]["terms"]["aux"]["coef_source"] == "config.aux_loss_coef"
    assert plan["total_loss"]["terms"]["z"]["coef_source"] == "config.z_loss_coef"
    assert (
        plan["total_loss"]["terms"]["sticky"]["coef_source"]
        == "config.sticky_loss_coef"
    )
    assert (
        plan["total_loss"]["terms"]["anchor"]["coef_source"]
        == "config.sticky_anchor_coef"
    )
    assert (
        plan["total_loss"]["terms"]["prerouter"]["coef_source"]
        == "config.prerouter_loss_coef"
    )
    assert plan["aux_aggregation"] == {"kind": "sum", "source": "model.named_aux_terms"}
    assert plan["optimizer"]["kind"] == "config_driven"
    assert plan["schedule"]["kind"] == "config_driven"
    assert plan["data"]["kind"] == "config_driven"
    assert (
        spec["fingerprint"]
        == runnable_spec.runnable_spec_from_config(cfg)["fingerprint"]
    )


def test_training_plan_preserves_legacy_total_when_absent():
    cfg = _tiny()
    spec = runnable_spec.runnable_spec_from_config(cfg)
    model = MoEGPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 8))
    y = torch.randint(0, cfg.vocab_size, (2, 8))
    ce, aux, z, sticky, anchor, prerouter = model(x, y)
    total = train.compute_total_loss(
        spec=spec,
        ce=ce,
        aux=aux,
        z=z,
        sticky=sticky,
        anchor=anchor,
        prerouter=prerouter,
        aux_coef=0.01,
        z_coef=0.001,
        sticky_coef=0.0,
        anchor_coef=0.0,
        prerouter_coef=0.0,
    )
    expected = ce + 0.01 * aux + 0.001 * z
    assert torch.allclose(total, expected)


def test_explicit_training_plan_binds_coeffs_deterministically():
    plan = runnable_spec.default_training_plan()
    plan["total_loss"]["terms"]["aux"]["coef"] = 0.5
    plan["total_loss"]["terms"]["z"]["coef"] = 0.25
    spec = runnable_spec.runnable_spec_from_config(_tiny(), training_plan=plan)
    spec2 = runnable_spec.runnable_spec_from_config(_tiny(), training_plan=plan)
    assert spec["training_plan"] == spec2["training_plan"]
    assert spec["fingerprint"] == spec2["fingerprint"]
    ce = torch.tensor(2.0)
    aux = torch.tensor(1.0)
    z = torch.tensor(4.0)
    zero = torch.tensor(0.0)
    total = train.compute_total_loss(
        spec=spec,
        ce=ce,
        aux=aux,
        z=z,
        sticky=zero,
        anchor=zero,
        prerouter=zero,
        aux_coef=99.0,
        z_coef=99.0,
        sticky_coef=99.0,
        anchor_coef=99.0,
        prerouter_coef=99.0,
    )
    assert torch.allclose(total, torch.tensor(2.0 + 0.5 * 1.0 + 0.25 * 4.0))
