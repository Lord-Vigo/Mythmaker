"""Fixed runtime builder for graph-defined forward models (ticket #69).

The builder consumes only the compiler-owned Runnable Spec / Module Plan /
component plan. It has a closed handler table keyed by forward catalog op,
expands template/repeat instances into independent modules, and executes the
plan in deterministic topological order with explicit residual/combine wiring
and MoE aux surfacing. No interpreter, no opaque nodes.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "models"))

import blueprint  # noqa: E402
import component_runtime  # noqa: E402
import presets  # noqa: E402
import typed_ir  # noqa: E402
from moe_gpt import MoEGPT, MoEConfig  # noqa: E402

TINY_ARCH = {
    "n_layer": 2,
    "d_model": 32,
    "n_heads": 4,
    "head_dim": 8,
    "n_experts": 4,
    "top_k": 2,
    "expert_d_ff": 16,
    "n_shared_experts": 1,
    "shared_d_ff": 32,
    "vocab_size": 64,
}


def _edge(source, source_port, target, target_port):
    return {
        "from_node": source,
        "from_port": source_port,
        "to_node": target,
        "to_port": target_port,
    }


def _add(bp, node_id, op, config=None):
    bp["nodes"].append({"id": node_id, "type": op, "config": config or {}})


def _new(name, arch=None):
    bp = blueprint.new_blueprint(name, "demo")
    bp["nodes"][1]["config"] = dict(arch or TINY_ARCH)
    bp["train_settings"] = {"block_size": 16}
    return bp


def _full_model(name="runtime-full"):
    bp = _new(name)
    for node_id, op, config in [
        ("tokens", "Boundary Input", {}),
        ("embed", "Embedding", {}),
        ("norm0", "Norm", {"norm": "rms"}),
        ("attn", "Attention Core", {"causal": True}),
        ("res0", "Residual Add", {}),
        ("norm1", "Norm", {"norm": "rms"}),
        ("moe", "Routed MoE FFN", {}),
        ("res1", "Residual Add", {}),
        ("norm2", "Norm", {"norm": "rms"}),
        ("head", "LM Head", {}),
        ("out", "Boundary Output", {}),
    ]:
        _add(bp, node_id, op, config)
    bp["edges"] = [
        _edge("tokens", "tokens", "embed", "tokens"),
        _edge("embed", "hidden", "norm0", "hidden"),
        _edge("norm0", "hidden", "attn", "hidden"),
        _edge("embed", "hidden", "res0", "activations"),
        _edge("attn", "hidden", "res0", "activations"),
        _edge("res0", "hidden", "norm1", "hidden"),
        _edge("norm1", "hidden", "moe", "hidden"),
        _edge("res0", "hidden", "res1", "activations"),
        _edge("moe", "hidden", "res1", "activations"),
        _edge("res1", "hidden", "norm2", "hidden"),
        _edge("norm2", "hidden", "head", "hidden"),
        _edge("head", "logits", "out", "logits"),
        _edge("moe", "aux", "out", "aux"),
    ]
    return bp


def _repeat_model(name="runtime-repeat", count=3):
    bp = _new(name)
    for node_id, op, config in [
        ("tokens", "Boundary Input", {}),
        ("embed", "Embedding", {}),
        ("tpl", "Transformer Block Template", {"norm": "rms", "index": 0}),
        ("rep", "Block Repeat", {"count": count}),
        ("head", "LM Head", {}),
        ("out", "Boundary Output", {}),
    ]:
        _add(bp, node_id, op, config)
    bp["edges"] = [
        _edge("tokens", "tokens", "embed", "tokens"),
        _edge("embed", "hidden", "tpl", "hidden"),
        _edge("tpl", "hidden", "rep", "body"),
        _edge("rep", "hidden", "head", "hidden"),
        _edge("head", "logits", "out", "logits"),
        _edge("rep", "aux", "out", "aux"),
    ]
    return bp


def _spec(bp):
    result = blueprint.compile_blueprint(bp)
    assert result["ok"], result["errors"]
    return result["compiled"]["runnable_spec"]


def _tiny_config():
    return MoEConfig(**TINY_ARCH, block_size=16)


def _token_ids(batch=2, block=8, vocab=64):
    torch.manual_seed(0)
    return torch.randint(0, vocab, (batch, block))


def test_builder_consumes_only_the_runnable_spec():
    spec = _spec(_full_model())
    minimal = {
        key: copy.deepcopy(spec[key])
        for key in (
            "config",
            "module_plan",
            "component_plan",
            "versions",
            "fingerprint",
            "errors",
        )
    }
    torch.manual_seed(1234)
    model_a = component_runtime.build_model_from_spec(spec).eval()
    torch.manual_seed(1234)
    model_b = component_runtime.build_model_from_spec(minimal).eval()
    assert isinstance(model_a, component_runtime.ComponentRuntime)
    assert isinstance(model_b, component_runtime.ComponentRuntime)
    idx = _token_ids()
    with torch.no_grad():
        assert torch.equal(model_a(idx)[0], model_b(idx)[0])


def test_full_graph_forward_shapes_and_determinism():
    spec = _spec(_full_model())
    torch.manual_seed(7)
    model = component_runtime.build_model_from_spec(spec).eval()
    idx = _token_ids()
    with torch.no_grad():
        first = model(idx)[0]
        second = model(idx)[0]
    assert first.shape == (2, 8, TINY_ARCH["vocab_size"])
    assert torch.equal(first, second)
    assert torch.isfinite(first).all()
    # MoE aux is surfaced as a declared output and stays a scalar.
    assert model.last_aux is not None
    assert model.last_aux.ndim == 0
    assert float(model.last_aux) > 0
    assert model.last_z is not None and model.last_z.ndim == 0


def test_explicit_residual_add_sums_its_inputs():
    spec = _spec(_full_model())
    torch.manual_seed(3)
    model = component_runtime.build_model_from_spec(spec).eval()
    idx = _token_ids()
    with torch.no_grad():
        trace = model.trace(idx)
        residual = trace[("res0", "hidden")]
        expected = trace[("embed", "hidden")] + trace[("attn", "hidden")]
    assert torch.allclose(residual, expected, atol=1e-6)


def test_variadic_residual_and_parallel_combine():
    bp = _new("runtime-variadic")
    for node_id, op, config in [
        ("tokens", "Boundary Input", {}),
        ("embed", "Embedding", {}),
        ("norm_a", "Norm", {"norm": "rms"}),
        ("norm_b", "Norm", {"norm": "layer"}),
        ("res", "Residual Add", {"scale": 1.0}),
        ("head", "LM Head", {}),
        ("out", "Boundary Output", {}),
    ]:
        _add(bp, node_id, op, config)
    bp["edges"] = [
        _edge("tokens", "tokens", "embed", "tokens"),
        _edge("embed", "hidden", "norm_a", "hidden"),
        _edge("embed", "hidden", "norm_b", "hidden"),
        _edge("embed", "hidden", "res", "activations"),
        _edge("norm_a", "hidden", "res", "activations"),
        _edge("norm_b", "hidden", "res", "activations"),
        _edge("res", "hidden", "head", "hidden"),
        _edge("head", "logits", "out", "logits"),
    ]
    spec = _spec(bp)
    assert spec["component_plan"]["residuals"][0]["fan_in"] == 3
    torch.manual_seed(11)
    model = component_runtime.build_model_from_spec(spec).eval()
    idx = _token_ids()
    with torch.no_grad():
        trace = model.trace(idx)
        expected = (
            trace[("embed", "hidden")]
            + trace[("norm_a", "hidden")]
            + trace[("norm_b", "hidden")]
        )
        assert torch.allclose(trace[("res", "hidden")], expected, atol=1e-6)
        logits, *_ = model(idx)
    assert logits.shape == (2, 8, TINY_ARCH["vocab_size"])


def test_parallel_mixer_core_add_combines_branches():
    bp = _new("runtime-parallel")
    for node_id, op, config in [
        ("tokens", "Boundary Input", {}),
        ("embed", "Embedding", {}),
        ("attn", "Attention Core", {}),
        ("ssm", "SSM Mixer", {}),
        ("par", "Parallel Mixer Core", {"combine": "add"}),
        ("head", "LM Head", {}),
        ("out", "Boundary Output", {}),
    ]:
        _add(bp, node_id, op, config)
    bp["edges"] = [
        _edge("tokens", "tokens", "embed", "tokens"),
        _edge("embed", "hidden", "attn", "hidden"),
        _edge("embed", "hidden", "ssm", "hidden"),
        _edge("attn", "hidden", "par", "attention"),
        _edge("ssm", "hidden", "par", "mamba"),
        _edge("par", "hidden", "head", "hidden"),
        _edge("head", "logits", "out", "logits"),
    ]
    spec = _spec(bp)
    torch.manual_seed(5)
    model = component_runtime.build_model_from_spec(spec).eval()
    idx = _token_ids()
    with torch.no_grad():
        trace = model.trace(idx)
        expected = trace[("attn", "hidden")] + trace[("ssm", "hidden")]
        assert torch.allclose(trace[("par", "hidden")], expected, atol=1e-6)


def test_template_repeat_expands_to_independent_modules_and_surfaces_aux():
    spec = _spec(_repeat_model(count=3))
    plan = spec["component_plan"]
    instances = [f"rep/tpl/{index}" for index in range(3)]
    assert plan["repeats"][0]["instances"] == instances

    torch.manual_seed(9)
    model = component_runtime.build_model_from_spec(spec).eval()
    modules = [model.module_for(instance) for instance in instances]
    assert len({id(module) for module in modules}) == 3
    params = [next(module.parameters()) for module in modules]
    assert len({id(param) for param in params}) == 3

    idx = _token_ids()
    with torch.no_grad():
        trace = model.trace(idx)
        logits, *_ = model(idx)
    for instance in instances:
        assert (instance, "hidden") in trace
    assert logits.shape == (2, 8, TINY_ARCH["vocab_size"])
    assert model.last_aux is not None and model.last_aux.ndim == 0


def test_tiny_graph_model_train_eval_smoke():
    spec = _spec(_full_model())
    torch.manual_seed(1)
    model = component_runtime.build_model_from_spec(spec)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = _token_ids(block=8)
    y = _token_ids(block=8)
    losses = []
    for _ in range(3):
        ce, aux, z, *_ = model(x, y)
        loss = ce + 0.01 * aux + 0.001 * z
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(ce.detach()))
    assert all(torch.isfinite(torch.tensor(losses)))
    model.eval()
    with torch.no_grad():
        logits, *_ = model(x)
    assert logits.shape == (2, 8, TINY_ARCH["vocab_size"])


def test_preset_models_still_route_through_the_spec_builder():
    import runnable_spec

    spec = runnable_spec.runnable_spec_from_preset(
        "demo", overrides={"n_layer": 1}, block_size=16
    )
    assert "component_plan" not in spec
    torch.manual_seed(0)
    model = component_runtime.build_model_from_spec(spec)
    assert isinstance(model, MoEGPT)
    assert model.cfg.n_layer == spec["summary"]["n_layer"]


def test_every_forward_op_has_a_closed_runtime_handler():
    component_ops = set(typed_ir.FORWARD_COMPONENTS)
    assert component_ops <= set(component_runtime.RUNNERS)
    assert set(typed_ir.FORWARD_REGISTRY) <= set(component_runtime.RUNNERS)
