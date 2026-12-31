"""Forward (phase a) v1 component catalog (ticket #66).

These tests pin the additive v1 forward catalog layered on the typed IR
substrate: component nodes with named typed ports and semantic boundary roles,
operator-level Advanced View leaves, activations-only edges, template/repeat
expansion, a normalized component plan attached to the Runnable Spec, and
node/port-attributed validation errors. Baseline preset/legacy compilation is
covered by the G0 parity harness and is intentionally untouched here.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "models"))

import blueprint  # noqa: E402
import typed_ir  # noqa: E402

COMPONENT_OPS = {
    "Boundary Input",
    "Boundary Output",
    "Embedding",
    "Norm",
    "Attention Core",
    "SSM Mixer",
    "Parallel Mixer Core",
    "Dense FeedForward",
    "Routed MoE FFN",
    "Residual Add",
    "Gate",
    "LM Head",
    "Transformer Block Template",
    "Block Repeat",
}

OPERATOR_OPS = {
    "Op Linear",
    "Op MatMul",
    "Op Add",
    "Op Mul",
    "Op Gate",
    "Op LayerNorm",
    "Op RMSNorm",
    "Op RoPE",
    "Op Softmax",
    "Op Causal Mask",
    "Op Embedding Lookup",
    "Op Conv1D",
    "Op SSM Scan",
    "Op Router",
    "Op TopK",
    "Op Dispatch",
    "Op Combine",
    "Op Cast",
}


def test_v1_forward_registry_is_closed_and_every_op_lowers_totally():
    assert COMPONENT_OPS <= set(typed_ir.FORWARD_COMPONENTS)
    assert OPERATOR_OPS <= set(typed_ir.FORWARD_OPERATORS)
    assert set(typed_ir.FORWARD_COMPONENTS) | set(typed_ir.FORWARD_OPERATORS) == set(
        typed_ir.FORWARD_REGISTRY
    )
    for op, spec in typed_ir.FORWARD_REGISTRY.items():
        assert spec.op == op
        assert spec.ir_op
        lowered = spec.lower(_Node(op="unused", config={}))
        assert isinstance(lowered, dict)
        assert lowered["op"] == spec.ir_op
        assert isinstance(lowered["config"], dict)
        assert spec.validate_config("n", {}) == []


def test_forward_ops_are_exposed_through_the_blueprint_registry():
    assert set(typed_ir.FORWARD_REGISTRY) <= set(blueprint.OP_REGISTRY)
    assert typed_ir.FORWARD_NODE_TYPES == set(typed_ir.FORWARD_REGISTRY)


def test_boundary_nodes_expose_named_typed_ports_with_semantic_roles():
    boundary_in = typed_ir.FORWARD_COMPONENTS["Boundary Input"]
    roles = {port.name: port.role for port in boundary_in.outputs}
    assert roles == {"tokens": "tokens", "mask": "mask", "position": "position"}
    tokens = next(p for p in boundary_in.outputs if p.name == "tokens")
    assert tokens.type == typed_ir.PortType("i32", 2, ("B", "T"))
    assert next(p for p in boundary_in.outputs if p.name == "mask").type.dtype == "bool"

    boundary_out = typed_ir.FORWARD_COMPONENTS["Boundary Output"]
    assert {p.name: p.role for p in boundary_out.inputs} == {
        "logits": "predictions",
        "aux": "aux",
    }
    assert {p.name: p.role for p in boundary_out.outputs} == {
        "predictions": "predictions"
    }
    for spec in typed_ir.FORWARD_REGISTRY.values():
        for port in (*spec.inputs, *spec.outputs):
            assert port.type.dtype in typed_ir.DTYPES
            assert port.type.rank == len(port.type.dims)


def test_forward_ports_expose_activations_only_no_params_state_or_config():
    forbidden = {"params", "state", "weights", "weight", "config", "bias"}
    for op, spec in typed_ir.FORWARD_REGISTRY.items():
        for port in (*spec.inputs, *spec.outputs):
            assert port.name not in forbidden, (op, port.name)


class _Node:
    def __init__(self, op="x", config=None):
        self.id = "n"
        self.op = op
        self.config = dict(config or {})


def _edge(source, source_port, target, target_port):
    return {
        "from_node": source,
        "from_port": source_port,
        "to_node": target,
        "to_port": target_port,
    }


def _add(bp, node_id, op, config=None):
    bp["nodes"].append({"id": node_id, "type": op, "config": config or {}})


def _full_model(name="forward-model"):
    bp = blueprint.new_blueprint(name, "demo")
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


def _compile(bp):
    result = blueprint.compile_blueprint(bp)
    assert result["ok"], result["errors"]
    return result["compiled"]["runnable_spec"]


def test_full_graph_defined_model_compiles_to_normalized_component_plan():
    spec = _compile(_full_model())
    plan = spec["component_plan"]

    assert plan["version"] == typed_ir.COMPONENT_PLAN_VERSION
    assert plan["catalog_version"] == typed_ir.FORWARD_CATALOG_VERSION
    assert [entry["id"] for entry in plan["components"]] == [
        "tokens",
        "embed",
        "norm0",
        "attn",
        "res0",
        "norm1",
        "moe",
        "res1",
        "norm2",
        "head",
        "out",
    ]
    components = {entry["id"]: entry for entry in plan["components"]}
    assert components["embed"]["inputs"]["tokens"]["role"] == "tokens"
    assert components["embed"]["outputs"]["hidden"]["dims"] == ["B", 128, 1024]
    assert components["out"]["inputs"]["logits"]["role"] == "predictions"
    assert components["moe"]["outputs"]["aux"]["rank"] == 0
    assert components["moe"]["outputs"]["aux"]["dtype"] == "f32"

    assert [entry["id"] for entry in plan["residuals"]] == ["res0", "res1"]
    assert all(entry["fan_in"] == 2 for entry in plan["residuals"])
    assert plan["edges"] == sorted(plan["edges"], key=typed_ir._edge_key)
    assert any(
        entry["from_node"] == "moe"
        and entry["from_port"] == "aux"
        and entry["to_node"] == "out"
        for entry in plan["aux"]
    )
    # Existing handoff fields are untouched: graph_plan stays None, module
    # plan comes from the resolved config.
    assert spec["module_plan"]["version"] == 1
    assert spec["typed_ir"]["version"] == typed_ir.TYPED_IR_VERSION


def test_component_plan_is_deterministic_for_same_input():
    bp = _full_model("forward-det")
    first = _compile(bp)
    second = _compile(bp)
    assert first["component_plan"] == second["component_plan"]
    assert first["fingerprint"] == second["fingerprint"]


def test_residual_add_is_variadic_with_three_activation_inputs():
    bp = blueprint.new_blueprint("forward-residual", "demo")
    for node_id, op in [
        ("tokens", "Boundary Input"),
        ("embed", "Embedding"),
        ("norm_a", "Norm"),
        ("norm_b", "Norm"),
        ("res", "Residual Add"),
    ]:
        _add(bp, node_id, op)
    bp["edges"] = [
        _edge("tokens", "tokens", "embed", "tokens"),
        _edge("embed", "hidden", "norm_a", "hidden"),
        _edge("embed", "hidden", "norm_b", "hidden"),
        _edge("embed", "hidden", "res", "activations"),
        _edge("norm_a", "hidden", "res", "activations"),
        _edge("norm_b", "hidden", "res", "activations"),
    ]
    plan = _compile(bp)["component_plan"]
    assert plan["residuals"] == [
        {
            "id": "res",
            "op": "Residual Add",
            "fan_in": 3,
            "inputs": [
                {"from_node": "embed", "from_port": "hidden"},
                {"from_node": "norm_a", "from_port": "hidden"},
                {"from_node": "norm_b", "from_port": "hidden"},
            ],
        }
    ]


def test_transformer_block_template_and_block_repeat_expand_independently():
    bp = blueprint.new_blueprint("forward-repeat", "demo")
    for node_id, op, config in [
        ("tokens", "Boundary Input", {}),
        ("embed", "Embedding", {}),
        ("tpl", "Transformer Block Template", {"norm": "rms", "index": 0}),
        ("rep", "Block Repeat", {"count": 3}),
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
    plan = _compile(bp)["component_plan"]
    ids = [entry["id"] for entry in plan["components"]]
    instances = [f"rep/tpl/{index}" for index in range(3)]
    assert "tpl" not in ids and "rep" not in ids
    assert instances == [node_id for node_id in ids if node_id in instances]

    by_id = {entry["id"]: entry for entry in plan["components"]}
    assert [by_id[instance]["index"] for instance in instances] == [0, 1, 2]
    assert [by_id[instance]["config"]["index"] for instance in instances] == [
        0,
        1,
        2,
    ]
    assert all(by_id[instance]["origin"] == "tpl" for instance in instances)
    assert plan["repeats"] == [
        {
            "id": "rep",
            "template": "tpl",
            "count": 3,
            "instances": instances,
            "aux": plan["repeats"][0]["aux"],
        }
    ]
    assert len(plan["repeats"][0]["aux"]) == 3
    assert [entry["id"] for entry in plan["templates"]] == ["tpl"]
    assert plan["templates"][0]["repeat"] == "rep"

    edge_keys = {
        (edge["from_node"], edge["from_port"], edge["to_node"], edge["to_port"])
        for edge in plan["edges"]
    }
    assert ("embed", "hidden", instances[0], "hidden") in edge_keys
    assert (instances[0], "hidden", instances[1], "hidden") in edge_keys
    assert (instances[1], "hidden", instances[2], "hidden") in edge_keys
    assert (instances[2], "hidden", "head", "hidden") in edge_keys


def test_bad_wiring_reports_node_and_port_attributed_errors():
    missing = _full_model("forward-missing")
    missing["edges"] = [
        edge
        for edge in missing["edges"]
        if not (edge["to_node"] == "attn" and edge["to_port"] == "hidden")
    ]
    result = blueprint.compile_blueprint(missing)
    assert not result["ok"]
    assert any(
        "node 'attn'" in error and "required input port 'hidden'" in error
        for error in result["errors"]
    ), result["errors"]
    assert "component_plan" not in result["compiled"]["runnable_spec"]

    rank = _full_model("forward-rank")
    rank["edges"] = [
        edge
        for edge in rank["edges"]
        if not (edge["to_node"] == "norm0" and edge["to_port"] == "hidden")
    ]
    rank["edges"].append(_edge("tokens", "tokens", "norm0", "hidden"))
    result = blueprint.compile_blueprint(rank)
    assert not result["ok"]
    assert any(
        "node 'norm0' port 'hidden'" in error and "rank 2 != 3" in error
        for error in result["errors"]
    ), result["errors"]

    aux = _full_model("forward-aux-miswire")
    aux["edges"] = [
        edge
        for edge in aux["edges"]
        if not (edge["to_node"] == "out" and edge["to_port"] == "aux")
    ]
    aux["edges"].append(_edge("moe", "hidden", "out", "aux"))
    result = blueprint.compile_blueprint(aux)
    assert not result["ok"]
    assert any(
        "moe.hidden" in error and "out.aux" in error and "type mismatch" in error
        for error in result["errors"]
    ), result["errors"]

    unknown = _full_model("forward-unknown")
    _add(unknown, "mystery", "Mystery Forward")
    result = blueprint.compile_blueprint(unknown)
    assert not result["ok"]
    assert any(
        "node 'mystery'" in error and "unknown op" in error
        for error in result["errors"]
    ), result["errors"]


def test_params_and_config_are_not_wireable_onto_activation_ports():
    bp = _full_model("forward-params")
    bp["edges"].append(_edge("core", "config", "embed", "tokens"))
    result = blueprint.compile_blueprint(bp)
    assert not result["ok"]
    assert any(
        "edge type mismatch" in error
        and "core.config" in error
        and "embed.tokens" in error
        for error in result["errors"]
    ), result["errors"]


def test_forward_catalog_requires_ir_version_two():
    bp = _full_model("forward-ir1")
    bp["ir_version"] = 1
    result = blueprint.compile_blueprint(bp)
    assert not result["ok"]
    assert any("requires ir_version" in error for error in result["errors"])
    assert "component_plan" not in result["compiled"]["runnable_spec"]


def test_preset_compilation_stays_free_of_component_plan():
    import json

    bp = blueprint.new_blueprint("forward-parity-demo", "demo")
    result = blueprint.compile_blueprint(bp)
    assert result["ok"], result["errors"]
    compiled = result["compiled"]
    spec = compiled["runnable_spec"]
    assert "component_plan" not in spec
    golden = json.loads(
        (ROOT / "tests/fixtures/blueprint_parity_golden.json").read_text()
    )
    assert compiled["fingerprint"] == golden["presets"]["demo"]["fingerprint"]
