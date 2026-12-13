"""Typed IR, port types, shape inference, and structural lowering (ticket #65).

These tests pin the additive typed substrate: a closed dtype contract,
``PortType(dtype, rank, dims)`` serialization/equality, deterministic dim
unification, node/port-attributed shape errors, and total lowering of every
currently registered op without changing baseline compile output.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "models"))

import blueprint  # noqa: E402
import typed_ir  # noqa: E402


def _graph_blueprint():
    bp = blueprint.new_blueprint("typed-graph", "demo")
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


def _lower_one(op: str):
    config = {
        "Preset/Base": {"preset": "demo"},
        "Export Target": {"targets": ["checkpoint_pt"]},
        "Parallel Mixer": {"combine": "add"},
        "Transformer Block": {"index": 0},
    }.get(op, {})
    node = types.SimpleNamespace(id="n", config=config)
    return typed_ir.TYPED_REGISTRY[op].lower(node), node


def test_dtype_contract_is_closed_and_versioned():
    assert typed_ir.TYPED_IR_VERSION >= 1
    assert typed_ir.DTYPES == ("bf16", "f16", "f32", "f64", "i32", "i64", "bool")


def test_port_type_round_trips_and_compares():
    port = typed_ir.PortType("f32", 3, ("B", "T", 512))
    assert port.to_dict() == {
        "dtype": "f32",
        "rank": 3,
        "dims": ["B", "T", 512],
    }
    assert typed_ir.PortType.from_dict(port.to_dict()) == port
    assert port != typed_ir.PortType("f32", 3, ("B", "T", 256))
    assert port != typed_ir.PortType("bf16", 3, ("B", "T", 512))
    assert hash(port) == hash(typed_ir.PortType("f32", 3, ["B", "T", 512]))

    with pytest.raises(ValueError):
        typed_ir.PortType("int8", 1, ("D",))
    with pytest.raises(ValueError):
        typed_ir.PortType("f32", 2, ("D",))
    with pytest.raises(ValueError):
        typed_ir.PortType("f32", 1, ("",))
    with pytest.raises(ValueError):
        typed_ir.PortType("f32", -1, ())


def test_dim_unifier_is_deterministic_transitive_and_symbolic():
    unifier = typed_ir.DimUnifier({"D": 512})
    assert unifier.resolve("D") == 512
    unifier.unify("D", 512)

    unifier.unify("A", "B")
    unifier.unify("B", "C")
    assert unifier.resolve("A") == unifier.resolve("B") == unifier.resolve("C")
    assert unifier.resolve("A") in {"A", "B", "C"}

    unifier.unify("C", 64)
    assert unifier.resolve("A") == unifier.resolve("C") == 64

    with pytest.raises(typed_ir.DimConflict):
        unifier.unify("D", 256)
    with pytest.raises(typed_ir.DimConflict):
        unifier.unify(8, 9)

    wildcard = typed_ir.DimUnifier()
    wildcard.unify("?", "D")
    assert wildcard.resolve("?") == "D"
    wildcard.unify("D", 7)
    assert wildcard.resolve("?") == 7

    unresolved = typed_ir.DimUnifier()
    assert unresolved.resolve("?") == "?"
    assert unresolved.resolve("B") == "B"


def test_shape_inference_reports_conflicts_with_node_port_attribution():
    shape = typed_ir.ShapeInference({"D": 512})
    shape.set_port("a", "out", "out", typed_ir.PortType("f32", 1, ("D",)))
    shape.set_port("b", "in", "in", typed_ir.PortType("f32", 1, (256,)))
    shape.connect("a", "out", "b", "in")
    shape.resolve_ports()
    errors = shape.errors()
    assert any(
        "node 'b' port 'in'" in error
        and "shape conflict" in error
        and "axis 0" in error
        for error in errors
    ), errors

    mismatch = typed_ir.ShapeInference()
    mismatch.set_port("in", "tokens", "out", typed_ir.PortType("i32", 2, ("B", "T")))
    mismatch.set_port(
        "core", "config", "in", typed_ir.PortType("f32", 3, ("B", "T", "D"))
    )
    mismatch.connect("in", "tokens", "core", "config")
    mismatch.resolve_ports()
    errors = mismatch.errors()
    assert any(
        "node 'core' port 'config'" in error and "dtype i32 != f32" in error
        for error in errors
    ), errors
    assert any(
        "node 'core' port 'config'" in error and "rank 2 != 3" in error
        for error in errors
    ), errors

    unresolved = typed_ir.ShapeInference()
    unresolved.set_port("x", "out", "out", typed_ir.PortType("f32", 2, ("B", "?")))
    unresolved.resolve_ports()
    assert any(
        "node 'x' port 'out'" in error
        and "unresolved dim '?'" in error
        and "axis 1" in error
        for error in unresolved.errors()
    ), unresolved.errors()


def test_registry_is_closed_and_every_op_lowers_totally():
    assert set(typed_ir.TYPED_REGISTRY) == set(blueprint.OP_REGISTRY)
    for op, spec in typed_ir.TYPED_REGISTRY.items():
        assert spec.op == op
        assert spec.ir_op
        lowered, node = _lower_one(op)
        assert isinstance(lowered, dict)
        assert lowered["op"] == spec.ir_op
        assert isinstance(lowered["config"], dict)
        assert spec.validate_config(node.id, node.config) == []


def test_preset_lowering_is_additive_and_matches_module_plan():
    bp = blueprint.new_blueprint("typed-preset", "ssd")
    result = blueprint.compile_blueprint(bp)
    assert result["ok"], result["errors"]
    compiled = result["compiled"]
    spec = compiled["runnable_spec"]
    typed = spec["typed_ir"]

    assert typed["version"] == typed_ir.TYPED_IR_VERSION
    assert typed["dtype_contract"] == list(typed_ir.DTYPES)
    assert [op["id"] for op in typed["ops"]] == ["preset", "core", "export"]
    assert compiled["graph_plan"] is None
    assert typed["module_plan"] == spec["module_plan"]
    assert (
        compiled["fingerprint"]
        == blueprint.compile_blueprint(bp)["compiled"]["fingerprint"]
    )


def test_graph_lowering_parity_and_resolved_port_dims():
    bp = _graph_blueprint()
    result = blueprint.compile_blueprint(bp)
    assert result["ok"], result["errors"]
    compiled = result["compiled"]
    spec = compiled["runnable_spec"]
    typed = spec["typed_ir"]
    cfg = compiled["config"]

    assert typed["module_plan"] == compiled["graph_plan"] == spec["module_plan"]
    assert typed["module_plan"]["layers"] == [
        {"mixer": "attention"},
        {"mixer": "mamba"},
        {"mixer": "parallel", "combine": "gate"},
        {"mixer": "attention"},
    ]

    ops = {op["id"]: op for op in typed["ops"]}
    block_out = ops["b0"]["outputs"]["block"]
    assert block_out["dtype"] == "f32"
    assert block_out["rank"] == 3
    assert block_out["dims"] == ["B", cfg["block_size"], cfg["d_model"]]
    assert ops["attn"]["outputs"]["mixer"] == ops["b0"]["inputs"]["mixer"]
    assert ops["stack"]["inputs"]["blocks"] == block_out

    edge = next(
        edge
        for edge in typed["edges"]
        if edge["from_node"] == "b0" and edge["to_node"] == "stack"
    )
    assert edge["type"] == block_out


def test_legacy_ir_keeps_string_validation_and_no_typed_ir():
    legacy = blueprint.new_blueprint("typed-legacy", "ssd")
    legacy.pop("ir_version")
    legacy_result = blueprint.compile_blueprint(legacy)
    assert legacy_result["ok"], legacy_result["errors"]
    assert legacy_result["compiled"]["runnable_spec"]["typed_ir"] is None

    rejected = _graph_blueprint()
    rejected["ir_version"] = 1
    rejected_result = blueprint.compile_blueprint(rejected)
    assert not rejected_result["ok"]
    assert rejected_result["compiled"]["runnable_spec"]["typed_ir"] is None
    assert all("shape" not in error for error in rejected_result["errors"])


def test_invalid_graph_wiring_fails_with_node_port_attributed_typed_error():
    bp = blueprint.new_blueprint("typed-bad-wiring", "ssd")
    bp["nodes"].append({"id": "in", "type": "Input", "config": {}})
    bp["edges"] = [
        {
            "from_node": "in",
            "from_port": "config",
            "to_node": "core",
            "to_port": "config",
        }
    ]
    result = blueprint.compile_blueprint(bp)
    assert not result["ok"]
    assert any(
        "node 'core' port 'config'" in error and "dtype i32 != f32" in error
        for error in result["errors"]
    ), result["errors"]
    assert result["compiled"]["graph_plan"] is None
    assert result["compiled"]["runnable_spec"]["typed_ir"] is None
