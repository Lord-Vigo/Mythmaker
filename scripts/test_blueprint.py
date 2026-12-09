import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blueprint
from graph_plan import (MAX_BLOCK_STACK_FAN_IN, MAX_GRAPH_EDGES,
                        MAX_GRAPH_NODES, MAX_N_LAYER)


def has_error(result, needle: str) -> bool:
    return any(needle in error for error in result["errors"])


def graph_blueprint():
    bp = blueprint.new_blueprint("graph-test", "demo")
    bp["nodes"][1]["config"]["n_layer"] = 4
    bp["nodes"].extend([
        {"id": "attn", "type": "Attention Mixer", "config": {}},
        {"id": "mamba", "type": "Mamba Mixer", "config": {}},
        {"id": "par", "type": "Parallel Mixer", "config": {"combine": "gate"}},
        {"id": "b0", "type": "Transformer Block", "config": {"index": 0}},
        {"id": "b1", "type": "Transformer Block", "config": {"index": 1}},
        {"id": "b2", "type": "Transformer Block", "config": {"index": 2}},
        {"id": "b3", "type": "Transformer Block", "config": {"index": 3}},
        {"id": "stack", "type": "Block Stack", "config": {}},
    ])
    def edge(source, source_port, target, target_port):
        return {"from_node": source, "from_port": source_port,
                "to_node": target, "to_port": target_port}
    bp["edges"] = [
        edge("attn", "mixer", "b0", "mixer"),
        edge("mamba", "mixer", "b1", "mixer"),
        edge("attn", "mixer", "par", "attention"),
        edge("mamba", "mixer", "par", "mamba"),
        edge("par", "mixer", "b2", "mixer"),
        edge("attn", "mixer", "b3", "mixer"),
    ] + [edge(f"b{i}", "block", "stack", "blocks") for i in range(4)]
    return bp


def main():
    bp = blueprint.new_blueprint("ssd-test", "ssd")
    result = blueprint.compile_blueprint(bp)
    assert result["ok"], result["errors"]
    caps = result["compiled"]["export_capabilities"]
    assert caps["trainable"]
    assert caps["checkpoint_pt"]
    assert caps["gguf_qwen2moe"], caps["reasons"]
    assert not caps["gguf_gpt2moe"], caps["reasons"]
    assert caps["hf_safetensors"], caps["reasons"]

    mamba = blueprint.new_blueprint("mamba-test", "mamba-demo")
    mamba_result = blueprint.compile_blueprint(mamba)
    assert mamba_result["ok"], mamba_result["errors"]
    mamba_caps = mamba_result["compiled"]["export_capabilities"]
    assert mamba_caps["trainable"]
    assert not mamba_caps["gguf_qwen2moe"]
    assert any("mixer_type" in r
               for r in mamba_caps["reasons"]["gguf_qwen2moe"])
    assert not mamba_caps["gguf_gpt2moe"]
    assert any("mixer_type" in r
               for r in mamba_caps["reasons"]["gguf_gpt2moe"])
    assert not mamba_caps["hf_safetensors"]
    assert any("mixer_type" in r
               for r in mamba_caps["reasons"]["hf_safetensors"])

    form = {
        "name": "form-test",
        "preset": "ssd",
        "d_model": 512,
        "n_layer": 4,
        "n_heads": 8,
        "head_dim": 64,
        "rms_norm": 1,
        "shared_expert_gate": 1,
        "attn_out_bias": 0,
        "expert_renorm": 0,
        "block_size": 128,
    }
    form_bp = blueprint.blueprint_from_form(form)
    form_result = blueprint.compile_blueprint(form_bp)
    assert form_result["ok"], form_result["errors"]
    arch = form_result["compiled"]["arch_overrides"]
    assert arch["d_model"] == 512
    assert arch["n_layer"] == 4
    assert arch["rms_norm"] is True
    assert form_result["compiled"]["train_settings"]["block_size"] == 128
    assert not form_result["compiled"]["export_capabilities"]["gguf_gpt2moe"]
    assert blueprint.compile_blueprint(form_bp)["compiled"]["fingerprint"] == \
        form_result["compiled"]["fingerprint"]

    bad = blueprint.new_blueprint("bad-test", "ssd")
    bad["nodes"][1]["config"]["d_model"] = 0
    bad_result = blueprint.compile_blueprint(bad)
    assert not bad_result["ok"]
    assert any("d_model" in e for e in bad_result["errors"])
    for target, reasons in bad_result["compiled"]["export_capabilities"][
            "reasons"].items():
        if target != "checkpoint_pt":
            assert any("compile errors" in r for r in reasons)

    for version in (3, -1, True):
        bad_version = blueprint.new_blueprint("version-negative", "ssd")
        bad_version["ir_version"] = version
        assert has_error(blueprint.compile_blueprint(bad_version), "ir_version")

    legacy = blueprint.new_blueprint("legacy-test", "ssd")
    legacy.pop("ir_version")
    legacy_result = blueprint.compile_blueprint(legacy)
    assert legacy_result["ok"], legacy_result["errors"]
    assert legacy_result["compiled"]["arch_overrides"] == \
        result["compiled"]["arch_overrides"]
    assert legacy_result["compiled"]["export_capabilities"] == \
        result["compiled"]["export_capabilities"]
    assert legacy_result["compiled"]["graph"]["ir_version"] == 0

    unknown = blueprint.new_blueprint("unknown-test", "ssd")
    unknown["nodes"].append({"id": "x", "type": "Mystery", "config": {}})
    assert has_error(blueprint.compile_blueprint(unknown), "unknown op")

    duplicate = blueprint.new_blueprint("duplicate-test", "ssd")
    duplicate["nodes"][1]["id"] = "preset"
    assert has_error(blueprint.compile_blueprint(duplicate), "duplicate node id")

    dangling = blueprint.new_blueprint("dangling-test", "ssd")
    dangling["edges"] = [{"from_node": "core", "from_port": "config",
                          "to_node": "missing", "to_port": "config"}]
    assert has_error(blueprint.compile_blueprint(dangling), "unknown")

    mismatched = blueprint.new_blueprint("mismatch-test", "ssd")
    mismatched["edges"] = [{"from_node": "preset", "from_port": "preset",
                            "to_node": "core", "to_port": "config"}]
    assert has_error(blueprint.compile_blueprint(mismatched), "type mismatch")

    double_input = blueprint.new_blueprint("double-input-test", "ssd")
    double_input["edges"] = [
        {"from_node": "preset", "from_port": "config",
         "to_node": "core", "to_port": "config"},
        {"from_node": "preset", "from_port": "config",
         "to_node": "core", "to_port": "config"},
    ]
    assert has_error(blueprint.compile_blueprint(double_input),
                     "already connected")

    cycle = blueprint.new_blueprint("cycle-test", "ssd")
    cycle["nodes"].append({"id": "attn", "type": "Attention", "config": {}})
    cycle["edges"] = [
        {"from_node": "core", "from_port": "config",
         "to_node": "attn", "to_port": "config"},
        {"from_node": "attn", "from_port": "config",
         "to_node": "core", "to_port": "config"},
    ]
    assert has_error(blueprint.compile_blueprint(cycle), "cycle")

    graph = blueprint.build_graph_spec(
        blueprint.normalize_blueprint(form_bp))
    assert graph[1] == []
    assert len(graph[0].nodes) == 3
    assert len(graph[0].edges) == 0

    version_base = blueprint.new_blueprint("version-test", "ssd")
    version_one = dict(version_base)
    version_one["ir_version"] = 1
    version_two = dict(version_base)
    version_two["ir_version"] = 2
    assert blueprint.compile_blueprint(version_one)["compiled"]["fingerprint"] \
        != blueprint.compile_blueprint(version_two)["compiled"]["fingerprint"]

    legacy_graph = graph_blueprint()
    legacy_graph["ir_version"] = 1
    legacy_graph_result = blueprint.compile_blueprint(legacy_graph)
    assert has_error(legacy_graph_result, "requires ir_version 2")
    assert legacy_graph_result["compiled"]["graph_plan"] is None

    graph_bp = graph_blueprint()
    graph_result = blueprint.compile_blueprint(graph_bp)
    assert graph_result["ok"], graph_result["errors"]
    plan = graph_result["compiled"]["graph_plan"]
    assert plan["version"] == 1
    assert plan["layers"] == [
        {"mixer": "attention"}, {"mixer": "mamba"},
        {"mixer": "parallel", "combine": "gate"}, {"mixer": "attention"}]
    graph_caps = graph_result["compiled"]["export_capabilities"]
    assert graph_caps["checkpoint_pt"]
    assert not graph_caps["gguf_qwen2moe"]
    assert any("graph-defined" in r
               for r in graph_caps["reasons"]["gguf_qwen2moe"])
    assert not graph_caps["gguf_gpt2moe"]
    assert any("graph-defined" in r
               for r in graph_caps["reasons"]["gguf_gpt2moe"])

    bad_combine = graph_blueprint()
    bad_combine["nodes"][5]["config"]["combine"] = "concat"
    bad_combine_result = blueprint.compile_blueprint(bad_combine)
    assert has_error(bad_combine_result, "combine")
    assert bad_combine_result["compiled"]["graph_plan"] is None

    bad_index = graph_blueprint()
    bad_index["nodes"][7]["config"]["index"] = 9
    bad_index_result = blueprint.compile_blueprint(bad_index)
    assert has_error(bad_index_result, "indices")
    assert bad_index_result["compiled"]["graph_plan"] is None

    duplicate_index = graph_blueprint()
    duplicate_index["nodes"][8]["config"]["index"] = 0
    duplicate_index_result = blueprint.compile_blueprint(duplicate_index)
    assert has_error(duplicate_index_result, "indices")
    assert duplicate_index_result["compiled"]["graph_plan"] is None

    degree_mismatch = graph_blueprint()
    degree_mismatch["nodes"][1]["config"]["n_layer"] = 5
    degree_mismatch_result = blueprint.compile_blueprint(degree_mismatch)
    assert has_error(degree_mismatch_result, "indices")
    assert degree_mismatch_result["compiled"]["graph_plan"] is None

    too_many_layers = graph_blueprint()
    too_many_layers["nodes"][1]["config"]["n_layer"] = MAX_N_LAYER + 1
    assert has_error(blueprint.compile_blueprint(too_many_layers),
                     f"n_layer must be <= {MAX_N_LAYER}")

    too_many_nodes = blueprint.new_blueprint("too-many-nodes", "ssd")
    too_many_nodes["nodes"] = [
        {"id": f"n{i}", "type": "Attention", "config": {}}
        for i in range(MAX_GRAPH_NODES + 1)]
    try:
        blueprint.normalize_blueprint(too_many_nodes)
        raise AssertionError("node cap was not enforced")
    except ValueError as exc:
        assert f"nodes must be <= {MAX_GRAPH_NODES}" in str(exc)

    too_many_edges = blueprint.new_blueprint("too-many-edges", "ssd")
    too_many_edges["edges"] = [
        {"from_node": "preset", "from_port": "preset",
         "to_node": "core", "to_port": "config"}
        for _ in range(MAX_GRAPH_EDGES + 1)]
    try:
        blueprint.normalize_blueprint(too_many_edges)
        raise AssertionError("edge cap was not enforced")
    except ValueError as exc:
        assert f"edges must be <= {MAX_GRAPH_EDGES}" in str(exc)

    too_many_blocks = blueprint.new_blueprint("too-many-blocks", "demo")
    too_many_blocks["ir_version"] = 2
    too_many_blocks["nodes"] = [{"id": "stack", "type": "Block Stack",
                                 "config": {}}]
    too_many_blocks["nodes"].extend(
        {"id": f"b{i}", "type": "Transformer Block",
         "config": {"index": i % MAX_BLOCK_STACK_FAN_IN}}
        for i in range(MAX_BLOCK_STACK_FAN_IN + 1))
    too_many_blocks["edges"] = [
        {"from_node": f"b{i}", "from_port": "block",
         "to_node": "stack", "to_port": "blocks"}
        for i in range(MAX_BLOCK_STACK_FAN_IN + 1)]
    _, fan_in_errors, _ = blueprint.build_graph_spec(too_many_blocks)
    assert any("fan-in must be <= " in error for error in fan_in_errors)

    frozen = json.loads(json.dumps(form_bp))
    frozen["id"] = "bp-frozen-id"
    frozen["name"] = "frozen-test"
    frozen["viewport"] = {"x": 999, "y": 999, "zoom": 3}
    frozen["metadata"] = {"created_at": 1, "updated_at": 2, "author": "x"}
    for node in frozen["nodes"]:
        node["position"] = {"x": 123, "y": 456}
    assert blueprint.compile_blueprint(frozen)["compiled"]["fingerprint"] == \
        form_result["compiled"]["fingerprint"]

    dense_graph = graph_blueprint()
    dense_graph["nodes"][1]["config"]["model_family"] = "dense_attention"
    dense_result = blueprint.compile_blueprint(dense_graph)
    assert has_error(dense_result, "dense_attention profiles")
    assert dense_result["compiled"]["graph_plan"] is None

    missing_mixer = graph_blueprint()
    missing_mixer["edges"] = [e for e in missing_mixer["edges"]
                              if not (e["to_node"] == "b3"
                                      and e["to_port"] == "mixer")]
    assert has_error(blueprint.compile_blueprint(missing_mixer),
                     "mixer input needs exactly one connection")

    original_compiler_version = blueprint.COMPILER_VERSION
    try:
        blueprint.COMPILER_VERSION = original_compiler_version + 1
        bumped = blueprint.compile_blueprint(form_bp)
        assert bumped["compiled"]["fingerprint"] != \
            form_result["compiled"]["fingerprint"]
        assert bumped["compiled"]["graph"]["compiler_version"] == \
            original_compiler_version + 1
    finally:
        blueprint.COMPILER_VERSION = original_compiler_version

    changed_plan = graph_blueprint()
    changed_plan["nodes"][5]["config"]["combine"] = "add"
    assert blueprint.compile_blueprint(changed_plan)["compiled"]["fingerprint"] \
        != graph_result["compiled"]["fingerprint"]

    repeated = [blueprint.compile_blueprint(graph_bp)["compiled"]
                for _ in range(3)]
    assert all(item == repeated[0] for item in repeated)
    assert all(item["fingerprint"] == repeated[0]["fingerprint"]
               for item in repeated)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        path = blueprint.save_blueprint(form_bp, root)
        assert path.exists()
        saved = json.loads(path.read_text())
        saved_result = blueprint.compile_blueprint(saved)
        assert saved["compiled"]["fingerprint"] == \
            saved_result["compiled"]["fingerprint"]
        saved["compiled"]["graph"]["compiler_version"] = \
            original_compiler_version - 1
        saved["compiled"]["graph"]["graph_plan_version"] = -1
        saved["compiled"]["fingerprint"] = "stale"
        path.write_text(json.dumps(saved))
        items = blueprint.list_blueprints(root)
        assert [item["name"] for item in items] == ["form-test"]
        assert items[0]["fingerprint"] == saved_result["compiled"]["fingerprint"]
        loaded = blueprint.load_blueprint("form-test", root)
        assert loaded["id"] == form_bp["id"]
        assert loaded["compiled"]["fingerprint"] == \
            saved_result["compiled"]["fingerprint"]
        assert loaded["compiled"]["graph"]["compiler_version"] == \
            original_compiler_version
        assert loaded["compiled"]["graph"]["graph_plan_version"] == \
            blueprint.GRAPH_PLAN_VERSION
        assert blueprint.delete_blueprint("form-test", root)
        assert not blueprint.list_blueprints(root)
        assert not blueprint.delete_blueprint("form-test", root)

    print(json.dumps(result["compiled"]["export_capabilities"], indent=2))
    print("blueprint compiler smoke tests passed")


if __name__ == "__main__":
    main()
