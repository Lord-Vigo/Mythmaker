"""Blueprint compiler: validate a model blueprint, build the typed IR, and lower
it to a model config plus a per-layer graph plan.

The entry point is ``compile_blueprint``. Compilation is deterministic for a
given input and ``COMPILER_VERSION``; the result carries the model config, graph
plan, summary, export capabilities, and a fingerprint.
"""

import copy
import hashlib
import json
import os
import re
import sys
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from exporters.registry import capabilities as export_capabilities
from graph_plan import (GRAPH_PLAN_VERSION, MAX_BLOCK_STACK_FAN_IN,
                        MAX_GRAPH_EDGES, MAX_GRAPH_NODES)
from presets import (ARCH_BOOLS, ARCH_ENUMS, ARCH_FLOATS, ARCH_KEYS,
                     ARCH_STRINGS, ARCH_ZERO_OK, PRESETS, build_config,
                     resolve_mixer_plan, summarize_config, validate_arch)
from runnable_spec import (blockers_for_config, build_runnable_spec,
                           compiled_cache_from_spec, module_plan_from_config)
from typed_ir import (FORWARD_NODE_TYPES, FORWARD_REGISTRY,
                      lower_component_plan, lower_typed_ir)

BLUEPRINT_VERSION = 1
LEGACY_IR_VERSION = 0
IR_VERSION = 2
SUPPORTED_IR_VERSIONS = (LEGACY_IR_VERSION, 1, IR_VERSION)
COMPILER_VERSION = 3
_NAME_RE = re.compile(r"[a-z][a-z0-9_-]{0,31}")
ARCH_INPUT_KEYS = (*ARCH_KEYS, *ARCH_ZERO_OK, *ARCH_FLOATS, *ARCH_BOOLS,
                   *ARCH_ENUMS, *ARCH_STRINGS)
TRAIN_INPUT_KEYS = ("block_size",)


@dataclass(frozen=True)
class PortSpec:
    name: str
    direction: str
    value_type: str
    repeatable: bool = False


@dataclass(frozen=True)
class NodeSpec:
    op: str
    inputs: tuple[PortSpec, ...] = ()
    outputs: tuple[PortSpec, ...] = ()
    config_types: dict[str, str] = field(default_factory=dict)
    lowers_to_arch: bool = False


@dataclass(frozen=True)
class NodeInstance:
    id: str
    spec: NodeSpec
    config: dict


@dataclass(frozen=True)
class EdgeSpec:
    source: str
    source_port: str
    target: str
    target_port: str
    value_type: str


@dataclass(frozen=True)
class GraphSpec:
    ir_version: int
    nodes: tuple[NodeInstance, ...]
    edges: tuple[EdgeSpec, ...]


def _arch_config_types() -> dict[str, str]:
    out = {}
    for key in (*ARCH_KEYS, *ARCH_ZERO_OK):
        out[key] = "int"
    for key in ARCH_FLOATS:
        out[key] = "float"
    for key in ARCH_BOOLS:
        out[key] = "bool"
    for key in (*ARCH_ENUMS, *ARCH_STRINGS):
        out[key] = "str"
    return out


ARCH_CONFIG_TYPES = _arch_config_types()
_CONFIG_IN = (PortSpec("config", "in", "arch_config"),)
_CONFIG_OUT = (PortSpec("config", "out", "arch_config"),)


def _config_node(op: str) -> NodeSpec:
    return NodeSpec(op, inputs=_CONFIG_IN, outputs=_CONFIG_OUT,
                    config_types=dict(ARCH_CONFIG_TYPES), lowers_to_arch=True)


OP_REGISTRY = {
    "Preset/Base": NodeSpec(
        "Preset/Base", outputs=(PortSpec("preset", "out", "str"), *_CONFIG_OUT),
        config_types={"preset": "str"}),
    "Export Target": NodeSpec(
        "Export Target", inputs=_CONFIG_IN,
        config_types={"targets": "list[str]"}),
    "Validation": NodeSpec("Validation", inputs=_CONFIG_IN,
                           outputs=_CONFIG_OUT),
    "Validation Node": NodeSpec("Validation Node", inputs=_CONFIG_IN,
                                outputs=_CONFIG_OUT),
    "Input": NodeSpec("Input", outputs=_CONFIG_OUT),
    "Attention Mixer": NodeSpec(
        "Attention Mixer",
        outputs=(PortSpec("mixer", "out", "mixer_spec"),)),
    "Mamba Mixer": NodeSpec(
        "Mamba Mixer",
        outputs=(PortSpec("mixer", "out", "mixer_spec"),)),
    "Parallel Mixer": NodeSpec(
        "Parallel Mixer",
        inputs=(PortSpec("attention", "in", "mixer_spec"),
                PortSpec("mamba", "in", "mixer_spec")),
        outputs=(PortSpec("mixer", "out", "mixer_spec"),),
        config_types={"combine": "str"}),
    "Transformer Block": NodeSpec(
        "Transformer Block",
        inputs=(PortSpec("mixer", "in", "mixer_spec"),),
        outputs=(PortSpec("block", "out", "block_spec"),),
        config_types={"index": "int"}),
    "Block Stack": NodeSpec(
        "Block Stack",
        inputs=(PortSpec("blocks", "in", "block_spec", repeatable=True),),
        outputs=(PortSpec("config", "out", "arch_config"),)),
    **{op: _config_node(op) for op in (
        "Core", "Attention", "Dense FFN", "Sequence Mixer", "Model Family",
        "Routed MoE", "Shared Expert", "Big Experts",
        "Norm/RoPE/Export Semantics", "SSD Locality")},
}


def _forward_value_type(port) -> str:
    if port.role == "aux" or port.type.rank == 0:
        return "aux_scalar"
    return "activation"


def _forward_node_spec(spec) -> NodeSpec:
    return NodeSpec(
        spec.op,
        inputs=tuple(PortSpec(p.name, "in", _forward_value_type(p),
                              repeatable=p.repeatable)
                     for p in spec.inputs),
        outputs=tuple(PortSpec(p.name, "out", _forward_value_type(p),
                               repeatable=p.repeatable)
                      for p in spec.outputs),
        config_types=dict(spec.config_types),
    )


OP_REGISTRY.update(
    {op: _forward_node_spec(spec) for op, spec in FORWARD_REGISTRY.items()})
OP_ALIASES = {
    "preset": "Preset/Base",
    "export": "Export Target",
    "validation": "Validation",
    "validation_node": "Validation Node",
    "input": "Input",
    "core": "Core",
    "attention": "Attention",
    "dense_ffn": "Dense FFN",
    "sequence_mixer": "Sequence Mixer",
    "model_family": "Model Family",
    "routed_moe": "Routed MoE",
    "shared_expert": "Shared Expert",
    "big_experts": "Big Experts",
    "norm_rope": "Norm/RoPE/Export Semantics",
    "ssd_locality": "SSD Locality",
    "attention_mixer": "Attention Mixer",
    "mamba_mixer": "Mamba Mixer",
    "parallel_mixer": "Parallel Mixer",
    "block": "Transformer Block",
    "transformer_block": "Transformer Block",
    "block_stack": "Block Stack",
    "boundary_input": "Boundary Input",
    "boundary_output": "Boundary Output",
    "embedding": "Embedding",
    "norm": "Norm",
    "attention_core": "Attention Core",
    "ssm_mixer": "SSM Mixer",
    "parallel_core": "Parallel Mixer Core",
    "routed_moe_ffn": "Routed MoE FFN",
    "residual_add": "Residual Add",
    "gate": "Gate",
    "lm_head": "LM Head",
    "transformer_block_template": "Transformer Block Template",
    "block_repeat": "Block Repeat",
    **{f"op_{op[3:].lower().replace(' ', '_')}": op
       for op in FORWARD_REGISTRY if op.startswith("Op ")},
}
CONFIG_NODE_TYPES = {op for op, spec in OP_REGISTRY.items()
                     if spec.lowers_to_arch}
GRAPH_NODE_TYPES = {"Attention Mixer", "Mamba Mixer", "Parallel Mixer",
                    "Transformer Block", "Block Stack"} | FORWARD_NODE_TYPES
ALL_NODE_TYPES = set(OP_REGISTRY)


def _canonical_op(op) -> str | None:
    if not isinstance(op, str):
        return None
    return OP_ALIASES.get(op, op)



def blueprint_dir(root: Path | str | None = None) -> Path:
    return Path(root or PROJECT_ROOT) / "runs" / "blueprints"


def _digest(data) -> str:
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _semantic_fingerprint_input(blueprint: dict, arch: dict, settings: dict,
                                graph_plan: dict | None) -> dict:
    nodes = [
        {"id": node.get("id"), "type": node.get("type"),
         "config": node.get("config") or {}}
        for node in sorted(blueprint["nodes"],
                           key=lambda node: str(node.get("id")))]
    edges = []
    for edge in blueprint["edges"]:
        source, source_port, target, target_port = _edge_endpoints(edge)
        edges.append({"from_node": source, "from_port": source_port,
                      "to_node": target, "to_port": target_port})
    edges.sort(key=lambda edge: (str(edge["from_node"]),
                                 str(edge["from_port"]),
                                 str(edge["to_node"]),
                                 str(edge["to_port"])))
    return {
        "blueprint_version": BLUEPRINT_VERSION,
        "ir_version": blueprint.get("ir_version", LEGACY_IR_VERSION),
        "compiler_version": COMPILER_VERSION,
        "graph_plan_version": GRAPH_PLAN_VERSION,
        "base_preset": blueprint["base_preset"],
        "nodes": nodes,
        "edges": edges,
        "train_settings": settings,
        "arch_overrides": arch,
        "graph_plan": graph_plan,
    }


def _compiled_is_current(data: dict) -> bool:
    compiled = data.get("compiled") or {}
    graph = compiled.get("graph") or {}
    expected_graph = {
        "blueprint_version": BLUEPRINT_VERSION,
        "ir_version": data.get("ir_version", LEGACY_IR_VERSION),
        "compiler_version": COMPILER_VERSION,
        "graph_plan_version": GRAPH_PLAN_VERSION,
    }
    if any(graph.get(key) != value for key, value in expected_graph.items()):
        return False
    fresh = compile_blueprint(data)["compiled"]
    return compiled.get("fingerprint") == fresh.get("fingerprint")


def _refresh_compiled(data: dict) -> None:
    if not _compiled_is_current(data):
        data["compiled"] = compile_blueprint(data)["compiled"]


def _name_path(name: str, root: Path | str | None = None) -> Path:
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise ValueError("blueprint name: lowercase letters, digits, '-', '_' "
                         "(max 32 chars, must start with a letter)")
    return blueprint_dir(root) / f"{name}.json"


def new_blueprint(name: str, base_preset: str = "spec32") -> dict:
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise ValueError("blueprint name: lowercase letters, digits, '-', '_' "
                         "(max 32 chars, must start with a letter)")
    if base_preset not in PRESETS:
        raise ValueError(f"unknown preset: {base_preset}")
    now = time.time()
    return {
        "blueprint_version": BLUEPRINT_VERSION,
        "ir_version": IR_VERSION,
        "id": f"bp-{uuid.uuid4().hex[:12]}",
        "name": name,
        "base_preset": base_preset,
        "nodes": [
            {"id": "preset", "type": "Preset/Base",
             "config": {"preset": base_preset}, "position": {"x": 40, "y": 40}},
            {"id": "core", "type": "Core", "config": {},
             "position": {"x": 320, "y": 40}},
            {"id": "export", "type": "Export Target",
             "config": {"targets": ["checkpoint_pt"]},
             "position": {"x": 600, "y": 40}},
        ],
        "edges": [],
        "viewport": {"x": 0, "y": 0, "zoom": 1.0},
        "metadata": {"created_at": now, "updated_at": now, "author": None},
        "train_settings": {},
        "compiled": {},
    }


def normalize_blueprint(data) -> dict:
    """Validate and canonicalize a raw blueprint dict.

    Raises ``ValueError`` on a bad version, shape, node, or edge. Returns the
    canonical dict used by the rest of the compiler.
    """
    if not isinstance(data, dict):
        raise ValueError("blueprint must be a JSON object")
    version = data.get("blueprint_version")
    if version != BLUEPRINT_VERSION:
        raise ValueError(f"unsupported blueprint_version {version!r}; "
                         f"expected {BLUEPRINT_VERSION}")
    name = data.get("name")
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise ValueError("blueprint name: lowercase letters, digits, '-', '_' "
                         "(max 32 chars, must start with a letter)")
    preset = data.get("base_preset")
    if preset not in PRESETS:
        raise ValueError(f"unknown base_preset: {preset!r}")
    ir_version = data.get("ir_version", LEGACY_IR_VERSION)
    if (isinstance(ir_version, bool) or not isinstance(ir_version, int)
            or ir_version not in SUPPORTED_IR_VERSIONS):
        raise ValueError(
            f"unsupported ir_version {ir_version!r}; expected one of "
            f"{SUPPORTED_IR_VERSIONS}")
    nodes_in = data.get("nodes", [])
    edges = data.get("edges", [])
    if not isinstance(nodes_in, list) or any(not isinstance(n, dict) for n in nodes_in):
        raise ValueError("blueprint nodes must be a list of objects")
    if not isinstance(edges, list) or any(not isinstance(e, dict) for e in edges):
        raise ValueError("blueprint edges must be a list of objects")
    if len(nodes_in) > MAX_GRAPH_NODES:
        raise ValueError(f"blueprint nodes must be <= {MAX_GRAPH_NODES}")
    if len(edges) > MAX_GRAPH_EDGES:
        raise ValueError(f"blueprint edges must be <= {MAX_GRAPH_EDGES}")
    nodes = []
    for raw in nodes_in:
        node = dict(raw)
        config = node.get("config", {})
        if not isinstance(config, dict):
            raise ValueError(f"node {node.get('id')!r} config must be an object")
        node["config"] = dict(config)
        op = _canonical_op(node.get("type"))
        if op is not None:
            node["type"] = op
        nodes.append(node)
    train_settings = data.get("train_settings", {})
    if not isinstance(train_settings, dict):
        raise ValueError("train_settings must be an object")
    metadata = data.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be an object")
    viewport = data.get("viewport", {})
    if not isinstance(viewport, dict):
        raise ValueError("viewport must be an object")
    result = dict(data)
    result.update({
        "blueprint_version": BLUEPRINT_VERSION,
        "ir_version": ir_version,
        "id": str(data.get("id") or f"bp-{_digest(data)[:12]}"),
        "name": name,
        "base_preset": preset,
        "nodes": nodes,
        "edges": [dict(edge) for edge in edges],
        "viewport": dict(viewport),
        "metadata": dict(metadata),
        "train_settings": dict(train_settings),
        "compiled": data.get("compiled") if isinstance(data.get("compiled"), dict) else {},
    })
    return result


def _node_overrides(blueprint: dict) -> dict:
    out = {}
    for node in blueprint["nodes"]:
        if node.get("type") not in CONFIG_NODE_TYPES:
            continue
        config = node.get("config") or {}
        for key in ARCH_INPUT_KEYS:
            if key in config and config[key] not in (None, ""):
                out[key] = config[key]
    return out


def _train_settings(blueprint: dict) -> dict:
    raw = blueprint.get("train_settings") or {}
    out = {}
    for key in TRAIN_INPUT_KEYS:
        if key in raw and raw[key] not in (None, ""):
            out[key] = int(raw[key])
    return out


def _value_type_ok(value, expected: str) -> bool:
    if expected == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "bool":
        return isinstance(value, bool) or value in (0, 1)
    if expected == "str":
        return isinstance(value, str)
    if expected == "list[str]":
        return isinstance(value, list) and all(isinstance(x, str) for x in value)
    return False


def _validate_node_config(node_id: str, config: dict, spec: NodeSpec,
                          strict: bool, errors: list[str]):
    for key, value in config.items():
        expected = spec.config_types.get(key)
        if expected is None:
            if strict:
                errors.append(f"node {node_id!r}: unknown config key {key!r}")
            continue
        if strict and not _value_type_ok(value, expected):
            errors.append(f"node {node_id!r}: config {key!r} must be {expected}")


def _edge_value(value):
    if isinstance(value, dict):
        node = value.get("node", value.get("id"))
        port = value.get("port")
        return node, port
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return value[0], value[1]
    return value, None


def _edge_endpoints(edge: dict):
    source = edge.get("from_node", edge.get("source", edge.get("from")))
    target = edge.get("to_node", edge.get("target", edge.get("to")))
    source_id, inline_source_port = _edge_value(source)
    target_id, inline_target_port = _edge_value(target)
    source_port = edge.get("from_port", edge.get("source_port",
                                                 inline_source_port))
    target_port = edge.get("to_port", edge.get("target_port",
                                               inline_target_port))
    return (source_id, source_port or "config",
            target_id, target_port or "config")


def _graph_has_cycle(adjacency: dict[str, set[str]]) -> bool:
    colors = {}

    def visit(node_id: str) -> bool:
        colors[node_id] = 1
        for next_id in adjacency.get(node_id, ()):
            if colors.get(next_id) == 1:
                return True
            if colors.get(next_id, 0) == 0 and visit(next_id):
                return True
        colors[node_id] = 2
        return False

    return any(colors.get(node_id, 0) == 0 and visit(node_id)
               for node_id in adjacency)


def build_graph_spec(blueprint: dict) -> tuple[GraphSpec, list[str], list[str]]:
    """Build the typed graph from a normalized blueprint.

    Returns ``(graph, errors, warnings)``; ``errors`` is non-empty when the
    blueprint violates the IR schema.
    """
    errors = []
    warnings = []
    if len(blueprint["nodes"]) > MAX_GRAPH_NODES:
        errors.append(f"blueprint nodes must be <= {MAX_GRAPH_NODES}")
    if len(blueprint["edges"]) > MAX_GRAPH_EDGES:
        errors.append(f"blueprint edges must be <= {MAX_GRAPH_EDGES}")
    ir_version = int(blueprint.get("ir_version") or LEGACY_IR_VERSION)
    strict = ir_version > LEGACY_IR_VERSION
    instances = []
    specs = {}
    seen_ids = set()
    for node in blueprint["nodes"]:
        node_id = node.get("id")
        if not isinstance(node_id, str) or not node_id:
            errors.append("node id must be a non-empty string")
            continue
        if node_id in seen_ids:
            errors.append(f"duplicate node id {node_id!r}")
            continue
        seen_ids.add(node_id)
        op = node.get("type")
        spec = OP_REGISTRY.get(op)
        if spec is None:
            errors.append(f"node {node_id!r}: unknown op {op!r}")
            continue
        if op in GRAPH_NODE_TYPES and ir_version < IR_VERSION:
            errors.append(f"node {node_id!r}: graph op {op!r} requires "
                          f"ir_version {IR_VERSION}")
            continue
        specs[node_id] = spec
        instances.append(NodeInstance(node_id, spec, node.get("config") or {}))
        _validate_node_config(node_id, node.get("config") or {}, spec,
                              strict, errors)

    edges = []
    occupied_inputs = set()
    fan_in_counts = defaultdict(int)
    adjacency = defaultdict(set)
    if strict:
        for edge in blueprint["edges"]:
            source_id, source_port, target_id, target_port = \
                _edge_endpoints(edge)
            if source_id not in specs:
                errors.append(f"edge source node {source_id!r} is unknown")
                continue
            if target_id not in specs:
                errors.append(f"edge target node {target_id!r} is unknown")
                continue
            source_port_spec = next(
                (p for p in specs[source_id].outputs if p.name == source_port),
                None)
            target_port_spec = next(
                (p for p in specs[target_id].inputs if p.name == target_port),
                None)
            if source_port_spec is None:
                errors.append(f"node {source_id!r}: unknown output port "
                              f"{source_port!r}")
                continue
            if target_port_spec is None:
                errors.append(f"node {target_id!r}: unknown input port "
                              f"{target_port!r}")
                continue
            if (source_port_spec.value_type != target_port_spec.value_type
                    and "any" not in (source_port_spec.value_type,
                                      target_port_spec.value_type)):
                errors.append(
                    f"edge type mismatch: {source_id}.{source_port} "
                    f"({source_port_spec.value_type}) -> "
                    f"{target_id}.{target_port} "
                    f"({target_port_spec.value_type})")
                continue
            target_key = (target_id, target_port)
            if (not target_port_spec.repeatable
                    and target_key in occupied_inputs):
                errors.append(f"node {target_id!r}: input port "
                              f"{target_port!r} is already connected")
                continue
            if target_port_spec.repeatable:
                fan_in_counts[target_key] += 1
                if fan_in_counts[target_key] > MAX_BLOCK_STACK_FAN_IN:
                    errors.append(f"node {target_id!r}: input port "
                                  f"{target_port!r} fan-in must be <= "
                                  f"{MAX_BLOCK_STACK_FAN_IN}")
                    continue
            occupied_inputs.add(target_key)
            adjacency[source_id].add(target_id)
            edges.append(EdgeSpec(source_id, source_port, target_id,
                                  target_port, source_port_spec.value_type))
        if _graph_has_cycle(adjacency):
            errors.append("blueprint graph contains a cycle")
    return GraphSpec(ir_version, tuple(instances), tuple(edges)), errors, warnings


def _incoming_edges(graph: GraphSpec, target_id: str, target_port: str):
    return [edge for edge in graph.edges
            if edge.target == target_id and edge.target_port == target_port]


def _mixer_spec(node_id: str, graph: GraphSpec, nodes: dict[str, NodeInstance],
                errors: list[str], seen: set[str] | None = None):
    seen = set() if seen is None else set(seen)
    if node_id in seen:
        errors.append(f"node {node_id!r}: mixer graph contains a cycle")
        return None
    seen.add(node_id)
    node = nodes.get(node_id)
    if node is None:
        errors.append(f"node {node_id!r}: mixer node is unknown")
        return None
    op = node.spec.op
    if op in ("Attention Mixer", "Mamba Mixer"):
        return {"mixer": ("attention" if op == "Attention Mixer" else "mamba")}
    if op != "Parallel Mixer":
        errors.append(f"node {node_id!r}: {op!r} is not a mixer node")
        return None
    parts = {}
    for port in ("attention", "mamba"):
        edges = _incoming_edges(graph, node_id, port)
        if len(edges) != 1:
            errors.append(f"node {node_id!r}: parallel mixer input "
                          f"{port!r} needs exactly one connection")
            continue
        spec = _mixer_spec(edges[0].source, graph, nodes, errors, seen)
        if spec is not None and spec.get("mixer") != port:
            errors.append(f"node {node_id!r}: {port!r} input must receive "
                          f"a {port} mixer, got {spec.get('mixer')!r}")
        parts[port] = spec
    combine = (node.config or {}).get("combine", "add")
    if combine not in ("add", "gate"):
        errors.append(f"node {node_id!r}: combine must be 'add' or 'gate'")
        combine = "add"
    if parts.get("attention") is None or parts.get("mamba") is None:
        return None
    return {"mixer": "parallel", "combine": combine}


def build_graph_plan(blueprint: dict, graph: GraphSpec, arch: dict,
                     errors: list[str]) -> dict | None:
    """Lower the typed graph to a per-layer graph plan.

    Appends any problems to ``errors`` and returns ``None`` when the graph is
    not a supported shape (for example, no block stack or a dense profile).
    """
    stacks = [node for node in graph.nodes if node.spec.op == "Block Stack"]
    if not stacks:
        return None
    if len(stacks) > 1:
        errors.append("blueprint may contain only one Block Stack")
        return None
    stack = stacks[0]
    preset = PRESETS[blueprint["base_preset"]]
    n_layer = arch.get("n_layer", preset.get("n_layer", 0))
    family = arch.get("model_family", preset.get("model_family", "moe_attention"))
    if family == "dense_attention":
        errors.append("Block Stack is not supported by dense_attention profiles")
        return None
    nodes = {node.id: node for node in graph.nodes}
    block_edges = _incoming_edges(graph, stack.id, "blocks")
    blocks = []
    for edge in block_edges:
        node = nodes.get(edge.source)
        if node is None or node.spec.op != "Transformer Block":
            errors.append(f"Block Stack {stack.id!r}: blocks input must "
                          "receive Transformer Block nodes")
            continue
        index = (node.config or {}).get("index")
        if not isinstance(index, int) or isinstance(index, bool):
            errors.append(f"node {node.id!r}: index must be an integer")
            continue
        blocks.append((index, node))
    indices = sorted(index for index, _ in blocks)
    if (n_layer < 1 or len(indices) != n_layer
            or len(set(indices)) != n_layer or indices[0] != 0
            or indices[-1] != n_layer - 1):
        errors.append(f"Block Stack needs indices 0..{n_layer - 1}, "
                      f"got {indices[:16]}")
        return None
    layers = []
    for _, node in sorted(blocks, key=lambda item: item[0]):
        mixer_edges = _incoming_edges(graph, node.id, "mixer")
        if len(mixer_edges) != 1:
            errors.append(f"node {node.id!r}: mixer input needs exactly "
                          "one connection")
            continue
        spec = _mixer_spec(mixer_edges[0].source, graph, nodes, errors)
        if spec is not None:
            layers.append(spec)
    if len(layers) != n_layer:
        return None
    return {"version": GRAPH_PLAN_VERSION, "layers": layers}


def compile_blueprint(data) -> dict:
    """Compile a raw blueprint into ``{ok, errors, warnings, compiled}``.

    This is the single entry point the dashboard, trainers, and exporters read;
    ``compiled`` is empty when ``ok`` is false.
    """
    errors = []
    warnings = []
    try:
        blueprint = normalize_blueprint(data)
    except ValueError as exc:
        return {
            "ok": False,
            "errors": [str(exc)],
            "warnings": warnings,
            "compiled": {},
        }

    graph, graph_errors, graph_warnings = build_graph_spec(blueprint)
    errors.extend(graph_errors)
    warnings.extend(graph_warnings)
    arch = {}
    try:
        arch = validate_arch(_node_overrides(blueprint))
    except ValueError as exc:
        errors.append(str(exc))

    settings = {}
    try:
        settings = _train_settings(blueprint)
    except (TypeError, ValueError) as exc:
        errors.append(f"train_settings: {exc}")

    graph_plan = None
    if not graph_errors and not errors:
        plan_errors = []
        graph_plan = build_graph_plan(blueprint, graph, arch, plan_errors)
        errors.extend(plan_errors)

    cfg = None
    if not errors:
        try:
            cfg = build_config(blueprint["base_preset"],
                               block_size=settings.get("block_size"),
                               overrides=arch)
            if graph_plan is not None:
                cfg.graph_plan = graph_plan
                cfg.graph_schema_version = GRAPH_PLAN_VERSION
                resolve_mixer_plan(cfg)
        except (KeyError, ValueError, TypeError) as exc:
            errors.append(str(exc))

    typed_ir = None
    component_plan = None
    if not errors and cfg is not None and graph.ir_version >= IR_VERSION:
        typed_ir, typed_errors = lower_typed_ir(
            blueprint, graph, cfg, module_plan=graph_plan)
        if typed_errors:
            errors.extend(typed_errors)
            graph_plan = None
            typed_ir = None
        else:
            component_plan, component_errors = lower_component_plan(
                graph, typed_ir, cfg)
            if component_errors:
                errors.extend(component_errors)
                graph_plan = None
                typed_ir = None
                component_plan = None

    summary = None
    if cfg is not None:
        try:
            summary = summarize_config(cfg, blueprint["base_preset"])
        except Exception as exc:  # noqa: BLE001 - capability report must not crash
            errors.append(f"summary failed: {exc}")

    if errors:
        graph_plan = None
    capabilities = export_capabilities(cfg if not errors else None, errors)
    for target, reasons in capabilities["reasons"].items():
        if not reasons:
            continue
        if target == "gguf_qwen2moe":
            warnings.append("GGUF/qwen2moe export is blocked")
        else:
            warnings.append(f"{target}: " + "; ".join(reasons))

    graph_summary = {
        "blueprint_version": BLUEPRINT_VERSION,
        "ir_version": graph.ir_version,
        "compiler_version": COMPILER_VERSION,
        "graph_plan_version": GRAPH_PLAN_VERSION,
        "nodes": len(graph.nodes),
        "edges": len(graph.edges),
    }
    fingerprint_input = _semantic_fingerprint_input(
        blueprint, arch, settings, graph_plan)
    module_plan = (module_plan_from_config(cfg, summary)
                   if cfg is not None else None)
    if typed_ir is not None:
        typed_ir = {**typed_ir, "module_plan": module_plan}
    spec = build_runnable_spec(
        config=summary.get("config") if summary else None,
        summary=summary,
        module_plan=module_plan,
        capabilities=capabilities,
        blockers=blockers_for_config(cfg, errors),
        fingerprint=_digest(fingerprint_input),
        errors=errors,
        warnings=warnings,
        typed_ir=typed_ir,
        component_plan=component_plan,
        blueprint_version=BLUEPRINT_VERSION,
        ir_version=graph.ir_version,
        compiler_version=COMPILER_VERSION,
        graph_plan_version=GRAPH_PLAN_VERSION,
    )
    compiled = compiled_cache_from_spec(
        spec,
        arch_overrides=arch,
        train_settings=settings,
        graph=graph_summary,
        graph_plan=graph_plan,
    )
    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "compiled": compiled,
    }


def blueprint_from_preset(name: str, base_preset: str,
                          overrides: dict | None = None,
                          train_settings: dict | None = None) -> dict:
    """Synthesize a canonical Blueprint from a Preset plus overrides.

    Preset files are read-only; the returned document carries ``base_preset``,
    a single ``Core`` config node with the overrides, and
    ``train_settings.block_size``. It is deterministic apart from its generated
    id and creation timestamps.
    """
    blueprint = new_blueprint(name, base_preset)
    arch = validate_arch(dict(overrides or {}))
    for node in blueprint["nodes"]:
        if node["type"] == "Core":
            node["config"] = arch
            break
    settings = {}
    raw_settings = dict(train_settings or {})
    if raw_settings.get("block_size") not in (None, ""):
        settings["block_size"] = int(raw_settings["block_size"])
    blueprint["train_settings"] = settings
    result = compile_blueprint(blueprint)
    blueprint["compiled"] = result["compiled"]
    return blueprint


def _form_arch_overrides(form: dict) -> dict:
    core = {}
    for key in ARCH_INPUT_KEYS:
        value = form.get(key)
        if value in (None, ""):
            continue
        if key in ARCH_BOOLS:
            core[key] = value in (True, 1, "1", "true", "on", "yes")
        elif key in ARCH_FLOATS:
            core[key] = float(value)
        elif key in ARCH_ENUMS or key in ARCH_STRINGS:
            core[key] = str(value)
        else:
            core[key] = int(value)
    return core


def blueprint_from_form(form: dict) -> dict:
    preset = str(form.get("preset") or "spec32")
    core = _form_arch_overrides(form)
    training = {}
    if form.get("block_size") not in (None, ""):
        training["block_size"] = int(form["block_size"])
    return blueprint_from_preset(
        str(form.get("name") or f"{preset}-blueprint"), preset, core, training)


_QUICK_TUNING_READ_ONLY = frozenset({"name", "id", "compiled"})
_QUICK_TUNING_WRITE = frozenset(
    {"preset", "base_preset", "block_size", *ARCH_INPUT_KEYS})


def _find_node(blueprint: dict, node_type: str) -> dict | None:
    return next((node for node in blueprint.get("nodes", [])
                 if node.get("type") == node_type), None)


def _ensure_node(blueprint: dict, node_type: str, node_id: str) -> dict:
    node = _find_node(blueprint, node_type)
    if node is not None:
        return node
    existing = {raw.get("id") for raw in blueprint.get("nodes", [])}
    unique = node_id
    suffix = 2
    while unique in existing:
        unique = f"{node_id}-{suffix}"
        suffix += 1
    node = {"id": unique, "type": node_type, "config": {}}
    blueprint.setdefault("nodes", []).append(node)
    return node


def project_quick_tuning(doc: dict) -> dict:
    """Project the coarse Quick Tuning knob subset from a canonical Blueprint.

    Returns only the preset (document + ``Preset/Base`` node), the ``Core``
    node's ``ARCH_INPUT_KEYS`` overrides, and ``train_settings.block_size``,
    plus read-only name/id/compiled metadata. Topology, other nodes, run
    settings, viewport, and unknown fields are deliberately excluded.
    """
    blueprint = normalize_blueprint(copy.deepcopy(doc))
    core = _find_node(blueprint, "Core")
    preset_node = _find_node(blueprint, "Preset/Base")
    preset_config = (preset_node or {}).get("config") or {}
    projection = {
        "name": blueprint["name"],
        "id": blueprint["id"],
        "base_preset": blueprint["base_preset"],
        "preset": preset_config.get("preset", blueprint["base_preset"]),
        "compiled": copy.deepcopy(blueprint.get("compiled") or {}),
    }
    core_config = (core or {}).get("config") or {}
    for key in ARCH_INPUT_KEYS:
        if key in core_config and core_config[key] not in (None, ""):
            projection[key] = copy.deepcopy(core_config[key])
    block_size = (blueprint.get("train_settings") or {}).get("block_size")
    if block_size not in (None, ""):
        projection["block_size"] = block_size
    return projection


def apply_quick_tuning(doc: dict, form: dict, *,
                       rebase: str = "keep") -> dict:
    """Patch a Quick Tuning form into an open canonical Blueprint.

    Returns ``{blueprint, notices, preset_changed, rebase}``. The input is never
    mutated: the projected subset is upserted onto a copy of the document while
    topology, edges, non-subset config, metadata, unknown fields, and other run
    settings are preserved. The derived ``compiled`` cache is refreshed exactly
    as the save/load path does. Form keys outside the Quick Tuning subset are
    ignored and reported in ``notices``.

    ``rebase="keep"`` keeps existing explicit overrides across a preset change;
    ``rebase="collapse"`` drops overrides (existing or from the form) that equal
    the new preset's default value.
    """
    if rebase not in ("keep", "collapse"):
        raise ValueError("rebase must be 'keep' or 'collapse'")
    if not isinstance(form, dict):
        raise ValueError("quick tuning form must be an object")
    blueprint = normalize_blueprint(copy.deepcopy(doc))
    notices = []
    for key in form:
        if key in _QUICK_TUNING_WRITE or key in _QUICK_TUNING_READ_ONLY:
            continue
        notices.append(f"{key}: outside Quick Tuning subset (ignored)")

    requested = form.get("preset", form.get("base_preset"))
    if requested in (None, ""):
        requested = blueprint["base_preset"]
    requested = str(requested)
    if requested not in PRESETS:
        raise ValueError(f"unknown preset: {requested}")
    old_preset = blueprint["base_preset"]
    preset_changed = requested != old_preset

    preset_node = _ensure_node(blueprint, "Preset/Base", "preset")
    preset_node.setdefault("config", {})["preset"] = requested
    blueprint["base_preset"] = requested

    core = _ensure_node(blueprint, "Core", "core")
    config = dict(core.get("config") or {})
    config.update(_form_arch_overrides(form))
    if rebase == "collapse":
        defaults = PRESETS[requested]
        for key in list(config):
            if (key in ARCH_INPUT_KEYS and key in defaults
                    and config[key] == defaults[key]):
                del config[key]
    core["config"] = config

    if "block_size" in form:
        settings = dict(blueprint.get("train_settings") or {})
        value = form["block_size"]
        if value in (None, ""):
            settings.pop("block_size", None)
        else:
            settings["block_size"] = int(value)
        blueprint["train_settings"] = settings

    _refresh_compiled(blueprint)
    return {
        "blueprint": blueprint,
        "notices": notices,
        "preset_changed": preset_changed,
        "rebase": rebase,
    }


def save_blueprint(blueprint: dict, root: Path | str | None = None) -> Path:
    data = normalize_blueprint(blueprint)
    data["compiled"] = compile_blueprint(data)["compiled"]
    data["metadata"]["updated_at"] = time.time()
    path = _name_path(data["name"], root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)
    return path


def load_blueprint(name: str, root: Path | str | None = None) -> dict:
    path = _name_path(name, root)
    data = normalize_blueprint(json.loads(path.read_text()))
    _refresh_compiled(data)
    return data


def list_blueprints(root: Path | str | None = None) -> list[dict]:
    directory = blueprint_dir(root)
    out = []
    try:
        paths = sorted(directory.glob("*.json"))
    except OSError:
        return out
    for path in paths:
        try:
            data = load_blueprint(path.stem, root)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        compiled = data.get("compiled") or {}
        out.append({
            "name": data["name"],
            "id": data["id"],
            "base_preset": data["base_preset"],
            "ok": bool(compiled.get("errors") == []),
            "fingerprint": compiled.get("fingerprint"),
            "updated_at": data.get("metadata", {}).get("updated_at"),
        })
    return out


def delete_blueprint(name: str, root: Path | str | None = None) -> bool:
    path = _name_path(name, root)
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True
