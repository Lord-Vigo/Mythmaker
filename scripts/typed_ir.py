"""Typed IR substrate for Blueprint compilation (ticket #65).

This module adds an additive, versioned typing layer above the existing string
port graph. It defines a closed dtype contract, typed ports of the form
``(dtype, rank, dims)``, a deterministic dim unifier/shape-inference engine, a
closed registry covering the currently supported op subset, and total
structural lowering of a component graph into typed IR ops plus the normalized
Module Plan.

Nothing here changes the baseline compiler's fingerprints, string-value
validation, or its serialized ``compiled`` keys; callers attach the typed IR to
the Runnable Spec additively.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from presets import (ARCH_BOOLS, ARCH_ENUMS, ARCH_FLOATS, ARCH_KEYS,
                     ARCH_STRINGS, ARCH_ZERO_OK)

TYPED_IR_VERSION = 1
DTYPES = ("bf16", "f16", "f32", "f64", "i32", "i64", "bool")
WILDCARD_DIM = "?"


@dataclass(frozen=True)
class PortType:
    """A typed port: ``(dtype, rank, dims)``.

    Dims are concrete ints, symbolic names (``B``, ``T``, ``D``, ...), or the
    internal-only wildcard ``?`` that unification must resolve.
    """

    dtype: str
    rank: int
    dims: tuple = ()

    def __post_init__(self):
        if self.dtype not in DTYPES:
            raise ValueError(
                f"unknown dtype {self.dtype!r}; expected one of {DTYPES}")
        if (isinstance(self.rank, bool) or not isinstance(self.rank, int)
                or self.rank < 0):
            raise ValueError("PortType rank must be an integer >= 0")
        dims = tuple(self.dims)
        if len(dims) != self.rank:
            raise ValueError(
                f"PortType rank {self.rank} needs {self.rank} dims, "
                f"got {len(dims)}")
        for dim in dims:
            if isinstance(dim, bool) or not isinstance(dim, (int, str)):
                raise ValueError(f"invalid dim {dim!r}")
            if isinstance(dim, int) and dim < 0:
                raise ValueError(f"invalid dim {dim!r}")
            if isinstance(dim, str) and not dim:
                raise ValueError("invalid empty dim name")
        object.__setattr__(self, "dims", dims)

    def to_dict(self) -> dict:
        return {"dtype": self.dtype, "rank": self.rank,
                "dims": list(self.dims)}

    @classmethod
    def from_dict(cls, data: dict) -> "PortType":
        return cls(str(data["dtype"]), int(data["rank"]),
                   tuple(data.get("dims") or ()))


class DimConflict(ValueError):
    """Raised when two dimensions cannot be unified."""

    def __init__(self, left, right):
        self.left = left
        self.right = right
        super().__init__(f"{left!r} != {right!r}")


class DimUnifier:
    """Deterministic union-find over symbolic dimensions plus concrete seeds.

    Concrete ints are constants; symbolic names are unioned; the wildcard
    ``?`` unifies like any symbol but stays unresolved if nothing binds it.
    Roots are canonicalized to the lexicographically smallest name so
    resolution is deterministic.
    """

    def __init__(self, seeds: dict | None = None):
        self._parent: dict[str, str] = {}
        self._value: dict[str, int | None] = {}
        for name, value in (seeds or {}).items():
            if isinstance(value, bool) or not isinstance(value, int):
                continue
            self._ensure(name)
            self._value[self._find(name)] = value

    def _ensure(self, dim) -> None:
        if isinstance(dim, str) and dim:
            if dim not in self._parent:
                self._parent[dim] = dim
                self._value[dim] = None
            return
        raise ValueError(f"invalid symbolic dim {dim!r}")

    def _find(self, dim: str) -> str:
        self._ensure(dim)
        root = dim
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[dim] != dim:
            nxt = self._parent[dim]
            self._parent[dim] = root
            dim = nxt
        return root

    def _bind(self, root: str, value: int) -> None:
        current = self._value.get(root)
        if current is not None and current != value:
            raise DimConflict(current, value)
        self._value[root] = value

    def unify(self, left, right) -> None:
        if isinstance(left, int) and isinstance(right, int):
            if left != right:
                raise DimConflict(left, right)
            return
        if isinstance(left, int):
            left, right = right, left
        if not isinstance(left, str) or not left:
            raise ValueError(f"invalid dim {left!r}")
        if isinstance(right, int):
            self._bind(self._find(left), right)
            return
        if not isinstance(right, str) or not right:
            raise ValueError(f"invalid dim {right!r}")
        root_left = self._find(left)
        root_right = self._find(right)
        if root_left == root_right:
            return
        if root_left == WILDCARD_DIM and root_right != WILDCARD_DIM:
            root, other = root_right, root_left
        elif root_right == WILDCARD_DIM and root_left != WILDCARD_DIM:
            root, other = root_left, root_right
        else:
            root = root_left if root_left < root_right else root_right
            other = root_right if root == root_left else root_left
        left_value = self._value.get(root)
        right_value = self._value.get(other)
        if (left_value is not None and right_value is not None
                and left_value != right_value):
            raise DimConflict(left_value, right_value)
        self._parent[other] = root
        self._value[root] = (left_value if left_value is not None
                             else right_value)

    def resolve(self, dim):
        if isinstance(dim, int):
            return dim
        root = self._find(dim)
        value = self._value.get(root)
        return root if value is None else value


@dataclass(frozen=True)
class TypedPort:
    name: str
    direction: str
    type: PortType
    repeatable: bool = False
    optional: bool = False
    role: str = ""
    min_fan_in: int = 0


@dataclass(frozen=True)
class TypedNodeSpec:
    op: str
    inputs: tuple = ()
    outputs: tuple = ()
    config_types: dict[str, str] = field(default_factory=dict)
    ir_op: str = ""
    kind: str = "component"
    template: bool = False
    repeat: bool = False

    def validate_config(self, node_id: str, config: dict,
                        strict: bool = True) -> list[str]:
        errors = []
        for key, value in (config or {}).items():
            expected = self.config_types.get(key)
            if expected is None:
                if strict:
                    errors.append(
                        f"node {node_id!r}: unknown config key {key!r}")
                continue
            if strict and not _value_type_ok(value, expected):
                errors.append(
                    f"node {node_id!r}: config {key!r} must be {expected}")
        return errors

    def lower(self, node) -> dict:
        """Total structural lowering: never returns ``None``."""
        config = dict(getattr(node, "config", None) or {})
        if self.op == "Parallel Mixer":
            config.setdefault("combine", "add")
        return {"op": self.ir_op or self.op, "config": config}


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

_SCALAR = PortType("i32", 0, ())
_TOKENS = PortType("i32", 2, ("B", "T"))
_HIDDEN = PortType("f32", 3, ("B", "T", "D"))


def _config_node(op: str) -> TypedNodeSpec:
    return TypedNodeSpec(
        op,
        inputs=(TypedPort("config", "in", _HIDDEN),),
        outputs=(TypedPort("config", "out", _HIDDEN),),
        config_types=dict(ARCH_CONFIG_TYPES),
        ir_op="config",
    )


TYPED_REGISTRY = {
    "Preset/Base": TypedNodeSpec(
        "Preset/Base",
        outputs=(TypedPort("preset", "out", _SCALAR),
                 TypedPort("config", "out", _HIDDEN)),
        config_types={"preset": "str"},
        ir_op="preset",
    ),
    "Export Target": TypedNodeSpec(
        "Export Target",
        inputs=(TypedPort("config", "in", _HIDDEN),),
        config_types={"targets": "list[str]"},
        ir_op="export",
    ),
    "Validation": TypedNodeSpec(
        "Validation",
        inputs=(TypedPort("config", "in", _HIDDEN),),
        outputs=(TypedPort("config", "out", _HIDDEN),),
        ir_op="validation",
    ),
    "Validation Node": TypedNodeSpec(
        "Validation Node",
        inputs=(TypedPort("config", "in", _HIDDEN),),
        outputs=(TypedPort("config", "out", _HIDDEN),),
        ir_op="validation",
    ),
    "Input": TypedNodeSpec(
        "Input",
        outputs=(TypedPort("config", "out", _TOKENS),),
        ir_op="input",
    ),
    "Attention Mixer": TypedNodeSpec(
        "Attention Mixer",
        outputs=(TypedPort("mixer", "out", _HIDDEN),),
        ir_op="attention_mixer",
    ),
    "Mamba Mixer": TypedNodeSpec(
        "Mamba Mixer",
        outputs=(TypedPort("mixer", "out", _HIDDEN),),
        ir_op="mamba_mixer",
    ),
    "Parallel Mixer": TypedNodeSpec(
        "Parallel Mixer",
        inputs=(TypedPort("attention", "in", _HIDDEN),
                TypedPort("mamba", "in", _HIDDEN)),
        outputs=(TypedPort("mixer", "out", _HIDDEN),),
        config_types={"combine": "str"},
        ir_op="parallel_mixer",
    ),
    "Transformer Block": TypedNodeSpec(
        "Transformer Block",
        inputs=(TypedPort("mixer", "in", _HIDDEN),),
        outputs=(TypedPort("block", "out", _HIDDEN),),
        config_types={"index": "int"},
        ir_op="transformer_block",
    ),
    "Block Stack": TypedNodeSpec(
        "Block Stack",
        inputs=(TypedPort("blocks", "in", _HIDDEN, repeatable=True),),
        outputs=(TypedPort("config", "out", _HIDDEN),),
        ir_op="block_stack",
    ),
    **{op: _config_node(op) for op in (
        "Core", "Attention", "Dense FFN", "Sequence Mixer", "Model Family",
        "Routed MoE", "Shared Expert", "Big Experts",
        "Norm/RoPE/Export Semantics", "SSD Locality")},
}


# --- v1 forward (phase a) catalog -------------------------------------------
#
# A closed, additive registry for the graph-defined forward model surface.
# Component nodes carry named typed activation ports (parameters/state/config
# are node config, never edges); operator nodes are the Advanced View / IR
# leaves. Boundary ports carry a semantic role so the editor and plan can tell
# tokens/mask/position/predictions/aux apart without inspecting names.

FORWARD_CATALOG_VERSION = 1

_TOKENS = PortType("i32", 2, ("B", "T"))
_MASK = PortType("bool", 2, ("B", "T"))
_AUX = PortType("f32", 0, ())
_LOGITS = PortType("f32", 3, ("B", "T", "V"))
_TOPK_IDS = PortType("i32", 3, ("B", "T", "K"))


def _forward_port(name, direction, port_type, *, role="", optional=False,
                  repeatable=False, min_fan_in=0) -> TypedPort:
    return TypedPort(name, direction, port_type, repeatable=repeatable,
                     optional=optional, role=role, min_fan_in=min_fan_in)


def _hidden_in(name, **kwargs) -> TypedPort:
    return _forward_port(name, "in", _HIDDEN, **kwargs)


def _hidden_out(name, **kwargs) -> TypedPort:
    return _forward_port(name, "out", _HIDDEN, **kwargs)


def _operator(op, inputs, outputs, config_types=None) -> TypedNodeSpec:
    return TypedNodeSpec(op, inputs=tuple(inputs), outputs=tuple(outputs),
                         config_types=dict(config_types or {}),
                         ir_op="op_" + op[3:].lower().replace(" ", "_"),
                         kind="operator")


FORWARD_COMPONENTS = {
    "Boundary Input": TypedNodeSpec(
        "Boundary Input", outputs=(
            _forward_port("tokens", "out", _TOKENS, role="tokens"),
            _forward_port("mask", "out", _MASK, role="mask", optional=True),
            _forward_port("position", "out", _TOKENS, role="position",
                          optional=True)),
        ir_op="boundary_input", kind="boundary"),
    "Boundary Output": TypedNodeSpec(
        "Boundary Output", inputs=(
            _forward_port("logits", "in", _LOGITS, role="predictions"),
            _forward_port("aux", "in", _AUX, role="aux", optional=True)),
        outputs=(
            _forward_port("predictions", "out", _LOGITS, role="predictions"),),
        ir_op="boundary_output", kind="boundary"),
    "Embedding": TypedNodeSpec(
        "Embedding", inputs=(
            _forward_port("tokens", "in", _TOKENS, role="tokens"),
            _forward_port("position", "in", _TOKENS, role="position",
                          optional=True)),
        outputs=(_hidden_out("hidden", role="hidden"),),
        config_types={"vocab_size": "int", "d_model": "int"},
        ir_op="embedding"),
    "Norm": TypedNodeSpec(
        "Norm", inputs=(_hidden_in("hidden", role="hidden"),),
        outputs=(_hidden_out("hidden", role="hidden"),),
        config_types={"norm": "str"}, ir_op="norm"),
    "Attention Core": TypedNodeSpec(
        "Attention Core", inputs=(
            _hidden_in("hidden", role="hidden"),
            _forward_port("mask", "in", _MASK, role="mask", optional=True)),
        outputs=(_hidden_out("hidden", role="hidden"),),
        config_types={"n_heads": "int", "head_dim": "int", "causal": "bool",
                      "rope": "bool"},
        ir_op="attention"),
    "SSM Mixer": TypedNodeSpec(
        "SSM Mixer", inputs=(_hidden_in("hidden", role="hidden"),),
        outputs=(_hidden_out("hidden", role="hidden"),),
        config_types={"d_state": "int", "d_conv": "int", "expand": "int"},
        ir_op="ssm_mixer"),
    "Parallel Mixer Core": TypedNodeSpec(
        "Parallel Mixer Core", inputs=(
            _hidden_in("attention", role="hidden"),
            _hidden_in("mamba", role="hidden")),
        outputs=(_hidden_out("hidden", role="hidden"),),
        config_types={"combine": "str"}, ir_op="parallel_core"),
    "Dense FeedForward": TypedNodeSpec(
        "Dense FeedForward", inputs=(_hidden_in("hidden", role="hidden"),),
        outputs=(_hidden_out("hidden", role="hidden"),),
        config_types={"d_ff": "int", "activation": "str"},
        ir_op="dense_ffn"),
    "Routed MoE FFN": TypedNodeSpec(
        "Routed MoE FFN", inputs=(_hidden_in("hidden", role="hidden"),),
        outputs=(_hidden_out("hidden", role="hidden"),
                 _forward_port("aux", "out", _AUX, role="aux", optional=True)),
        config_types={"n_experts": "int", "top_k": "int", "d_ff": "int",
                      "renorm": "bool"},
        ir_op="routed_moe"),
    "Residual Add": TypedNodeSpec(
        "Residual Add", inputs=(
            _forward_port("activations", "in", _HIDDEN, role="activation",
                          repeatable=True, min_fan_in=2),),
        outputs=(_hidden_out("hidden", role="hidden"),),
        config_types={"scale": "float"}, ir_op="residual_add"),
    "Gate": TypedNodeSpec(
        "Gate", inputs=(_hidden_in("hidden", role="hidden"),
                        _hidden_in("gate", role="gate")),
        outputs=(_hidden_out("hidden", role="hidden"),), ir_op="gate"),
    "LM Head": TypedNodeSpec(
        "LM Head", inputs=(_hidden_in("hidden", role="hidden"),),
        outputs=(_forward_port("logits", "out", _LOGITS, role="logits"),),
        config_types={"tie_weights": "bool"}, ir_op="lm_head"),
    "Transformer Block Template": TypedNodeSpec(
        "Transformer Block Template",
        inputs=(_hidden_in("hidden", role="hidden"),
                _forward_port("mask", "in", _MASK, role="mask",
                              optional=True)),
        outputs=(_hidden_out("hidden", role="hidden"),
                 _forward_port("aux", "out", _AUX, role="aux", optional=True)),
        config_types={"index": "int", "norm": "str"},
        ir_op="transformer_block_template", kind="template", template=True),
    "Block Repeat": TypedNodeSpec(
        "Block Repeat", inputs=(_hidden_in("body", role="hidden"),),
        outputs=(_hidden_out("hidden", role="hidden"),
                 _forward_port("aux", "out", _AUX, role="aux", optional=True)),
        config_types={"count": "int"}, ir_op="block_repeat", kind="repeat",
        repeat=True),
}

FORWARD_OPERATORS = {
    "Op Linear": _operator(
        "Op Linear", [_hidden_in("x", role="activation")],
        [_hidden_out("y", role="activation")],
        {"in_features": "int", "out_features": "int", "bias": "bool"}),
    "Op MatMul": _operator(
        "Op MatMul", [_hidden_in("a", role="activation"),
                      _hidden_in("b", role="activation")],
        [_hidden_out("y", role="activation")]),
    "Op Add": _operator(
        "Op Add", [_forward_port("x", "in", _HIDDEN, role="activation",
                                 repeatable=True, min_fan_in=2)],
        [_hidden_out("y", role="activation")]),
    "Op Mul": _operator(
        "Op Mul", [_hidden_in("a", role="activation"),
                   _hidden_in("b", role="activation")],
        [_hidden_out("y", role="activation")]),
    "Op Gate": _operator(
        "Op Gate", [_hidden_in("a", role="activation"),
                    _hidden_in("b", role="activation")],
        [_hidden_out("y", role="activation")]),
    "Op LayerNorm": _operator(
        "Op LayerNorm", [_hidden_in("x", role="activation")],
        [_hidden_out("y", role="activation")], {"eps": "float"}),
    "Op RMSNorm": _operator(
        "Op RMSNorm", [_hidden_in("x", role="activation")],
        [_hidden_out("y", role="activation")], {"eps": "float"}),
    "Op RoPE": _operator(
        "Op RoPE", [_hidden_in("x", role="activation")],
        [_hidden_out("y", role="activation")], {"base": "float"}),
    "Op Softmax": _operator(
        "Op Softmax", [_hidden_in("x", role="activation")],
        [_hidden_out("y", role="activation")], {"axis": "int"}),
    "Op Causal Mask": _operator(
        "Op Causal Mask", [_hidden_in("scores", role="activation")],
        [_hidden_out("masked", role="activation")]),
    "Op Embedding Lookup": _operator(
        "Op Embedding Lookup",
        [_forward_port("ids", "in", _TOKENS, role="tokens")],
        [_hidden_out("embedding", role="activation")],
        {"vocab_size": "int", "d_model": "int"}),
    "Op Conv1D": _operator(
        "Op Conv1D", [_hidden_in("x", role="activation")],
        [_hidden_out("y", role="activation")], {"kernel_size": "int"}),
    "Op SSM Scan": _operator(
        "Op SSM Scan", [_hidden_in("x", role="activation")],
        [_hidden_out("y", role="activation")], {"d_state": "int"}),
    "Op Router": _operator(
        "Op Router", [_hidden_in("x", role="activation")],
        [_hidden_out("routing", role="activation")], {"n_experts": "int"}),
    "Op TopK": _operator(
        "Op TopK", [_hidden_in("routing", role="activation")],
        [_hidden_out("values", role="activation"),
         _forward_port("indices", "out", _TOPK_IDS, role="indices")],
        {"k": "int"}),
    "Op Dispatch": _operator(
        "Op Dispatch", [_hidden_in("values", role="activation"),
                        _forward_port("indices", "in", _TOPK_IDS,
                                      role="indices")],
        [_hidden_out("dispatched", role="activation")]),
    "Op Combine": _operator(
        "Op Combine", [_hidden_in("dispatched", role="activation")],
        [_hidden_out("combined", role="activation")]),
    "Op Cast": _operator(
        "Op Cast", [_hidden_in("x", role="activation")],
        [_hidden_out("y", role="activation")], {"dtype": "str"}),
}

FORWARD_REGISTRY = {**FORWARD_COMPONENTS, **FORWARD_OPERATORS}
FORWARD_NODE_TYPES = set(FORWARD_REGISTRY)
TYPED_REGISTRY.update(FORWARD_REGISTRY)


class ShapeInference:
    """Unify connected typed ports and report node/port-attributed errors."""

    def __init__(self, seeds: dict | None = None):
        self._unifier = DimUnifier(seeds)
        self._ports: dict[tuple[str, str, str], PortType] = {}
        self._errors: list[str] = []
        self._resolved: dict[tuple[str, str, str], PortType] | None = None

    def set_port(self, node_id: str, port: str, direction: str,
                 port_type: PortType) -> None:
        self._ports[(node_id, port, direction)] = port_type

    def connect(self, source_id: str, source_port: str, target_id: str,
                target_port: str) -> None:
        source = self._ports.get((source_id, source_port, "out"))
        target = self._ports.get((target_id, target_port, "in"))
        if source is None or target is None:
            self._errors.append(
                f"node {target_id!r} port {target_port!r}: typed edge from "
                f"{source_id}.{source_port} has no matching port")
            return
        where = (f"node {target_id!r} port {target_port!r}: shape mismatch "
                 f"with {source_id}.{source_port}")
        if source.dtype != target.dtype:
            self._errors.append(
                f"{where}: dtype {source.dtype} != {target.dtype}")
        if source.rank != target.rank:
            self._errors.append(f"{where}: rank {source.rank} != {target.rank}")
        for axis in range(min(source.rank, target.rank)):
            try:
                self._unifier.unify(source.dims[axis], target.dims[axis])
            except DimConflict as exc:
                self._errors.append(
                    f"node {target_id!r} port {target_port!r}: shape conflict "
                    f"on axis {axis} with {source_id}.{source_port}: "
                    f"{exc.left!r} != {exc.right!r}")

    def resolve_ports(self) -> dict[tuple[str, str, str], PortType]:
        resolved = {}
        for key, port_type in self._ports.items():
            dims = []
            for axis, dim in enumerate(port_type.dims):
                value = self._unifier.resolve(dim)
                if value == WILDCARD_DIM:
                    self._errors.append(
                        f"node {key[0]!r} port {key[1]!r}: unresolved dim "
                        f"{WILDCARD_DIM!r} on axis {axis}")
                dims.append(value)
            resolved[key] = PortType(port_type.dtype, port_type.rank,
                                     tuple(dims))
        self._resolved = resolved
        return resolved

    def errors(self) -> list[str]:
        return list(self._errors)


def _seeds(cfg) -> dict[str, int]:
    if cfg is None:
        return {}
    seeds = {}
    for name, attr in (("B", "batch_size"), ("D", "d_model"),
                       ("V", "vocab_size"), ("L", "n_layer"),
                       ("H", "n_heads"), ("K", "head_dim"),
                       ("F", "expert_d_ff"), ("T", "block_size")):
        value = getattr(cfg, attr, None)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            seeds[name] = value
    return seeds


def lower_typed_ir(blueprint: dict, graph, cfg=None, module_plan=None):
    """Lower a component graph to typed IR ops + a normalized Module Plan.

    Returns ``(typed_ir, errors)``. ``typed_ir`` is ``None`` when shape
    inference reports a conflict/unresolved dim or an op is outside the closed
    registry. Every registered op lowers structurally; there are no opaque or
    interpreted nodes.
    """
    seeds = _seeds(cfg)
    shape = ShapeInference(seeds)
    for node in graph.nodes:
        spec = TYPED_REGISTRY.get(node.spec.op)
        if spec is None:
            return None, [
                f"node {node.id!r}: op {node.spec.op!r} is not in the typed "
                "registry"]
        for port in spec.inputs:
            shape.set_port(node.id, port.name, "in", port.type)
        for port in spec.outputs:
            shape.set_port(node.id, port.name, "out", port.type)
    for edge in graph.edges:
        shape.connect(edge.source, edge.source_port, edge.target,
                      edge.target_port)
    resolved = shape.resolve_ports()
    errors = shape.errors()
    if errors:
        return None, errors

    ops = []
    for node in graph.nodes:
        spec = TYPED_REGISTRY[node.spec.op]
        lowered = spec.lower(node)
        ops.append({
            "id": node.id,
            "op": spec.op,
            "ir_op": lowered["op"],
            "config": lowered["config"],
            "inputs": {port.name: resolved[(node.id, port.name, "in")].to_dict()
                       for port in spec.inputs},
            "outputs": {port.name: resolved[(node.id, port.name, "out")].to_dict()
                        for port in spec.outputs},
        })

    edges = []
    for edge in graph.edges:
        port_type = resolved.get((edge.source, edge.source_port, "out"))
        edges.append({
            "from_node": edge.source,
            "from_port": edge.source_port,
            "to_node": edge.target,
            "to_port": edge.target_port,
            "type": port_type.to_dict() if port_type is not None else None,
        })

    return {
        "version": TYPED_IR_VERSION,
        "dtype_contract": list(DTYPES),
        "seeds": dict(sorted(seeds.items())),
        "ops": ops,
        "edges": edges,
        "module_plan": module_plan,
    }, []


COMPONENT_PLAN_VERSION = FORWARD_CATALOG_VERSION


def _forward_incoming(graph, forward_ids):
    incoming = {}
    for edge in graph.edges:
        if edge.source in forward_ids and edge.target in forward_ids:
            incoming.setdefault((edge.target, edge.target_port), []).append(edge)
    return incoming


def _positive_count(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def validate_forward_graph(graph, cfg=None) -> list[str]:
    """Validate required ports and template/repeat structure for forward nodes.

    All errors are attributed to a node (and port where relevant). Registry
    closure and dtype/rank/dim unification are handled by ``lower_typed_ir``.
    """
    forward_ids = {node.id for node in graph.nodes
                   if node.spec.op in FORWARD_NODE_TYPES}
    if not forward_ids:
        return []
    errors = []
    nodes = {node.id: node for node in graph.nodes}
    incoming = _forward_incoming(graph, forward_ids)
    for node_id in sorted(forward_ids):
        spec = FORWARD_REGISTRY[nodes[node_id].spec.op]
        for port in spec.inputs:
            edges = incoming.get((node_id, port.name), ())
            if port.optional:
                continue
            if port.repeatable:
                minimum = max(1, port.min_fan_in)
                if len(edges) < minimum:
                    errors.append(
                        f"node {node_id!r}: input port {port.name!r} needs at "
                        f"least {minimum} connection(s)")
            elif not edges:
                errors.append(
                    f"node {node_id!r}: required input port {port.name!r} is "
                    "not connected")
    consumed_by = {}
    for node_id in sorted(forward_ids):
        node = nodes[node_id]
        spec = FORWARD_REGISTRY[node.spec.op]
        if not spec.repeat:
            continue
        body_edges = incoming.get((node_id, "body"), ())
        if len(body_edges) != 1:
            errors.append(
                f"node {node_id!r}: input port 'body' needs exactly one "
                "Transformer Block Template")
            continue
        body_id = body_edges[0].source
        body = nodes.get(body_id)
        if body is None or not FORWARD_REGISTRY[body.spec.op].template:
            errors.append(
                f"node {node_id!r}: input port 'body' must receive a "
                "Transformer Block Template")
            continue
        if body_id in consumed_by:
            errors.append(
                f"node {node_id!r}: template {body_id!r} is already consumed by "
                f"Block Repeat {consumed_by[body_id]!r}")
            continue
        consumed_by[body_id] = node_id
        config = node.config or {}
        if "count" in config:
            if not _positive_count(config["count"]):
                errors.append(
                    f"node {node_id!r}: config 'count' must be an integer >= 1")
        elif cfg is not None and not _positive_count(getattr(cfg, "n_layer", 0)):
            errors.append(
                f"node {node_id!r}: config 'count' must be given (no n_layer)")
    return errors


def _topological_forward_order(graph, forward_ids):
    adjacency = {node_id: set() for node_id in forward_ids}
    indegree = {node_id: 0 for node_id in forward_ids}
    for edge in graph.edges:
        if edge.source in forward_ids and edge.target in forward_ids:
            if edge.target not in adjacency[edge.source]:
                adjacency[edge.source].add(edge.target)
                indegree[edge.target] += 1
    ready = sorted(node_id for node_id in forward_ids if indegree[node_id] == 0)
    order = []
    while ready:
        node_id = ready.pop(0)
        order.append(node_id)
        for target in sorted(adjacency[node_id]):
            indegree[target] -= 1
            if indegree[target] == 0:
                ready.append(target)
                ready.sort()
    order.extend(sorted(forward_ids - set(order)))
    return order


def _forward_default_config(op, cfg):
    if cfg is None:
        return {}
    get = lambda name, default=None: getattr(cfg, name, default)  # noqa: E731
    if op == "Embedding":
        return {"vocab_size": get("vocab_size"), "d_model": get("d_model")}
    if op == "Attention Core":
        return {"n_heads": get("n_heads"), "head_dim": get("head_dim")}
    if op == "SSM Mixer":
        return {"d_state": get("mamba_d_state"),
                "d_conv": get("mamba_d_conv"), "expand": get("mamba_expand")}
    if op == "Dense FeedForward":
        return {"d_ff": get("dense_d_ff") or get("expert_d_ff")}
    if op == "Routed MoE FFN":
        return {"n_experts": get("n_experts"), "top_k": get("top_k"),
                "d_ff": get("expert_d_ff")}
    if op == "LM Head":
        return {"tie_weights": get("tie_weights")}
    if op in ("Norm", "Transformer Block Template"):
        return {"norm": "rms" if get("rms_norm") else "layer"}
    return {}


def _component_config(op, raw, cfg):
    merged = {**_forward_default_config(op, cfg), **dict(raw or {})}
    return {key: merged[key] for key in sorted(merged)}


def _port_payload(port, resolved):
    payload = dict(resolved)
    payload["role"] = port.role
    payload["optional"] = port.optional
    payload["repeatable"] = port.repeatable
    return payload


def _ports_payload(ports, resolved_map):
    return {port.name: _port_payload(port, resolved_map[port.name])
            for port in ports}


def _edge_key(edge):
    return (edge["from_node"], edge["from_port"],
            edge["to_node"], edge["to_port"])


def lower_component_plan(graph, typed_ir, cfg=None):
    """Lower a forward catalog graph to a normalized, versioned component plan.

    Returns ``(component_plan, errors)``. ``component_plan`` is ``None`` for
    graphs that contain no forward catalog nodes, so baseline compilation is
    untouched. Template instances and Block Repeat bodies are expanded
    deterministically into independent component instances with stable ids.
    """
    forward_ids = {node.id for node in graph.nodes
                   if node.spec.op in FORWARD_NODE_TYPES}
    if not forward_ids:
        return None, []
    nodes = {node.id: node for node in graph.nodes}
    errors = validate_forward_graph(graph, cfg)
    if errors:
        return None, errors
    ops = {entry["id"]: entry for entry in typed_ir["ops"]}
    order = _topological_forward_order(graph, forward_ids)
    position = {node_id: index for index, node_id in enumerate(order)}

    repeat_ids = [node_id for node_id in order
                  if FORWARD_REGISTRY[nodes[node_id].spec.op].repeat]
    template_for_repeat = {}
    repeat_instances = {}
    repeat_aux = {}
    alias_in = {}
    alias_out = {}
    instances = {}
    repeats = []
    consumed_templates = set()
    for repeat_id in repeat_ids:
        incoming = [edge for edge in graph.edges
                    if edge.target == repeat_id and edge.target_port == "body"]
        template_id = incoming[0].source
        consumed_templates.add(template_id)
        template_node = nodes[template_id]
        template_spec = FORWARD_REGISTRY[template_node.spec.op]
        config = dict(template_node.config or {})
        count = (nodes[repeat_id].config or {}).get("count")
        if count is None:
            count = getattr(cfg, "n_layer", 1)
        template_for_repeat[repeat_id] = (template_id, int(count))
        ids = [f"{repeat_id}/{template_id}/{index}" for index in range(count)]
        repeat_instances[repeat_id] = ids
        for index, instance_id in enumerate(ids):
            instance_config = {**config, "index": index}
            instances[instance_id] = {
                "id": instance_id,
                "op": template_spec.op,
                "kind": "template_instance",
                "origin": template_id,
                "template": template_id,
                "index": index,
                "config": _component_config(
                    template_spec.op, instance_config, cfg),
                "inputs": _ports_payload(
                    template_spec.inputs, ops[template_id]["inputs"]),
                "outputs": _ports_payload(
                    template_spec.outputs, ops[template_id]["outputs"]),
            }
        alias_in[(template_id, "hidden")] = (ids[0], "hidden")
        alias_out[(template_id, "hidden")] = (ids[-1], "hidden")
        alias_in[(repeat_id, "body")] = None
        alias_out[(repeat_id, "hidden")] = (ids[-1], "hidden")
        if any(port.name == "aux" for port in template_spec.outputs):
            alias_out[(template_id, "aux")] = (ids[-1], "aux")
            alias_out[(repeat_id, "aux")] = (ids[-1], "aux")
        aux_edges = []
        if any(port.name == "aux" for port in template_spec.outputs):
            aux_type = dict(ops[template_id]["outputs"]["aux"])
            for instance_id in ids:
                aux_edges.append({
                    "from_node": instance_id, "from_port": "aux",
                    "to_node": repeat_id, "to_port": "aux",
                    "type": aux_type, "aggregate": True,
                })
        repeat_aux[repeat_id] = aux_edges
        repeats.append({
            "id": repeat_id,
            "template": template_id,
            "count": count,
            "instances": ids,
            "aux": aux_edges,
        })

    components = []
    for node_id in order:
        if node_id in consumed_templates or node_id in repeat_ids:
            continue
        node = nodes[node_id]
        spec = FORWARD_REGISTRY[node.spec.op]
        entry = {
            "id": node_id,
            "op": spec.op,
            "kind": "template_instance" if spec.template else spec.kind,
            "origin": node_id,
            "template": node_id if spec.template else None,
            "index": ((node.config or {}).get("index")
                      if spec.template else None),
            "config": _component_config(spec.op, node.config, cfg),
            "inputs": _ports_payload(spec.inputs, ops[node_id]["inputs"]),
            "outputs": _ports_payload(spec.outputs, ops[node_id]["outputs"]),
        }
        components.append((position[node_id], 0, 0, node_id, entry))
    for repeat_id in sorted(repeat_ids, key=lambda rid: position[rid]):
        ids = repeat_instances[repeat_id]
        for index, instance_id in enumerate(ids):
            components.append(
                (position[repeat_id], 1, index, instance_id,
                 instances[instance_id]))
    components.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    component_entries = [item[4] for item in components]
    allowed = {entry["id"] for entry in component_entries}

    edges = []
    aux = []

    def add_edge(source, source_port, target, target_port, port_type):
        if source not in allowed or target not in allowed:
            return
        edge = {"from_node": source, "from_port": source_port,
                "to_node": target, "to_port": target_port,
                "type": dict(port_type) if port_type else None}
        if edge not in edges:
            edges.append(edge)

    for edge in graph.edges:
        if edge.source not in forward_ids or edge.target not in forward_ids:
            continue
        source, source_port = edge.source, edge.source_port
        target, target_port = edge.target, edge.target_port
        if (source, source_port) in alias_out:
            mapped = alias_out[(source, source_port)]
            if mapped is None:
                continue
            source, source_port = mapped
        if (target, target_port) in alias_in:
            mapped = alias_in[(target, target_port)]
            if mapped is None:
                continue
            target, target_port = mapped
        port_type = ops[edge.source]["outputs"].get(edge.source_port)
        add_edge(source, source_port, target, target_port, port_type)
        if port_type is not None:
            source_spec = FORWARD_REGISTRY[nodes[edge.source].spec.op]
            source_port_spec = next(
                (p for p in source_spec.outputs
                 if p.name == edge.source_port), None)
            if source_port_spec is not None and source_port_spec.role == "aux":
                aux.append({"from_node": source, "from_port": source_port,
                            "to_node": target, "to_port": target_port,
                            "type": dict(port_type)})

    for repeat_id in repeat_ids:
        template_id, count = template_for_repeat[repeat_id]
        hidden_type = dict(ops[template_id]["outputs"]["hidden"])
        ids = repeat_instances[repeat_id]
        for index in range(count - 1):
            add_edge(ids[index], "hidden", ids[index + 1], "hidden",
                     hidden_type)
        aux.extend(repeat_aux[repeat_id])

    edges.sort(key=_edge_key)
    residuals = []
    for entry in component_entries:
        if entry["op"] not in ("Residual Add", "Op Add"):
            continue
        fan_in = sum(1 for edge in edges
                     if edge["to_node"] == entry["id"]
                     and edge["to_port"] == "activations")
        residuals.append({"id": entry["id"], "op": entry["op"],
                          "fan_in": fan_in,
                          "inputs": [
                              {"from_node": edge["from_node"],
                               "from_port": edge["from_port"]}
                              for edge in edges
                              if edge["to_node"] == entry["id"]
                              and edge["to_port"] == "activations"]})
    residuals.sort(key=lambda item: item["id"])

    templates = []
    for template_id in sorted(
            {entry["template"] for entry in component_entries
             if entry["template"] is not None}):
        node = nodes[template_id]
        spec = FORWARD_REGISTRY[node.spec.op]
        repeat_id = None
        for rid, (tid, _count) in template_for_repeat.items():
            if tid == template_id:
                repeat_id = rid
                break
        templates.append({
            "id": template_id,
            "op": spec.op,
            "inputs": _ports_payload(spec.inputs, ops[template_id]["inputs"]),
            "outputs": _ports_payload(
                spec.outputs, ops[template_id]["outputs"]),
            "config_types": dict(spec.config_types),
            "repeat": repeat_id,
        })
    repeats.sort(key=lambda item: position[item["id"]])

    plan = {
        "version": COMPONENT_PLAN_VERSION,
        "catalog_version": FORWARD_CATALOG_VERSION,
        "components": component_entries,
        "edges": edges,
        "templates": templates,
        "repeats": repeats,
        "aux": aux,
        "residuals": residuals,
    }
    return plan, []
