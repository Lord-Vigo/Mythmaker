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


@dataclass(frozen=True)
class TypedNodeSpec:
    op: str
    inputs: tuple = ()
    outputs: tuple = ()
    config_types: dict[str, str] = field(default_factory=dict)
    ir_op: str = ""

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
