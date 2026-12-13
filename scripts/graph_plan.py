GRAPH_PLAN_VERSION = 1
GRAPH_MIXERS = ("attention", "mamba", "parallel")
GRAPH_COMBINES = ("add", "gate")
MAX_N_LAYER = 256
MAX_GRAPH_NODES = 4096
MAX_GRAPH_EDGES = 16384
MAX_BLOCK_STACK_FAN_IN = 256
UI_GRAPH_NODE_LIMIT = 512
UI_GRAPH_EDGE_LIMIT = 2048

_GRAPH_PLAN_KEYS = {"version", "layers"}
_GRAPH_LAYER_KEYS = {"mixer", "combine"}
GRAPH_MODULE_PLAN_BLOCKER = ("graph-defined models are checkpoint-only until "
                             "a target adapter supports the graph plan")
_GRAPH_BLOCKER = GRAPH_MODULE_PLAN_BLOCKER


def validate_graph_schema_version(value) -> int:
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("graph_schema_version must be an integer")
    if value < 0:
        raise ValueError("graph_schema_version must be >= 0")
    if value > GRAPH_PLAN_VERSION:
        raise ValueError(
            f"unsupported graph_schema_version {value}; "
            f"supported up to {GRAPH_PLAN_VERSION}")
    return value


def validate_graph_plan(plan, n_layer: int, graph_schema_version=None) -> list[dict] | None:
    if n_layer > MAX_N_LAYER:
        raise ValueError(f"n_layer must be <= {MAX_N_LAYER}")
    if plan is None:
        version = validate_graph_schema_version(graph_schema_version)
        if version not in (0, GRAPH_PLAN_VERSION):
            raise ValueError(
                f"unsupported graph_schema_version {version}")
        return None
    if not isinstance(plan, dict):
        raise ValueError("graph_plan must be an object")
    version = validate_graph_schema_version(graph_schema_version)
    if version != GRAPH_PLAN_VERSION:
        raise ValueError(
            f"graph_plan requires graph_schema_version {GRAPH_PLAN_VERSION}, "
            f"got {version}")
    keys = set(plan.keys())
    if keys != _GRAPH_PLAN_KEYS:
        raise ValueError(
            "graph_plan keys must be exactly 'version' and 'layers'")
    if plan["version"] != GRAPH_PLAN_VERSION:
        raise ValueError(
            f"unsupported graph_plan version {plan['version']!r}")
    layers = plan["layers"]
    if not isinstance(layers, list) or len(layers) != n_layer:
        raise ValueError(f"graph_plan needs {n_layer} layers")
    out = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, dict):
            raise ValueError(f"graph_plan layer {index} must be an object")
        keys = set(layer.keys())
        if not keys <= _GRAPH_LAYER_KEYS or "mixer" not in keys:
            raise ValueError(
                f"graph_plan layer {index} has invalid keys {sorted(keys)}")
        mixer = layer["mixer"]
        if mixer not in GRAPH_MIXERS:
            raise ValueError(
                f"graph_plan layer {index}: unknown mixer {mixer!r}")
        spec = {"mixer": mixer}
        if mixer == "parallel":
            combine = layer.get("combine", "add")
            if combine not in GRAPH_COMBINES:
                raise ValueError(
                    f"graph_plan layer {index}: unknown combine {combine!r}")
            spec["combine"] = combine
        elif "combine" in keys:
            raise ValueError(
                f"graph_plan layer {index}: combine is only valid for parallel")
        out.append(spec)
    return out


def apply_graph_plan(cfg, plan) -> dict:
    if plan is None:
        raise ValueError("graph_plan must be an object; omit it for no plan")
    layers = validate_graph_plan(plan, cfg.n_layer, GRAPH_PLAN_VERSION)
    cfg.graph_plan = {"version": GRAPH_PLAN_VERSION, "layers": layers}
    cfg.graph_schema_version = GRAPH_PLAN_VERSION
    return cfg.graph_plan


def has_graph_plan(cfg) -> bool:
    return getattr(cfg, "graph_plan", None) is not None


def graph_plan_blockers(cfg) -> list[str]:
    if has_graph_plan(cfg):
        return [_GRAPH_BLOCKER]
    return []
