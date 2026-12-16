"""Fixed runtime builder for graph-defined forward models (ticket #69).

This module is the *only* place a Runnable Spec's component plan is turned into
executable PyTorch. It has no interpreter and no opaque/``eval`` nodes: every
forward catalog op maps to a closed entry in ``RUNNERS``, template/repeat
instances are materialised as independent modules, and execution follows the
plan's component edges in deterministic topological order with explicit
residual/combine wiring. Baseline preset specs (no ``component_plan``) keep
building the existing ``MoEGPT`` class untouched.
"""

from __future__ import annotations

import heapq
import sys
from dataclasses import fields, replace
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parent
MODELS_DIR = SCRIPTS_DIR.parent / "models"
for _dir in (SCRIPTS_DIR, MODELS_DIR):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

from moe_gpt import (
    CausalSelfAttention,
    DenseFeedForward,
    MambaMixer,  # noqa: E402
    MoEBlock,
    MoEConfig,
    MoEFeedForward,
    MoEGPT,
    RMSNorm,
    RotaryEmbedding,
)


_CFG_FIELDS = {field.name for field in fields(MoEConfig)}


def _merge_cfg(cfg: MoEConfig, **overrides) -> MoEConfig:
    filtered = {
        key: value
        for key, value in overrides.items()
        if key in _CFG_FIELDS and value is not None
    }
    return replace(cfg, **filtered)


def _port_values(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _sum_inputs(value):
    values = _port_values(value)
    if not values:
        return None
    total = values[0]
    for extra in values[1:]:
        total = total + extra
    return total


class _Embedding(nn.Module):
    def __init__(self, cfg: MoEConfig, entry_config: dict):
        super().__init__()
        vocab = int(entry_config.get("vocab_size", cfg.vocab_size))
        d_model = int(entry_config.get("d_model", cfg.d_model))
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = (
            nn.Embedding(cfg.block_size, d_model)
            if cfg.position_type == "learned"
            else None
        )
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, tokens, position=None):
        out = self.drop(self.tok(tokens))
        if self.pos is not None:
            if position is None:
                position = torch.arange(tokens.shape[1], device=tokens.device)
            out = out + self.pos(position)
        return out


class _Attention(nn.Module):
    def __init__(self, cfg: MoEConfig, entry_config: dict):
        super().__init__()
        local = _merge_cfg(
            cfg,
            n_heads=entry_config.get("n_heads"),
            head_dim=entry_config.get("head_dim"),
        )
        rope = (
            RotaryEmbedding(local)
            if entry_config.get("rope", cfg.position_type == "rope")
            else None
        )
        self.core = CausalSelfAttention(local, rope)

    def forward(self, hidden):
        return self.core(hidden)


class _ParallelCore(nn.Module):
    def __init__(self, cfg: MoEConfig, entry_config: dict):
        super().__init__()
        self.combine = entry_config.get("combine") or cfg.mamba_parallel_combine
        if self.combine not in ("add", "gate"):
            raise ValueError(f"unknown parallel combine {self.combine!r}")
        self.gate = (
            nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            if self.combine == "gate"
            else None
        )

    def forward(self, attention, mamba):
        if self.gate is not None:
            g = torch.sigmoid(self.gate(attention))
            return g * attention + (1 - g) * mamba
        return attention + mamba


class _DenseFFN(nn.Module):
    def __init__(self, cfg: MoEConfig, entry_config: dict):
        super().__init__()
        local = _merge_cfg(cfg, dense_d_ff=entry_config.get("d_ff"))
        self.core = DenseFeedForward(local)

    def forward(self, hidden):
        return self.core(hidden)


class _MoEFFN(nn.Module):
    def __init__(self, cfg: MoEConfig, entry_config: dict):
        super().__init__()
        local = _merge_cfg(
            cfg,
            n_experts=entry_config.get("n_experts"),
            top_k=entry_config.get("top_k"),
            expert_d_ff=entry_config.get("d_ff"),
            expert_renorm=entry_config.get("renorm"),
        )
        self.core = MoEFeedForward(local)
        self.last_aux = self.core.aux_loss
        self.last_z = self.core.z_loss

    def forward(self, hidden):
        out = self.core(hidden)
        self.last_aux = self.core.aux_loss
        self.last_z = self.core.z_loss
        return out


class _TransformerBlock(nn.Module):
    def __init__(self, cfg: MoEConfig, entry_config: dict):
        super().__init__()
        norm = entry_config.get("norm")
        local = _merge_cfg(cfg, rms_norm=(norm == "rms") if norm else None)
        rope = RotaryEmbedding(local) if local.position_type == "rope" else None
        self.block = MoEBlock(local, rope, "attention")

    def forward(self, hidden):
        return self.block(hidden)


class _LMHead(nn.Module):
    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.proj = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.weight = self.proj.weight

    def forward(self, hidden):
        return self.proj(hidden)


class _OpLinear(nn.Module):
    def __init__(self, entry_config: dict):
        super().__init__()
        self.layer = nn.Linear(
            int(entry_config["in_features"]),
            int(entry_config["out_features"]),
            bias=bool(entry_config.get("bias", True)),
        )

    def forward(self, x):
        return self.layer(x)


class _OpEmbeddingLookup(nn.Module):
    def __init__(self, entry_config: dict):
        super().__init__()
        self.table = nn.Embedding(
            int(entry_config["vocab_size"]), int(entry_config["d_model"])
        )

    def forward(self, ids):
        return self.table(ids)


class _OpConv1D(nn.Module):
    def __init__(self, entry_config: dict):
        super().__init__()
        self.kernel_size = int(entry_config.get("kernel_size", 1))
        self.conv: nn.Conv1d | None = None

    def forward(self, x):
        if self.conv is None:
            channels = x.shape[-1]
            self.conv = (
                nn.Conv1d(
                    channels,
                    channels,
                    self.kernel_size,
                    padding=self.kernel_size - 1,
                    groups=channels,
                )
                .to(x.device)
                .to(x.dtype)
            )
        y = self.conv(x.transpose(1, 2))
        return y[..., : x.shape[1]].transpose(1, 2)


class _OpRouter(nn.Module):
    def __init__(self, entry_config: dict):
        super().__init__()
        self.proj = nn.LazyLinear(int(entry_config.get("n_experts", 1)))

    def forward(self, x):
        return self.proj(x)


def _rms_norm(x, eps):
    dt = x.dtype
    y = x.float()
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return y.to(dt)


def _rope(x, base):
    dim = x.shape[-1]
    if dim % 2:
        return x
    half = dim // 2
    inv = 1.0 / (
        base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / dim)
    )
    pos = torch.arange(x.shape[-2], device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv)
    cos = torch.cat((freqs, freqs), dim=-1).cos().to(x.dtype)
    sin = torch.cat((freqs, freqs), dim=-1).sin().to(x.dtype)
    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat((-x2, x1), dim=-1)
    return x * cos + rotated * sin


def _causal_mask(scores):
    _, _, t, _ = scores.shape
    mask = torch.triu(
        torch.ones(t, t, dtype=torch.bool, device=scores.device), diagonal=1
    )
    return scores.masked_fill(mask, float("-inf"))


def _build_embedding(model, entry, cfg):
    return _Embedding(cfg, entry["config"])


def _build_norm(model, entry, cfg):
    kind = entry["config"].get("norm") or ("rms" if cfg.rms_norm else "layer")
    return RMSNorm(cfg.d_model) if kind == "rms" else nn.LayerNorm(cfg.d_model)


def _build_attention(model, entry, cfg):
    return _Attention(cfg, entry["config"])


def _build_ssm(model, entry, cfg):
    local = _merge_cfg(
        cfg,
        mamba_d_state=entry["config"].get("d_state"),
        mamba_d_conv=entry["config"].get("d_conv"),
        mamba_expand=entry["config"].get("expand"),
    )
    return MambaMixer(local)


def _build_parallel(model, entry, cfg):
    return _ParallelCore(cfg, entry["config"])


def _build_dense_ffn(model, entry, cfg):
    return _DenseFFN(cfg, entry["config"])


def _build_moe(model, entry, cfg):
    return _MoEFFN(cfg, entry["config"])


def _build_template(model, entry, cfg):
    return _TransformerBlock(cfg, entry["config"])


def _build_lm_head(model, entry, cfg):
    return _LMHead(cfg)


def _build_op_linear(model, entry, cfg):
    return _OpLinear(entry["config"])


def _build_op_embedding(model, entry, cfg):
    return _OpEmbeddingLookup(entry["config"])


def _build_op_conv(model, entry, cfg):
    return _OpConv1D(entry["config"])


def _build_op_router(model, entry, cfg):
    return _OpRouter(entry["config"])


MODULE_FACTORIES = {
    "Embedding": _build_embedding,
    "Norm": _build_norm,
    "Attention Core": _build_attention,
    "SSM Mixer": _build_ssm,
    "Parallel Mixer Core": _build_parallel,
    "Dense FeedForward": _build_dense_ffn,
    "Routed MoE FFN": _build_moe,
    "Transformer Block Template": _build_template,
    "LM Head": _build_lm_head,
    "Op Linear": _build_op_linear,
    "Op Embedding Lookup": _build_op_embedding,
    "Op Conv1D": _build_op_conv,
    "Op Router": _build_op_router,
}


def _run_boundary_input(model, entry, inputs):
    idx = model._current_idx
    mask = torch.tril(
        torch.ones(idx.shape[1], idx.shape[1], dtype=torch.bool, device=idx.device)
    )
    position = torch.arange(idx.shape[1], device=idx.device)
    return {"tokens": idx, "mask": mask, "position": position}


def _run_boundary_output(model, entry, inputs):
    logits = inputs.get("logits")
    aux = _sum_inputs(inputs.get("aux"))
    if aux is not None:
        model.last_aux = aux
    return {"predictions": logits}


def _run_embedding(model, entry, inputs):
    return {
        "hidden": model._module(entry["id"])(inputs["tokens"], inputs.get("position"))
    }


def _run_norm(model, entry, inputs):
    return {"hidden": model._module(entry["id"])(inputs["hidden"])}


def _run_attention(model, entry, inputs):
    return {"hidden": model._module(entry["id"])(inputs["hidden"])}


def _run_ssm(model, entry, inputs):
    return {"hidden": model._module(entry["id"])(inputs["hidden"])}


def _run_parallel(model, entry, inputs):
    return {"hidden": model._module(entry["id"])(inputs["attention"], inputs["mamba"])}


def _run_dense_ffn(model, entry, inputs):
    return {"hidden": model._module(entry["id"])(inputs["hidden"])}


def _run_moe(model, entry, inputs):
    module = model._module(entry["id"])
    hidden = module(inputs["hidden"])
    model.last_aux = module.last_aux
    model.last_z = module.last_z
    return {"hidden": hidden, "aux": module.last_aux}


def _run_residual(model, entry, inputs):
    scale = float(entry["config"].get("scale", 1.0) or 1.0)
    total = _sum_inputs(inputs.get("activations"))
    if total is None:
        total = _sum_inputs(inputs.get("hidden"))
    return {"hidden": total if scale == 1.0 else total * scale}


def _run_gate(model, entry, inputs):
    return {"hidden": inputs["hidden"] * inputs["gate"]}


def _run_template(model, entry, inputs):
    block = model._module(entry["id"])
    hidden = block(inputs["hidden"])
    moe = getattr(block.block, "moe", None)
    aux = getattr(moe, "aux_loss", None) if moe is not None else None
    if aux is not None:
        model.last_aux = aux
        model.last_z = moe.z_loss
        return {"hidden": hidden, "aux": aux}
    return {"hidden": hidden}


def _run_lm_head(model, entry, inputs):
    return {"logits": model._module(entry["id"])(inputs["hidden"])}


def _run_op_linear(model, entry, inputs):
    return {"y": model._module(entry["id"])(inputs["x"])}


def _run_op_matmul(model, entry, inputs):
    return {"y": inputs["a"] @ inputs["b"]}


def _run_op_add(model, entry, inputs):
    return {"y": _sum_inputs(inputs.get("x"))}


def _run_op_mul(model, entry, inputs):
    return {"y": inputs["a"] * inputs["b"]}


def _run_op_gate(model, entry, inputs):
    return {"y": inputs["a"] * inputs["b"]}


def _run_op_layernorm(model, entry, inputs):
    eps = float(entry["config"].get("eps", 1e-5))
    x = inputs["x"]
    return {"y": F.layer_norm(x, (x.shape[-1],), eps=eps)}


def _run_op_rmsnorm(model, entry, inputs):
    return {"y": _rms_norm(inputs["x"], float(entry["config"].get("eps", 1e-6)))}


def _run_op_rope(model, entry, inputs):
    return {"y": _rope(inputs["x"], float(entry["config"].get("base", 10000.0)))}


def _run_op_softmax(model, entry, inputs):
    return {"y": F.softmax(inputs["x"], dim=int(entry["config"].get("axis", -1)))}


def _run_op_causal_mask(model, entry, inputs):
    return {"masked": _causal_mask(inputs["scores"])}


def _run_op_embedding_lookup(model, entry, inputs):
    return {"embedding": model._module(entry["id"])(inputs["ids"])}


def _run_op_conv(model, entry, inputs):
    return {"y": model._module(entry["id"])(inputs["x"])}


def _run_op_ssm_scan(model, entry, inputs):
    x = inputs["x"]
    d_state = int(entry["config"].get("d_state", 16))
    decay = 1.0 - 1.0 / max(d_state, 1)
    out = torch.empty_like(x)
    acc = torch.zeros_like(x[:, 0])
    for step in range(x.shape[1]):
        acc = acc * decay + x[:, step]
        out[:, step] = acc
    return {"y": out}


def _run_op_router(model, entry, inputs):
    return {"routing": model._module(entry["id"])(inputs["x"])}


def _run_op_topk(model, entry, inputs):
    k = int(entry["config"].get("k", 1))
    values, indices = torch.topk(inputs["routing"], k, dim=-1)
    return {"values": values, "indices": indices}


def _run_op_dispatch(model, entry, inputs):
    return {"dispatched": inputs["values"] * inputs["indices"].float().unsqueeze(-1)}


def _run_op_combine(model, entry, inputs):
    return {"combined": inputs["dispatched"]}


def _run_op_cast(model, entry, inputs):
    dtype = getattr(torch, str(entry["config"].get("dtype", "float32")))
    return {"y": inputs["x"].to(dtype)}


def _run_block_repeat(model, entry, inputs):
    value = inputs.get("body")
    if value is None:
        value = inputs.get("hidden")
    return {"hidden": value}


RUNNERS = {
    "Boundary Input": _run_boundary_input,
    "Boundary Output": _run_boundary_output,
    "Embedding": _run_embedding,
    "Norm": _run_norm,
    "Attention Core": _run_attention,
    "SSM Mixer": _run_ssm,
    "Parallel Mixer Core": _run_parallel,
    "Dense FeedForward": _run_dense_ffn,
    "Routed MoE FFN": _run_moe,
    "Residual Add": _run_residual,
    "Gate": _run_gate,
    "LM Head": _run_lm_head,
    "Transformer Block Template": _run_template,
    "Block Repeat": _run_block_repeat,
    "Op Linear": _run_op_linear,
    "Op MatMul": _run_op_matmul,
    "Op Add": _run_op_add,
    "Op Mul": _run_op_mul,
    "Op Gate": _run_op_gate,
    "Op LayerNorm": _run_op_layernorm,
    "Op RMSNorm": _run_op_rmsnorm,
    "Op RoPE": _run_op_rope,
    "Op Softmax": _run_op_softmax,
    "Op Causal Mask": _run_op_causal_mask,
    "Op Embedding Lookup": _run_op_embedding_lookup,
    "Op Conv1D": _run_op_conv,
    "Op SSM Scan": _run_op_ssm_scan,
    "Op Router": _run_op_router,
    "Op TopK": _run_op_topk,
    "Op Dispatch": _run_op_dispatch,
    "Op Combine": _run_op_combine,
    "Op Cast": _run_op_cast,
}


class ComponentRuntime(nn.Module):
    """Executes a component plan as a fixed, deterministic forward graph."""

    def __init__(self, spec: dict, *, init_weights: bool = True):
        super().__init__()
        if not spec.get("component_plan"):
            raise ValueError("ComponentRuntime requires a component plan")
        self.spec = spec
        self.cfg = MoEConfig(
            **{
                key: value
                for key, value in (spec.get("config") or {}).items()
                if key in _CFG_FIELDS
            }
        )
        self.plan = spec["component_plan"]
        self.last_aux: torch.Tensor | None = None
        self.last_z: torch.Tensor | None = None
        self._current_idx: torch.Tensor | None = None
        self.module_factories = dict(MODULE_FACTORIES)

        self._key_by_id: dict[str, str] = {}
        self._ids_by_key: dict[str, str] = {}
        self.component_modules = nn.ModuleDict()
        for entry in self.plan["components"]:
            node_id = entry["id"]
            key = node_id.replace(".", "__")
            self._key_by_id[node_id] = key
            self._ids_by_key[key] = node_id
            factory = self.module_factories.get(entry["op"])
            module = factory(self, entry, self.cfg) if factory else None
            if module is not None:
                self.component_modules[key] = module
        self._init_policy = (spec or {}).get("init_policy") or {}
        if init_weights:
            self._apply_init_policy()
        self._order = self._topological_order()

    def _apply_init_policy(self):
        # Init/tie policy is lowered into the Runnable Spec and applied on fresh
        # build only (resume/export load state_dict instead).
        self._tie_weights()

    def _tie_weights(self):
        tie = self._init_policy.get("tie_weights", self.cfg.tie_weights)
        if not tie:
            return
        embedding = next(
            (entry for entry in self.plan["components"] if entry["op"] == "Embedding"),
            None,
        )
        head = next(
            (entry for entry in self.plan["components"] if entry["op"] == "LM Head"),
            None,
        )
        if embedding is None or head is None:
            return
        emb = self._module(embedding["id"])
        head_module = self._module(head["id"])
        if emb is not None and head_module is not None:
            head_module.proj.weight = emb.tok.weight

    def _module(self, node_id):
        key = self._key_by_id.get(node_id)
        return self.component_modules[key] if key is not None else None

    def module_for(self, node_id):
        """Debug seam: the concrete module materialised for a component id."""
        return self._module(node_id)

    def _topological_order(self):
        components = self.plan["components"]
        index = {entry["id"]: position for position, entry in enumerate(components)}
        adjacency = {node_id: [] for node_id in index}
        indegree = {node_id: 0 for node_id in index}
        for edge in self.plan["edges"]:
            source = edge["from_node"]
            target = edge["to_node"]
            if source not in index or target not in index:
                continue
            if target in adjacency[source]:
                continue
            adjacency[source].append(target)
            indegree[target] += 1
        ready = [
            (index[node_id], node_id) for node_id in index if indegree[node_id] == 0
        ]
        heapq.heapify(ready)
        order = []
        while ready:
            _, node_id = heapq.heappop(ready)
            order.append(node_id)
            for target in sorted(adjacency[node_id], key=index.get):
                indegree[target] -= 1
                if indegree[target] == 0:
                    heapq.heappush(ready, (index[target], target))
        order.extend(sorted(set(index) - set(order), key=index.get))
        return order

    def _incoming(self):
        incoming: dict[str, dict[str, list]] = {}
        for edge in self.plan["edges"]:
            ports = incoming.setdefault(edge["to_node"], {})
            ports.setdefault(edge["to_port"], []).append(
                (edge["from_node"], edge["from_port"])
            )
        return incoming

    def _execute(self, idx):
        incoming = self._incoming()
        values: dict[tuple[str, str], torch.Tensor] = {}
        self.last_aux = None
        self.last_z = None
        self._current_idx = idx
        try:
            for node_id in self._order:
                ports = {}
                for port, sources in incoming.get(node_id, {}).items():
                    gathered = [
                        values[source] for source in sources if source in values
                    ]
                    if not gathered:
                        continue
                    ports[port] = gathered[0] if len(gathered) == 1 else gathered
                entry = self._entry(node_id)
                runner = RUNNERS.get(entry["op"])
                if runner is None:
                    raise ValueError(
                        f"no runtime handler for forward op {entry['op']!r}"
                    )
                for port, value in runner(self, entry, ports).items():
                    values[(node_id, port)] = value
        finally:
            self._current_idx = None
        return values

    def _entry(self, node_id):
        if not hasattr(self, "_entries"):
            self._entries = {entry["id"]: entry for entry in self.plan["components"]}
        return self._entries[node_id]

    def trace(self, idx):
        """Run the plan and return every ``(component, port)`` value."""
        with torch.no_grad():
            return self._execute(idx)

    def forward(self, idx, targets=None):
        values = self._execute(idx)
        logits = None
        for (node_id, port), value in values.items():
            if port in ("predictions", "logits"):
                entry = self._entry(node_id)
                if entry["op"] == "Boundary Output":
                    logits = value
        if logits is None:
            for (node_id, port), value in values.items():
                if port == "predictions":
                    logits = value
        if logits is None:
            raise ValueError("component plan produced no predictions output")

        zero = logits.new_zeros(())
        aux = self.last_aux if self.last_aux is not None else zero
        z = self.last_z if self.last_z is not None else zero
        if targets is None:
            return logits, aux, z, zero, zero, zero
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        return ce, aux, z, zero, zero, zero

    def set_gradient_checkpointing(self, enabled: bool):
        for module in self.modules():
            if hasattr(module, "use_checkpoint"):
                module.use_checkpoint = enabled

    def gradient_checkpointing_enable(self):
        self.set_gradient_checkpointing(True)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size :]
            logits, _, _, _, _, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-8)
            if top_k is not None:
                values, _ = torch.topk(logits, top_k)
                logits[logits < values[:, [-1]]] = -float("inf")
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx


def build_model_from_spec(spec: dict, *, init_weights: bool = True):
    """Build the runtime model chosen by the Runnable Spec.

    Baseline specs (no component plan) build ``MoEGPT`` exactly as before;
    graph-defined specs build a ``ComponentRuntime`` from the component plan.
    """
    if spec.get("component_plan"):
        return ComponentRuntime(spec)
    cfg = MoEConfig(
        **{
            key: value
            for key, value in (spec.get("config") or {}).items()
            if key in _CFG_FIELDS
        }
    )
    return MoEGPT(cfg, init_weights=init_weights)


def is_component_model(model) -> bool:
    return isinstance(model, ComponentRuntime)


def model_summary(model) -> str:
    if not is_component_model(model):
        from moe_gpt import summarize

        return summarize(model)
    components = model.plan["components"]
    templates = len(model.plan.get("templates") or [])
    params = sum(p.numel() for p in model.parameters())
    return (
        f"ComponentRuntime: {len(components)} components, "
        f"{templates} template(s), {params:,} params"
    )
