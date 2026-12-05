"""GPT-style Mixture-of-Experts language model built from scratch (PyTorch).

Architecture (default config matches the project spec, v2):
  - Token embeddings + rotary position embeddings (RoPE), tied output head
  - 24 transformer blocks, pre-LayerNorm
  - Causal multi-head attention (12 heads x head_dim 64; GPT-2-style head size,
    projected to/from d_model=1024 since 1024 is not divisible by 12)
  - RoPE supports YaRN-style context extension (rope_scale / rope_base /
    per-dimension ramp + attention temperature) so the context window can be
    extended by knob changes + fine-tuning, not by architecture changes
  - MoE feed-forward: SwiGLU experts (router 60 experts, top_k=4, d_ff=256
    each) plus 1 always-active shared expert (d_ff=853), Switch-style
    load-balancing aux loss + router z-loss
  - Gradient checkpointing (per block, non-reentrant), autocast-friendly
  - Chunked cross-entropy: the [tokens, vocab] logits buffer is computed in
    checkpointed chunks, capping activation memory for large batches/contexts

Backpropagation runs through standard autograd, including the router and the
auxiliary load-balancing / z losses.
"""

import math
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from graph_plan import (GRAPH_COMBINES, GRAPH_MIXERS, GRAPH_PLAN_VERSION,
                        validate_graph_plan)


@dataclass
class MoEConfig:
    vocab_size: int = 50257          # GPT-2 byte-level BPE
    block_size: int = 256            # training context length
    n_layer: int = 24
    d_model: int = 1024              # dense model width
    n_heads: int = 12
    head_dim: int = 64               # attention width = 12*64 = 768
    n_experts: int = 60
    top_k: int = 4
    expert_d_ff: int = 256           # SwiGLU FFN width per routed expert
    n_shared_experts: int = 1
    shared_d_ff: int = 853           # SwiGLU FFN width per shared expert
    dropout: float = 0.0
    aux_loss_coef: float = 0.01      # load-balancing loss weight
    z_loss_coef: float = 0.001       # router z-loss weight (ST-MoE)
    tie_weights: bool = True         # lm_head shares wte weights
    model_family: str = "moe_attention"
    dense_target: str = ""
    dense_d_ff: int = 0
    position_type: str = "rope"
    # --- Sequence mixer / Mamba hybrid knobs (experimental) ----------------
    mixer_type: str = "attention"    # attention | mamba | hybrid | parallel
    mixer_pattern: str = ""          # hybrid: e.g. AMAM or A,A,M,A; empty = alternating
    mamba_d_state: int = 16
    mamba_d_conv: int = 4
    mamba_expand: int = 2
    mamba_dt_rank: int = 0           # 0 = auto (ceil(d_model/16))
    mamba_norm: str = "rmsnorm"      # rmsnorm | layernorm | none
    mamba_parallel_combine: str = "add"  # parallel: add | gate
    # --- SSD-native knobs (all default-off; legacy checkpoints unaffected) --
    rms_norm: bool = False           # RMSNorm instead of LayerNorm (GGUF/qwen2moe export requires this)
    shared_expert_gate: bool = False # qwen2moe mlp.shared_expert_gate: sigmoid(w.x) scales shared-expert output (GGUF export requires this)
    attn_out_bias: bool = True       # attention out-proj bias; qwen2moe has none (export requires False)
    expert_renorm: bool = True       # renormalize top-k router weights; llama.cpp qwen2moe does not (export requires False)
    sticky_loss_coef: float = 0.0    # lambda: soft routing-consistency loss (StickyMoE)
    sticky_window: int = 0           # >0 adds the windowed-anchor (soft-hard) variant
    sticky_anchor_coef: float = 0.0  # alpha: windowed-anchor loss weight
    n_big_experts: int = 0           # heterogeneous pools: big experts get indices [0, n_big) (experimental)
    big_d_ff: int = 0                # SwiGLU FFN width per big expert
    prerouter_hidden: int = 0        # >0 ships per-layer next-layer routing-prediction heads (Edge0-style)
    prerouter_loss_coef: float = 0.0 # weight of the prerouter routing-prediction CE
    # --- RoPE / YaRN context extension knobs -------------------------------
    rope_base: float = 10000.0       # rotation base frequency
    rope_scale: float = 1.0          # target_ctx / train_ctx (PI / YaRN factor)
    rope_beta_fast: float = 32.0     # per-dim ramp thresholds (YaRN)
    rope_beta_slow: float = 1.0
    rope_attn_temp: float = 1.0      # attention temperature (YaRN: ~0.07*ln(s)+1)
    rope_max_context: int = 131072   # precompute cos/sin tables up to here
    capture_routing: bool = False    # opt-in dashboard telemetry
    capture_attention: bool = False  # opt-in attention-matrix sampling
    attn_capture_tokens: int = 64    # max tokens sampled per attention heatmap
    graph_schema_version: int = 0
    graph_plan: dict | None = None


def _yarn_ramp(lower: float, upper: float, dim: int) -> torch.Tensor:
    """Linear ramp over dimension indices: 0 below `lower`, 1 above `upper`."""
    if upper <= lower:
        upper = lower + 0.001
    linear = torch.arange(dim, dtype=torch.float32) / (dim - 1) * (dim - 1)
    ramp = (linear - lower) / (upper - lower)
    return ramp.clamp(0.0, 1.0)


def _yarn_correction_dim(rotations: float, dim: int, base: float, train_ctx: int) -> float:
    """Dimension index whose wavelength gives `rotations` turns over train_ctx."""
    return dim * math.log(train_ctx / (rotations * 2 * math.pi)) / (2 * math.log(base))


class RotaryEmbedding(nn.Module):
    """YaRN/NTK-by-parts RoPE with context-extension knobs.

    scale == 1.0 reproduces standard RoPE exactly. For extension, set
    scale = target_ctx / train_ctx: high-frequency dims (short wavelengths)
    follow NTK base scaling, low-frequency dims are position-interpolated,
    with a per-dimension ramp between rope_beta_fast / rope_beta_slow.
    Positions are divided by scale (PI), and attention gets a temperature
    correction (YaRN suggests ~0.07*ln(scale)+1 for scale > 1).
    Tables are precomputed to rope_max_context; longer sequences compute
    cos/sin on the fly, so there is no hard structural cap.
    """

    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.dim = cfg.head_dim
        self.base = cfg.rope_base
        self.scale = cfg.rope_scale
        self.train_ctx = max(1, int(round(cfg.block_size / cfg.rope_scale)))
        self.max_context = max(cfg.rope_max_context, cfg.block_size)
        self.beta_fast = cfg.rope_beta_fast
        self.beta_slow = cfg.rope_beta_slow
        self.inv_freq = self._compute_inv_freq()
        self._cache_len = 0
        self._cos_cache: torch.Tensor | None = None
        self._sin_cache: torch.Tensor | None = None

    def _compute_inv_freq(self) -> torch.Tensor:
        d = self.dim
        std = 1.0 / (self.base ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
        if self.scale == 1.0:
            return std
        s = self.scale
        interp = std / s
        base_ntk = self.base * (s ** (d / (d - 2)))
        ntk = 1.0 / (base_ntk ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
        low = math.floor(_yarn_correction_dim(self.beta_fast, d, self.base, self.train_ctx))
        high = math.ceil(_yarn_correction_dim(self.beta_slow, d, self.base, self.train_ctx))
        ntk_mask = 1.0 - _yarn_ramp(low, high, d // 2)  # 1 = high-freq -> NTK branch
        return (1 - ntk_mask) * interp + ntk_mask * ntk

    def _build_tables(self, seq_len: int, device):
        inv_freq = self.inv_freq.to(device)
        t = torch.arange(seq_len, device=device, dtype=torch.float32) / self.scale
        freqs = torch.outer(t, inv_freq)                  # [T, D/2]
        emb = torch.cat((freqs, freqs), dim=-1)           # [T, D]
        self._cos_cache = emb.cos()
        self._sin_cache = emb.sin()
        self._cache_len = seq_len

    @torch.no_grad()
    def get(self, seq_len: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        if (self._cos_cache is None or self._cache_len < seq_len
                or self._cos_cache.device != device):
            if seq_len <= self.max_context:
                need = self.max_context
            else:
                need = seq_len
            self._build_tables(need, device)
        return self._cos_cache[:seq_len], self._sin_cache[:seq_len]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor,
                sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: [B, H, T, D]; cos/sin: [T, D]
    cos = cos[None, None].to(q.dtype)
    sin = sin[None, None].to(q.dtype)
    q = q * cos + _rotate_half(q) * sin
    k = k * cos + _rotate_half(k) * sin
    return q, k


class RMSNorm(nn.Module):
    """Root-mean-square norm (weight-only, no mean subtraction).

    Numerically matches llama.cpp's LLM_NORM_RMS with eps 1e-6 so a model
    trained with rms_norm=True exports to a qwen2moe-style GGUF exactly.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dt)


def make_norm(cfg: MoEConfig, dim: int) -> nn.Module:
    """Norm selected by cfg.rms_norm (eps fixed at 1e-6 for export parity)."""
    if cfg.rms_norm:
        return RMSNorm(dim)
    return nn.LayerNorm(dim)


MODEL_FAMILIES = ("moe_attention", "moe_hybrid_mamba", "dense_attention",
                  "experimental")
MIXER_TYPES = ("attention", "mamba", "hybrid", "parallel")
MAMBA_NORMS = ("rmsnorm", "layernorm", "none")
MAMBA_COMBINES = GRAPH_COMBINES
DENSE_TARGETS = ("qwen2", "gpt2")
POSITION_TYPES = ("rope", "learned")


def dense_ff_width(cfg: MoEConfig) -> int:
    if cfg.dense_d_ff > 0:
        return cfg.dense_d_ff
    if cfg.dense_target == "gpt2":
        return 4 * cfg.d_model
    return cfg.shared_d_ff or cfg.d_model * 4


def normalize_mixer_config(cfg: MoEConfig) -> MoEConfig:
    if cfg.model_family == "moe_attention" and cfg.mixer_type in (
            "mamba", "hybrid", "parallel"):
        cfg.model_family = "moe_hybrid_mamba"
    return cfg


def parse_mixer_pattern(pattern: str, n_layer: int) -> list[str] | None:
    if not pattern:
        return None
    parts = [p for p in re.split(r"[\s,]+", pattern.strip()) if p]
    if len(parts) == 1 and len(parts[0]) == n_layer \
            and set(parts[0]) <= {"A", "M"}:
        parts = list(parts[0])
    if len(parts) != n_layer:
        raise ValueError(
            f"mixer_pattern must describe {n_layer} layers, got {pattern!r}")
    if any(p not in ("A", "M") for p in parts):
        raise ValueError("mixer_pattern accepts only A (attention) and "
                         "M (mamba), separated by commas or whitespace")
    return ["attention" if p == "A" else "mamba" for p in parts]


def normalize_graph_plan(cfg: MoEConfig) -> list[dict] | None:
    return validate_graph_plan(cfg.graph_plan, cfg.n_layer,
                               cfg.graph_schema_version)


def resolve_mixer_plan(cfg: MoEConfig) -> list[str]:
    normalize_mixer_config(cfg)
    if cfg.model_family not in MODEL_FAMILIES:
        raise ValueError(f"unknown model_family {cfg.model_family!r}")
    if cfg.mixer_type not in MIXER_TYPES:
        raise ValueError(f"unknown mixer_type {cfg.mixer_type!r}")
    if cfg.mamba_norm not in MAMBA_NORMS:
        raise ValueError(f"unknown mamba_norm {cfg.mamba_norm!r}")
    if cfg.mamba_parallel_combine not in MAMBA_COMBINES:
        raise ValueError("unknown mamba_parallel_combine "
                         f"{cfg.mamba_parallel_combine!r}")
    if cfg.mamba_d_state < 1 or cfg.mamba_d_conv < 1 or cfg.mamba_expand < 1:
        raise ValueError("mamba_d_state/d_conv/expand must be >= 1")
    if cfg.mamba_dt_rank < 0:
        raise ValueError("mamba_dt_rank must be >= 0 (0 = auto)")
    if cfg.dense_target and cfg.dense_target not in DENSE_TARGETS:
        raise ValueError(f"unknown dense_target {cfg.dense_target!r}")
    if cfg.position_type not in POSITION_TYPES:
        raise ValueError(f"unknown position_type {cfg.position_type!r}")
    graph = normalize_graph_plan(cfg)
    if graph is not None:
        canonical = {"version": GRAPH_PLAN_VERSION, "layers": graph}
        if cfg.graph_plan != canonical:
            cfg.graph_plan = canonical
        if cfg.model_family == "dense_attention":
            raise ValueError("graph_plan is not supported by dense_attention")
        if (cfg.model_family == "moe_attention"
                and any(spec["mixer"] != "attention" for spec in graph)):
            cfg.model_family = "moe_hybrid_mamba"
        return [spec["mixer"] for spec in graph]
    if cfg.model_family == "dense_attention":
        if cfg.mixer_type != "attention":
            raise ValueError("dense_attention profile requires mixer_type='attention'")
        if cfg.dense_target not in DENSE_TARGETS:
            raise ValueError("dense_attention requires dense_target qwen2 or gpt2")
        want_norm = cfg.dense_target == "qwen2"
        want_pos = "rope" if want_norm else "learned"
        if cfg.rms_norm != want_norm:
            raise ValueError(f"dense_target={cfg.dense_target!r} requires "
                             f"rms_norm={want_norm}")
        if cfg.attn_out_bias != (not want_norm):
            raise ValueError(f"dense_target={cfg.dense_target!r} requires "
                             f"attn_out_bias={not want_norm}")
        if cfg.position_type != want_pos:
            raise ValueError(f"dense_target={cfg.dense_target!r} requires "
                             f"position_type={want_pos!r}")
        if dense_ff_width(cfg) < 1:
            raise ValueError("dense_attention requires dense_d_ff >= 1")
    if cfg.model_family == "moe_attention" and cfg.mixer_type != "attention":
        raise ValueError("moe_attention profile requires mixer_type='attention'")
    if cfg.model_family == "moe_hybrid_mamba" and cfg.mixer_type == "attention":
        raise ValueError("moe_hybrid_mamba profile requires a mamba/hybrid/"
                         "parallel mixer_type")
    if cfg.mixer_type == "hybrid":
        plan = parse_mixer_pattern(cfg.mixer_pattern, cfg.n_layer)
        if plan is None:
            plan = ["attention" if i % 2 == 0 else "mamba"
                    for i in range(cfg.n_layer)]
    else:
        if cfg.mixer_pattern:
            raise ValueError("mixer_pattern is only valid with "
                             "mixer_type='hybrid'")
        plan = [cfg.mixer_type] * cfg.n_layer
    return plan


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: MoEConfig, rope: RotaryEmbedding | None = None):
        super().__init__()
        self.n_heads, self.head_dim = cfg.n_heads, cfg.head_dim
        self.attn_dim = cfg.n_heads * cfg.head_dim
        self.dropout = cfg.dropout
        self.attn_temp = cfg.rope_attn_temp
        self.capture_attn = cfg.capture_attention
        self.attn_tokens = max(1, cfg.attn_capture_tokens)
        self.last_attn: torch.Tensor | None = None
        self.qkv = nn.Linear(cfg.d_model, 3 * self.attn_dim)
        self.proj = nn.Linear(self.attn_dim, cfg.d_model, bias=cfg.attn_out_bias)
        self.resid_drop = nn.Dropout(cfg.dropout)
        self.rope = rope

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).split(self.attn_dim, dim=2)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if self.rope is not None:
            cos, sin = self.rope.get(T, x.device)
            q, k = _apply_rope(q, k, cos, sin)
        scale = 1.0 / math.sqrt(self.head_dim) / math.sqrt(self.attn_temp)
        if self.capture_attn and not self.training:
            scores = (q @ k.transpose(-2, -1)) * scale
            mask = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
            scores = scores.masked_fill(mask, float("-inf"))
            probs = F.softmax(scores, dim=-1)
            n = min(T, self.attn_tokens)
            self.last_attn = probs[0, 0, :n, :n].detach().float().cpu()
            y = probs @ v
        else:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, scale=scale, is_causal=True,
                dropout_p=self.dropout if self.training else 0.0,
            )
        y = y.transpose(1, 2).contiguous().view(B, T, self.attn_dim)
        return self.resid_drop(self.proj(y))


class MambaMixer(nn.Module):
    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.d_model = cfg.d_model
        self.d_state = cfg.mamba_d_state
        self.d_conv = cfg.mamba_d_conv
        self.d_inner = cfg.d_model * cfg.mamba_expand
        self.dt_rank = cfg.mamba_dt_rank or max(1, cfg.d_model // 16)
        self.resid_drop = nn.Dropout(cfg.dropout)
        if cfg.mamba_norm == "rmsnorm":
            self.norm = RMSNorm(cfg.d_model)
        elif cfg.mamba_norm == "layernorm":
            self.norm = nn.LayerNorm(cfg.d_model)
        else:
            self.norm = nn.Identity()
        self.in_proj = nn.Linear(cfg.d_model, 2 * self.d_inner, bias=False)
        self.conv = nn.Conv1d(self.d_inner, self.d_inner, self.d_conv,
                              padding=self.d_conv - 1, groups=self.d_inner,
                              bias=True)
        self.x_proj = nn.Linear(self.d_inner,
                                2 * self.d_state + self.dt_rank, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self.A_log = nn.Parameter(
            torch.arange(1, self.d_state + 1).float().log().repeat(self.d_inner, 1))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.proj = nn.Linear(self.d_inner, cfg.d_model, bias=False)
        self.last_attn = None

    def forward(self, x):
        B, T, _ = x.shape
        h = self.norm(x)
        xb, gate = self.in_proj(h).chunk(2, dim=-1)
        xb = F.pad(xb.transpose(1, 2), (self.d_conv - 1, 0))
        xb = F.silu(self.conv(xb)[..., :T]).transpose(1, 2)
        p = self.x_proj(xb)
        b = p[..., :self.d_state]
        c = p[..., self.d_state:2 * self.d_state]
        dt = F.softplus(self.dt_proj(p[..., 2 * self.d_state:]))
        xb = xb * F.silu(gate)
        a = -torch.exp(self.A_log).to(dtype=x.dtype)
        d = self.D.to(dtype=x.dtype)
        state = x.new_zeros(B, self.d_inner, self.d_state)
        ys = []
        for t in range(T):
            dt_t = dt[:, t].unsqueeze(-1)
            decay = torch.exp(dt_t * a.unsqueeze(0))
            bx = xb[:, t].unsqueeze(-1) * b[:, t].unsqueeze(1)
            state = decay * state + dt_t * bx
            y = (state * c[:, t].unsqueeze(1)).sum(-1) + d * xb[:, t]
            ys.append(y)
        y = torch.stack(ys, dim=1)
        return self.resid_drop(self.proj(y))


class ParallelMixer(nn.Module):
    def __init__(self, cfg: MoEConfig, rope: RotaryEmbedding | None = None,
                 combine: str | None = None, init_weights: bool = True):
        super().__init__()
        self.attn = CausalSelfAttention(cfg, rope)
        self.mamba = MambaMixer(cfg)
        self.combine = combine or cfg.mamba_parallel_combine
        if self.combine not in MAMBA_COMBINES:
            raise ValueError(f"unknown parallel combine {self.combine!r}")
        if self.combine == "gate":
            self.gate = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            if init_weights:
                nn.init.zeros_(self.gate.weight)

    @property
    def last_attn(self):
        return self.attn.last_attn

    def forward(self, x):
        a = self.attn(x)
        m = self.mamba(x)
        if self.combine == "gate":
            g = torch.sigmoid(self.gate(x))
            return g * a + (1 - g) * m
        return a + m


class Expert(nn.Module):
    """SwiGLU FFN: d_model -> (gate,up) 2*d_ff -> silu(gate)*up -> proj d_model.

    Fused gate/up projection (one matmul). With d_ff = 2/3 of the equivalent
    GELU-FFN width, params/FLOPs match: 3*d_model*d_ff = 2*d_model*(1.5*d_ff).
    """

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w13 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        gate, up = self.w13(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class DenseFeedForward(nn.Module):
    def __init__(self, cfg: MoEConfig):
        super().__init__()
        d_ff = dense_ff_width(cfg)
        bias = cfg.dense_target == "gpt2"
        self.cfg = cfg
        self.d_ff = d_ff
        self.gate = (nn.Linear(cfg.d_model, d_ff, bias=bias)
                     if cfg.dense_target != "gpt2" else None)
        self.up = nn.Linear(cfg.d_model, d_ff, bias=bias)
        self.down = nn.Linear(d_ff, cfg.d_model, bias=bias)

    def forward(self, x):
        if self.gate is None:
            return self.down(F.gelu(self.up(x)))
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MoEFeedForward(nn.Module):
    """Sparse MoE FFN: top_k routed experts + always-on shared expert(s).

    Heterogeneous pools (n_big_experts > 0): the router scores the combined
    pool (n_big_experts big experts at indices [0, n_big) with width big_d_ff,
    then n_experts little experts at width expert_d_ff). Big experts are the
    "always resident" tier in an SSD-native deployment; little experts stream.
    """

    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.cfg = cfg
        self.n_big = cfg.n_big_experts
        self.n_routed_total = cfg.n_experts + self.n_big
        self.gate = nn.Linear(cfg.d_model, self.n_routed_total, bias=False)
        self.experts = nn.ModuleList(
            Expert(cfg.d_model, cfg.expert_d_ff) for _ in range(cfg.n_experts)
        )
        self.big_experts = nn.ModuleList(
            Expert(cfg.d_model, cfg.big_d_ff) for _ in range(self.n_big)
        )
        self.shared_experts = nn.ModuleList(
            Expert(cfg.d_model, cfg.shared_d_ff) for _ in range(cfg.n_shared_experts)
        )
        # qwen2moe-style shared-expert gate: sigmoid(w . x) scales the summed
        # shared-expert output. llama.cpp computes it as silu(z)/z (== sigmoid
        # for z != 0); weights are never exactly zero, so the two agree.
        self.sh_gate = (
            nn.Linear(cfg.d_model, 1, bias=False) if cfg.shared_expert_gate else None
        )
        self.aux_loss = torch.zeros((), dtype=torch.float32)
        self.z_loss = torch.zeros((), dtype=torch.float32)
        self.sticky_loss = torch.zeros((), dtype=torch.float32)
        self.sticky_anchor_loss = torch.zeros((), dtype=torch.float32)
        # per-forward routing telemetry for the prerouter and for trace tooling
        self.last_xf: torch.Tensor | None = None      # MoE input [B, T, C]
        self.last_indices: torch.Tensor | None = None # top-k expert ids [B, T, k]
        self.last_counts: torch.Tensor | None = None
        self.last_entropy: float | None = None

    def forward(self, x):
        B, T, C = x.shape
        N = B * T
        xf = x.reshape(N, C)

        logits = self.gate(xf).float()                           # [N, E]
        probs = torch.softmax(logits, dim=-1)                    # [N, E]
        weights, indices = torch.topk(probs, self.cfg.top_k, dim=-1)   # [N, k]
        if self.cfg.expert_renorm:
            weights = weights / weights.sum(dim=-1, keepdim=True)    # renormalize
        self.last_xf = x                                         # [B, T, C]
        self.last_indices = indices.view(B, T, self.cfg.top_k)   # [B, T, k]
        if self.cfg.capture_routing:
            self.last_counts = torch.bincount(
                indices.reshape(-1), minlength=self.n_routed_total).float()
            self.last_entropy = float(
                -(probs * probs.clamp_min(1e-12).log()).sum(-1).mean().item())

        # dispatch: each token goes to its top_k experts, output accumulated.
        # Indices [0, n_big) hit the big-expert pool, [n_big, E) the little pool.
        y = torch.zeros_like(xf)
        tok = (torch.arange(N, device=x.device)
               .unsqueeze(1).expand(N, self.cfg.top_k).reshape(-1))
        flat_idx = indices.reshape(-1)
        flat_w = weights.reshape(-1)
        for e, expert in enumerate(self.big_experts):
            sel = flat_idx == e
            if sel.any():
                tokens = tok[sel]
                contrib = expert(xf[tokens]) * flat_w[sel].unsqueeze(-1)
                y.index_add_(0, tokens, contrib.to(y.dtype))
        for j, expert in enumerate(self.experts):
            sel = flat_idx == (self.n_big + j)
            if sel.any():
                tokens = tok[sel]
                contrib = expert(xf[tokens]) * flat_w[sel].unsqueeze(-1)
                y.index_add_(0, tokens, contrib.to(y.dtype))
        sh = None
        for shared in self.shared_experts:
            out = shared(xf)
            sh = out if sh is None else sh + out
        if sh is not None:
            if self.sh_gate is not None:
                sh = torch.sigmoid(self.sh_gate(xf)) * sh
            y = y + sh

        # Switch-style load-balancing aux loss: E * sum_i f_i * P_i
        mean_prob = probs.mean(dim=0)                            # differentiable
        assign = probs.argmax(dim=-1)
        frac = torch.zeros_like(mean_prob).index_add_(
            0, assign, torch.ones(N, device=x.device, dtype=mean_prob.dtype)
        ) / N
        self.aux_loss = self.n_routed_total * torch.dot(frac, mean_prob)
        # router z-loss (ST-MoE): penalize large router logits for stability
        self.z_loss = (torch.logsumexp(logits, dim=-1) ** 2).mean()

        # StickyMoE routing-consistency losses (temporal locality for SSD
        # expert caching). Soft: ||g_t - g_{t-1}||^2 over adjacent tokens.
        # Hard: windowed anchor - distance from the window's first-token gate
        # distribution, weighted linearly by position inside the window.
        want_soft = self.cfg.sticky_loss_coef > 0
        want_hard = self.cfg.sticky_window > 0 and self.cfg.sticky_anchor_coef > 0
        if want_soft or want_hard:
            g = probs.view(B, T, self.n_routed_total)
            if want_soft:
                if T > 1:
                    diff = g[:, 1:, :] - g[:, :-1, :]
                    self.sticky_loss = diff.pow(2).sum(-1).mean()
                else:
                    self.sticky_loss = torch.zeros((), device=x.device)
            if want_hard:
                w = self.cfg.sticky_window
                tpos = torch.arange(T, device=x.device) % w
                anchor_pos = torch.arange(T, device=x.device) - tpos
                g_anchor = g[:, anchor_pos, :]                   # [B, T, E]
                dist2 = (g - g_anchor).pow(2).sum(-1)            # [B, T]
                self.sticky_anchor_loss = ((tpos.float() / w) * dist2).mean()
        return y.view(B, T, C)


def make_mixer(cfg: MoEConfig, rope: RotaryEmbedding | None,
               kind: str, combine: str | None = None,
               init_weights: bool = True) -> nn.Module:
    if kind == "attention":
        return CausalSelfAttention(cfg, rope)
    if kind == "mamba":
        return MambaMixer(cfg)
    return ParallelMixer(cfg, rope, combine, init_weights=init_weights)


class MoEBlock(nn.Module):
    def __init__(self, cfg: MoEConfig, rope: RotaryEmbedding | None = None,
                 mixer_kind: str = "attention", combine: str | None = None,
                 init_weights: bool = True):
        super().__init__()
        self.mixer_kind = mixer_kind
        self.ln1 = make_norm(cfg, cfg.d_model)
        self.attn = make_mixer(cfg, rope, mixer_kind, combine,
                               init_weights=init_weights)
        self.ln2 = make_norm(cfg, cfg.d_model)
        self.is_dense = cfg.model_family == "dense_attention"
        self.ffn = DenseFeedForward(cfg) if self.is_dense else None
        self.moe = None if self.is_dense else MoEFeedForward(cfg)
        self.use_checkpoint = False

    def _forward(self, x):
        x = x + self.attn(self.ln1(x))
        ffn = self.ffn if self.is_dense else self.moe
        x = x + ffn(self.ln2(x))
        return x

    def forward(self, x):
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)


CHUNK_CE_TOKENS = 2048   # tokens per chunk in the checkpointed cross-entropy


class PrerouterHead(nn.Module):
    """Per-layer next-layer routing-prediction head (Edge0-style).

    Input: concat[MoE input of layer N, layer-N top-k one-hot (token t),
    layer-N top-k one-hot (token t-1)]. Output: router logits for layer N+1.
    Structure: fc1 -> exact (erf) GELU -> fc2, plus a zero-initialised
    linear_init residual so the head starts as a no-op predictor.
    """

    def __init__(self, d_model: int, n_experts_total: int, hidden: int,
                 init_weights: bool = True):
        super().__init__()
        f_in = d_model + 2 * n_experts_total
        self.fc1 = nn.Linear(f_in, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, n_experts_total, bias=False)
        self.linear_init = nn.Linear(f_in, n_experts_total, bias=False)
        if init_weights:
            nn.init.zeros_(self.linear_init.weight)

    def forward(self, hidden, cur_onehot, prev_onehot):
        x = torch.cat([hidden, cur_onehot, prev_onehot], dim=-1)
        return self.fc2(F.gelu(self.fc1(x), approximate="none")) + self.linear_init(x)


class MoEGPT(nn.Module):
    def __init__(self, cfg: MoEConfig, init_weights: bool = True):
        super().__init__()
        self.cfg = normalize_mixer_config(cfg)
        self.mixer_plan = resolve_mixer_plan(self.cfg)
        self.block_plan = (normalize_graph_plan(self.cfg)
                           or [{"mixer": kind} for kind in self.mixer_plan])
        self.wte = nn.Embedding(self.cfg.vocab_size, self.cfg.d_model)
        self.wpe = (nn.Embedding(self.cfg.block_size, self.cfg.d_model)
                    if self.cfg.position_type == "learned" else None)
        self.rope = (RotaryEmbedding(self.cfg)
                     if self.cfg.position_type == "rope" else None)
        self.drop = nn.Dropout(self.cfg.dropout)
        self.blocks = nn.ModuleList(
            MoEBlock(self.cfg, self.rope, spec["mixer"], spec.get("combine"),
                     init_weights=init_weights)
            for spec in self.block_plan)
        self.ln_f = make_norm(self.cfg, self.cfg.d_model)
        self.lm_head = nn.Linear(self.cfg.d_model, self.cfg.vocab_size, bias=False)
        if self.cfg.tie_weights:
            self.lm_head.weight = self.wte.weight
        self.gradient_checkpointing = False
        if init_weights:
            self.apply(self._init_weights)
            # GPT-2 style: scale down residual-out projections for stable deep nets
            for name, p in self.named_parameters():
                if name.endswith(("proj.weight", "w2.weight")):
                    nn.init.normal_(p, mean=0.0,
                                    std=0.02 / math.sqrt(2 * cfg.n_layer))
            for blk in self.blocks:
                if (isinstance(blk.attn, ParallelMixer)
                        and blk.attn.combine == "gate"):
                    nn.init.zeros_(blk.attn.gate.weight)
        # prerouter heads: layer N's head predicts layer N+1's routing
        self.prerouter = nn.ModuleList(
            PrerouterHead(cfg.d_model, cfg.n_experts + cfg.n_big_experts,
                          cfg.prerouter_hidden, init_weights=init_weights)
            for _ in range(cfg.n_layer - 1)
        ) if cfg.prerouter_hidden > 0 and cfg.model_family != "dense_attention" else None
        if init_weights and self.prerouter is not None:
            for head in self.prerouter:   # apply() above re-randomised these
                nn.init.zeros_(head.linear_init.weight)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def set_gradient_checkpointing(self, enabled: bool):
        self.gradient_checkpointing = enabled
        for block in self.blocks:
            block.use_checkpoint = enabled

    def _forward_hidden(self, idx):
        B, T = idx.shape
        x = self.drop(self.wte(idx))
        if self.wpe is not None:
            if T > self.cfg.block_size:
                raise ValueError(f"sequence length {T} exceeds block_size "
                                 f"{self.cfg.block_size}")
            x = x + self.wpe(torch.arange(T, device=idx.device))
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                block.use_checkpoint = True
            x = block(x)
        return self.ln_f(x)

    def _prerouter_loss(self) -> torch.Tensor:
        """Mean CE of each layer's head predicting the next layer's top-k set.

        Head N runs on layer N's MoE input with layer N's top-k one-hots
        (token t and t-1); the target is layer N+1's actual top-k selection
        at token t (next-layer, same-token).
        """
        losses = []
        n_layers = len(self.blocks)
        e_total = self.cfg.n_experts + self.cfg.n_big_experts
        for i in range(n_layers - 1):
            moe_n, moe_next = self.blocks[i].moe, self.blocks[i + 1].moe
            cur_idx = moe_n.last_indices                     # [B, T, k]
            prev_idx = torch.zeros_like(cur_idx)
            prev_idx[:, 1:] = cur_idx[:, :-1]
            cur_1h = F.one_hot(cur_idx, e_total).float().sum(dim=2)
            prev_1h = F.one_hot(prev_idx, e_total).float().sum(dim=2)
            logits = self.prerouter[i](moe_n.last_xf, cur_1h, prev_1h)
            logp = F.log_softmax(logits.float(), dim=-1)
            tgt = moe_next.last_indices                      # [B, T, k]
            losses.append(-logp.gather(-1, tgt).mean())
        return sum(losses) / max(1, len(losses))

    def _ce_chunk_fn(self, h, y):
        return F.cross_entropy(self.lm_head(h), y, reduction="sum")

    def _chunked_ce(self, h, targets) -> torch.Tensor:
        """Cross-entropy over chunked logits, memory-capped via checkpointing.

        The [tokens, vocab] logits buffer is never materialized in full: each
        chunk recomputes lm_head(h_chunk) on the backward pass, so peak
        activation memory stays ~CHUNK_CE_TOKENS * vocab * 4B regardless of
        batch size or context length.
        """
        N = targets.numel()
        hf = h.reshape(N, h.size(-1))
        yf = targets.reshape(-1)
        total = hf.new_zeros(())
        for s in range(0, N, CHUNK_CE_TOKENS):
            hc, yc = hf[s:s + CHUNK_CE_TOKENS], yf[s:s + CHUNK_CE_TOKENS]
            total = total + checkpoint(self._ce_chunk_fn, hc, yc, use_reentrant=False)
        return total / N

    def forward(self, idx, targets=None):
        """Returns (logits_or_ce, aux, z, sticky, sticky_anchor, prerouter).

        With targets: ce_loss + the four raw auxiliary losses (unweighted).
        Without: logits + zero-valued auxiliaries.
        """
        h = self._forward_hidden(idx)
        zero = h.new_zeros(())
        if targets is not None:
            ce_loss = self._chunked_ce(h, targets)

            def ffn_loss(name):
                return sum((getattr(b.moe, name, zero)
                            if b.moe is not None else zero)
                           for b in self.blocks) / self.cfg.n_layer

            aux_loss = ffn_loss("aux_loss")
            z_loss = ffn_loss("z_loss")
            sticky = ffn_loss("sticky_loss")
            sticky_anchor = ffn_loss("sticky_anchor_loss")
            prerouter = (self._prerouter_loss()
                         if self.prerouter is not None else zero)
            return ce_loss, aux_loss, z_loss, sticky, sticky_anchor, prerouter
        logits = self.lm_head(h)
        return logits, zero, zero, zero, zero, zero

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _, _, _, _, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-8)
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = torch.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_tok), dim=1)
        return idx


MUTABLE_STATE_KEYS = ("step", "exp_avg", "exp_avg_sq")


def owns_mutable_state(key, value) -> bool:
    return key in MUTABLE_STATE_KEYS and isinstance(value, torch.Tensor)


def defer_owned_state(optimizer, param, key, value) -> None:
    pending = getattr(optimizer, "_pending_owned_states", None)
    if pending is None:
        pending = {}
        optimizer._pending_owned_states = pending
    pending.setdefault(param, {})[key] = value


def materialize_owned_states(optimizer) -> None:
    pending = getattr(optimizer, "_pending_owned_states", None)
    if not pending:
        return
    for param, states in list(pending.items()):
        state = optimizer.state.get(param)
        if state is None:
            continue
        for key, saved in states.items():
            fresh = torch.zeros_like(saved, device=param.device)
            fresh.copy_(saved)
            state[key] = fresh
        del pending[param]


class AdamWOwnedStates(torch.optim.AdamW):
    def step(self, closure=None):
        materialize_owned_states(self)
        return super().step(closure)


def configure_optimizer(model: nn.Module, lr: float, betas=(0.9, 0.95),
                        weight_decay: float = 0.0,
                        states_dtype: torch.dtype | None = None,
                        optimizer: str = "adam"):
    """Adam variants. states_dtype=torch.bfloat16 stores exp_avg/exp_avg_sq in
    bf16 (12 B/param total); optimizer="adamw8bit" stores them in int8
    blockwise-quantized (10 B/param total). weight_decay is decoupled
    (AdamW-style) and applied to fp32 params before the update."""
    if optimizer == "adamw8bit":
        return AdamInt8States(model.parameters(), lr=lr, betas=betas,
                              weight_decay=weight_decay)
    if states_dtype == torch.bfloat16:
        return AdamBF16States(model.parameters(), lr=lr, betas=betas,
                              weight_decay=weight_decay)
    return AdamWOwnedStates(model.parameters(), lr=lr, betas=betas,
                            weight_decay=weight_decay)


class AdamBF16States(torch.optim.Optimizer):
    """Adam with fp32 params/grads but exp_avg/exp_avg_sq stored in bf16.

    Each step: moments are loaded to fp32, updated, bias-corrected, applied,
    then rounded to bf16 on store (round-to-nearest; per-step error ~0.4%
    relative — comparable to int8 8-bit-Adam, empirically stable).
    bf16 (fp32-wide exponent) avoids the underflow hazard fp16 states would
    have for tiny v (v->0 forces step ~ m/eps blowups).
    """

    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.95),
                 eps: float = 1e-8, weight_decay: float = 0.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps,
                                      weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        materialize_owned_states(self)
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad if wd == 0 else p.grad.add(p, alpha=wd)
                state = self.state[p]
                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(p, dtype=torch.bfloat16)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.bfloat16)
                    state["step"] = 0
                state["step"] += 1
                t = state["step"]
                m32 = state["exp_avg"].float().mul_(beta1).add_(g, alpha=1 - beta1)
                v32 = state["exp_avg_sq"].float().mul_(beta2).addcmul_(g, g, value=1 - beta2)
                state["exp_avg"].copy_(m32)
                state["exp_avg_sq"].copy_(v32)
                denom = (v32 / (1 - beta2 ** t)).sqrt_().add_(eps)
                p.add_(m32 / denom, alpha=-lr / (1 - beta1 ** t))
        return loss


class AdamInt8States(torch.optim.Optimizer):
    """Adam with blockwise-int8-quantized exp_avg/exp_avg_sq (10 B/param total
    with fp32 params+grads: 4+4 params/grads + 2 int8 states).

    States are stored as int8 scales+zeros per 1024-element block along the
    last dim (absmax dynamic-range quantization, bitsandbytes-style). Each
    step dequantizes -> updates in fp32 -> re-quantizes. Quantization error
    (~0.2% relative per step) is what 8-bit optimizers like bitsandbytes
    base theirs on; Adam is robust to moment noise.

    Decoupled (AdamW-style) weight decay applied directly to fp32 params.

    NOTE: state dicts keep a compact ("scales","zeros","packed") triple per
    moment; loading a checkpoint saved with this optimizer requires this
    class (or a converter), not torch.optim.Adam.
    """

    BLOCK = 1024
    STEP_CLAMP = 3.0   # |m/sqrt(v)| ~ +-1 for healthy Adam; bounds quant noise

    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.95),
                 eps: float = 1e-8, weight_decay: float = 0.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps,
                                      weight_decay=weight_decay))

    def _quantize(self, x32: torch.Tensor):
        flat = x32.detach().reshape(-1)
        n = flat.numel()
        bs = self.BLOCK if n % self.BLOCK == 0 else n   # handle small params
        x = flat.reshape(-1, bs)
        scales = x.abs().amax(dim=1).clamp_min(1e-12) / 127.0
        zeros = torch.zeros(scales.numel(), device=x.device, dtype=torch.int8)
        q = torch.round(x / scales.unsqueeze(1))
        return q.to(torch.int8), scales, zeros, bs

    def _dequantize(self, state, like: torch.Tensor) -> torch.Tensor:
        q, scales, _, _ = state
        x = q.float() * scales.unsqueeze(1)
        return x.reshape(like.shape)

    @torch.no_grad()
    def step(self, closure=None):
        materialize_owned_states(self)
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if wd != 0:
                    p.mul_(1.0 - lr * wd)          # decoupled weight decay
                state = self.state[p]
                if "m_q" not in state:
                    m_q, m_s, m_z, _bs = self._quantize(torch.zeros_like(p))
                    v_q, v_s, v_z, _ = self._quantize(torch.zeros_like(p))
                    state["m_q"], state["m_s"], state["m_z"] = m_q, m_s, m_z
                    state["v_q"], state["v_s"], state["v_z"] = v_q, v_s, v_z
                    state["step"] = 0
                state["step"] += 1
                t = state["step"]
                g = p.grad
                m32 = self._dequantize((state["m_q"], state["m_s"], state["m_z"], None), p)
                m32.mul_(beta1).add_(g, alpha=1 - beta1)
                v32 = self._dequantize((state["v_q"], state["v_s"], state["v_z"], None), p)
                v32.mul_(beta2).addcmul_(g, g, value=1 - beta2)
                m_q, m_s, m_z, _ = self._quantize(m32)
                v_q, v_s, v_z, _ = self._quantize(v32)
                state["m_q"], state["m_s"], state["m_z"] = m_q, m_s, m_z
                state["v_q"], state["v_s"], state["v_z"] = v_q, v_s, v_z
                denom = (v32 / (1 - beta2 ** t)).sqrt_().add_(eps)
                # int8 states can round a small v to 0 while m != 0, which
                # would make the step m/eps explode; healthy Adam steps are
                # ~ +-1·lr, so clamp the pre-lr step to a sane range
                delta = (m32 / denom).clamp_(-self.STEP_CLAMP, self.STEP_CLAMP)
                p.add_(delta, alpha=-lr / (1 - beta1 ** t))
        return loss


def _numel(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def effective_mixer_metadata(model: MoEGPT) -> dict:
    plan = list(getattr(model, "mixer_plan", None)
                or ["attention"] * model.cfg.n_layer)
    kinds = set(plan)
    if len(kinds) == 1:
        mixer_type = next(iter(kinds))
    elif "parallel" in kinds:
        mixer_type = "parallel"
    else:
        mixer_type = "hybrid"
    if model.cfg.model_family == "dense_attention":
        model_family = "dense_attention"
    elif kinds == {"attention"}:
        model_family = "moe_attention"
    else:
        model_family = "moe_hybrid_mamba"
    return {
        "effective_mixer_plan": plan,
        "effective_mixer_type": mixer_type,
        "effective_model_family": model_family,
    }


def mixer_param_groups(model: MoEGPT) -> list[dict]:
    block_plan = getattr(model, "block_plan", None) or [
        {"mixer": kind} for kind in model.mixer_plan]
    groups = []
    index = {}
    for spec, block in zip(block_plan, model.blocks):
        kind = spec["mixer"]
        combine = None
        if kind == "parallel":
            combine = (getattr(block.attn, "combine", None)
                       or spec.get("combine")
                       or model.cfg.mamba_parallel_combine)
        key = (kind, combine)
        group = index.get(key)
        if group is None:
            group = {"mixer": kind, "combine": combine,
                     "layers": 0, "params": 0}
            index[key] = group
            groups.append(group)
        group["layers"] += 1
        group["params"] += _numel(block.attn)
    return groups


def summarize(model: MoEGPT) -> str:
    """Human-readable architecture summary with exact parameter counts."""
    cfg = model.cfg
    meta = effective_mixer_metadata(model)
    plan = meta["effective_mixer_plan"]
    groups = mixer_param_groups(model)
    mixer_p = sum(g["params"] for g in groups)
    dense = meta["effective_model_family"] == "dense_attention"
    expert_p = 0 if dense else _numel(Expert(cfg.d_model, cfg.expert_d_ff))
    big_p = (0 if dense else
             (_numel(Expert(cfg.d_model, cfg.big_d_ff))
              if cfg.n_big_experts else 0))
    shared_p = 0 if dense else _numel(Expert(cfg.d_model, cfg.shared_d_ff))
    dense_p = _numel(DenseFeedForward(cfg)) if dense else 0
    attn_layers = plan.count("attention")
    mamba_layers = plan.count("mamba")
    parallel_layers = plan.count("parallel")
    per_ln_p = sum(_numel(ln) for ln in (model.blocks[0].ln1,
                                         model.blocks[0].ln2)) if model.blocks else 0
    ln_p = sum(_numel(ln) for b in model.blocks for ln in (b.ln1, b.ln2))
    router_p = 0 if dense else cfg.d_model * (cfg.n_experts + cfg.n_big_experts)
    prerouter_p = 0
    if cfg.prerouter_hidden > 0 and not dense:
        e_total = cfg.n_experts + cfg.n_big_experts
        f_in = cfg.d_model + 2 * e_total
        prerouter_p = (cfg.n_layer - 1) * (
            f_in * cfg.prerouter_hidden + cfg.prerouter_hidden * e_total
            + f_in * e_total)

    emb_p = _numel(model.wte)
    pos_p = _numel(model.wpe) if model.wpe is not None else 0
    if dense:
        block_p = mixer_p + ln_p + dense_p
    else:
        block_p = (mixer_p + ln_p + router_p + cfg.n_experts * expert_p
                   + cfg.n_big_experts * big_p
                   + cfg.n_shared_experts * shared_p + prerouter_p)
    total_p = sum(p.numel() for p in model.parameters())
    non_emb_p = total_p - emb_p
    head_p = 0 if cfg.tie_weights else cfg.d_model * cfg.vocab_size
    if dense:
        active_p = (emb_p + pos_p + head_p + _numel(model.ln_f)
                    + cfg.n_layer * (per_ln_p + mixer_p / max(1, cfg.n_layer)
                                     + dense_p))
    else:
        active_p = (emb_p + head_p + _numel(model.ln_f) + mixer_p + prerouter_p
                    + cfg.n_layer * (per_ln_p + router_p
                                     + cfg.top_k * expert_p
                                     + cfg.n_shared_experts * shared_p))

    def fmt(n):
        if n >= 1e9:
            return f"{n/1e9:.3f}B"
        if n >= 1e6:
            return f"{n/1e6:.3f}M"
        return f"{n:,}"

    raw_bits = []
    if cfg.model_family != meta["effective_model_family"]:
        raw_bits.append(f"raw family={cfg.model_family}")
    if cfg.mixer_type != meta["effective_mixer_type"]:
        raw_bits.append(f"raw mixer={cfg.mixer_type}")
    plan_code = "".join({"attention": "A", "mamba": "M",
                         "parallel": "P"}.get(kind, kind[0].upper())
                        for kind in plan)
    if cfg.mixer_pattern:
        raw_plan = None
        if cfg.graph_plan is None and cfg.mixer_type == "hybrid":
            raw_plan = parse_mixer_pattern(cfg.mixer_pattern, len(plan))
        raw_plan_code = ("".join({"attention": "A", "mamba": "M",
                                  "parallel": "P"}.get(kind, kind[0].upper())
                                 for kind in raw_plan)
                         if raw_plan else "")
        if raw_plan_code != plan_code:
            raw_bits.append(f"raw pattern={cfg.mixer_pattern}")
    mixer_rows = []
    for group in groups:
        kind = group["mixer"]
        if kind == "attention":
            label = f"  attention (x{group['layers']})"
        elif kind == "mamba":
            label = f"  mamba mixer (x{group['layers']})"
        else:
            label = (f"  parallel mixer {group['combine']} "
                     f"(x{group['layers']})")
        mixer_rows.append(f"  {label:<38}{group['params']:>15,}")

    lines = [
        "=" * 66,
        "MoE/Dense-GPT model summary (v2: SwiGLU + RoPE/YaRN)",
        "=" * 66,
        f"  vocab={cfg.vocab_size}  block={cfg.block_size}  layers={cfg.n_layer}  d_model={cfg.d_model}",
        f"  family={meta['effective_model_family']}  mixer={meta['effective_mixer_type']}"
        + (f" target={cfg.dense_target}" if cfg.dense_target else "")
        + (f" plan={plan_code}" if cfg.graph_plan is not None else "")
        + (f" [{'; '.join(raw_bits)}]" if raw_bits else ""),
        f"  heads={cfg.n_heads} x head_dim={cfg.head_dim} (attn width {cfg.n_heads*cfg.head_dim})"
        + (f" | mamba state={cfg.mamba_d_state} conv={cfg.mamba_d_conv} "
           f"expand={cfg.mamba_expand} dt_rank={cfg.mamba_dt_rank}"
           if meta["effective_mixer_type"] != "attention" else ""),
        (f"  pos: learned embedding block={cfg.block_size}"
         if cfg.position_type == "learned" else
         f"  pos: RoPE base={cfg.rope_base:g} scale={cfg.rope_scale} "
         f"(max_ctx {cfg.rope_max_context}, YaRN betas {cfg.rope_beta_fast}/{cfg.rope_beta_slow}, "
         f"attn_temp {cfg.rope_attn_temp})"),
        (f"  dense FFN: d_ff={dense_ff_width(cfg)} "
         f"({'GELU up/down' if cfg.dense_target == 'gpt2' else 'SwiGLU gate/up/down'})"
         if dense else
         f"  experts: {cfg.n_experts} routed (top_k={cfg.top_k}, SwiGLU d_ff={cfg.expert_d_ff})"
         + (f" + {cfg.n_big_experts} big (SwiGLU d_ff={cfg.big_d_ff})" if cfg.n_big_experts else "")
         + f" + {cfg.n_shared_experts} shared (SwiGLU d_ff={cfg.shared_d_ff})"),
        f"  norms: {'RMSNorm (eps 1e-6)' if cfg.rms_norm else 'LayerNorm'}"
        + (f" | sticky λ={cfg.sticky_loss_coef} W={cfg.sticky_window} α={cfg.sticky_anchor_coef}"
           if cfg.sticky_loss_coef or cfg.sticky_anchor_coef else "")
        + (f" | prerouter hidden={cfg.prerouter_hidden}" if cfg.prerouter_hidden else ""),
        "-" * 66,
        f"  {'module':<38}{'params':>15}",
        f"  {'tok_emb (tied head)' if cfg.tie_weights else 'tok_emb':<38}{_numel(model.wte):>15,}"
        + (f"\n  {'pos embedding':<38}{pos_p:>15,}" if pos_p else ""),
        "\n".join(mixer_rows) if mixer_rows else
        f"  {'  attention (x' + str(attn_layers) + ')':<38}{0:>15,}",
        f"  {'  layer norms (x2)':<38}{ln_p:>15,}",
        (f"  {'  dense FFN (x' + str(cfg.n_layer) + ')':<38}{dense_p*cfg.n_layer:>15,}"
         if dense else
         f"  {'  router':<38}{router_p:>15,}"
         + f"\n  {'  routed experts x' + str(cfg.n_experts):<38}{cfg.n_experts*expert_p:>15,}"
         + f"\n  {'  shared expert x' + str(cfg.n_shared_experts):<38}{cfg.n_shared_experts*shared_p:>15,}"
         + (f"\n  {'  big experts x' + str(cfg.n_big_experts):<38}{cfg.n_big_experts*big_p:>15,}" if cfg.n_big_experts else "")
         + (f"\n  {'  prerouter heads':<38}{prerouter_p:>15,}" if cfg.prerouter_hidden else "")),
        f"  {'block total (x' + str(cfg.n_layer) + ')':<38}{block_p:>15,}",
        f"  {'final ln + head':<38}{_numel(model.ln_f)+head_p:>15,}",
        "-" * 66,
        f"  total params      : {total_p:,}  ({fmt(total_p)})",
        f"  non-embedding     : {non_emb_p:,}  ({fmt(non_emb_p)})",
        f"  active per token  : {active_p:,}  ({fmt(active_p)}, "
        f"{100*active_p/total_p:.1f}% of total)",
        f"  fp32 memory       : params {total_p*4/2**30:.2f} GiB | "
        f"+grads {total_p*8/2**30:.2f} GiB | +Adam states {total_p*16/2**30:.2f} GiB",
        f"  +Adam bf16 states : {total_p*12/2**30:.2f} GiB | "
        f"bf16 p+g+states: {total_p*6/2**30:.2f} GiB",
        f"  +Adam int8 states : {total_p*10/2**30:.2f} GiB (fp32 p+g)",
        "=" * 66,
    ]
    return "\n".join(lines)


def config_dict(cfg: MoEConfig) -> dict:
    return asdict(cfg)
