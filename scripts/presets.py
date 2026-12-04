"""Shared training presets and per-preset model summaries.

Used by scripts/train.py (run presets) and scripts/dashboard.py (settings
panel / model info). Summaries are computed on the meta device (no RAM).

Repo-owned preset templates live in presets/templates/ and user presets live
one-per-file in presets/user/ (gitignored). Both use the same plain config-dict
format as the built-ins below; the filename stem is the preset name. All
capacity knobs are explicit per preset so A/B variants are one-line changes;
anything omitted falls back to MoEConfig defaults (vocab 50257, block 256,
d_model 1024, head_dim 64, aux_loss_coef 0.01, z_loss_coef 1e-3, tie_weights,
LayerNorm, no sticky/prerouter).
"""

import json
import os
import re
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "models"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from graph_plan import MAX_N_LAYER  # noqa: E402
from moe_gpt import (DENSE_TARGETS, POSITION_TYPES, DenseFeedForward,  # noqa: E402
                        Expert, MAMBA_COMBINES, MAMBA_NORMS, MIXER_TYPES,
                        MODEL_FAMILIES, MoEConfig, MoEGPT, config_dict,
                        dense_ff_width, effective_mixer_metadata,
                        mixer_param_groups, resolve_mixer_plan)



from torch import nn  # noqa: E402

SUMMARY_INIT_LOCK = threading.Lock()
SUMMARY_INIT_NAMES = ("normal_", "kaiming_uniform_", "kaiming_normal_",
                      "uniform_", "zeros_", "ones_", "constant_")


def _no_init(tensor, *args, **kwargs):
    return tensor


@contextmanager
def _skip_summary_init():
    with SUMMARY_INIT_LOCK:
        originals = {name: getattr(torch.nn.init, name)
                     for name in SUMMARY_INIT_NAMES}
        for name in SUMMARY_INIT_NAMES:
            setattr(torch.nn.init, name, _no_init)
        try:
            yield
        finally:
            for name, func in originals.items():
                setattr(torch.nn.init, name, func)


# v3: SSD-native family (rms_norm + sticky routing-locality loss). Uniform
# expert pools only - GGUF export (qwen2moe arch) cannot represent mixed
# expert sizes; n_big_experts stays available as an experimental knob.
PRESETS = {
    # 1.324B total / ~267M active. Needs ~12.3 GiB with int8 Adam states:
    # batch 1 only on 15 GiB (batch 2 OOMs); spec32 is the practical trainer.
    "spec": dict(n_layer=24, n_heads=12, n_experts=60, top_k=4,
                 expert_d_ff=256, n_shared_experts=1, shared_d_ff=853),
    # 795M total / ~266M active. ~7.4 GiB int8 states; trains at batch 4
    # (~30 tok/s) on this CPU.
    "spec32": dict(n_layer=24, n_heads=12, n_experts=32, top_k=4,
                   expert_d_ff=256, n_shared_experts=1, shared_d_ff=853),
    # 1.313B total / ~180M active. Wide-shallow bet: 8 layers, 128 experts,
    # top_k 8 (6.25% of experts/token), d_ff 384, 2 shared experts at routed
    # size (DeepSeek-style). ~12.2 GiB int8 -> batch 1 only (~11 tok/s);
    # batch 2 OOMs.
    "spec8": dict(n_layer=8, n_heads=16, n_experts=128, top_k=8,
                  expert_d_ff=384, n_shared_experts=2, shared_d_ff=384),
    # 264M total / ~87M active. Identical design, fewer layers; quick tests.
    "demo": dict(n_layer=4, block_size=128, n_heads=12, n_experts=60, top_k=4,
                 expert_d_ff=256, n_shared_experts=1, shared_d_ff=853),
    # --- SSD-native family -------------------------------------------------
    # Small resident base, wide uniform expert pool, RMSNorm + qwen2moe
    # inference semantics (single gated shared expert, no attn-out bias, no
    # top-k renormalization) so a trained checkpoint exports to GGUF 1:1.
    # StickyMoE soft consistency loss at the paper's sweet spot.
    # ~0.71B total (GPT-2 vocab) / ~142M active; resident non-expert base
    # (attn+norms+router+shared) ~57M; streams 128 experts d_ff 192.
    # Batch 2-4 on this 15 GiB CPU (spec8-class step cost, smaller experts).
    "ssd": dict(n_layer=8, n_heads=16, n_experts=128, top_k=8,
                expert_d_ff=192, n_shared_experts=1, shared_d_ff=768,
                rms_norm=True, shared_expert_gate=True, attn_out_bias=False,
                expert_renorm=False, sticky_loss_coef=0.05),
    # Aspirational SSD-native scale: ~1.95B total / ~214M active, batch 1
    # only on this machine. Train elsewhere or accept ~3 tok/s.
    "ssd-big": dict(n_layer=12, n_heads=16, n_experts=192, top_k=8,
                    expert_d_ff=256, n_shared_experts=1, shared_d_ff=1024,
                    rms_norm=True, shared_expert_gate=True, attn_out_bias=False,
                    expert_renorm=False, sticky_loss_coef=0.05),
    # --- Experimental mixer-lab family (checkpoint-only) ------------------
    # No GGUF/HF exporter support: these train/serialize/reload in PyTorch
    # only. Small widths keep CPU smoke tests practical.
    "mamba-demo": dict(n_layer=8, block_size=128, d_model=256, n_heads=4,
                       n_experts=32, top_k=4, expert_d_ff=128,
                       n_shared_experts=1, shared_d_ff=256,
                       mixer_type="mamba", mixer_pattern="",
                       mamba_d_state=16, mamba_d_conv=4, mamba_expand=2,
                       mamba_dt_rank=0, mamba_norm="rmsnorm",
                       mamba_parallel_combine="add"),
    "hybrid-demo": dict(n_layer=8, block_size=128, d_model=256, n_heads=4,
                        n_experts=32, top_k=4, expert_d_ff=128,
                        n_shared_experts=1, shared_d_ff=256,
                        mixer_type="hybrid", mixer_pattern="AMAMAMAM",
                        mamba_d_state=16, mamba_d_conv=4, mamba_expand=2,
                        mamba_dt_rank=0, mamba_norm="rmsnorm",
                        mamba_parallel_combine="add"),
    "parallel-demo": dict(n_layer=8, block_size=128, d_model=256, n_heads=4,
                          n_experts=32, top_k=4, expert_d_ff=128,
                          n_shared_experts=1, shared_d_ff=256,
                          mixer_type="parallel", mixer_pattern="",
                          mamba_d_state=16, mamba_d_conv=4, mamba_expand=2,
                           mamba_dt_rank=0, mamba_norm="rmsnorm",
                           mamba_parallel_combine="gate"),
    "dense-qwen2-demo": dict(n_layer=4, block_size=128, d_model=256,
                             n_heads=4, n_experts=8, top_k=1,
                             model_family="dense_attention",
                             dense_target="qwen2", dense_d_ff=512,
                             position_type="rope", rms_norm=True,
                             attn_out_bias=False),
    "dense-gpt2-demo": dict(n_layer=4, block_size=128, d_model=256,
                            n_heads=4, n_experts=8, top_k=1,
                            model_family="dense_attention",
                            dense_target="gpt2", dense_d_ff=1024,
                            position_type="learned", rms_norm=False,
                            attn_out_bias=True),
}


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRESET_TEMPLATES_DIR = PROJECT_ROOT / "presets" / "templates"
USER_PRESETS_DIR = PROJECT_ROOT / "presets" / "user"
LEGACY_USER_PRESETS_PATH = Path(__file__).resolve().parent / "user_presets.json"
_PRESET_NAME_RE = re.compile(r"[a-z][a-z0-9_-]{0,31}")


def _read_preset_file(path: Path) -> dict:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a preset object")
    return dict(data)


def _load_preset_dir(path: Path) -> dict:
    presets = {}
    try:
        files = sorted(path.glob("*.json"))
    except OSError:
        return presets
    for file in files:
        name = file.stem
        if not _PRESET_NAME_RE.fullmatch(name):
            continue
        try:
            presets[name] = _read_preset_file(file)
        except (OSError, ValueError, TypeError):
            continue
    return presets


def _write_user_preset(name: str, preset: dict) -> None:
    USER_PRESETS_DIR.mkdir(parents=True, exist_ok=True)
    path = USER_PRESETS_DIR / f"{name}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(preset, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


PRESET_TEMPLATES = _load_preset_dir(PRESET_TEMPLATES_DIR)
PRESETS.update({k: dict(v) for k, v in PRESET_TEMPLATES.items()
                if k not in PRESETS})
_RESERVED_PRESET_NAMES = frozenset(PRESETS)


def _migrate_legacy_user_presets() -> None:
    """One-time import of the old scripts/user_presets.json format."""
    try:
        data = json.loads(LEGACY_USER_PRESETS_PATH.read_text())
    except (OSError, ValueError):
        return
    if not isinstance(data, dict):
        return
    for name, preset in data.items():
        if (not isinstance(name, str)
                or not _PRESET_NAME_RE.fullmatch(name)
                or name in _RESERVED_PRESET_NAMES
                or not isinstance(preset, dict)):
            continue
        if not (USER_PRESETS_DIR / f"{name}.json").exists():
            _write_user_preset(name, preset)


def _load_user_presets() -> dict:
    _migrate_legacy_user_presets()
    return {k: dict(v) for k, v in _load_preset_dir(USER_PRESETS_DIR).items()
            if k not in _RESERVED_PRESET_NAMES}


def _check_user_preset_name(name: str) -> None:
    if not _PRESET_NAME_RE.fullmatch(name):
        raise ValueError("preset name: lowercase letters, digits, '-', '_' "
                         "(max 32 chars, must start with a letter)")


def save_user_preset(name: str, preset: dict) -> None:
    """Persist a new named preset to presets/user/<name>.json."""
    _check_user_preset_name(name)
    if name in _RESERVED_PRESET_NAMES:
        if name in PRESET_TEMPLATES:
            raise ValueError(f"'{name}' is a template preset")
        raise ValueError(f"'{name}' is a built-in preset")
    if (USER_PRESETS_DIR / f"{name}.json").exists():
        raise ValueError(f"'{name}' already exists")
    _write_user_preset(name, preset)
    PRESETS[name] = dict(preset)


def update_user_preset(name: str, preset: dict) -> None:
    """Overwrite an existing user preset file from the dashboard."""
    _check_user_preset_name(name)
    if (name in _RESERVED_PRESET_NAMES
            or not (USER_PRESETS_DIR / f"{name}.json").exists()):
        raise ValueError(f"'{name}' is not a user preset")
    _write_user_preset(name, preset)
    PRESETS[name] = dict(preset)


def delete_user_preset(name: str) -> None:
    _check_user_preset_name(name)
    path = USER_PRESETS_DIR / f"{name}.json"
    if name in _RESERVED_PRESET_NAMES or not path.exists():
        raise ValueError(f"'{name}' is not a user preset")
    path.unlink()
    PRESETS.pop(name, None)


PRESETS.update(_load_user_presets())


# Architecture knobs a user may override from the CLI/dashboard.
#   ARCH_KEYS      ints, must be >= 1
#   ARCH_ZERO_OK   ints, may be 0 (disables the feature)
#   ARCH_FLOATS    float loss weights, >= 0
#   ARCH_BOOLS     booleans (dashboard sends 0/1)
#   ARCH_ENUMS     closed string sets
#   ARCH_STRINGS   free-form strings (layer pattern)
ARCH_KEYS = ("d_model", "n_layer", "n_heads", "head_dim", "n_experts",
             "top_k", "expert_d_ff", "n_shared_experts", "shared_d_ff",
             "vocab_size", "mamba_d_state", "mamba_d_conv", "mamba_expand")
ARCH_ZERO_OK = ("n_big_experts", "big_d_ff", "sticky_window", "prerouter_hidden",
                "mamba_dt_rank", "dense_d_ff")
ARCH_FLOATS = ("sticky_loss_coef", "sticky_anchor_coef", "prerouter_loss_coef")
ARCH_BOOLS = ("rms_norm", "shared_expert_gate", "attn_out_bias",
              "expert_renorm")
ARCH_ENUMS = {
    "model_family": tuple(MODEL_FAMILIES),
    "mixer_type": tuple(MIXER_TYPES),
    "mamba_norm": tuple(MAMBA_NORMS),
    "mamba_parallel_combine": tuple(MAMBA_COMBINES),
    "dense_target": DENSE_TARGETS,
    "position_type": POSITION_TYPES,
}
ARCH_STRINGS = ("mixer_pattern",)


def validate_arch(overrides: dict) -> dict:
    """Sanitize user-supplied architecture overrides -> {key: value}."""
    out = {}
    for k, v in overrides.items():
        if k in ARCH_KEYS:
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"{k} must be an integer")
            if v < 1:
                raise ValueError(f"{k} must be >= 1")
            if k == "n_layer" and v > MAX_N_LAYER:
                raise ValueError(f"n_layer must be <= {MAX_N_LAYER}")
        elif k in ARCH_ZERO_OK:
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"{k} must be an integer")
            if v < 0:
                raise ValueError(f"{k} must be >= 0")
        elif k in ARCH_FLOATS:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"{k} must be a number")
            if v < 0:
                raise ValueError(f"{k} must be >= 0")
            v = float(v)
        elif k in ARCH_BOOLS:
            v = bool(v) if not isinstance(v, str) else v.lower() in ("1", "true", "on", "yes")
        elif k in ARCH_ENUMS:
            if not isinstance(v, str) or v not in ARCH_ENUMS[k]:
                raise ValueError(f"{k} must be one of {', '.join(ARCH_ENUMS[k])}")
        elif k in ARCH_STRINGS:
            if not isinstance(v, str):
                raise ValueError(f"{k} must be a string")
        else:
            raise ValueError(f"unknown architecture knob: {k}")
        out[k] = v
    return out


def build_config(preset: str, block_size: int | None = None,
                 overrides: dict | None = None) -> MoEConfig:
    kwargs = dict(PRESETS[preset])
    if block_size is not None:
        kwargs["block_size"] = block_size
    if overrides:
        kwargs.update(validate_arch(overrides))
    total_experts = kwargs.get("n_experts", 60) + kwargs.get("n_big_experts", 0)
    if kwargs["top_k"] > total_experts:
        raise ValueError(
            f"top_k {kwargs['top_k']} > {total_experts} routed experts")
    if kwargs.get("n_big_experts", 0) > 0 and not kwargs.get("big_d_ff", 0):
        raise ValueError("n_big_experts requires big_d_ff")
    cfg = MoEConfig(**kwargs)
    resolve_mixer_plan(cfg)
    return cfg


def activation_estimate(cfg: MoEConfig, plan=None, batch_size: int = 1,
                        block_size: int | None = None) -> dict:
    plan = list(plan if plan is not None else resolve_mixer_plan(cfg))
    block = max(1, int(block_size or cfg.block_size))
    batch = max(1, int(batch_size))
    baseline = batch * block * 4.0 / 1024**3
    state = 0.0
    factor = 1.0
    if cfg.graph_plan is not None:
        mamba_layers = plan.count("mamba") + plan.count("parallel")
        parallel_layers = plan.count("parallel")
        d_inner = cfg.d_model * cfg.mamba_expand
        state = batch * mamba_layers * d_inner * cfg.mamba_d_state * 8 / 2**30
        factor += 0.5 * parallel_layers / max(1, len(plan))
    return {
        "activation_baseline_gib": baseline,
        "activation_baseline_per_token_gib": 4.0 / 1024**3,
        "activation_state_gib_per_batch": state,
        "activation_parallel_factor": factor,
        "activation_estimate_gib": baseline * factor + state,
    }


def summarize_config(cfg: MoEConfig, preset: str | None = None) -> dict:
    """Structured parameter/memory stats for a config (meta device, no RAM)."""
    resolve_mixer_plan(cfg)
    with _skip_summary_init(), torch.device("meta"):
        model = MoEGPT(cfg, init_weights=False)
        meta = effective_mixer_metadata(model)
        plan = meta["effective_mixer_plan"]
        groups = mixer_param_groups(model)
        total = sum(p.numel() for p in model.parameters())
        dense = cfg.model_family == "dense_attention"
        dense_p = (sum(p.numel() for p in DenseFeedForward(cfg).parameters())
                   if dense else 0)
        expert_p = (0 if dense else
                    sum(p.numel() for p in Expert(cfg.d_model, cfg.expert_d_ff).parameters()))
        big_p = (0 if dense else
                 (sum(p.numel() for p in Expert(cfg.d_model, cfg.big_d_ff).parameters())
                  if cfg.n_big_experts else 0))
        mixer_p = sum(g["params"] for g in groups)
        attn_layers = plan.count("attention")
        mamba_layers = plan.count("mamba")
        parallel_layers = plan.count("parallel")
        attn_p = sum(g["params"] for g in groups if g["mixer"] == "attention")
        mamba_p = sum(g["params"] for g in groups if g["mixer"] == "mamba")
        parallel_p = sum(g["params"] for g in groups if g["mixer"] == "parallel")

        ln_p = sum(sum(q.numel() for q in ln.parameters())
                   for b in model.blocks for ln in (b.ln1, b.ln2))
        per_ln_p = ln_p // cfg.n_layer if cfg.n_layer else 0
        ln_f_p = sum(p.numel() for p in model.ln_f.parameters())
        router_p = 0 if dense else cfg.d_model * (cfg.n_experts + cfg.n_big_experts)
        shared_p = (0 if dense else cfg.n_shared_experts * sum(
            p.numel() for p in Expert(cfg.d_model, cfg.shared_d_ff).parameters()))
        prerouter_p = sum(p.numel() for p in model.prerouter.parameters()) \
            if model.prerouter is not None else 0
        emb_p = model.wte.weight.numel()
        pos_p = sum(p.numel() for p in model.wpe.parameters()) \
            if model.wpe is not None else 0
        head_p = 0 if cfg.tie_weights else cfg.d_model * cfg.vocab_size
        if dense:
            block_p = mixer_p + ln_p + dense_p
            active = (emb_p + pos_p + head_p + ln_f_p + mixer_p
                      + cfg.n_layer * (per_ln_p + dense_p) + 2048)
            resident = total
            streamable = 0
        else:
            block_p = mixer_p + ln_p + router_p + cfg.n_experts * expert_p \
                + cfg.n_big_experts * big_p + shared_p + prerouter_p
            active = (emb_p + head_p + ln_f_p + prerouter_p + mixer_p + cfg.n_layer * (
                per_ln_p + router_p + cfg.top_k * expert_p + shared_p) + 2048)
            resident = (emb_p + head_p + mixer_p + cfg.n_layer * (
                per_ln_p + router_p + shared_p + cfg.n_big_experts * big_p))
            streamable = cfg.n_layer * cfg.n_experts * expert_p
        return {
            "preset": preset,
            "layers": cfg.n_layer,
            "n_layer": cfg.n_layer,
            "d_model": cfg.d_model,
            "heads": cfg.n_heads,
            "n_heads": cfg.n_heads,
            "head_dim": cfg.head_dim,
            "n_experts": cfg.n_experts,
            "top_k": cfg.top_k,
            "expert_d_ff": cfg.expert_d_ff,
            "n_big_experts": cfg.n_big_experts,
            "big_d_ff": cfg.big_d_ff,
            "n_shared_experts": cfg.n_shared_experts,
            "shared_d_ff": cfg.shared_d_ff,
            "rms_norm": cfg.rms_norm,
            "sticky_loss_coef": cfg.sticky_loss_coef,
            "sticky_window": cfg.sticky_window,
            "sticky_anchor_coef": cfg.sticky_anchor_coef,
            "prerouter_hidden": cfg.prerouter_hidden,
            "prerouter_loss_coef": cfg.prerouter_loss_coef,
            "model_family": cfg.model_family,
            "dense_target": cfg.dense_target,
            "dense_d_ff": dense_ff_width(cfg) if dense else 0,
            "position_type": cfg.position_type,
            "mixer_type": cfg.mixer_type,
            "mixer_pattern": cfg.mixer_pattern,
            "mamba_d_state": cfg.mamba_d_state,
            "mamba_d_conv": cfg.mamba_d_conv,
            "mamba_expand": cfg.mamba_expand,
            "mamba_dt_rank": cfg.mamba_dt_rank,
            "mamba_norm": cfg.mamba_norm,
            "mamba_parallel_combine": cfg.mamba_parallel_combine,
            "attention_layers": attn_layers,
            "mamba_layers": mamba_layers,
            "parallel_layers": parallel_layers,
            "mixer_params": mixer_p,
            "dense_params": dense_p * cfg.n_layer,
            "attention_params": attn_p,
            "mamba_params": mamba_p,
            "parallel_params": parallel_p,
            "graph_schema_version": cfg.graph_schema_version,
            "graph_plan": cfg.graph_plan,
            "effective_mixer_plan": list(plan),
            "effective_mixer_type": meta["effective_mixer_type"],
            "effective_model_family": meta["effective_model_family"],
            "mixer_breakdown": [dict(g) for g in groups],
            **activation_estimate(cfg, plan),
            "vocab": cfg.vocab_size,
            "vocab_size": cfg.vocab_size,
            "block_size": cfg.block_size,
            "rope_base": cfg.rope_base,
            "rope_scale": cfg.rope_scale,
            "rope_max_context": cfg.rope_max_context,
            "z_loss_coef": cfg.z_loss_coef,
            "total_params": total,
            "non_embedding": total - emb_p,
            "active_per_token": active,
            "block_params": block_p,
            "resident_params": resident,
            "streamable_params": streamable,
            "prerouter_params": prerouter_p,
            "mem_fp32_adam": total * 16 / 2**30,
            "mem_fp32_adam_bf16_states": total * 12 / 2**30,
            "mem_fp32_adam_int8_states": total * 10 / 2**30,
            "config": config_dict(cfg),
        }


def summarize_preset(preset: str) -> dict:
    """Structured parameter/memory stats for a preset (meta device, no RAM)."""
    return summarize_config(build_config(preset), preset)
