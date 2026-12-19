"""Architecture contract shared by the qwen2moe GGUF and HF exporters.

Both targets express the same Qwen2-MoE layout: RMSNorm, a sigmoid shared
expert gate, no attention out-projection bias, no top-k weight renorm, one
shared expert, uniform expert sizes, rope positions at scale 1.0, and
head_dim * n_heads == d_model. Keeping the checks here means the GGUF and
HF paths cannot drift apart.
"""

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))



def check_exportable(cfg) -> list[str]:
    """Return every architecture violation that would break the qwen2moe
    contract, phrased as 'what to change'."""
    bad = []
    try:
        from graph_plan import graph_plan_blockers
        bad.extend(graph_plan_blockers(cfg))
    except Exception:
        pass
    family = getattr(cfg, "model_family", "moe_attention")
    mixer = getattr(cfg, "mixer_type", "attention")
    pattern = getattr(cfg, "mixer_pattern", "")
    if family != "moe_attention":
        bad.append(
            f"model_family={family!r} has no qwen2moe layout: only "
            "moe_attention is exportable"
        )
    if mixer != "attention":
        bad.append(
            f"mixer_type={mixer!r} has no qwen2moe/GGUF tensor layout: "
            "Mamba/hybrid/parallel checkpoints are PyTorch-only"
        )
    if pattern:
        bad.append(
            f"mixer_pattern={pattern!r} is checkpoint-only; clear it "
            "for attention-only export"
        )
    if getattr(cfg, "position_type", "rope") != "rope":
        bad.append(
            "qwen2moe requires position_type='rope': learned "
            "positions have no qwen2moe tensor layout"
        )
    if not cfg.rms_norm:
        bad.append(
            "LayerNorm is not representable: train with rms_norm=True (--rms-norm 1)"
        )
    if not cfg.shared_expert_gate:
        bad.append(
            "missing shared-expert gate: train with "
            "shared_expert_gate=True (--shared-expert-gate 1)"
        )
    if cfg.attn_out_bias:
        bad.append(
            "attention out-proj bias has no qwen2moe tensor: train "
            "with attn_out_bias=False (--attn-out-bias 0)"
        )
    if cfg.expert_renorm:
        bad.append(
            "top-k weight renorm is not in llama.cpp qwen2moe: train "
            "with expert_renorm=False (--expert-renorm 0)"
        )
    if cfg.n_big_experts:
        bad.append("mixed expert sizes are not representable: n_big_experts must be 0")
    if cfg.n_shared_experts != 1:
        bad.append(
            f"qwen2moe has exactly 1 shared expert, model has {cfg.n_shared_experts}"
        )
    if cfg.head_dim * cfg.n_heads != cfg.d_model:
        bad.append(
            f"head_dim*n_heads ({cfg.head_dim}*{cfg.n_heads}) must "
            f"equal d_model ({cfg.d_model})"
        )
    if cfg.rope_scale != 1.0:
        bad.append(
            f"rope_scale={cfg.rope_scale:g} is not exported yet (train at scale 1.0)"
        )
    if cfg.rope_attn_temp != 1.0:
        bad.append(
            f"rope_attn_temp={cfg.rope_attn_temp:g} has no qwen2moe "
            f"equivalent (train at 1.0)"
        )
    return bad
