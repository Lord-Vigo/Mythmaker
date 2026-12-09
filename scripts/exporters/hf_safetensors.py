import json
import shutil
import sys
from pathlib import Path

import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
MODEL_DIR = SCRIPTS_DIR.parent / "models"
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from graph_plan import graph_plan_blockers  # noqa: E402
from moe_gpt import dense_ff_width  # noqa: E402
from tokenizer_utils import describe_tokenizer_json  # noqa: E402

from .qwen2moe_compat import check_exportable as check_qwen2moe  # noqa: E402

TOKENIZER_CLASSES = {"qwen2": "Qwen2TokenizerFast",
                     "qwen2-restricted": "Qwen2TokenizerFast",
                     "gpt2": "GPT2TokenizerFast"}
HF_REPOS = {"qwen2": "Qwen/Qwen2.5-0.5B", "gpt2": "gpt2"}


def check_exportable(cfg) -> list[str]:
    family = getattr(cfg, "model_family", "moe_attention")
    if family == "moe_attention":
        return check_qwen2moe(cfg)
    bad = graph_plan_blockers(cfg)
    target = getattr(cfg, "dense_target", "")
    mixer = getattr(cfg, "mixer_type", "attention")
    pattern = getattr(cfg, "mixer_pattern", "")
    position = getattr(cfg, "position_type", "rope")
    if family != "dense_attention":
        bad.append(f"model_family={family!r} has no HF safetensors layout")
    if target not in ("qwen2", "gpt2"):
        bad.append(f"dense_target={target!r} must be qwen2 or gpt2")
    if mixer != "attention":
        bad.append(f"mixer_type={mixer!r} has no HF safetensors layout")
    if pattern:
        bad.append(f"mixer_pattern={pattern!r} is checkpoint-only; clear it for export")
    if cfg.head_dim * cfg.n_heads != cfg.d_model:
        bad.append(f"head_dim*n_heads ({cfg.head_dim}*{cfg.n_heads}) must "
                   f"equal d_model ({cfg.d_model})")
    if dense_ff_width(cfg) < 1:
        bad.append("dense_d_ff must be >= 1")
    if target == "qwen2":
        if position != "rope":
            bad.append("dense_target='qwen2' requires position_type='rope'")
        if not cfg.rms_norm:
            bad.append("dense qwen2 requires rms_norm=True (--rms-norm 1)")
        if cfg.attn_out_bias:
            bad.append("dense qwen2 requires attn_out_bias=False (--attn-out-bias 0)")
        if cfg.rope_scale != 1.0:
            bad.append(f"rope_scale={cfg.rope_scale:g} has no HF config equivalent")
        if cfg.rope_attn_temp != 1.0:
            bad.append(f"rope_attn_temp={cfg.rope_attn_temp:g} has no HF equivalent")
    elif target == "gpt2":
        if position != "learned":
            bad.append("dense_target='gpt2' requires position_type='learned'")
        if cfg.rms_norm:
            bad.append("dense GPT-2 requires rms_norm=False (--rms-norm 0)")
        if not cfg.attn_out_bias:
            bad.append("dense GPT-2 requires attn_out_bias=True (--attn-out-bias 1)")
        if cfg.block_size < 1:
            bad.append("block_size must be >= 1")
    return bad


def hf_config(cfg, eot_id=None):
    name = target_name(cfg)
    if name == "gpt2":
        from transformers import GPT2Config
        return GPT2Config(
            vocab_size=cfg.vocab_size, n_positions=cfg.block_size,
            n_embd=cfg.d_model, n_layer=cfg.n_layer, n_head=cfg.n_heads,
            n_inner=dense_ff_width(cfg), bos_token_id=eot_id,
            eos_token_id=eot_id, tie_word_embeddings=True,
            resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    if name == "qwen2":
        from transformers import Qwen2Config
        return Qwen2Config(
            vocab_size=cfg.vocab_size, hidden_size=cfg.d_model,
            num_hidden_layers=cfg.n_layer, num_attention_heads=cfg.n_heads,
            num_key_value_heads=cfg.n_heads,
            intermediate_size=dense_ff_width(cfg),
            max_position_embeddings=cfg.block_size, rope_theta=cfg.rope_base,
            rms_norm_eps=1e-6, bos_token_id=None, eos_token_id=eot_id,
            tie_word_embeddings=True, use_cache=True)
    if name == "qwen2moe":
        from transformers import Qwen2MoeConfig
        return Qwen2MoeConfig(
            vocab_size=cfg.vocab_size, hidden_size=cfg.d_model,
            intermediate_size=cfg.shared_d_ff,
            num_hidden_layers=cfg.n_layer, num_attention_heads=cfg.n_heads,
            num_key_value_heads=cfg.n_heads, hidden_act="silu",
            max_position_embeddings=cfg.block_size, rope_theta=cfg.rope_base,
            rms_norm_eps=1e-6, bos_token_id=None, eos_token_id=eot_id,
            tie_word_embeddings=True, use_cache=True,
            decoder_sparse_step=1, moe_intermediate_size=cfg.expert_d_ff,
            shared_expert_intermediate_size=cfg.shared_d_ff,
            num_experts_per_tok=cfg.top_k, num_experts=cfg.n_experts,
            norm_topk_prob=False, output_router_logits=False,
            router_aux_loss_coef=0.0, mlp_only_layers=[], qkv_bias=True)
    raise ValueError(f"unsupported HF target: {name!r}")


def target_name(cfg) -> str:
    if getattr(cfg, "model_family", "") == "moe_attention":
        return "qwen2moe"
    return cfg.dense_target


def _moe_expert_layout() -> str:
    """Which expert tensor names the installed Transformers expects."""
    global _MOE_EXPERT_LAYOUT
    if _MOE_EXPERT_LAYOUT is None:
        from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM
        probe = Qwen2MoeConfig(
            vocab_size=8, hidden_size=8, intermediate_size=8,
            num_hidden_layers=1, num_attention_heads=1,
            num_key_value_heads=1, moe_intermediate_size=4,
            shared_expert_intermediate_size=4, num_experts=2,
            num_experts_per_tok=1, max_position_embeddings=4)
        keys = Qwen2MoeForCausalLM(probe).state_dict().keys()
        if any(k.endswith("mlp.experts.gate_up_proj") for k in keys):
            _MOE_EXPERT_LAYOUT = "fused"
        elif any(k.endswith("mlp.experts.0.gate_proj.weight") for k in keys):
            _MOE_EXPERT_LAYOUT = "per_expert"
        else:
            raise RuntimeError("unrecognized Qwen2Moe expert tensor layout")
    return _MOE_EXPERT_LAYOUT


_MOE_EXPERT_LAYOUT: str | None = None


def _qwen2moe_state_dict(model, cfg) -> dict[str, torch.Tensor]:
    layout = _moe_expert_layout()
    sd = {
        "model.embed_tokens.weight": model.wte.weight,
        "model.norm.weight": model.ln_f.weight,
    }
    for i, blk in enumerate(model.blocks):
        p = f"model.layers.{i}."
        sd[p + "input_layernorm.weight"] = blk.ln1.weight
        sd[p + "post_attention_layernorm.weight"] = blk.ln2.weight
        q, k, v = blk.attn.qkv.weight.chunk(3, dim=0)
        qb, kb, vb = blk.attn.qkv.bias.chunk(3, dim=0)
        sd[p + "self_attn.q_proj.weight"] = q
        sd[p + "self_attn.q_proj.bias"] = qb
        sd[p + "self_attn.k_proj.weight"] = k
        sd[p + "self_attn.k_proj.bias"] = kb
        sd[p + "self_attn.v_proj.weight"] = v
        sd[p + "self_attn.v_proj.bias"] = vb
        sd[p + "self_attn.o_proj.weight"] = blk.attn.proj.weight
        moe = blk.moe
        sd[p + "mlp.gate.weight"] = moe.gate.weight
        if layout == "fused":
            sd[p + "mlp.experts.gate_up_proj"] = torch.stack(
                [e.w13.weight for e in moe.experts])
            sd[p + "mlp.experts.down_proj"] = torch.stack(
                [e.w2.weight for e in moe.experts])
        else:
            for j, expert in enumerate(moe.experts):
                e = p + f"mlp.experts.{j}."
                sd[e + "gate_proj.weight"] = \
                    expert.w13.weight[:cfg.expert_d_ff]
                sd[e + "up_proj.weight"] = \
                    expert.w13.weight[cfg.expert_d_ff:]
                sd[e + "down_proj.weight"] = expert.w2.weight
        shared = moe.shared_experts[0]
        sd[p + "mlp.shared_expert.gate_proj.weight"] = \
            shared.w13.weight[:cfg.shared_d_ff]
        sd[p + "mlp.shared_expert.up_proj.weight"] = \
            shared.w13.weight[cfg.shared_d_ff:]
        sd[p + "mlp.shared_expert.down_proj.weight"] = shared.w2.weight
        sd[p + "mlp.shared_expert_gate.weight"] = moe.sh_gate.weight
    return sd


def hf_state_dict(model, cfg) -> dict[str, torch.Tensor]:
    if target_name(cfg) == "qwen2moe":
        return _qwen2moe_state_dict(model, cfg)
    if target_name(cfg) == "qwen2":
        sd = {
            "model.embed_tokens.weight": model.wte.weight,
            "model.norm.weight": model.ln_f.weight,
        }
        for i, blk in enumerate(model.blocks):
            p = f"model.layers.{i}."
            sd[p + "input_layernorm.weight"] = blk.ln1.weight
            sd[p + "post_attention_layernorm.weight"] = blk.ln2.weight
            q, k, v = blk.attn.qkv.weight.chunk(3, dim=0)
            qb, kb, vb = blk.attn.qkv.bias.chunk(3, dim=0)
            sd[p + "self_attn.q_proj.weight"] = q
            sd[p + "self_attn.q_proj.bias"] = qb
            sd[p + "self_attn.k_proj.weight"] = k
            sd[p + "self_attn.k_proj.bias"] = kb
            sd[p + "self_attn.v_proj.weight"] = v
            sd[p + "self_attn.v_proj.bias"] = vb
            sd[p + "self_attn.o_proj.weight"] = blk.attn.proj.weight
            sd[p + "mlp.gate_proj.weight"] = blk.ffn.gate.weight
            sd[p + "mlp.up_proj.weight"] = blk.ffn.up.weight
            sd[p + "mlp.down_proj.weight"] = blk.ffn.down.weight
        return sd

    sd = {
        "transformer.wte.weight": model.wte.weight,
        "transformer.wpe.weight": model.wpe.weight,
        "transformer.ln_f.weight": model.ln_f.weight,
        "transformer.ln_f.bias": model.ln_f.bias,
    }
    for i, blk in enumerate(model.blocks):
        p = f"transformer.h.{i}."
        sd[p + "ln_1.weight"] = blk.ln1.weight
        sd[p + "ln_1.bias"] = blk.ln1.bias
        sd[p + "attn.c_attn.weight"] = blk.attn.qkv.weight.t()
        sd[p + "attn.c_attn.bias"] = blk.attn.qkv.bias
        sd[p + "attn.c_proj.weight"] = blk.attn.proj.weight.t()
        sd[p + "attn.c_proj.bias"] = blk.attn.proj.bias
        sd[p + "ln_2.weight"] = blk.ln2.weight
        sd[p + "ln_2.bias"] = blk.ln2.bias
        sd[p + "mlp.c_fc.weight"] = blk.ffn.up.weight.t()
        sd[p + "mlp.c_fc.bias"] = blk.ffn.up.bias
        sd[p + "mlp.c_proj.weight"] = blk.ffn.down.weight.t()
        sd[p + "mlp.c_proj.bias"] = blk.ffn.down.bias
    return sd


def write_tokenizer_files(out_dir: Path, tokenizer_json: Path | None,
                          tok_name: str, cfg, eot_id: int | None,
                          chat_template: str | None) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if tokenizer_json is None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(HF_REPOS[tok_name])
        if chat_template:
            tok.chat_template = chat_template
        tok.save_pretrained(str(out_dir))
        return sorted(p.name for p in out_dir.iterdir() if p.is_file())

    src = Path(tokenizer_json)
    if not src.exists():
        raise ValueError(f"tokenizer.json not found: {src}")
    shutil.copyfile(src, out_dir / "tokenizer.json")
    tokenizer_config_path = src.parent / "tokenizer_config.json"
    if tokenizer_config_path.exists():
        shutil.copyfile(tokenizer_config_path, out_dir / "tokenizer_config.json")
        config = json.loads((out_dir / "tokenizer_config.json").read_text())
    else:
        config = {}
    config.setdefault("tokenizer_class", TOKENIZER_CLASSES[tok_name])
    config.setdefault("model_max_length", cfg.block_size)
    config.setdefault("add_bos_token", False)
    config.setdefault("add_eos_token", False)
    if chat_template:
        config["chat_template"] = chat_template
        (out_dir / "chat_template.jinja").write_text(chat_template)
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False))

    special_path = src.parent / "special_tokens_map.json"
    if special_path.exists():
        shutil.copyfile(special_path, out_dir / "special_tokens_map.json")
    else:
        token = "<|endoftext|>"
        special = {"bos_token": token, "eos_token": token, "unk_token": token}
        (out_dir / "special_tokens_map.json").write_text(
            json.dumps(special, indent=2))
    return sorted(p.name for p in out_dir.iterdir() if p.is_file())


def write_hf(model, cfg, out_path, quant=None, name=None, tokenizer_json=None,
             tok_name=None, eot_id=None, chat_template=None, **kwargs) -> dict:
    blockers = graph_plan_blockers(cfg)
    if blockers:
        raise ValueError("not exportable to HF safetensors:\n  - "
                         + "\n  - ".join(blockers))
    problems = check_exportable(cfg)
    if problems:
        raise ValueError("not exportable to HF safetensors:\n  - "
                         + "\n  - ".join(problems))
    target = target_name(cfg)
    tok_name = tok_name or ("gpt2" if target == "gpt2" else "qwen2")
    if tok_name not in TOKENIZER_CLASSES:
        raise ValueError(f"unsupported tokenizer {tok_name!r}")
    if tokenizer_json is None and tok_name not in HF_REPOS:
        raise ValueError(f"no offline tokenizer source for {tok_name!r}")
    if tokenizer_json is not None:
        desc = describe_tokenizer_json(tokenizer_json, cfg.vocab_size)
        if desc["native_vocab_size"] > cfg.vocab_size or any(
                i >= cfg.vocab_size for i in desc["added_token_ids"]):
            raise ValueError("tokenizer has ids outside model vocab; reprocess "
                             "the dataset or train with the matching vocab_size")
        if eot_id is not None and not 0 <= int(eot_id) < cfg.vocab_size:
            raise ValueError(f"EOT id {eot_id} is outside vocab {cfg.vocab_size}")

    try:
        from safetensors.torch import save_file
    except ImportError as e:
        raise RuntimeError("safetensors is required for HF export") from e

    out_dir = Path(out_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for key, value in hf_state_dict(model, cfg).items():
        tensors[key] = value.detach().to(dtype=torch.float32).contiguous().cpu()
    weights_path = out_dir / "model.safetensors"
    save_file(tensors, str(weights_path), metadata={"format": "pt"})

    hf_config(cfg, eot_id).to_json_file(str(out_dir / "config.json"))
    generation = {
        "_from_model_config": True,
        "bos_token_id": None,
        "eos_token_id": eot_id,
        "max_new_tokens": cfg.block_size,
        "transformers_version": "4.0.0",
    }
    (out_dir / "generation_config.json").write_text(
        json.dumps(generation, indent=2))
    files = ["model.safetensors", "config.json", "generation_config.json"]
    if tokenizer_json is not None or not kwargs.get("no_tokenizer"):
        files += write_tokenizer_files(out_dir, tokenizer_json, tok_name, cfg,
                                       eot_id, chat_template)
    return {
        "path": str(out_dir),
        "weights": str(weights_path),
        "tensors": len(tensors),
        "size_bytes": weights_path.stat().st_size,
        "files": sorted(set(files)),
        "target": "hf_" + target,
    }
