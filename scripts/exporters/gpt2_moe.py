import sys
from pathlib import Path

import gguf
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
MODEL_DIR = SCRIPTS_DIR.parent / "models"
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from gguf_writer import FTYPE, _Sink, _np, add_tokenizer  # noqa: E402
from graph_plan import graph_plan_blockers  # noqa: E402


class _MoESink(_Sink):
    def add(self, name: str, t, f32: bool = False):
        if f32 and self.quant != "f32":
            self.w.add_tensor(name, _np(t))
            self.count += 1
            return
        super().add(name, t, f32=f32)


def check_exportable(cfg) -> list[str]:
    bad = graph_plan_blockers(cfg)
    family = getattr(cfg, "model_family", "moe_attention")
    mixer = getattr(cfg, "mixer_type", "attention")
    pattern = getattr(cfg, "mixer_pattern", "")
    position = getattr(cfg, "position_type", "rope")
    if family != "moe_attention":
        bad.append(f"model_family={family!r} has no GPT-2 MoE GGUF layout")
    if mixer != "attention":
        bad.append(f"mixer_type={mixer!r} has no GPT-2 MoE GGUF tensor layout")
    if pattern:
        bad.append(f"mixer_pattern={pattern!r} is checkpoint-only; clear it for export")
    if position != "learned":
        bad.append("GPT-2 MoE requires position_type='learned'")
    if cfg.rms_norm:
        bad.append("GPT-2 MoE requires rms_norm=False (--rms-norm 0)")
    if not cfg.attn_out_bias:
        bad.append("GPT-2 MoE requires attn_out_bias=True (--attn-out-bias 1)")
    if not cfg.shared_expert_gate:
        bad.append("GPT-2 MoE requires shared_expert_gate=True (--shared-expert-gate 1)")
    if cfg.expert_renorm:
        bad.append("GPT-2 MoE requires expert_renorm=False (--expert-renorm 0)")
    if cfg.n_big_experts:
        bad.append("mixed expert sizes are not representable: n_big_experts must be 0")
    if cfg.n_shared_experts != 1:
        bad.append(f"GPT-2 MoE has exactly 1 shared expert, model has "
                   f"{cfg.n_shared_experts}")
    if getattr(cfg, "prerouter_hidden", 0):
        bad.append("prerouter_hidden is checkpoint-only; train with prerouter_hidden=0")
    if getattr(cfg, "rope_attn_temp", 1.0) != 1.0:
        bad.append(f"rope_attn_temp={cfg.rope_attn_temp:g} changes attention scale; "
                   "train at 1.0")
    if cfg.head_dim * cfg.n_heads != cfg.d_model:
        bad.append(f"head_dim*n_heads ({cfg.head_dim}*{cfg.n_heads}) must "
                   f"equal d_model ({cfg.d_model})")
    if cfg.block_size < 1:
        bad.append("block_size must be >= 1")
    if cfg.n_experts < 1 or not 1 <= cfg.top_k <= cfg.n_experts:
        bad.append("n_experts and top_k must describe a non-empty top-k pool")
    if cfg.expert_d_ff < 1 or cfg.shared_d_ff < 1:
        bad.append("expert_d_ff and shared_d_ff must be >= 1")
    return bad


def add_metadata(w: gguf.GGUFWriter, cfg, name: str, quant: str):
    kv = gguf.GGUFValueType.UINT32
    w.add_name(name)
    w.add_file_type(FTYPE[quant])
    w.add_context_length(cfg.block_size)
    w.add_embedding_length(cfg.d_model)
    w.add_block_count(cfg.n_layer)
    w.add_feed_forward_length(cfg.shared_d_ff)
    w.add_head_count(cfg.n_heads)
    w.add_head_count_kv(cfg.n_heads)
    w.add_layer_norm_eps(1e-5)
    for key, val in (
            ("gpt2moe.attention.key_length", cfg.head_dim),
            ("gpt2moe.attention.value_length", cfg.head_dim),
            ("gpt2moe.expert_count", cfg.n_experts),
            ("gpt2moe.expert_used_count", cfg.top_k),
            ("gpt2moe.expert_shared_count", cfg.n_shared_experts),
            ("gpt2moe.expert_feed_forward_length", cfg.expert_d_ff),
            ("gpt2moe.expert_shared_feed_forward_length", cfg.shared_d_ff)):
        w.add_key_value(key, val, kv)


def add_model_tensors(w: gguf.GGUFWriter, model, cfg, quant: str,
                      sink: _Sink | None = None) -> _Sink:
    s = sink or _MoESink(w, quant)
    s.add("token_embd.weight", model.wte.weight)
    s.add("position_embd.weight", model.wpe.weight, f32=True)
    s.add("output_norm.weight", model.ln_f.weight, f32=True)
    s.add("output_norm.bias", model.ln_f.bias, f32=True)
    s.add("output.weight", model.lm_head.weight)
    for i, blk in enumerate(model.blocks):
        p = f"blk.{i}."
        attn, moe = blk.attn, blk.moe
        s.add(p + "attn_norm.weight", blk.ln1.weight, f32=True)
        s.add(p + "attn_norm.bias", blk.ln1.bias, f32=True)
        s.add(p + "attn_qkv.weight", attn.qkv.weight)
        s.add(p + "attn_qkv.bias", attn.qkv.bias, f32=True)
        s.add(p + "attn_output.weight", attn.proj.weight)
        s.add(p + "attn_output.bias", attn.proj.bias, f32=True)
        s.add(p + "ffn_norm.weight", blk.ln2.weight, f32=True)
        s.add(p + "ffn_norm.bias", blk.ln2.bias, f32=True)
        s.add(p + "ffn_gate_inp.weight", moe.gate.weight, f32=True)
        s.add(p + "ffn_gate_inp_shexp.weight",
              moe.sh_gate.weight.reshape(-1), f32=True)
        gate = [e.w13.weight[:cfg.expert_d_ff] for e in moe.experts]
        up = [e.w13.weight[cfg.expert_d_ff:] for e in moe.experts]
        down = [e.w2.weight for e in moe.experts]
        s.add(p + "ffn_gate_exps.weight", torch.stack(gate))
        s.add(p + "ffn_up_exps.weight", torch.stack(up))
        s.add(p + "ffn_down_exps.weight", torch.stack(down))
        sh = moe.shared_experts[0]
        s.add(p + "ffn_gate_shexp.weight", sh.w13.weight[:cfg.shared_d_ff])
        s.add(p + "ffn_up_shexp.weight", sh.w13.weight[cfg.shared_d_ff:])
        s.add(p + "ffn_down_shexp.weight", sh.w2.weight)
    return s


def write_gguf(model, cfg, out_path: Path, quant: str = "q8_0",
               name: str | None = None, tokenizer_json: Path | None = None,
               tok_name: str = "gpt2", eot_id: int | None = None,
               chat_template: str | None = None) -> dict:
    blockers = graph_plan_blockers(cfg)
    if blockers:
        raise ValueError("not exportable to gpt2moe:\n  - "
                         + "\n  - ".join(blockers))
    problems = check_exportable(cfg)
    if problems:
        raise ValueError("not exportable to gpt2moe:\n  - "
                         + "\n  - ".join(problems))
    if quant not in FTYPE:
        raise ValueError(f"unknown quant {quant!r} (f32|f16|q8_0)")
    if tok_name not in ("gpt2", "custom-bpe"):
        raise ValueError(f"gpt2moe requires the gpt2 or custom-bpe tokenizer "
                         f"(got {tok_name!r})")
    if model.wpe is None or cfg.block_size != model.wpe.num_embeddings:
        raise ValueError("gpt2moe checkpoint is missing matching learned pos_embd")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(out_path), arch="gpt2moe")
    add_metadata(w, cfg, name or out_path.stem, quant)
    if tokenizer_json is not None:
        add_tokenizer(w, tok_name, tokenizer_json, cfg.vocab_size, eot_id,
                      chat_template)
    sink = add_model_tensors(w, model, cfg, quant)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return {"path": str(out_path), "quant": quant,
            "tensors": sink.count,
            "size_bytes": out_path.stat().st_size}
