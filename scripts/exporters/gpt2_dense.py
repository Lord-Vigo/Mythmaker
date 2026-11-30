import sys
from pathlib import Path

import gguf

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
MODEL_DIR = SCRIPTS_DIR.parent / "models"
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from gguf_writer import FTYPE, _Sink, add_tokenizer  # noqa: E402
from graph_plan import graph_plan_blockers  # noqa: E402
from moe_gpt import dense_ff_width  # noqa: E402


def check_exportable(cfg) -> list[str]:
    bad = graph_plan_blockers(cfg)
    family = getattr(cfg, "model_family", "moe_attention")
    target = getattr(cfg, "dense_target", "")
    mixer = getattr(cfg, "mixer_type", "attention")
    pattern = getattr(cfg, "mixer_pattern", "")
    position = getattr(cfg, "position_type", "rope")
    if family != "dense_attention":
        bad.append(f"model_family={family!r} has no dense GPT-2 GGUF layout")
    if target != "gpt2":
        bad.append(f"dense_target={target!r} is not gpt2")
    if mixer != "attention":
        bad.append(f"mixer_type={mixer!r} has no GPT-2 GGUF tensor layout")
    if pattern:
        bad.append(f"mixer_pattern={pattern!r} is checkpoint-only; clear it for export")
    if position != "learned":
        bad.append("dense_target='gpt2' requires position_type='learned'")
    if cfg.rms_norm:
        bad.append("dense GPT-2 requires rms_norm=False (--rms-norm 0)")
    if not cfg.attn_out_bias:
        bad.append("dense GPT-2 requires attn_out_bias=True (--attn-out-bias 1)")
    if cfg.head_dim * cfg.n_heads != cfg.d_model:
        bad.append(f"head_dim*n_heads ({cfg.head_dim}*{cfg.n_heads}) must "
                   f"equal d_model ({cfg.d_model})")
    if cfg.block_size < 1:
        bad.append("block_size must be >= 1")
    if dense_ff_width(cfg) < 1:
        bad.append("dense_d_ff must be >= 1")
    return bad


def add_metadata(w: gguf.GGUFWriter, cfg, name: str, quant: str):
    w.add_name(name)
    w.add_file_type(FTYPE[quant])
    w.add_context_length(cfg.block_size)
    w.add_embedding_length(cfg.d_model)
    w.add_block_count(cfg.n_layer)
    w.add_feed_forward_length(dense_ff_width(cfg))
    w.add_head_count(cfg.n_heads)
    w.add_layer_norm_eps(1e-5)


def add_model_tensors(w: gguf.GGUFWriter, model, cfg, quant: str,
                      sink: _Sink | None = None) -> _Sink:
    s = sink or _Sink(w, quant)
    s.add("token_embd.weight", model.wte.weight)
    s.add("pos_embd.weight", model.wpe.weight, f32=True)
    s.add("output_norm.weight", model.ln_f.weight, f32=True)
    s.add("output_norm.bias", model.ln_f.bias, f32=True)
    s.add("output.weight", model.lm_head.weight)
    for i, blk in enumerate(model.blocks):
        p = f"blk.{i}."
        s.add(p + "attn_norm.weight", blk.ln1.weight, f32=True)
        s.add(p + "attn_norm.bias", blk.ln1.bias, f32=True)
        s.add(p + "attn_qkv.weight", blk.attn.qkv.weight)
        s.add(p + "attn_qkv.bias", blk.attn.qkv.bias, f32=True)
        s.add(p + "attn_output.weight", blk.attn.proj.weight)
        s.add(p + "attn_output.bias", blk.attn.proj.bias, f32=True)
        s.add(p + "ffn_norm.weight", blk.ln2.weight, f32=True)
        s.add(p + "ffn_norm.bias", blk.ln2.bias, f32=True)
        s.add(p + "ffn_up.weight", blk.ffn.up.weight)
        s.add(p + "ffn_up.bias", blk.ffn.up.bias, f32=True)
        s.add(p + "ffn_down.weight", blk.ffn.down.weight)
        s.add(p + "ffn_down.bias", blk.ffn.down.bias, f32=True)
    return s


def write_gguf(model, cfg, out_path: Path, quant: str = "q8_0",
               name: str | None = None, tokenizer_json: Path | None = None,
               tok_name: str = "gpt2", eot_id: int | None = None,
                chat_template: str | None = None) -> dict:
    blockers = graph_plan_blockers(cfg)
    if blockers:
        raise ValueError("not exportable to dense GPT-2:\n  - "
                         + "\n  - ".join(blockers))
    problems = check_exportable(cfg)

    if problems:
        raise ValueError("not exportable to dense GPT-2:\n  - "
                         + "\n  - ".join(problems))
    if quant not in FTYPE:
        raise ValueError(f"unknown quant {quant!r} (f32|f16|q8_0)")
    if model.wpe is None or cfg.block_size != model.wpe.num_embeddings:
        raise ValueError("dense GPT-2 checkpoint is missing matching pos_embd")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(out_path), arch="gpt2")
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
