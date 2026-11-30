"""GGUF serialization for SSD-native MoE-GPT checkpoints (qwen2moe arch).

Emits the tensor layout and metadata that llama.cpp-family runtimes expect
for `qwen2moe` models, which is what InferSSD (the SSD-expert streaming
engine) and LM Studio / Ollama load:

    token_embd, output_norm, output                    (tied wte duplicated)
    blk.N.attn_norm, blk.N.ffn_norm                    (our ln1 / ln2)
    blk.N.attn_q|k|v.weight + .bias                    (split from fused qkv)
    blk.N.attn_output.weight                           (no bias in qwen2moe)
    blk.N.ffn_gate_inp.weight                          (router, [E, d_model])
    blk.N.ffn_gate_inp_shexp.weight                    (sigmoid shared gate)
    blk.N.ffn_{gate,up,down}_exps.weight               (expert-contiguous 3-D)
    blk.N.ffn_{gate,up,down}_shexp.weight              (single shared expert)

GGUF stores ne = reversed(numpy shape); our fused Expert tensors are
stacked as [E, n_ff, n_embd] / [E, n_embd, n_ff] so no transposes are
involved. Q8_0 quantization is fp16 scale + int8 per 32 contiguous values;
norm and shared-gate vectors stay F32 (cheap and precision-sensitive).

The model must be trained with the qwen2moe-compatible knobs
(rms_norm, shared_expert_gate, no attn_out_bias, no expert_renorm);
check_exportable() lists every violation with the flag that fixes it.
"""

import json
from pathlib import Path

import gguf
import numpy as np
import torch

from graph_plan import graph_plan_blockers

Q8_0 = gguf.GGMLQuantizationType.Q8_0
FTYPE = {"f32": 0, "f16": 1, "q8_0": 7}   # llama_ftype enum values
PRE_TOKENIZER = {"gpt2": "gpt-2", "qwen2": "qwen2",
                 "qwen2-restricted": "qwen2", "custom-bpe": "gpt-2"}

TOK_NORMAL = int(gguf.TokenType.NORMAL)
TOK_CONTROL = int(gguf.TokenType.CONTROL)
TOK_UNUSED = int(gguf.TokenType.UNUSED)


def check_exportable(cfg) -> list[str]:
    """Return every architecture violation that would break the qwen2moe
    runtime contract, phrased as 'what to change'."""
    bad = graph_plan_blockers(cfg)
    family = getattr(cfg, "model_family", "moe_attention")
    mixer = getattr(cfg, "mixer_type", "attention")
    pattern = getattr(cfg, "mixer_pattern", "")
    if family != "moe_attention":
        bad.append(f"model_family={family!r} has no GGUF layout: only "
                   "moe_attention is exportable")
    if mixer != "attention":
        bad.append(f"mixer_type={mixer!r} has no qwen2moe/GGUF tensor layout: "
                   "Mamba/hybrid/parallel checkpoints are PyTorch-only")
    if pattern:
        bad.append(f"mixer_pattern={pattern!r} is checkpoint-only; clear it "
                   "for attention-only export")
    if not cfg.rms_norm:
        bad.append("LayerNorm is not representable: train with rms_norm=True "
                   "(--rms-norm 1)")
    if not cfg.shared_expert_gate:
        bad.append("missing shared-expert gate: train with "
                   "shared_expert_gate=True (--shared-expert-gate 1)")
    if cfg.attn_out_bias:
        bad.append("attention out-proj bias has no qwen2moe tensor: train "
                   "with attn_out_bias=False (--attn-out-bias 0)")
    if cfg.expert_renorm:
        bad.append("top-k weight renorm is not in llama.cpp qwen2moe: train "
                   "with expert_renorm=False (--expert-renorm 0)")
    if cfg.n_big_experts:
        bad.append("mixed expert sizes are not representable: n_big_experts "
                   "must be 0")
    if cfg.n_shared_experts != 1:
        bad.append(f"qwen2moe has exactly 1 shared expert, model has "
                   f"{cfg.n_shared_experts}")
    if cfg.head_dim * cfg.n_heads != cfg.d_model:
        bad.append(f"head_dim*n_heads ({cfg.head_dim}*{cfg.n_heads}) must "
                   f"equal d_model ({cfg.d_model})")
    if cfg.rope_scale != 1.0:
        bad.append(f"rope_scale={cfg.rope_scale:g} is not exported yet "
                   f"(train at scale 1.0)")
    if cfg.rope_attn_temp != 1.0:
        bad.append(f"rope_attn_temp={cfg.rope_attn_temp:g} has no qwen2moe "
                   f"equivalent (train at 1.0)")
    return bad


def _np(t: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(t.detach().to(torch.float32).cpu().numpy())


class _Sink:
    def __init__(self, writer: gguf.GGUFWriter, quant: str):
        self.w = writer
        self.quant = quant
        self.count = 0

    def add(self, name: str, t: torch.Tensor, f32: bool = False):
        arr = _np(t)
        if self.quant == "q8_0" and not f32 and arr.size:
            if arr.shape[-1] % 32:
                raise ValueError(
                    f"{name}: last dim {arr.shape[-1]} is not a multiple of "
                    f"32; Q8_0 needs block-aligned rows (pick an exportable "
                    f"d_ff/d_model or export --quant f16)")
            self.w.add_tensor(name, gguf.quants.quantize(arr, Q8_0),
                              raw_dtype=Q8_0)
        elif self.quant == "f16":
            self.w.add_tensor(name, arr.astype(np.float16))
        else:
            self.w.add_tensor(name, arr)
        self.count += 1


def add_metadata(w: gguf.GGUFWriter, cfg, name: str, quant: str):
    w.add_name(name)
    w.add_file_type(FTYPE[quant])
    w.add_context_length(cfg.block_size)
    w.add_embedding_length(cfg.d_model)
    w.add_block_count(cfg.n_layer)
    # qwen2moe fallbacks: n_ff (dense) defaults to the shared width, and
    # n_ff_exp / n_ff_shexp carry the routed and shared expert widths.
    w.add_feed_forward_length(cfg.shared_d_ff)
    w.add_head_count(cfg.n_heads)
    w.add_head_count_kv(cfg.n_heads)
    w.add_rope_freq_base(cfg.rope_base)
    w.add_layer_norm_rms_eps(1e-6)
    kv = gguf.GGUFValueType.UINT32
    for key, val in (
            ("qwen2moe.expert_count", cfg.n_experts),
            ("qwen2moe.expert_used_count", cfg.top_k),
            ("qwen2moe.expert_shared_count", cfg.n_shared_experts),
            ("qwen2moe.expert_feed_forward_length", cfg.expert_d_ff),
            ("qwen2moe.expert_shared_feed_forward_length", cfg.shared_d_ff)):
        w.add_key_value(key, val, kv)
    w.add_key_value("qwen2moe.attention.key_length", cfg.head_dim, kv)
    w.add_key_value("qwen2moe.attention.value_length", cfg.head_dim, kv)


def add_model_tensors(w: gguf.GGUFWriter, model, cfg, quant: str,
                      sink: _Sink | None = None):
    s = sink or _Sink(w, quant)
    s.add("token_embd.weight", model.wte.weight)
    s.add("output_norm.weight", model.ln_f.weight, f32=True)
    s.add("output.weight", model.lm_head.weight)
    for i, blk in enumerate(model.blocks):
        p = f"blk.{i}."
        attn, moe = blk.attn, blk.moe
        s.add(p + "attn_norm.weight", blk.ln1.weight, f32=True)
        s.add(p + "ffn_norm.weight", blk.ln2.weight, f32=True)
        q, k, v = attn.qkv.weight.chunk(3, dim=0)
        qb, kb, vb = attn.qkv.bias.chunk(3, dim=0)
        for nm, wt, bs in (("attn_q", q, qb), ("attn_k", k, kb),
                           ("attn_v", v, vb)):
            s.add(p + nm + ".weight", wt)
            s.add(p + nm + ".bias", bs, f32=True)
        s.add(p + "attn_output.weight", attn.proj.weight)
        s.add(p + "ffn_gate_inp.weight", moe.gate.weight)
        s.add(p + "ffn_gate_inp_shexp.weight",
              moe.sh_gate.weight.reshape(-1), f32=True)
        gate = torch.stack([e.w13.weight[:cfg.expert_d_ff] for e in moe.experts])
        up = torch.stack([e.w13.weight[cfg.expert_d_ff:] for e in moe.experts])
        down = torch.stack([e.w2.weight for e in moe.experts])
        s.add(p + "ffn_gate_exps.weight", gate)
        s.add(p + "ffn_up_exps.weight", up)
        s.add(p + "ffn_down_exps.weight", down)
        sh = moe.shared_experts[0]
        s.add(p + "ffn_gate_shexp.weight", sh.w13.weight[:cfg.shared_d_ff])
        s.add(p + "ffn_up_shexp.weight", sh.w13.weight[cfg.shared_d_ff:])
        s.add(p + "ffn_down_shexp.weight", sh.w2.weight)
    return s


def tokenizer_metadata(tokenizer_json: Path, vocab_size: int) -> dict:
    """Token list / types / merges from a HF fast-tokenizer tokenizer.json.

    The base BPE vocab provides normal tokens; added tokens (special ids
    such as <|endoftext|> / <|im_end|>) become CONTROL entries. Gaps are
    filled with UNUSED placeholders so the list always has vocab_size
    entries (llama.cpp derives n_vocab from the token list length).
    """
    tj = json.loads(Path(tokenizer_json).read_text())
    model = tj.get("model") or {}
    vocab = model.get("vocab") or {}
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError(f"{tokenizer_json}: no BPE vocab found")
    added = tj.get("added_tokens") or []
    tokens = [f"<unused{i}>" for i in range(vocab_size)]
    types = [TOK_UNUSED] * vocab_size
    for tok, i in vocab.items():
        if 0 <= i < vocab_size:
            tokens[i] = tok
            types[i] = TOK_NORMAL
    for a in added:
        i = int(a.get("id", -1))
        if 0 <= i < vocab_size:
            tokens[i] = str(a.get("content", tokens[i]))
            types[i] = TOK_CONTROL if a.get("special") else TOK_NORMAL
    top_id = max([max(vocab.values(), default=-1)]
                 + [int(a.get("id", -1)) for a in added])
    if top_id >= vocab_size:
        raise ValueError(
            f"tokenizer has id {top_id} but model vocab_size is {vocab_size}; "
            f"the dataset bins or meta.json were built with a different "
            f"tokenizer - reprocess the dataset or train with the right "
            f"vocab_size")
    merges = []
    known = set(vocab.keys())
    known.update(str(a.get("content")) for a in added)
    for m in model.get("merges") or []:
        if isinstance(m, str):
            pieces = m.split(" ", 1)
        elif isinstance(m, (list, tuple)) and len(m) == 2:
            pieces = [str(m[0]), str(m[1])]
        else:
            continue
        if any(p not in known for p in pieces):
            raise ValueError(
                f"{tokenizer_json}: merge {m!r} uses a token outside "
                f"the tokenizer vocab; reprocess the dataset")
        merges.append(m if isinstance(m, str) else " ".join(m))
    if vocab_size > max(vocab.values()) + 1 and not added:
        pass  # padded vocab is fine; llama.cpp only needs the token count
    return {"tokens": tokens, "types": types, "merges": merges}


def add_tokenizer(w: gguf.GGUFWriter, tok_name: str, tokenizer_json: Path,
                  vocab_size: int, eot_id: int | None,
                  chat_template: str | None = None):
    meta = tokenizer_metadata(tokenizer_json, vocab_size)
    if eot_id is not None and not 0 <= int(eot_id) < vocab_size:
        raise ValueError(f"EOT id {eot_id} is outside vocab {vocab_size}")
    w.add_tokenizer_model("gpt2")   # the BPE family in GGUF terms
    pre = PRE_TOKENIZER.get(tok_name)
    if pre is None:
        raise ValueError("unknown tokenizer "
                         f"{tok_name!r} (gpt2|qwen2|qwen2-restricted|custom-bpe)")
    w.add_tokenizer_pre(pre)
    w.add_token_list(meta["tokens"])
    w.add_token_types(meta["types"])
    if meta["merges"]:
        w.add_token_merges(meta["merges"])
    if tok_name == "gpt2":
        w.add_bos_token_id(50256)
        w.add_eos_token_id(50256)
        w.add_add_bos_token(False)
    elif tok_name == "custom-bpe":
        w.add_add_bos_token(False)
        w.add_add_eos_token(False)
        if eot_id is not None:
            w.add_eos_token_id(int(eot_id))
            w.add_eot_token_id(int(eot_id))
    else:
        w.add_add_bos_token(False)
        w.add_add_eos_token(False)
        if eot_id is not None:
            w.add_eos_token_id(eot_id)
            w.add_eot_token_id(eot_id)
    if chat_template:
        w.add_key_value("tokenizer.chat_template", chat_template,
                        gguf.GGUFValueType.STRING)


def write_gguf(model, cfg, out_path: Path, quant: str = "q8_0",
               name: str | None = None, tokenizer_json: Path | None = None,
               tok_name: str = "gpt2", eot_id: int | None = None,
               chat_template: str | None = None) -> dict:
    """Serialize `model` to `out_path`. Returns a stats dict for logging."""
    blockers = graph_plan_blockers(cfg)
    if blockers:
        raise ValueError("not exportable to qwen2moe:\n  - "
                         + "\n  - ".join(blockers))
    problems = check_exportable(cfg)
    if problems:
        raise ValueError("not exportable to qwen2moe:\n  - " + "\n  - ".join(problems))
    if quant not in FTYPE:
        raise ValueError(f"unknown quant {quant!r} (f32|f16|q8_0)")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(out_path), arch="qwen2moe")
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
