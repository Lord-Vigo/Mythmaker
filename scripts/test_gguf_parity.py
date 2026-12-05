"""Round-trip parity test for the GGUF exporter.

Builds small exportable models, exports them through the real CLI
(scripts/export_gguf.py), reads each GGUF back with gguf.GGUFReader,
reconstructs a PyTorch model from the (dequantized) tensors, and checks:

  * tensor names / shapes / metadata match the qwen2moe/dense contracts,
  * the tied embedding is duplicated into output.weight,
  * logits agree with the original fp32 model within quant tolerance,
  * the export guards reject unsupported architectures/targets.

Run: .venv/bin/python scripts/test_gguf_parity.py
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import gguf
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "models"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "tests"))

from exporters.registry import capabilities, check_target  # noqa: E402
from gguf_writer import check_exportable  # noqa: E402
from moe_gpt import MoEConfig, MoEGPT, dense_ff_width  # noqa: E402
from support import qwen_native_tokenizer  # noqa: E402
from tokenizer_utils import build_restricted_qwen_tokenizer  # noqa: E402

torch.manual_seed(0)
np.random.seed(0)


def make_cfg(**over) -> MoEConfig:
    cfg = MoEConfig(
        vocab_size=512, block_size=64, n_layer=2, d_model=128, n_heads=4,
        head_dim=32, n_experts=8, top_k=2, expert_d_ff=64,
        n_shared_experts=1, shared_d_ff=96,
        rms_norm=True, shared_expert_gate=True, attn_out_bias=False,
        expert_renorm=False, sticky_loss_coef=0.05,
    )
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def make_dense_cfg(target: str, **over) -> MoEConfig:
    cfg = make_cfg(
        model_family="dense_attention", dense_target=target, dense_d_ff=64,
        position_type="rope" if target == "qwen2" else "learned",
        rms_norm=target == "qwen2", attn_out_bias=target == "gpt2")
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def make_gpt2moe_cfg(**over) -> MoEConfig:
    cfg = make_cfg(
        model_family="moe_attention", dense_target="", dense_d_ff=0,
        mixer_type="attention", mixer_pattern="", position_type="learned",
        rms_norm=False, shared_expert_gate=True, attn_out_bias=True,
        expert_renorm=False, n_big_experts=0, n_shared_experts=1,
        prerouter_hidden=0, rope_attn_temp=1.0)
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def write_tokenizer_json(path: Path, vocab_size: int):
    vocab = {f"t{i}": i for i in range(vocab_size - 1)}
    added = [{"id": vocab_size - 1, "content": "<|endoftext|>",
              "special": True, "single_word": False, "lstrip": False,
              "rstrip": False, "normalized": False}]
    merges = [["t1", "t2"], ["t3", "t4"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(
        {"model": {"type": "BPE", "vocab": vocab, "merges": merges},
         "added_tokens": added}))


def run_export(ckpt: Path, out: Path, data_dir: Path, quant: str,
               tokenizer: str | None = "qwen2", target: str | None = None) -> str:
    cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "export_gguf.py"),
           "--ckpt", str(ckpt), "--out", str(out), "--quant", quant,
           "--data-dir", str(data_dir)]
    if tokenizer:
        cmd += ["--tokenizer", tokenizer]
    if target:
        cmd += ["--target", target]
    r = subprocess.run(cmd, capture_output=True, text=True,
                       cwd=PROJECT_ROOT)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr[-3000:])
        raise SystemExit(f"export failed ({r.returncode})")
    return r.stdout


def reconstruct(gguf_path: Path, cfg: MoEConfig) -> MoEGPT:
    r = gguf.GGUFReader(str(gguf_path))

    def field(key):
        f = r.fields.get(key)
        if f is None:
            raise AssertionError(f"missing metadata key {key}")
        return f.contents()

    assert field("general.architecture") == "qwen2moe"
    assert field("qwen2moe.expert_count") == cfg.n_experts
    assert field("qwen2moe.expert_used_count") == cfg.top_k
    assert field("qwen2moe.expert_shared_count") == 1
    assert field("qwen2moe.expert_feed_forward_length") == cfg.expert_d_ff
    assert field("qwen2moe.expert_shared_feed_forward_length") == cfg.shared_d_ff
    assert abs(field("qwen2moe.attention.layer_norm_rms_epsilon") - 1e-6) < 1e-12
    assert field("tokenizer.ggml.model") == "gpt2"
    assert field("tokenizer.ggml.pre") == "qwen2"
    tokens = field("tokenizer.ggml.tokens")
    assert len(tokens) == cfg.vocab_size, (len(tokens), cfg.vocab_size)

    t = {x.name: x for x in r.tensors}
    expected = {"token_embd.weight", "output_norm.weight", "output.weight"}
    for i in range(cfg.n_layer):
        p = f"blk.{i}."
        expected |= {p + n for n in (
            "attn_norm.weight", "ffn_norm.weight",
            "attn_q.weight", "attn_q.bias", "attn_k.weight", "attn_k.bias",
            "attn_v.weight", "attn_v.bias", "attn_output.weight",
            "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight",
            "ffn_gate_exps.weight", "ffn_up_exps.weight",
            "ffn_down_exps.weight",
            "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
            "ffn_down_shexp.weight")}
    missing = expected - set(t)
    extra = set(t) - expected
    assert not missing, f"missing tensors: {sorted(missing)}"
    assert not extra, f"unexpected tensors: {sorted(extra)}"

    def arr(name):
        x = t[name]
        if x.tensor_type in (gguf.GGMLQuantizationType.F32,
                            gguf.GGMLQuantizationType.F16):
            return x.data
        return gguf.quants.dequantize(x.data, x.tensor_type)

    d, ff, e, sh = cfg.d_model, cfg.expert_d_ff, cfg.n_experts, cfg.shared_d_ff
    def shape(n):
        return tuple(arr(n).shape)  # numpy order == torch order
    assert shape("token_embd.weight") == (cfg.vocab_size, d)
    assert shape("blk.0.attn_q.weight") == (d, d)
    assert shape("blk.0.ffn_gate_inp.weight") == (e, d)
    assert shape("blk.0.ffn_gate_inp_shexp.weight") == (d,)
    assert shape("blk.0.ffn_gate_exps.weight") == (e, ff, d)
    assert shape("blk.0.ffn_up_exps.weight") == (e, ff, d)
    assert shape("blk.0.ffn_down_exps.weight") == (e, d, ff)
    assert shape("blk.0.ffn_gate_shexp.weight") == (sh, d)
    assert shape("blk.0.ffn_up_shexp.weight") == (sh, d)
    assert shape("blk.0.ffn_down_shexp.weight") == (d, sh)
    assert np.array_equal(arr("output.weight"), arr("token_embd.weight"))

    m = MoEGPT(cfg).eval()
    sd = {}
    sd["wte.weight"] = arr("token_embd.weight")
    sd["lm_head.weight"] = arr("output.weight")
    sd["ln_f.weight"] = arr("output_norm.weight")
    for i, blk in enumerate(m.blocks):
        p = f"blk.{i}."
        sd[f"blocks.{i}.ln1.weight"] = arr(p + "attn_norm.weight")
        sd[f"blocks.{i}.ln2.weight"] = arr(p + "ffn_norm.weight")
        sd[f"blocks.{i}.attn.qkv.weight"] = np.concatenate([
            arr(p + n + ".weight") for n in ("attn_q", "attn_k", "attn_v")])
        sd[f"blocks.{i}.attn.qkv.bias"] = np.concatenate([
            arr(p + n + ".bias") for n in ("attn_q", "attn_k", "attn_v")])
        sd[f"blocks.{i}.attn.proj.weight"] = arr(p + "attn_output.weight")
        sd[f"blocks.{i}.moe.gate.weight"] = arr(p + "ffn_gate_inp.weight")
        sd[f"blocks.{i}.moe.sh_gate.weight"] = \
            arr(p + "ffn_gate_inp_shexp.weight").reshape(1, d)
        gate = arr(p + "ffn_gate_exps.weight")
        up = arr(p + "ffn_up_exps.weight")
        down = arr(p + "ffn_down_exps.weight")
        for j, expert in enumerate(blk.moe.experts):
            sd[f"blocks.{i}.moe.experts.{j}.w13.weight"] = \
                np.concatenate([gate[j], up[j]], axis=0)
            sd[f"blocks.{i}.moe.experts.{j}.w2.weight"] = down[j]
        sd[f"blocks.{i}.moe.shared_experts.0.w13.weight"] = np.concatenate([
            arr(p + "ffn_gate_shexp.weight"),
            arr(p + "ffn_up_shexp.weight")], axis=0)
        sd[f"blocks.{i}.moe.shared_experts.0.w2.weight"] = \
            arr(p + "ffn_down_shexp.weight")
    m.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in sd.items()})
    return m


def check_custom_tokenizer(tmp: Path, cfg, ckpt: Path):
    data_dir = tmp / "custom_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    write_tokenizer_json(data_dir / "tokenizer.json", cfg.vocab_size)
    (data_dir / "meta.json").write_text(json.dumps(
        {"tokenizer": "custom-bpe", "vocab_size": cfg.vocab_size,
         "eot_token_id": cfg.vocab_size - 1}))
    out = tmp / "custom.gguf"
    run_export(ckpt, out, data_dir, "f32", None)
    fields = gguf.GGUFReader(str(out)).fields
    assert fields["tokenizer.ggml.model"].contents() == "gpt2"
    assert fields["tokenizer.ggml.pre"].contents() == "gpt-2"
    assert int(fields["tokenizer.ggml.eos_token_id"].contents()) == cfg.vocab_size - 1
    assert int(fields["tokenizer.ggml.eot_token_id"].contents()) == cfg.vocab_size - 1
    print("PASS: custom-bpe GGUF metadata uses gpt2 pre-tokenizer and meta EOT")


def reconstruct_dense(gguf_path: Path, cfg: MoEConfig) -> MoEGPT:
    r = gguf.GGUFReader(str(gguf_path))
    arch = "qwen2" if cfg.dense_target == "qwen2" else "gpt2"

    def field(key):
        f = r.fields.get(key)
        if f is None:
            raise AssertionError(f"missing metadata key {key}")
        return f.contents()

    assert field("general.architecture") == arch
    assert field(f"{arch}.context_length") == cfg.block_size
    assert field(f"{arch}.embedding_length") == cfg.d_model
    assert field(f"{arch}.block_count") == cfg.n_layer
    assert field(f"{arch}.feed_forward_length") == dense_ff_width(cfg)
    assert field(f"{arch}.attention.head_count") == cfg.n_heads
    assert field("tokenizer.ggml.model") == "gpt2"
    assert field("tokenizer.ggml.pre") == ("qwen2" if arch == "qwen2" else "gpt-2")
    if arch == "qwen2":
        assert field("qwen2.attention.head_count_kv") == cfg.n_heads
        assert field("qwen2.attention.key_length") == cfg.head_dim
        assert field("qwen2.attention.value_length") == cfg.head_dim
        assert abs(field("qwen2.attention.layer_norm_rms_epsilon") - 1e-6) < 1e-12
    else:
        assert abs(field("gpt2.attention.layer_norm_epsilon") - 1e-5) < 1e-12

    t = {x.name: x for x in r.tensors}
    expected = {"token_embd.weight", "output_norm.weight", "output.weight"}
    if arch == "gpt2":
        expected |= {"pos_embd.weight", "output_norm.bias"}
    for i in range(cfg.n_layer):
        p = f"blk.{i}."
        names = ["attn_norm.weight", "ffn_norm.weight", "attn_output.weight"]
        if arch == "qwen2":
            names += ["attn_q.weight", "attn_q.bias", "attn_k.weight",
                      "attn_k.bias", "attn_v.weight", "attn_v.bias",
                      "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"]
        else:
            names += ["attn_norm.bias", "attn_qkv.weight", "attn_qkv.bias",
                      "attn_output.bias", "ffn_norm.bias", "ffn_up.weight",
                      "ffn_up.bias", "ffn_down.weight", "ffn_down.bias"]
        expected |= {p + n for n in names}
    missing = expected - set(t)
    extra = set(t) - expected
    assert not missing, f"missing tensors: {sorted(missing)}"
    assert not extra, f"unexpected tensors: {sorted(extra)}"

    def arr(name):
        x = t[name]
        if x.tensor_type in (gguf.GGMLQuantizationType.F32,
                             gguf.GGMLQuantizationType.F16):
            return x.data
        return gguf.quants.dequantize(x.data, x.tensor_type)

    assert np.array_equal(arr("output.weight"), arr("token_embd.weight"))
    d = cfg.d_model
    assert arr("token_embd.weight").shape == (cfg.vocab_size, d)
    if arch == "gpt2":
        assert arr("pos_embd.weight").shape == (cfg.block_size, d)

    m = MoEGPT(cfg).eval()
    sd = {
        "wte.weight": arr("token_embd.weight"),
        "lm_head.weight": arr("output.weight"),
        "ln_f.weight": arr("output_norm.weight"),
    }
    if arch == "gpt2":
        sd["wpe.weight"] = arr("pos_embd.weight")
        sd["ln_f.bias"] = arr("output_norm.bias")
    for i in range(cfg.n_layer):
        p = f"blk.{i}."
        sd[f"blocks.{i}.ln1.weight"] = arr(p + "attn_norm.weight")
        sd[f"blocks.{i}.ln2.weight"] = arr(p + "ffn_norm.weight")
        if arch == "qwen2":
            sd[f"blocks.{i}.attn.qkv.weight"] = np.concatenate([
                arr(p + n + ".weight") for n in ("attn_q", "attn_k", "attn_v")])
            sd[f"blocks.{i}.attn.qkv.bias"] = np.concatenate([
                arr(p + n + ".bias") for n in ("attn_q", "attn_k", "attn_v")])
            sd[f"blocks.{i}.attn.proj.weight"] = arr(p + "attn_output.weight")
            sd[f"blocks.{i}.ffn.gate.weight"] = arr(p + "ffn_gate.weight")
            sd[f"blocks.{i}.ffn.up.weight"] = arr(p + "ffn_up.weight")
            sd[f"blocks.{i}.ffn.down.weight"] = arr(p + "ffn_down.weight")
        else:
            sd[f"blocks.{i}.ln1.bias"] = arr(p + "attn_norm.bias")
            sd[f"blocks.{i}.ln2.bias"] = arr(p + "ffn_norm.bias")
            sd[f"blocks.{i}.attn.qkv.weight"] = arr(p + "attn_qkv.weight")
            sd[f"blocks.{i}.attn.qkv.bias"] = arr(p + "attn_qkv.bias")
            sd[f"blocks.{i}.attn.proj.weight"] = arr(p + "attn_output.weight")
            sd[f"blocks.{i}.attn.proj.bias"] = arr(p + "attn_output.bias")
            sd[f"blocks.{i}.ffn.up.weight"] = arr(p + "ffn_up.weight")
            sd[f"blocks.{i}.ffn.up.bias"] = arr(p + "ffn_up.bias")
            sd[f"blocks.{i}.ffn.down.weight"] = arr(p + "ffn_down.weight")
            sd[f"blocks.{i}.ffn.down.bias"] = arr(p + "ffn_down.bias")
    m.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in sd.items()})
    return m


def reconstruct_gpt2moe(gguf_path: Path, cfg: MoEConfig) -> MoEGPT:
    r = gguf.GGUFReader(str(gguf_path))

    def field(key):
        f = r.fields.get(key)
        if f is None:
            raise AssertionError(f"missing metadata key {key}")
        return f.contents()

    assert field("general.architecture") == "gpt2moe"
    for key, val in (
            ("gpt2moe.context_length", cfg.block_size),
            ("gpt2moe.embedding_length", cfg.d_model),
            ("gpt2moe.block_count", cfg.n_layer),
            ("gpt2moe.feed_forward_length", cfg.shared_d_ff),
            ("gpt2moe.attention.head_count", cfg.n_heads),
            ("gpt2moe.attention.head_count_kv", cfg.n_heads),
            ("gpt2moe.attention.key_length", cfg.head_dim),
            ("gpt2moe.attention.value_length", cfg.head_dim),
            ("gpt2moe.expert_count", cfg.n_experts),
            ("gpt2moe.expert_used_count", cfg.top_k),
            ("gpt2moe.expert_shared_count", cfg.n_shared_experts),
            ("gpt2moe.expert_feed_forward_length", cfg.expert_d_ff),
            ("gpt2moe.expert_shared_feed_forward_length", cfg.shared_d_ff)):
        assert field(key) == val, (key, field(key), val)
    assert abs(field("gpt2moe.attention.layer_norm_epsilon") - 1e-5) < 1e-12
    assert field("tokenizer.ggml.model") == "gpt2"
    assert field("tokenizer.ggml.pre") == "gpt-2"
    tokens = field("tokenizer.ggml.tokens")
    assert len(tokens) == cfg.vocab_size, (len(tokens), cfg.vocab_size)

    t = {x.name: x for x in r.tensors}
    expected = {"token_embd.weight", "position_embd.weight",
                "output_norm.weight", "output_norm.bias", "output.weight"}
    per_layer = ("attn_norm.weight", "attn_norm.bias", "attn_qkv.weight",
                 "attn_qkv.bias", "attn_output.weight", "attn_output.bias",
                 "ffn_norm.weight", "ffn_norm.bias", "ffn_gate_inp.weight",
                 "ffn_gate_inp_shexp.weight", "ffn_gate_exps.weight",
                 "ffn_up_exps.weight", "ffn_down_exps.weight",
                 "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                 "ffn_down_shexp.weight")
    for i in range(cfg.n_layer):
        expected |= {f"blk.{i}." + n for n in per_layer}
    missing = expected - set(t)
    extra = set(t) - expected
    assert not missing, f"missing tensors: {sorted(missing)}"
    assert not extra, f"unexpected tensors: {sorted(extra)}"

    def arr(name):
        x = t[name]
        if x.tensor_type in (gguf.GGMLQuantizationType.F32,
                             gguf.GGMLQuantizationType.F16):
            return x.data
        return gguf.quants.dequantize(x.data, x.tensor_type)

    d, ff, e, sh = cfg.d_model, cfg.expert_d_ff, cfg.n_experts, cfg.shared_d_ff
    assert arr("token_embd.weight").shape == (cfg.vocab_size, d)
    assert arr("position_embd.weight").shape == (cfg.block_size, d)
    assert arr("blk.0.attn_qkv.weight").shape == (3 * d, d)
    assert arr("blk.0.attn_output.weight").shape == (d, d)
    assert arr("blk.0.ffn_gate_inp.weight").shape == (e, d)
    assert arr("blk.0.ffn_gate_inp_shexp.weight").shape == (d,)
    assert arr("blk.0.ffn_gate_exps.weight").shape == (e, ff, d)
    assert arr("blk.0.ffn_up_exps.weight").shape == (e, ff, d)
    assert arr("blk.0.ffn_down_exps.weight").shape == (e, d, ff)
    assert arr("blk.0.ffn_gate_shexp.weight").shape == (sh, d)
    assert arr("blk.0.ffn_up_shexp.weight").shape == (sh, d)
    assert arr("blk.0.ffn_down_shexp.weight").shape == (d, sh)
    assert np.array_equal(arr("output.weight"), arr("token_embd.weight"))

    m = MoEGPT(cfg).eval()
    sd = {
        "wte.weight": arr("token_embd.weight"),
        "wpe.weight": arr("position_embd.weight"),
        "lm_head.weight": arr("output.weight"),
        "ln_f.weight": arr("output_norm.weight"),
        "ln_f.bias": arr("output_norm.bias"),
    }
    for i, blk in enumerate(m.blocks):
        p = f"blk.{i}."
        b = f"blocks.{i}."
        sd[b + "ln1.weight"] = arr(p + "attn_norm.weight")
        sd[b + "ln1.bias"] = arr(p + "attn_norm.bias")
        sd[b + "attn.qkv.weight"] = arr(p + "attn_qkv.weight")
        sd[b + "attn.qkv.bias"] = arr(p + "attn_qkv.bias")
        sd[b + "attn.proj.weight"] = arr(p + "attn_output.weight")
        sd[b + "attn.proj.bias"] = arr(p + "attn_output.bias")
        sd[b + "ln2.weight"] = arr(p + "ffn_norm.weight")
        sd[b + "ln2.bias"] = arr(p + "ffn_norm.bias")
        sd[b + "moe.gate.weight"] = arr(p + "ffn_gate_inp.weight")
        sd[b + "moe.sh_gate.weight"] = \
            arr(p + "ffn_gate_inp_shexp.weight").reshape(1, d)
        gate = arr(p + "ffn_gate_exps.weight")
        up = arr(p + "ffn_up_exps.weight")
        down = arr(p + "ffn_down_exps.weight")
        for j, expert in enumerate(blk.moe.experts):
            sd[f"{b}moe.experts.{j}.w13.weight"] = \
                np.concatenate([gate[j], up[j]], axis=0)
            sd[f"{b}moe.experts.{j}.w2.weight"] = down[j]
        sd[f"{b}moe.shared_experts.0.w13.weight"] = np.concatenate([
            arr(p + "ffn_gate_shexp.weight"),
            arr(p + "ffn_up_shexp.weight")], axis=0)
        sd[f"{b}moe.shared_experts.0.w2.weight"] = \
            arr(p + "ffn_down_shexp.weight")
    m.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in sd.items()})
    return m


def check_gpt2moe_custom_tokenizer(tmp: Path, cfg, ckpt: Path):
    data_dir = tmp / "gpt2moe_custom_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    write_tokenizer_json(data_dir / "tokenizer.json", cfg.vocab_size)
    (data_dir / "meta.json").write_text(json.dumps(
        {"tokenizer": "custom-bpe", "vocab_size": cfg.vocab_size,
         "eot_token_id": cfg.vocab_size - 1}))
    out = tmp / "gpt2moe-custom.gguf"
    run_export(ckpt, out, data_dir, "f32", None, target="gguf_gpt2moe")
    fields = gguf.GGUFReader(str(out)).fields
    assert fields["tokenizer.ggml.model"].contents() == "gpt2"
    assert fields["tokenizer.ggml.pre"].contents() == "gpt-2"
    assert int(fields["tokenizer.ggml.eos_token_id"].contents()) == cfg.vocab_size - 1
    assert int(fields["tokenizer.ggml.eot_token_id"].contents()) == cfg.vocab_size - 1
    print("PASS: gpt2moe accepts custom-bpe tokenizer metadata")


def check_gpt2moe_export(tmp: Path):
    cfg = make_gpt2moe_cfg()
    model = MoEGPT(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (2, 16))
    with torch.no_grad():
        ref = model(idx)[0]

    caps = capabilities(cfg)
    assert caps["gguf_gpt2moe"], caps["reasons"]
    for other in ("gguf_qwen2moe", "gguf_gpt", "gguf_qwen2_dense",
                  "hf_safetensors"):
        assert not caps[other], (other, caps["reasons"][other])
    for other in ("gguf_qwen2moe", "gguf_gpt", "gguf_qwen2_dense",
                  "hf_safetensors"):
        assert check_target(other, cfg), other
    legacy = make_cfg(rms_norm=False, shared_expert_gate=False,
                      attn_out_bias=True, expert_renorm=True)
    assert check_target("gguf_gpt2moe", legacy)
    mamba = make_cfg(mixer_type="mamba")
    assert any("mixer_type" in r for r in check_target("gguf_gpt2moe", mamba))
    rope = make_gpt2moe_cfg(position_type="rope")
    assert any("position_type" in r for r in check_target("gguf_gpt2moe", rope))
    graph = make_gpt2moe_cfg(graph_plan={
        "version": 1, "layers": [{"mixer": "attention"}] * cfg.n_layer},
        graph_schema_version=1)
    assert any("graph-defined" in r
               for r in check_target("gguf_gpt2moe", graph))

    ckpt = tmp / "gpt2moe.pt"
    torch.save({"model_state": model.state_dict(), "config": vars(cfg),
                "step": 13}, ckpt)
    data_dir = tmp / "gpt2moe_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    write_tokenizer_json(data_dir / "tokenizer.json", cfg.vocab_size)
    (data_dir / "meta.json").write_text(json.dumps(
        {"tokenizer": "gpt2", "vocab_size": cfg.vocab_size,
         "eot_token_id": cfg.vocab_size - 1}))

    ok = True
    for quant, tol in (("f32", 2e-4), ("f16", 0.05), ("q8_0", 0.15)):
        out = tmp / f"gpt2moe-{quant}.gguf"
        stdout = run_export(ckpt, out, data_dir, quant, "gpt2",
                            target="gguf_gpt2moe")
        assert "[next]" in stdout
        assert "custom GPT-2 MoE llama.cpp runtime" in stdout
        got = reconstruct_gpt2moe(out, cfg)
        with torch.no_grad():
            logits = got(idx)[0]
        diff = (logits - ref).abs().max().item()
        status = "PASS" if diff < tol else "FAIL"
        ok &= diff < tol
        print(f"{status}: gpt2moe {quant} max|dlogit|={diff:.5f} (tol {tol})")
        if quant == "q8_0":
            t = {x.name: x for x in gguf.GGUFReader(str(out)).tensors}
            f32 = ["position_embd.weight", "output_norm.weight",
                   "output_norm.bias"]
            for i in range(cfg.n_layer):
                p = f"blk.{i}."
                f32 += [p + n for n in (
                    "attn_norm.weight", "attn_norm.bias", "attn_qkv.bias",
                    "attn_output.bias", "ffn_norm.weight", "ffn_norm.bias",
                    "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight")]
            for name in f32:
                assert t[name].tensor_type == gguf.GGMLQuantizationType.F32, name
            for name in ("token_embd.weight", "output.weight",
                         "blk.0.attn_qkv.weight", "blk.0.attn_output.weight",
                         "blk.0.ffn_gate_exps.weight",
                         "blk.0.ffn_up_exps.weight",
                         "blk.0.ffn_down_exps.weight"):
                assert t[name].tensor_type == gguf.GGMLQuantizationType.Q8_0, name
    check_gpt2moe_custom_tokenizer(tmp, cfg, ckpt)

    reject = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "export_gguf.py"),
         "--ckpt", str(ckpt), "--out", str(tmp / "gpt2moe-reject.gguf"),
         "--quant", "f32", "--data-dir", str(data_dir),
         "--tokenizer", "qwen2", "--target", "gguf_gpt2moe"],
        capture_output=True, text=True, cwd=PROJECT_ROOT)
    assert reject.returncode == 1, reject.stdout + reject.stderr
    assert "use gpt2 or custom-bpe" in reject.stdout
    assert not (tmp / "gpt2moe-reject.gguf").exists()
    print("PASS: gpt2moe rejects qwen2 tokenizer metadata")
    assert ok
    print("PASS: gpt2moe target guards and tensor names")


def check_dense_export(tmp: Path, target: str):
    cfg = make_dense_cfg(target)
    model = MoEGPT(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (2, 16))
    with torch.no_grad():
        ref = model(idx)[0]

    caps = capabilities(cfg)
    assert caps["checkpoint_pt"] and caps["hf_safetensors"]
    assert caps[f"gguf_{'qwen2_dense' if target == 'qwen2' else 'gpt'}"]
    assert not caps["gguf_qwen2moe"]
    assert not caps["gguf_gpt2moe"]
    cross = "gguf_gpt" if target == "qwen2" else "gguf_qwen2_dense"
    assert check_target(cross, cfg)
    assert check_target("gguf_gpt2moe", cfg)

    ckpt = tmp / f"dense-{target}.pt"
    torch.save({"model_state": model.state_dict(), "config": vars(cfg),
                "step": 11}, ckpt)
    data_dir = tmp / f"dense-{target}-data"
    data_dir.mkdir(parents=True, exist_ok=True)
    write_tokenizer_json(data_dir / "tokenizer.json", cfg.vocab_size)
    (data_dir / "meta.json").write_text(json.dumps(
        {"tokenizer": target, "vocab_size": cfg.vocab_size,
         "eot_token_id": cfg.vocab_size - 1}))

    out = tmp / f"dense-{target}.gguf"
    stdout = run_export(ckpt, out, data_dir, "f32", target)
    assert "[next]" in stdout
    got = reconstruct_dense(out, cfg)
    with torch.no_grad():
        logits = got(idx)[0]
    diff = (logits - ref).abs().max().item()
    assert diff < 2e-4, diff
    print(f"PASS: dense {target} GGUF round-trip max|dlogit|={diff:.6f}")


def check_restricted_qwen_export(tmp: Path):
    native = PROJECT_ROOT / "data" / "datasets" / "qwen-test" / "tokenizer.json"
    if not native.exists():
        native = tmp / "qwen-native-tokenizer.json"
        native.write_text(json.dumps(qwen_native_tokenizer(), ensure_ascii=False))
    restricted = tmp / "qwen-restricted.json"
    info = build_restricted_qwen_tokenizer(native, restricted, 50_257)
    assert info["eot_token_id"] == 50_256

    cfg = make_dense_cfg("qwen2")
    cfg.vocab_size = 50_257
    model = MoEGPT(cfg).eval()
    idx = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        ref = model(idx)[0]

    ckpt = tmp / "restricted-qwen.pt"
    torch.save({"model_state": model.state_dict(), "config": vars(cfg),
                "step": 11}, ckpt)
    data_dir = tmp / "restricted-qwen-data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "meta.json").write_text(json.dumps({
        "tokenizer": "qwen2-restricted", "vocab_size": cfg.vocab_size,
        "eot_token_id": info["eot_token_id"], "restricted_vocab": True,
        "native_vocab_size": info["native_vocab_size"],
        "restriction_version": info["restriction_version"],
        "tokenizer_sha256": info["tokenizer_sha256"]}))
    (data_dir / "tokenizer.json").write_text(restricted.read_text())

    out = tmp / "restricted-qwen.gguf"
    run_export(ckpt, out, data_dir, "f32", "qwen2-restricted")
    fields = gguf.GGUFReader(str(out)).fields
    assert fields["general.architecture"].contents() == "qwen2"
    assert fields["tokenizer.ggml.model"].contents() == "gpt2"
    assert fields["tokenizer.ggml.pre"].contents() == "qwen2"
    assert int(fields["tokenizer.ggml.eos_token_id"].contents()) == 50_256
    assert int(fields["tokenizer.ggml.eot_token_id"].contents()) == 50_256
    assert len(fields["tokenizer.ggml.tokens"].contents()) == 50_257

    got = reconstruct_dense(out, cfg)
    with torch.no_grad():
        logits = got(idx)[0]
    diff = (logits - ref).abs().max().item()
    assert diff < 2e-4, diff
    print(f"PASS: qwen2-restricted GGUF round-trip max|dlogit|={diff:.6f}")


def main():
    cfg = make_cfg()
    model = MoEGPT(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (2, 32))
    with torch.no_grad():
        ref = model(idx)[0]

    problems = check_exportable(cfg)
    assert not problems, problems
    assert check_target("gguf_gpt2moe", cfg)
    assert not capabilities(cfg)["gguf_gpt2moe"]
    legacy = make_cfg(rms_norm=False, shared_expert_gate=False,
                      attn_out_bias=True, expert_renorm=True)
    legacy_problems = check_exportable(legacy)
    assert len(legacy_problems) >= 4, legacy_problems
    assert check_target("gguf_gpt2moe", legacy)
    mamba_cfg = make_cfg(mixer_type="mamba")
    assert any("mixer_type" in r for r in check_exportable(mamba_cfg))
    assert any("mixer_type" in r
               for r in check_target("gguf_gpt2moe", mamba_cfg))

    tmp = Path(tempfile.mkdtemp(prefix="gguf-parity-"))
    ckpt = tmp / "tiny.pt"
    torch.save({"model_state": model.state_dict(), "config": vars(cfg),
                "step": 7}, ckpt)
    data_dir = tmp / "data"
    data_dir.mkdir()
    write_tokenizer_json(data_dir / "tokenizer.json", cfg.vocab_size)
    (data_dir / "meta.json").write_text(json.dumps(
        {"tokenizer": "qwen2", "vocab_size": cfg.vocab_size,
         "eot_token_id": cfg.vocab_size - 1}))

    ok = True
    for quant, tol in (("f32", 2e-4), ("f16", 0.05), ("q8_0", 0.15)):
        out = tmp / f"tiny-{quant}.gguf"
        run_export(ckpt, out, data_dir, quant)
        got = reconstruct(out, cfg)
        with torch.no_grad():
            logits = got(idx)[0]
        diff = (logits - ref).abs().max().item()
        scale = ref.abs().max().item()
        status = "PASS" if diff < tol else "FAIL"
        ok &= diff < tol
        print(f"{status}: {quant} max|dlogit|={diff:.5f} "
              f"(ref scale {scale:.3f}, tol {tol})")
        if quant == "q8_0":
            q = {x.name: x for x in gguf.GGUFReader(str(out)).tensors}
            q = q["blk.0.ffn_up_exps.weight"]
            print(f"      q8_0 tensor ne={tuple(q.shape)} "
                   f"dtype={q.tensor_type.name}")
    check_custom_tokenizer(tmp, cfg, ckpt)
    check_dense_export(tmp, "qwen2")
    check_dense_export(tmp, "gpt2")
    check_restricted_qwen_export(tmp)
    check_gpt2moe_export(tmp)
    print("ALL GGUF PARITY CHECKS PASSED" if ok else "PARITY FAILED")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
