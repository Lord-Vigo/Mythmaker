import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from exporters.registry import check_target  # noqa: E402
from moe_gpt import MoEConfig, MoEGPT  # noqa: E402
from presets import build_config  # noqa: E402
from support import qwen_native_tokenizer  # noqa: E402
from tokenizer_utils import build_restricted_qwen_tokenizer  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


def make_cfg(target: str) -> MoEConfig:
    return MoEConfig(
        vocab_size=512, block_size=32, n_layer=2, d_model=32, n_heads=4,
        head_dim=8, n_experts=4, top_k=2, expert_d_ff=16,
        model_family="dense_attention", dense_target=target, dense_d_ff=48,
        position_type="rope" if target == "qwen2" else "learned",
        rms_norm=target == "qwen2", attn_out_bias=target == "gpt2",
        shared_expert_gate=True, expert_renorm=False)


def write_tokenizer_json(path: Path, vocab_size: int):
    vocab = {f"t{i}": i for i in range(vocab_size - 1)}
    added = [{"id": vocab_size - 1, "content": "<|endoftext|>",
              "special": True, "single_word": False, "lstrip": False,
              "rstrip": False, "normalized": False}]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "added_tokens": added}))


def run_export(ckpt: Path, out: Path, data_dir: Path, tokenizer_json=None,
               tokenizer="gpt2"):
    cmd = [sys.executable, str(ROOT / "scripts" / "export_hf.py"),
           "--ckpt", str(ckpt), "--out", str(out),
           "--data-dir", str(data_dir), "--tokenizer", tokenizer]
    if tokenizer_json is None:
        cmd.append("--no-tokenizer")
    else:
        cmd += ["--tokenizer-json", str(tokenizer_json)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr[-3000:])
        raise SystemExit(f"HF export failed ({r.returncode})")


def check_roundtrip(tmp: Path, target: str, tokenizer: bool):
    cfg = make_cfg(target)
    assert not check_target("hf_safetensors", cfg)
    torch.manual_seed(11)
    model = MoEGPT(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (2, 16))
    with torch.no_grad():
        ref = model(idx)[0]

    ckpt = tmp / f"hf-{target}-{int(tokenizer)}.pt"
    torch.save({"config": vars(cfg), "model_state": model.state_dict(),
                "step": 9}, ckpt)
    data_dir = tmp / "hf-data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "meta.json").write_text(json.dumps(
        {"tokenizer": "gpt2", "vocab_size": cfg.vocab_size,
         "eot_token_id": cfg.vocab_size - 1}))
    tokenizer_json = None
    if tokenizer:
        tokenizer_json = data_dir / "tokenizer.json"
        write_tokenizer_json(tokenizer_json, cfg.vocab_size)
    out = tmp / f"hf-{target}-{int(tokenizer)}"
    run_export(ckpt, out, data_dir, tokenizer_json)

    for name in ("model.safetensors", "config.json", "generation_config.json"):
        assert (out / name).exists(), name
    if tokenizer:
        for name in ("tokenizer.json", "tokenizer_config.json",
                     "special_tokens_map.json"):
            assert (out / name).exists(), name
        tok = AutoTokenizer.from_pretrained(str(out), local_files_only=True)
        assert len(tok) == cfg.vocab_size, len(tok)

    hf = AutoModelForCausalLM.from_pretrained(str(out), local_files_only=True).eval()
    with torch.no_grad():
        got = hf(idx).logits
    diff = (got - ref).abs().max().item()
    tol = 1e-3 if target == "gpt2" else 1e-5
    assert diff < tol, (target, diff)
    print(f"PASS: HF {target} safetensors round-trip max|dlogit|={diff:.6f}")


def check_restricted_qwen_export(tmp: Path):
    native = ROOT / "data" / "datasets" / "qwen-test" / "tokenizer.json"
    if not native.exists():
        native = tmp / "qwen-native-tokenizer.json"
        native.write_text(json.dumps(qwen_native_tokenizer(), ensure_ascii=False))
    restricted = tmp / "qwen-restricted.json"
    info = build_restricted_qwen_tokenizer(native, restricted, 50_257)
    assert info["eot_token_id"] == 50_256
    assert info["retained_added_token_count"] == 22

    cfg = make_cfg("qwen2")
    cfg.vocab_size = 50_257
    assert not check_target("hf_safetensors", cfg)
    torch.manual_seed(7)
    model = MoEGPT(cfg).eval()
    idx = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        ref = model(idx)[0]

    ckpt = tmp / "restricted-qwen.pt"
    torch.save({"config": vars(cfg), "model_state": model.state_dict(),
                "step": 9}, ckpt)
    data_dir = tmp / "restricted-qwen-data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "meta.json").write_text(json.dumps({
        "tokenizer": "qwen2-restricted", "vocab_size": cfg.vocab_size,
        "eot_token_id": 50_256, "restricted_vocab": True,
        "native_vocab_size": info["native_vocab_size"],
        "restriction_version": info["restriction_version"],
        "tokenizer_sha256": info["tokenizer_sha256"]}))
    out = tmp / "restricted-qwen-hf"
    run_export(ckpt, out, data_dir, restricted, "qwen2-restricted")

    tok = AutoTokenizer.from_pretrained(str(out), local_files_only=True)
    assert len(tok) == 50_257, len(tok)
    assert tok.convert_tokens_to_ids("<|endoftext|>") == 50_256
    hf = AutoModelForCausalLM.from_pretrained(str(out), local_files_only=True).eval()
    with torch.no_grad():
        got = hf(idx).logits
    diff = (got - ref).abs().max().item()
    assert diff < 1e-5, diff
    print(f"PASS: HF qwen2-restricted round-trip max|dlogit|={diff:.6f}")


def make_moe_cfg(**over) -> MoEConfig:
    base = dict(
        vocab_size=512, block_size=32, n_layer=2, d_model=32, n_heads=4,
        head_dim=8, n_experts=4, top_k=2, expert_d_ff=16,
        n_shared_experts=1, shared_d_ff=24,
        model_family="moe_attention", position_type="rope",
        rms_norm=True, shared_expert_gate=True, attn_out_bias=False,
        expert_renorm=False)
    base.update(over)
    return MoEConfig(**base)


def run_check_only(ckpt: Path):
    cmd = [sys.executable, str(ROOT / "scripts" / "export_hf.py"),
           "--ckpt", str(ckpt), "--check-only"]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)


def check_moe_roundtrip(tmp: Path):
    from transformers import Qwen2MoeForCausalLM

    cfg = make_moe_cfg()
    assert not check_target("hf_safetensors", cfg), \
        check_target("hf_safetensors", cfg)
    torch.manual_seed(13)
    model = MoEGPT(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (2, 12))
    with torch.no_grad():
        ref = model(idx)[0]

    ckpt = tmp / "hf-qwen2moe.pt"
    torch.save({"config": vars(cfg), "model_state": model.state_dict(),
                "step": 3}, ckpt)
    data_dir = tmp / "moe-data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "meta.json").write_text(json.dumps(
        {"tokenizer": "gpt2", "vocab_size": cfg.vocab_size,
         "eot_token_id": cfg.vocab_size - 1}))
    out = tmp / "hf-qwen2moe"
    run_export(ckpt, out, data_dir, None)

    for name in ("model.safetensors", "config.json", "generation_config.json"):
        assert (out / name).exists(), name
    hf = AutoModelForCausalLM.from_pretrained(
        str(out), local_files_only=True).eval()
    assert isinstance(hf, Qwen2MoeForCausalLM), type(hf)
    with torch.no_grad():
        got = hf(idx).logits
    diff = (got - ref).abs().max().item()
    assert diff < 1e-5, diff
    print(f"PASS: HF qwen2moe round-trip max|dlogit|={diff:.6f}")


def check_moe_blockers(tmp: Path):
    good = make_moe_cfg()
    assert not check_target("hf_safetensors", good), \
        check_target("hf_safetensors", good)
    cases = {
        "renorm": make_moe_cfg(expert_renorm=True),
        "shared": make_moe_cfg(n_shared_experts=2),
        "big": make_moe_cfg(n_big_experts=1, big_d_ff=8),
        "attn_bias": make_moe_cfg(attn_out_bias=True),
        "rope_scale": make_moe_cfg(rope_scale=2.0),
        "position": make_moe_cfg(position_type="learned"),
        "mamba": make_moe_cfg(mixer_type="mamba"),
    }
    markers = {"renorm": "renorm", "shared": "shared expert",
               "big": "mixed expert sizes", "attn_bias": "out-proj bias",
               "rope_scale": "rope_scale", "position": "position_type",
               "mamba": "mixer_type"}
    for label, cfg in cases.items():
        reasons = " | ".join(check_target("hf_safetensors", cfg))
        assert markers[label] in reasons, (label, reasons)

    ckpt_good = tmp / "moe-check-good.pt"
    torch.save({"config": vars(good),
                "model_state": MoEGPT(good).state_dict(), "step": 1},
               ckpt_good)
    r = run_check_only(ckpt_good)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "[ok" in r.stdout, r.stdout

    bad = make_moe_cfg(expert_renorm=True)
    ckpt_bad = tmp / "moe-check-bad.pt"
    torch.save({"config": vars(bad),
                "model_state": MoEGPT(bad).state_dict(), "step": 1},
               ckpt_bad)
    r = run_check_only(ckpt_bad)
    assert r.returncode != 0, r.stdout + r.stderr
    assert "renorm" in (r.stdout + r.stderr)
    print("PASS: HF qwen2moe blockers and --check-only")


def main():
    legacy = build_config("demo")
    assert check_target("hf_safetensors", legacy)
    hybrid = build_config("mamba-demo")
    reasons = " | ".join(check_target("hf_safetensors", hybrid))
    assert "checkpoint-only" in reasons or "model_family" in reasons, reasons

    with tempfile.TemporaryDirectory(prefix="hf-parity-") as td:
        tmp = Path(td)
        check_roundtrip(tmp, "qwen2", False)
        check_roundtrip(tmp, "gpt2", False)
        check_roundtrip(tmp, "gpt2", True)
        check_restricted_qwen_export(tmp)
        check_moe_roundtrip(tmp)
        check_moe_blockers(tmp)
    print("ALL HF SAFETENSORS CHECKS PASSED")


if __name__ == "__main__":
    main()
