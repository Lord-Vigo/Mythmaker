"""Export a trained checkpoint to a llama.cpp-compatible GGUF.

Supported targets: legacy `qwen2moe`, dense `qwen2`, dense `gpt2`, and
explicit-only experimental `gpt2moe`. The target is inferred from the
checkpoint unless --target is supplied.
See scripts/gguf_writer.py and scripts/exporters/ for tensor mappings.

CLI:
    python scripts/export_gguf.py --ckpt models/checkpoints/ssd-run1.pt
    python scripts/export_gguf.py --ckpt ... --target gguf_gpt --quant f16
    python scripts/export_gguf.py --ckpt ... --check-only

The run's `runs/<run>/config.json` supplies the dataset dir and tokenizer
name; `data/.../tokenizer.json` (snapshotted by preprocess.py) supplies
token strings and merges, so no network access is needed.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "models"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from exporters.registry import check_target, target_label, writer_for  # noqa: E402
from runnable_spec import checkpoint_export_errors  # noqa: E402
from moe_gpt import MoEGPT, MoEConfig  # noqa: E402

CKPT_DIR = PROJECT_ROOT / "models" / "checkpoints"
RUNS_DIR = PROJECT_ROOT / "runs"
GGUF_DIR = PROJECT_ROOT / "models" / "gguf"
DEFAULT_DATA = PROJECT_ROOT / "data" / "processed"
GGUF_TARGETS = ("gguf_qwen2moe", "gguf_qwen2_dense", "gguf_gpt",
                "gguf_gpt2moe")


from dataset_artifacts import export_data_defaults, read_dict as read_json_dict


def _run_config(ckpt_path: Path) -> dict:
    """Best-effort run snapshot: models/checkpoints/<run>.pt -> runs/<run>/."""
    return read_json_dict(RUNS_DIR / ckpt_path.stem / "config.json") or {}


def _meta(data_dir: Path) -> dict:
    return export_data_defaults(data_dir)["meta"]


def main():
    p = argparse.ArgumentParser(
        description="Export a checkpoint to GGUF (qwen2moe) for "
                    "InferSSD/LM Studio/Ollama.")
    p.add_argument("--ckpt", required=True,
                   help="checkpoint path (models/checkpoints/<run>.pt)")
    p.add_argument("--target", choices=GGUF_TARGETS, default=None,
                   help="GGUF target (default: inferred from checkpoint "
                        "dense_target, else qwen2moe)")
    p.add_argument("--out", help="output .gguf path "
                                  "(default: models/gguf/<run>-<quant>.gguf)")

    p.add_argument("--quant", choices=["q8_0", "f16", "f32"], default="q8_0",
                   help="tensor quantization (default q8_0)")
    p.add_argument("--name", help="general.name metadata "
                                  "(default: output file stem)")
    p.add_argument("--data-dir", help="dataset dir with tokenizer.json + "
                                      "meta.json (default: from run config)")
    p.add_argument("--tokenizer-json", help="explicit tokenizer.json path")
    p.add_argument("--tokenizer",
                   choices=["gpt2", "qwen2", "qwen2-restricted", "custom-bpe"],
                   help="tokenizer family (default: run config / meta.json)")
    p.add_argument("--eot-id", type=int,
                   help="end-of-text token id (default: meta.json)")
    p.add_argument("--chat-template",
                   help="file with a jinja chat template to embed")
    p.add_argument("--no-tokenizer", action="store_true",
                   help="skip tokenizer metadata (tensor-only debugging)")
    p.add_argument("--check-only", action="store_true",
                   help="validate the architecture and exit")
    args = p.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_absolute():
        cand = PROJECT_ROOT / ckpt_path
        ckpt_path = cand if cand.exists() else CKPT_DIR / ckpt_path
    if not ckpt_path.exists():
        p.error(f"checkpoint not found: {ckpt_path}")
    run_cfg = _run_config(ckpt_path)
    data_dir = Path(args.data_dir or run_cfg.get("data_dir") or DEFAULT_DATA)
    meta = _meta(data_dir)
    tok_name = args.tokenizer or run_cfg.get("tokenizer") or \
        meta.get("tokenizer") or "gpt2"
    eot_id = args.eot_id if args.eot_id is not None else \
        meta.get("eot_token_id")
    tok_json = Path(args.tokenizer_json) if args.tokenizer_json else \
        data_dir / "tokenizer.json"

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    export_errors = checkpoint_export_errors(ckpt)
    if export_errors:
        for msg in export_errors:
            print(f"[fail] {msg}")
        return 1
    cfg = MoEConfig(**ckpt["config"])
    if args.target:
        target = args.target
    elif cfg.dense_target == "gpt2":
        target = "gguf_gpt"
    elif cfg.dense_target == "qwen2":
        target = "gguf_qwen2_dense"
    else:
        target = "gguf_qwen2moe"
    problems = check_target(target, cfg)
    if problems:
        for msg in problems:
            print(f"[fail] {msg}")
        print(f"[fail] {target_label(target)} export is blocked - see "
              "docs/model-builder-blueprint-plan.md")
        return 1
    if target == "gguf_qwen2moe":
        ok_msg = (f"qwen2moe-compatible architecture ({cfg.n_layer}L, "
                  f"{cfg.n_experts}x{cfg.expert_d_ff} experts, "
                  f"top-{cfg.top_k}, shared {cfg.shared_d_ff})")
    elif target == "gguf_gpt2moe":
        ok_msg = (f"experimental GPT-2 MoE architecture ({cfg.n_layer}L, "
                  f"{cfg.n_experts}x{cfg.expert_d_ff} experts, "
                  f"top-{cfg.top_k}, shared {cfg.shared_d_ff})")
    else:
        ok_msg = (f"dense {cfg.dense_target}-compatible architecture "
                  f"({cfg.n_layer}L, d_ff="
                  f"{cfg.dense_d_ff or cfg.shared_d_ff})")
    print(f"[ok  ] {ok_msg}")
    if args.check_only:
        return 0
    if not args.no_tokenizer:
        if not tok_json.exists():
            print(f"[fail] {tok_json} missing - run preprocess.py with the "
                  f"same tokenizer (it snapshots tokenizer.json) or pass "
                  f"--tokenizer-json")
            return 1
        if tok_name not in ("gpt2", "qwen2", "qwen2-restricted", "custom-bpe"):
            print(f"[fail] unsupported tokenizer {tok_name!r}")
            return 1
        if target == "gguf_gpt" and tok_name != "gpt2":
            print(f"[fail] {target_label(target)} needs the gpt2 tokenizer "
                  f"(got {tok_name!r})")
            return 1
        if target == "gguf_gpt2moe" and tok_name in ("qwen2", "qwen2-restricted"):
            print(f"[fail] {target_label(target)} rejects Qwen tokenizers; "
                  "use gpt2 or custom-bpe")
            return 1
        if tok_name == "custom-bpe" and eot_id is None:
            print("[fail] custom-bpe needs --eot-id or meta.json eot_token_id")
            return 1

    model = MoEGPT(cfg).eval()
    model.load_state_dict(ckpt["model_state"])
    params = sum(t.numel() for t in model.parameters())
    print(f"[ckpt] {ckpt_path.name} step={ckpt.get('step')} "
          f"params={params/1e9:.3f}B vocab={cfg.vocab_size} "
          f"tokenizer={tok_name}")
    tag = {"gguf_qwen2moe": "", "gguf_qwen2_dense": "-qwen2",
           "gguf_gpt": "-gpt2", "gguf_gpt2moe": "-gpt2moe"}[target]
    out = Path(args.out) if args.out else \
        GGUF_DIR / f"{ckpt_path.stem}{tag}-{args.quant}.gguf"
    template = None
    if args.chat_template:
        template = Path(args.chat_template).read_text()
    try:
        stats = writer_for(target)(
            model, cfg, out, quant=args.quant, name=args.name,
            tokenizer_json=None if args.no_tokenizer else tok_json,
            tok_name=tok_name, eot_id=eot_id, chat_template=template)
    except ValueError as e:
        print(f"[fail] {e}")
        return 1
    print(f"[done] {stats['path']} | {stats['tensors']} tensors | "
          f"{stats['size_bytes']/2**20:.2f} MiB | {stats['quant']}")
    if target == "gguf_gpt2moe":
        print("[next] a custom GPT-2 MoE llama.cpp runtime is required; "
              "stock llama.cpp, LM Studio and Ollama cannot load this file")
    else:
        print(f"[next] serve {target_label(target)} with llama.cpp-compatible "
              "runtimes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
