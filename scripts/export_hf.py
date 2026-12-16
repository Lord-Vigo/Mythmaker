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
from moe_gpt import MoEConfig, MoEGPT  # noqa: E402

CKPT_DIR = PROJECT_ROOT / "models" / "checkpoints"
RUNS_DIR = PROJECT_ROOT / "runs"
HF_DIR = PROJECT_ROOT / "models" / "hf"
DEFAULT_DATA = PROJECT_ROOT / "data" / "processed"
TARGET = "hf_safetensors"


from dataset_artifacts import export_data_defaults, read_dict as read_json_dict


def _run_config(ckpt_path: Path) -> dict:
    return read_json_dict(RUNS_DIR / ckpt_path.stem / "config.json") or {}


def _meta(data_dir: Path) -> dict:
    return export_data_defaults(data_dir)["meta"]


def main():
    p = argparse.ArgumentParser(
        description="Export a checkpoint to an HF safetensors directory.")
    p.add_argument("--ckpt", required=True,
                   help="checkpoint path (models/checkpoints/<run>.pt)")
    p.add_argument("--out", help="output directory "
                                  "(default: models/hf/<run>)")
    p.add_argument("--data-dir", help="dataset dir with tokenizer.json + "
                                      "meta.json (default: from run config)")
    p.add_argument("--tokenizer-json", help="explicit tokenizer.json path")
    p.add_argument("--tokenizer", choices=["gpt2", "qwen2", "qwen2-restricted"],
                   help="tokenizer family (default: run config / meta.json)")
    p.add_argument("--eot-id", type=int,
                   help="end-of-text token id (default: meta.json)")
    p.add_argument("--chat-template",
                   help="file with a jinja chat template to embed")
    p.add_argument("--no-tokenizer", action="store_true",
                   help="skip tokenizer files (weights/config only)")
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

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    export_errors = checkpoint_export_errors(ckpt)
    if export_errors:
        for msg in export_errors:
            print(f"[fail] {msg}")
        return 1
    cfg = MoEConfig(**ckpt["config"])
    problems = check_target(TARGET, cfg)
    if problems:
        for msg in problems:
            print(f"[fail] {msg}")
        print(f"[fail] {target_label(TARGET)} export is blocked - see "
              "docs/model-builder-blueprint-plan.md")
        return 1
    if cfg.model_family == "moe_attention":
        print(f"[ok  ] qwen2moe-compatible MoE architecture "
              f"({cfg.n_layer}L, {cfg.n_experts} experts, top-{cfg.top_k})")
    else:
        print(f"[ok  ] dense {cfg.dense_target}-compatible architecture "
              f"({cfg.n_layer}L, d_ff={cfg.dense_d_ff or cfg.shared_d_ff})")
    if args.check_only:
        return 0

    tok_name = args.tokenizer or run_cfg.get("tokenizer") or \
        meta.get("tokenizer") or "gpt2"
    if tok_name not in ("gpt2", "qwen2", "qwen2-restricted"):
        p.error(f"unsupported tokenizer {tok_name!r} for HF export")
    eot_id = args.eot_id if args.eot_id is not None else \
        meta.get("eot_token_id")
    tok_json = Path(args.tokenizer_json) if args.tokenizer_json else \
        data_dir / "tokenizer.json"
    if not args.no_tokenizer and not tok_json.exists():
        print(f"[fail] {tok_json} missing - run preprocess.py with the "
              f"same tokenizer or pass --tokenizer-json, or use "
              f"--no-tokenizer")
        return 1

    model = MoEGPT(cfg).eval()
    model.load_state_dict(ckpt["model_state"], strict=True)
    out = Path(args.out) if args.out else HF_DIR / ckpt_path.stem
    template = None
    if args.chat_template:
        template = Path(args.chat_template).read_text()
    try:
        stats = writer_for(TARGET)(
            model, cfg, out, tokenizer_json=None if args.no_tokenizer else tok_json,
            tok_name=tok_name, eot_id=eot_id, chat_template=template,
            no_tokenizer=args.no_tokenizer)
    except (ValueError, RuntimeError) as e:
        print(f"[fail] {e}")
        return 1
    print(f"[done] {stats['path']} | {stats['tensors']} tensors | "
          f"{stats['size_bytes']/2**20:.2f} MiB | {TARGET}")
    print(f"[next] load {target_label(TARGET)} with "
          "transformers.AutoModelForCausalLM.from_pretrained")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
