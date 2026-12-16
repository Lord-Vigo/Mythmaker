"""Train the from-scratch MoE-GPT (v2) on data/processed/*.bin (next-token).

Features:
  - AdamW-style optimizers: plain Adam, bf16-state Adam, or int8 blockwise
    state Adam (10 B/param total: fp32 params+grads + 2 int8 moment tensors)
  - Decoupled weight decay (default 0.1) + warmup & cosine LR schedule
  - Device selection via --device auto|cpu|cuda (auto prefers CUDA when usable)
  - Mixed precision via --amp: fp16 + GradScaler on CUDA; on CPU defaults to
    fp32 because this machine lacks AVX512-BF16/AMX (low-precision kernels
    measure ~100x slower than fp32, incl. all backward matmuls)
  - Gradient checkpointing (per transformer block, non-reentrant) +
    chunked checkpointed cross-entropy (logits never fully materialized)
  - Losses: next-token CE + Switch-style MoE load-balancing aux + router
    z-loss (ST-MoE), all with standard autograd
  - SSD-native knobs (default off; see docs/ssd-native.md): StickyMoE
    routing-locality loss (soft lambda + windowed anchor), Edge0-style
    prerouter routing-prediction loss, RMSNorm (GGUF-exportable), big
    experts, and routing telemetry (switch rate / utilization / LRU
    replay cache-hit simulation) logged to metrics.jsonl at every eval
  - --resume for checkpoint continuation and YaRN context extension
    (--block-size + --rope-scale move up the 256 -> 128k ladder)

Presets (v2: SwiGLU experts + RoPE, explicit capacity knobs per preset):
  spec     : 24 layers, 60 experts, top_k 4 -> 1.324B params, ~12.3 GiB int8
             states: batch 1 only on this 15 GiB machine (batch 2 OOMs).
  spec32   : 24 layers, 32 experts -> 795M params; ~7.4 GiB int8 states,
             trains at batch 4 (~30 tok/s) on this CPU.
  spec8    : 8 layers, 128 experts, 16 heads, top_k 8, d_ff 384,
             2x384 shared -> 1.313B params, ~180M active/token; wide-shallow
              bet. ~12.2 GiB int8 states: batch 1 only here (~11 tok/s);
              batch 2 OOMs.
  demo     : 4 layers -> 264M params, quick CPU tests.
  ssd      : SSD-native wide-shallow: 8L, 128+2 experts d_ff 192,
             top_k 8, RMSNorm + sticky λ0.05 -> 0.71B / 143M active.
  ssd-big  : 12L, 192+2 experts d_ff 256 -> 1.95B / 218M active.
  mamba-demo/hybrid-demo/parallel-demo : experimental checkpoint-only
             sequence-mixer lab (no GGUF/HF export path yet).
"""

import argparse
import contextlib
import hashlib
import gc
import json
import math
import os
import pickle
import re
import resource
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR.parent / "models"))

from data_loader import DATA_DIR, get_batch
from dataset_artifacts import (check_bin_ids as check_dataset_bin_ids,
                               meta_state as read_dataset_meta,
                               read_dict as read_json_dict,
                               validate_dataset_for_training,
                               validate_resume_compatibility)
from run_launch import resolve_run_device
from runnable_spec import (CHECKPOINT_METADATA_KEY, apply_module_plan,
                           checkpoint_metadata_from_spec,
                           checkpoint_resume_errors, normalize_training_plan,
                           runnable_spec_from_config)
import component_runtime
from run_protocol import atomic_write_json, clear_control, read_control, write_status
from moe_gpt import (DENSE_TARGETS, MAMBA_COMBINES, MAMBA_NORMS, MIXER_TYPES,
                     MODEL_FAMILIES, POSITION_TYPES, AdamBF16States,
                     AdamInt8States, MoEConfig, MoEGPT, configure_optimizer,
                     defer_owned_state, materialize_owned_states,
                     owns_mutable_state, resolve_mixer_plan, summarize)



from device_support import DEVICE_CHOICES, device_name, resolve_device
from presets import PRESETS, build_config

CHECKPOINT_DIR = SCRIPTS_DIR.parent / "models" / "checkpoints"
METRICS_SCHEMA = 3
CHECKPOINT_SCHEMA_VERSION = 1


def checkpoint_payload(*, cfg: MoEConfig, spec: dict | None, model, optimizer,
                       step: int, losses: list[float]) -> dict:
    """Checkpoint payload with the additive resolved runtime metadata.

    The metadata records the resolved Module/component plan, compiler versions
    and fingerprint so a future resume can refuse silently-wrong runtimes.
    Legacy checkpoints simply lack the key and keep loading.
    """
    payload = {
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model_state": model.state_dict(),
        "config": vars(cfg),
        "optimizer_state": optimizer.state_dict(),
        "step": step,
        "losses": losses,
    }
    if spec is not None:
        payload[CHECKPOINT_METADATA_KEY] = checkpoint_metadata_from_spec(spec)
    return payload


def compute_total_loss(*, spec: dict | None, ce, aux, z, sticky, anchor, prerouter,
                       aux_coef: float, z_coef: float, sticky_coef: float,
                       anchor_coef: float, prerouter_coef: float):
    """Apply the resolved training plan's total-loss binding.

    Config-driven coeffs remain the source unless the plan pins explicit numeric
    coefficients. Absent phase-b plan preserves legacy behavior.
    """
    plan = normalize_training_plan((spec or {}).get("training_plan"))
    terms = ((plan.get("total_loss") or {}).get("terms") or {})
    def coef(name, default):
        term = terms.get(name) or {}
        if isinstance(term.get("coef"), (int, float)):
            return float(term["coef"])
        return float(default)
    return (ce
            + coef("aux", aux_coef) * aux
            + coef("z", z_coef) * z
            + coef("sticky", sticky_coef) * sticky
            + coef("anchor", anchor_coef) * anchor
            + coef("prerouter", prerouter_coef) * prerouter)


def seed_chart_history(run_dir: Path, resume: str | None,
                       runs_dir: Path) -> str | None:
    """Copy a resumed run's chart history forward into the new run directory.

    The source run's own history (if it was itself a resume) comes first,
    followed by its live metrics. Malformed or partial lines are skipped.
    Returns the source run name when a history file was written.
    """
    if not resume:
        return None
    source_run = Path(resume).stem
    if source_run == run_dir.name:
        return None
    source_dir = runs_dir / source_run
    if not source_dir.is_dir():
        return None
    lines = []
    for name in ("history.jsonl", "metrics.jsonl"):
        path = source_dir / name
        if not path.exists():
            continue
        for line in path.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                json.loads(line)
            except json.JSONDecodeError:
                continue
            lines.append(line)
    if not lines:
        return None
    tmp = run_dir / "history.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, run_dir / "history.jsonl")
    return source_run
_STATUS_PATH: Path | None = None


def clamp_ce_chunk(value) -> int | None:
    return None if value is None else max(1, int(value))


def sample_indices(numel: int, limit: int) -> torch.Tensor:
    if numel <= limit:
        return torch.arange(numel)
    ix = torch.linspace(0, numel - 1, limit, dtype=torch.float64)
    return ix.long().clamp_(0, numel - 1)



def record_fatal(status_path: Path | None, exc: BaseException) -> None:
    if status_path is None:
        return
    try:
        try:
            state = json.loads(status_path.read_text())
            if not isinstance(state, dict):
                state = {}
        except (OSError, json.JSONDecodeError):
            state = {}
        state.update(status="dead", step=state.get("step", 0),
                     pid=os.getpid(), t=time.time(),
                     error=f"{type(exc).__name__}: {exc}")
        tmp = status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state))
        os.replace(tmp, status_path)
    except OSError:
        pass


def rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # KB -> GiB


def vm_rss_gib() -> float:
    """Current resident set (ru_maxrss above is a lifetime peak)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return float("nan")


def optimizer_states_gib(optimizer) -> float:
    n = 0
    for group in optimizer.param_groups:
        for p in group["params"]:
            for v in optimizer.state[p].values():
                if torch.is_tensor(v):
                    n += v.numel() * v.element_size()
    return n / 2**30


def load_optimizer_state(optimizer, saved: dict) -> None:
    """Restore optimizer state without mutating mmap-backed tensors.

    torch.optim.Optimizer.load_state_dict casts every floating state tensor
    to the param's dtype (fp32 here), which converts the int8 quantized
    moments into 4x fp32 copies (~5.9 GiB anon instead of ~1.5 GiB) and
    OOM-kills resumed runs. This loader keeps tensors exactly as saved: int8
    tuples stay file-backed because they are read-only, while mutable float
    moments are deferred and copied into owned buffers on the first step.
    Tensors are also moved to the parameter's device, so checkpoints saved on
    CPU resume on CUDA (and vice versa).
    """
    groups = optimizer.param_groups
    saved_groups = saved["param_groups"]
    if len(groups) != len(saved_groups):
        raise ValueError(f"param_groups mismatch: {len(groups)} vs "
                         f"{len(saved_groups)}")
    saved_state = saved["state"]
    for g, sg in zip(groups, saved_groups):
        if len(g["params"]) != len(sg["params"]):
            raise ValueError("param count mismatch within a group")
        for p, idx in zip(g["params"], sg["params"]):
            s = saved_state.get(idx)
            if not s:
                continue
            st = {}
            for k, v in s.items():
                if isinstance(v, torch.Tensor):
                    if owns_mutable_state(k, v):
                        st[k] = v
                        defer_owned_state(optimizer, p, k, v)
                    else:
                        if v.device != p.device:
                            v = v.to(p.device)
                        st[k] = v
                elif isinstance(v, (list, tuple)):
                    st[k] = list(v)
                else:
                    st[k] = v
            optimizer.state[p] = st


def amp_setup(amp_mode: str, device: str):
    """Mixed-precision setup.

    auto: CUDA -> fp16 (or bf16 if supported) + GradScaler.
          CPU  -> fp32. On this CPU there is no AVX512-BF16/AMX, so bf16/fp16
          tensor kernels (including every backward matmul) run a fallback at
          ~1.5 GFLOP/s vs ~206 GFLOP/s for fp32 (~100x slower, measured).
    fp16/bf16: force that autocast dtype (with GradScaler for fp16).
    """
    if amp_mode == "off":
        return contextlib.nullcontext(), None
    if amp_mode == "auto":
        if device == "cpu":
            return contextlib.nullcontext(), None
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast(device_type=device, dtype=dtype), torch.amp.GradScaler(
            device, enabled=dtype == torch.float16
        )
    dtype = torch.float16 if amp_mode == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler(device, enabled=dtype == torch.float16)
    return torch.autocast(device_type=device, dtype=dtype), scaler


def lr_at(step: int, peak_lr: float, warmup: int, total: int,
          min_ratio: float = 0.1) -> float:
    """Linear warmup -> cosine decay to peak_lr * min_ratio."""
    if step < warmup:
        return peak_lr * (step + 1) / warmup
    if total <= warmup:
        return peak_lr
    progress = (step - warmup) / (total - warmup)
    return peak_lr * (min_ratio + (1 - min_ratio)
                      * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))


def main():
    global _STATUS_PATH
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=PRESETS, default="demo")
    p.add_argument("--summary-only", action="store_true",
                   help="Print architecture summary and parameter counts, then exit.")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--block-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1,
                   help="Cosine decay floor as a fraction of --lr.")
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.1,
                   help="Decoupled (AdamW-style) weight decay.")
    p.add_argument("--z-loss-coef", type=float, default=None,
                   help="Router z-loss coefficient (default: config value 1e-3).")
    p.add_argument("--aux-loss-coef", type=float, default=None,
                   help="MoE load-balancing aux-loss coefficient "
                        "(default: config value 1e-2).")
    p.add_argument("--sticky-loss-coef", type=float, default=None,
                   help="StickyMoE soft routing-consistency coefficient "
                        "(default: config value, 0 = off). Wins on resume.")
    p.add_argument("--sticky-window", type=int, default=None,
                   help="Windowed-anchor (soft-hard) window size; 0 = off "
                        "(default: config value).")
    p.add_argument("--sticky-anchor-coef", type=float, default=None,
                   help="Windowed-anchor loss weight (default: config value).")
    p.add_argument("--prerouter-loss-coef", type=float, default=None,
                   help="Prerouter routing-prediction CE weight "
                        "(default: config value).")
    p.add_argument("--cache-experts", type=int, default=None,
                   help="Routing telemetry: simulate a per-layer LRU cache of "
                        "this many experts over each eval batch and log the "
                        "hit rate (default: ~12.5%% of the routed pool; "
                        "0 disables the simulator).")
    p.add_argument("--telemetry-detail", choices=["off", "compact", "full"],
                   default="compact",
                   help="Dashboard telemetry level; full adds attention samples.")
    p.add_argument("--telemetry-every", type=int, default=0,
                   help="Log a telemetry frame every N steps (0 = eval cadence).")
    p.add_argument("--telemetry-grad-samples", type=int, default=4096,
                   help="Max gradient samples per parameter tensor for quantiles.")
    p.add_argument("--telemetry-attn-tokens", type=int, default=64,
                   help="Token window for attention samples (full detail only).")
    p.add_argument("--dropout", type=float, default=None,
                   help="Override dropout probability (default: config value, "
                        "usually 0); applies to fresh runs and resumes alike.")
    p.add_argument("--int8-states", action="store_true",
                   help="Store Adam moments blockwise-quantized to int8 "
                        "(10 B/param total) instead of fp32 (16 B/param) or "
                        "--adam-states-dtype bf16 (12 B/param).")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", choices=DEVICE_CHOICES, default="auto",
                   help="Execution device: auto (CUDA when available, else CPU), "
                        "cpu, or cuda. Default: auto.")
    p.add_argument("--amp", choices=["auto", "fp16", "bf16", "off"], default="auto",
                   help="Mixed-precision autocast mode. 'auto' uses fp16+GradScaler "
                        "on CUDA and fp32 on CPU (see amp_setup docstring).")
    p.add_argument("--no-grad-ckpt", action="store_true")
    p.add_argument("--ce-chunk", type=int, default=None,
                   help="Override chunked cross-entropy chunk size in tokens "
                        "(default 2048; smaller caps logits memory further).")
    p.add_argument("--save", action="store_true", help="Save final checkpoint.")
    p.add_argument("--adam-states-dtype", choices=["fp32", "bf16"], default="fp32",
                   help="Store Adam exp_avg/exp_avg_sq in bf16 (custom AdamBF16States), "
                        "reducing optimizer-state memory; params/grads stay fp32. "
                        "Ignored when --int8-states is set.")
    p.add_argument("--resume", default=None,
                   help="Checkpoint path to continue from (see also --block-size "
                        "and --rope-scale for YaRN context extension).")
    p.add_argument("--data-dir", default=None,
                   help="Dataset directory with train.bin/val.bin/meta.json "
                        "(default: data/processed; dashboard datasets live in "
                        "data/datasets/<name>).")
    p.add_argument("--rope-scale", type=float, default=None,
                   help="Override rope_scale (target_ctx/train_ctx) for staged "
                        "context extension, e.g. --block-size 1024 --rope-scale 4.")
    p.add_argument("--run-name", default=None,
                   help="Run directory name under runs/. Default: <preset>-<timestamp>.")
    p.add_argument("--eval-every", type=int, default=50,
                   help="Evaluate a val batch every N steps and log it (0 = off).")
    p.add_argument("--eval-batches", type=int, default=1,
                   help="Average each val eval over this many batches (less noise).")
    p.add_argument("--sample-every", type=int, default=0,
                   help="Generate a short sample every N steps (0 = end of run only).")
    p.add_argument("--save-every", type=int, default=0,
                   help="Rolling checkpoint every N steps; enables spike rollback.")
    p.add_argument("--spike-factor", type=float, default=2.0,
                   help="Loss-spike tripwire: auto-rollback when train CE exceeds "
                        "this multiple of the rolling 20-step median "
                        "(0 disables detection).")
    for flag, key, hlp in (
            ("--d-model", "d_model", "residual width"),
            ("--n-layer", "n_layer", "transformer block count"),
            ("--n-heads", "n_heads", "attention head count"),
            ("--head-dim", "head_dim", "attention width per head"),
            ("--n-experts", "n_experts", "routed experts per block"),
            ("--top-k", "top_k", "experts active per token"),
            ("--expert-d-ff", "expert_d_ff", "SwiGLU hidden width per expert"),
            ("--n-shared-experts", "n_shared_experts",
             "always-on shared experts (0 = pure routed)"),
            ("--shared-d-ff", "shared_d_ff", "SwiGLU width of shared experts"),
            ("--n-big-experts", "n_big_experts",
             "experimental: big experts at pool indices [0, n_big)"),
            ("--big-d-ff", "big_d_ff", "SwiGLU width of big experts"),
             ("--prerouter-hidden", "prerouter_hidden",
              "prerouter head hidden width (0 = no heads)"),
             ("--mamba-d-state", "mamba_d_state",
              "experimental: Mamba SSM state width"),
             ("--mamba-d-conv", "mamba_d_conv",
              "experimental: Mamba depthwise conv width"),
             ("--mamba-expand", "mamba_expand",
              "experimental: Mamba inner-width multiplier"),
             ("--mamba-dt-rank", "mamba_dt_rank",
              "experimental: Mamba dt low-rank (0 = auto)")):
        p.add_argument(flag, type=int, default=None,
                       help=f"Architecture override (default: preset {key}); "
                             f"ignored when --resume is set.")
    p.add_argument("--model-family", choices=MODEL_FAMILIES, default=None,
                   help="Experimental profile family override; ignored on resume.")
    p.add_argument("--mixer-type", choices=MIXER_TYPES, default=None,
                   help="Sequence mixer: attention, mamba, hybrid, parallel; "
                        "ignored on resume.")
    p.add_argument("--mixer-pattern", default=None,
                   help="Hybrid layer pattern, e.g. AMAMA or A,M,A,M,A; "
                        "ignored on resume.")
    p.add_argument("--mamba-norm", choices=MAMBA_NORMS, default=None,
                   help="Experimental Mamba input norm; ignored on resume.")
    p.add_argument("--mamba-parallel-combine", choices=MAMBA_COMBINES,
                    default=None, help="Parallel mixer combine mode; ignored on resume.")
    p.add_argument("--dense-target", choices=DENSE_TARGETS, default=None,
                    help="Dense FFN/export target: qwen2 or gpt2; ignored on resume.")
    p.add_argument("--dense-d-ff", type=int, default=None,
                    help="Dense FFN hidden width (0 = target default); ignored on resume.")
    p.add_argument("--position-type", choices=POSITION_TYPES, default=None,
                    help="Position encoding: rope or learned; ignored on resume.")
    p.add_argument("--rms-norm", type=int, choices=[0, 1], default=None,


                   help="Architecture override: RMSNorm instead of LayerNorm "
                        "(required for GGUF export); ignored when --resume.")
    for flag, key, help_txt in (
            ("--shared-expert-gate", "shared_expert_gate",
             "qwen2moe mlp.shared_expert_gate (sigmoid gate on shared experts)"),
            ("--attn-out-bias", "attn_out_bias",
             "attention out-projection bias (qwen2moe has none)"),
            ("--expert-renorm", "expert_renorm",
             "renormalize top-k router weights (llama.cpp qwen2moe does not)")):
        p.add_argument(flag, type=int, choices=[0, 1], default=None,
                       help=f"Architecture override: {help_txt}; "
                            f"required for GGUF export; ignored when --resume.")
    p.add_argument("--vocab-size", type=int, default=None,
                   help="Override vocab size (default: dataset meta.json, "
                        "falling back to 50257); ignored when --resume.")
    p.add_argument("--blueprint", default=None,
                   help="Blueprint JSON sidecar to record in run config.json.")
    p.add_argument("--graph-plan", default=None,
                   help="JSON graph plan from a compiled blueprint; "
                        "builds per-layer mixers (checkpoint-only).")
    args = p.parse_args()

    arch_keys = ("d_model", "n_layer", "n_heads", "head_dim",
                 "n_experts", "top_k", "expert_d_ff",
                 "n_shared_experts", "shared_d_ff",
                 "n_big_experts", "big_d_ff", "prerouter_hidden",
                  "mamba_d_state", "mamba_d_conv", "mamba_expand",
                  "mamba_dt_rank", "dense_d_ff")

    arch = {k: v for k in arch_keys
            if (v := getattr(args, k)) is not None}
    string_keys = ("model_family", "mixer_type", "mixer_pattern",
                   "mamba_norm", "mamba_parallel_combine", "dense_target",
                   "position_type")
    arch.update({k: v for k in string_keys
                 if (v := getattr(args, k)) is not None})
    if args.rms_norm is not None:
        arch["rms_norm"] = bool(args.rms_norm)
    for key in ("shared_expert_gate", "attn_out_bias", "expert_renorm"):
        if getattr(args, key) is not None:
            arch[key] = bool(getattr(args, key))
    try:
        device = resolve_device(args.device)
    except ValueError as e:
        p.error(str(e))
    device_label = device_name(device)
    torch.manual_seed(args.seed)

    # ---- dataset selection (before build_config: vocab comes from meta.json)
    data_dir = Path(args.data_dir) if args.data_dir else DATA_DIR
    if not data_dir.is_absolute():
        data_dir = SCRIPTS_DIR.parent / data_dir
    if not (data_dir / "train.bin").exists() and not args.summary_only:
        p.error(f"--data-dir: no train.bin in {data_dir}")
    dataset_tokenizer = "gpt2"
    meta = {}
    meta_path = data_dir / "meta.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
            if meta.get("tokenizer"):
                dataset_tokenizer = meta["tokenizer"]
        except (json.JSONDecodeError, OSError, TypeError, ValueError) as e:
            print(f"[warn] unreadable {meta_path} ({e}); assuming gpt2 bins")
    try:
        meta_vs = int(meta.get("vocab_size") or 0)
    except (TypeError, ValueError):
        meta_vs = 0
    try:
        meta_eot = int(meta.get("eot_token_id") or -1)
    except (TypeError, ValueError):
        meta_eot = -1
    if meta_vs and 0 <= meta_eot >= meta_vs:
        p.error(f"dataset meta EOT {meta_eot} is outside vocab {meta_vs}")
    if args.vocab_size is not None:
        arch["vocab_size"] = args.vocab_size
        if meta_vs and meta_vs != args.vocab_size:
            p.error(f"--vocab-size {args.vocab_size} does not match dataset "
                    f"meta vocab {meta_vs}; reprocess the dataset or clear "
                    f"the override")
    elif meta_vs > 0:
        arch["vocab_size"] = meta_vs

    try:
        cfg = build_config(args.preset, args.block_size, overrides=arch or None)
    except ValueError as e:
        p.error(str(e))
    if not args.summary_only:
        try:
            validate_dataset_for_training(data_dir, cfg.vocab_size)
        except ValueError as e:
            p.error(str(e))
    elif meta_vs and cfg.vocab_size != int(meta_vs):
        p.error(f"model vocab {cfg.vocab_size} does not match dataset meta vocab {meta_vs}")
    if args.graph_plan is not None:
        try:
            apply_module_plan(cfg, args.graph_plan)
        except (TypeError, ValueError) as e:
            p.error(f"--graph-plan invalid: {e}")
    z_coef = args.z_loss_coef if args.z_loss_coef is not None else cfg.z_loss_coef
    aux_coef = (args.aux_loss_coef if args.aux_loss_coef is not None
                else cfg.aux_loss_coef)
    sticky_coef = (args.sticky_loss_coef if args.sticky_loss_coef is not None
                   else cfg.sticky_loss_coef)
    anchor_coef = (args.sticky_anchor_coef if args.sticky_anchor_coef is not None
                   else cfg.sticky_anchor_coef)
    prerouter_coef = (args.prerouter_loss_coef
                      if args.prerouter_loss_coef is not None
                      else cfg.prerouter_loss_coef)

    ckpt = None
    if args.resume:
        # mmap=True keeps checkpoint tensors file-backed (evictable) instead
        # of copying ~4.5 GiB into the heap - avoids an OOM spike while the
        # live model/optimizer are built on top. Fall back if unsupported.
        try:
            ckpt = torch.load(args.resume, mmap=True, map_location="cpu",
                              weights_only=True)
        except (RuntimeError, ValueError, TypeError, EOFError,
                pickle.UnpicklingError) as e:
            print(f"[warn] mmap load failed ({e.__class__.__name__}: {e}); "
                  f"falling back to full load")
            ckpt = torch.load(args.resume, map_location="cpu",
                              weights_only=False)
        ckpt_schema = int(ckpt.get("checkpoint_schema_version", 0) or 0)
        if ckpt_schema > CHECKPOINT_SCHEMA_VERSION:
            p.error(f"checkpoint schema {ckpt_schema} is newer than "
                    f"supported {CHECKPOINT_SCHEMA_VERSION}")
        resume_errors = checkpoint_resume_errors(ckpt)
        if resume_errors:
            p.error("; ".join(resume_errors))
        base = MoEConfig(**ckpt["config"])
        base_d = asdict(base)
        # extension overrides win; everything else comes from the checkpoint
        overrides = {}
        if args.block_size is not None:
            overrides["block_size"] = args.block_size
        if args.rope_scale is not None:
            overrides["rope_scale"] = args.rope_scale
        cfg = MoEConfig(**{**base_d, **overrides,
                           "block_size": overrides.get("block_size", base_d["block_size"])})
        if meta_vs and base.vocab_size != meta_vs:
            p.error(f"checkpoint vocab {base.vocab_size} does not match "
                    f"dataset meta vocab {meta_vs}")
        if dataset_tokenizer == "qwen2-restricted" and meta_eot >= 0 \
                and meta_eot != base.vocab_size - 1:
            p.error(f"checkpoint vocab {base.vocab_size} does not match "
                    f"restricted dataset EOT {meta_eot}")
        run_json = (SCRIPTS_DIR.parent / "runs" / Path(args.resume).stem
                    / "config.json")
        run_cfg = read_json_dict(run_json)
        try:
            validate_resume_compatibility(run_cfg, meta)
        except ValueError as e:
            p.error(str(e))
        z_coef = args.z_loss_coef if args.z_loss_coef is not None else base.z_loss_coef
        aux_coef = (args.aux_loss_coef if args.aux_loss_coef is not None
                    else base.aux_loss_coef)
        sticky_coef = (args.sticky_loss_coef
                       if args.sticky_loss_coef is not None
                       else base.sticky_loss_coef)
        anchor_coef = (args.sticky_anchor_coef
                       if args.sticky_anchor_coef is not None
                       else base.sticky_anchor_coef)
        prerouter_coef = (args.prerouter_loss_coef
                          if args.prerouter_loss_coef is not None
                          else base.prerouter_loss_coef)
        if arch:
            print(f"[warn] --resume: architecture overrides ignored "
                  f"({', '.join(arch)}); using the checkpoint's own config.")
        if args.graph_plan:
            print("[warn] --resume: --graph-plan ignored; using the "
                  "checkpoint's own graph plan.")
        if args.rope_scale is not None and args.block_size is None:
            p.error("--rope-scale requires --block-size (the new context length).")

    try:
        resolve_mixer_plan(cfg)
    except ValueError as e:
        p.error(str(e))
    adam_mode = ("int8" if args.int8_states
                 else args.adam_states_dtype)
    if args.dropout is not None:  # training behavior: wins even on resume
        cfg.dropout = args.dropout
    # The model gates sticky/anchor/prerouter loss computation on its config,
    # so the CLI weights must land in cfg itself (loss shaping only - safe on
    # resume; weights stay untouched).
    if args.sticky_loss_coef is not None:
        cfg.sticky_loss_coef = sticky_coef
    if args.sticky_window is not None:
        cfg.sticky_window = args.sticky_window
    if args.sticky_anchor_coef is not None:
        cfg.sticky_anchor_coef = anchor_coef
    if args.prerouter_loss_coef is not None:
        cfg.prerouter_loss_coef = prerouter_coef
    cfg.capture_routing = args.telemetry_detail != "off"
    cfg.capture_attention = args.telemetry_detail == "full"
    cfg.attn_capture_tokens = max(1, args.telemetry_attn_tokens)

    runtime_metadata = (ckpt or {}).get(CHECKPOINT_METADATA_KEY) or {}
    try:
        spec = runnable_spec_from_config(
            cfg,
            module_plan=runtime_metadata.get("module_plan"),
            component_plan=runtime_metadata.get("component_plan"),
            versions=runtime_metadata.get("versions"),
        )
    except (TypeError, ValueError) as e:
        p.error(f"runnable spec handoff failed: {e}")

    # ---- run directory: config snapshot + JSONL metrics for the dashboard ---
    run_name = args.run_name or f"{args.preset}-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = SCRIPTS_DIR.parent / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    _STATUS_PATH = run_dir / "status.json"

    def _atomic_write(path: Path, obj) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(obj if isinstance(obj, str) else json.dumps(obj))
        os.replace(tmp, path)

    history_from = seed_chart_history(
        run_dir, args.resume, SCRIPTS_DIR.parent / "runs")

    blueprint_meta = None
    if args.blueprint:
        bp_path = Path(args.blueprint)
        if not bp_path.is_absolute():
            bp_path = SCRIPTS_DIR.parent / bp_path
        try:
            bp_bytes = bp_path.read_bytes()
            bp_data = json.loads(bp_bytes)
            blueprint_meta = {
                "path": str(bp_path),
                "id": bp_data.get("id"),
                "name": bp_data.get("name"),
                "blueprint_version": bp_data.get("blueprint_version"),
                "fingerprint": (bp_data.get("compiled") or {}).get("fingerprint"),
                "file_sha256": hashlib.sha256(bp_bytes).hexdigest(),
                "blueprint": bp_data,
            }
        except (OSError, ValueError, AttributeError):
            blueprint_meta = {"path": str(bp_path), "error": "unreadable blueprint"}
    config = {
        "run_name": run_name,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "preset": args.preset, "steps": args.steps,
        "batch_size": args.batch_size, "block_size": cfg.block_size,
        "lr": args.lr, "min_lr_ratio": args.min_lr_ratio,
        "warmup_steps": args.warmup_steps, "weight_decay": args.weight_decay,
        "z_loss_coef": z_coef, "aux_loss_coef": aux_coef,
        "sticky_loss_coef": sticky_coef, "sticky_anchor_coef": anchor_coef,
        "prerouter_loss_coef": prerouter_coef,
        "cache_experts": args.cache_experts,
        "telemetry_detail": args.telemetry_detail,
        "telemetry_every": args.telemetry_every,
        "telemetry_grad_samples": args.telemetry_grad_samples,
        "tokenizer": dataset_tokenizer,
        "dropout": cfg.dropout, "adam_states": adam_mode,
        "resume": args.resume,
        "resume_step": int((ckpt or {}).get("step", 0) or 0),
        "history_from": history_from, "rope_scale": cfg.rope_scale,
        "blueprint": blueprint_meta,
        "data_dir": str(data_dir),
        "amp": args.amp, "grad_ckpt": not args.no_grad_ckpt,
        "eval_every": args.eval_every, "eval_batches": args.eval_batches,
        "sample_every": args.sample_every, "save_every": args.save_every,
        "spike_factor": args.spike_factor,
        "device": device, "device_requested": args.device,
        "device_name": device_label, "seed": args.seed,
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model_config": vars(cfg),
    }
    _atomic_write(run_dir / "config.json", json.dumps(config, indent=2))
    metrics_path = run_dir / "metrics.jsonl"

    # first heartbeat: lets the dashboard show "initializing" (with our pid)
    # instead of waiting silently through model construction
    _STATUS_PATH.write_text(json.dumps(
        {"status": "initializing", "step": 0, "pid": os.getpid(),
         "device": device, "device_name": device_label, "t": time.time()}))

    def log_event(ev: dict) -> None:
        ev.setdefault("schema_version", METRICS_SCHEMA)
        with metrics_path.open("a") as f:
            f.write(json.dumps(ev) + "\n")

    if args.summary_only:
        with torch.device("meta"):  # build without allocating RAM
            model = component_runtime.build_model_from_spec(spec)
        print(component_runtime.model_summary(model))
        return

    import moe_gpt as _mg
    chunk = clamp_ce_chunk(args.ce_chunk)
    if chunk is not None:
        _mg.CHUNK_CE_TOKENS = chunk

    autocast_ctx, scaler = amp_setup(args.amp, device)
    print(f"[init] preset={args.preset} device={device} ({device_label}) "
          f"requested={args.device} amp={args.amp} "
          f"grad_ckpt={not args.no_grad_ckpt} adam_states={adam_mode}"
          + (f" resume={args.resume}" if args.resume else ""))
    if device == "cpu" and args.amp in ("fp16", "bf16"):
        print("[warn] forced low-precision on CPU: no AVX512-BF16/AMX on this "
              "machine, backward matmuls run ~100x slower than fp32.")
    if sticky_coef or anchor_coef or prerouter_coef:
        print(f"[init] ssd-native: sticky λ={sticky_coef:g} "
              f"anchor λ={anchor_coef:g} (window {cfg.sticky_window}) "
              f"prerouter λ={prerouter_coef:g}"
              + (f" | big experts: {cfg.n_big_experts}×d_ff {cfg.big_d_ff}"
                 if cfg.n_big_experts else "")
              + (" | qwen2moe-compatible" if (cfg.rms_norm and cfg.shared_expert_gate
                 and not cfg.attn_out_bias and not cfg.expert_renorm) else ""))
    model = component_runtime.build_model_from_spec(spec).to(device)
    resume_step = 0
    if ckpt is not None:
        resume_step = int(ckpt.get("step", 0))
        model.load_state_dict(ckpt["model_state"])
        ckpt.pop("model_state", None)  # free the fp32 copy before more allocs
        print(f"[init] resumed model weights (step {resume_step})")
    print(component_runtime.model_summary(model))
    model.set_gradient_checkpointing(not args.no_grad_ckpt)
    model.train()

    optimizer = configure_optimizer(
        model, lr=args.lr, weight_decay=args.weight_decay,
        states_dtype=torch.bfloat16 if args.adam_states_dtype == "bf16" else None,
        optimizer="adamw8bit" if args.int8_states else "adam",
    )
    if ckpt is not None and "optimizer_state" in ckpt:
        try:
            load_optimizer_state(optimizer, ckpt["optimizer_state"])
            ckpt.pop("optimizer_state", None)
            print("[opt ] resumed optimizer state")
        except (ValueError, KeyError, RuntimeError) as e:
            print(f"[warn] optimizer state not resumed ({e}); starting fresh")
    ckpt = None  # release the rest (config copy etc.); weights now live only in model
    try:  # return freed/fragmented heap pages to the OS after the load phase
        import ctypes
        before = vm_rss_gib()
        ctypes.CDLL("libc.so.6").malloc_trim(0)
        print(f"[opt ] heap trimmed: current rss {before:.2f} -> "
              f"{vm_rss_gib():.2f} GiB")
    except Exception:  # noqa: BLE001 - best effort
        pass
    print(f"[opt ] Adam states = {adam_mode} | wd {args.weight_decay} | "
          f"warmup {args.warmup_steps} -> cosine to {args.lr*args.min_lr_ratio:.1e} "
          f"| rss so far {rss_gib():.2f} GiB")
    print(f"[data] streams from {data_dir} (meta.json)")

    print(f"[run ] metrics -> {run_dir}  "
          f"(dashboard: python scripts/dashboard.py --run {run_name})")

    # ---- dashboard controls: command file in, status heartbeat out ----------
    control_path = run_dir / "control.json"
    status_path = _STATUS_PATH

    def set_status(status: str, step: int) -> None:
        write_status(run_dir, {"status": status, "step": step,
                               "pid": os.getpid(), "device": device,
                               "device_name": device_label,
                               "t": time.time()})

    def read_cmd() -> str | None:
        cmd = read_control(run_dir).get("command")
        return str(cmd) if cmd else None

    def clear_cmd(handled: str) -> None:
        atomic_write_json(control_path, {"cmd": None, "handled": handled,
                                         "handled_at": time.time()})

    def save_checkpoint(model, optimizer, step: int) -> Path:
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        materialize_owned_states(optimizer)
        out = CHECKPOINT_DIR / f"{run_name}.pt"
        torch.save(checkpoint_payload(
            cfg=cfg, spec=spec, model=model, optimizer=optimizer,
            step=step, losses=losses,
        ), out)
        return out

    def poll_control(step: int) -> bool:
        """Process dashboard commands. Returns True if training should stop."""
        stop_requested = False
        while (cmd := read_cmd()) is not None:
            if cmd == "pause":
                clear_cmd(cmd)
                set_status("paused", step)
                print(f"[ctrl] paused at step {step} (waiting for resume/stop)")
                while True:
                    time.sleep(2)
                    set_status("paused", step)  # fresh heartbeat while waiting
                    nxt = read_cmd()
                    if nxt in ("resume", "stop"):
                        break
                if nxt:
                    clear_cmd(nxt)
                if nxt == "resume":
                    set_status("running", step)
                    print("[ctrl] resumed")
                else:
                    stop_requested = True
            elif cmd == "stop":
                clear_cmd(cmd)
                stop_requested = True
            elif cmd == "save":
                clear_cmd(cmd)
                out = save_checkpoint(model, optimizer, step)
                print(f"[ctrl] checkpoint saved -> {out}")
            else:  # unknown/None command: clear it
                clear_cmd(cmd)
            if stop_requested:
                break
        return stop_requested

    cache_experts = args.cache_experts
    if cache_experts is None:
        cache_experts = max(1, round((cfg.n_experts + cfg.n_big_experts) / 8))

    def routing_telemetry(ex_batch) -> tuple[list[dict], list[int] | None]:
        B, T = ex_batch.shape
        pool = cfg.n_experts + cfg.n_big_experts
        indices = (None if pool <= 256 else
                   sorted(set(round(i * (pool - 1) / 255) for i in range(256))))
        layers = []
        for li, blk in enumerate(getattr(model, "blocks", [])):
            moe = getattr(blk, "moe", None)
            if moe is None or moe.last_indices is None:
                continue
            idx = moe.last_indices
            rows = idx.detach().cpu().tolist()
            k = len(rows[0][0])
            sw = pairs = 0
            counts = [0] * pool
            for b in range(B):
                prev = None
                for t in range(T):
                    cur = rows[b][t]
                    for e in cur:
                        counts[e] += 1
                    if prev is not None:
                        pairs += 1
                        if cur != prev and set(cur) != set(prev):
                            sw += 1
                    prev = cur
            total_sel = B * T * k
            used = sum(1 for c in counts if c)
            mu = statistics.mean(counts)
            cv = statistics.pstdev(counts) / mu if mu else 0.0
            shown = counts if indices is None else [counts[e] for e in indices]
            ev = {"layer": li, "mixer": blk.mixer_kind,
                  "switch_rate": round(sw / max(1, pairs), 4),
                  "util_used": used, "counts": shown,
                  "cv": round(cv, 4),
                   "entropy": (round(moe.last_entropy, 4)
                               if moe.last_entropy is not None else None),

                  "util_max_share": round(max(counts) / max(1, total_sel), 4)}
            if cache_experts > 0:
                n_cache = min(cache_experts, pool)
                hit = miss = 0
                for b in range(B):
                    cache = {}
                    for t in range(T):
                        for e in rows[b][t]:
                            if e in cache:
                                hit += 1
                                cache[e] = t
                            else:
                                miss += 1
                                cache[e] = t
                                if len(cache) > n_cache:
                                    cache.pop(min(cache, key=cache.get))
                ev["cache_hit_rate"] = round(hit / max(1, hit + miss), 4)
            layers.append(ev)
        return layers, indices

    def grad_summary() -> list[dict]:
        limit = max(1, args.telemetry_grad_samples)
        groups: dict[int, list[torch.Tensor]] = {}
        q = torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9])
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            m = re.match(r"blocks\.(\d+)\.", name)
            layer = int(m.group(1)) if m else -1
            g = p.grad.detach().float().reshape(-1)
            if g.numel() > limit:
                g = g[sample_indices(g.numel(), limit)]
            groups.setdefault(layer, []).append(g)
        out = []
        for layer, tensors in sorted(groups.items()):
            flat = torch.cat(tensors)
            vals = torch.quantile(flat.abs(), q)
            out.append({"layer": layer,
                        "norm": round(float(torch.linalg.vector_norm(flat)), 9),
                        "q10": round(float(vals[0]), 9),
                        "q25": round(float(vals[1]), 9),
                        "q50": round(float(vals[2]), 9),
                        "q75": round(float(vals[3]), 9),
                        "q90": round(float(vals[4]), 9)})
        return out

    def telemetry_due(step: int) -> bool:
        return (args.telemetry_detail != "off" and
                (not args.telemetry_every or step % args.telemetry_every == 0))

    pending_grads: list[dict] = []
    last_grad_norm = None

    def eval_split(split: str, step: int) -> tuple[float, float, float]:
        n = max(1, args.eval_batches)
        do_telemetry = telemetry_due(step)
        model.eval()
        ces, auxes, zes = [], [], []
        telemetry = None
        expert_indices = None
        with torch.no_grad():
            for i in range(n):
                ex, ey = get_batch(split, batch_size=args.batch_size,
                                   block_size=cfg.block_size, device=device,
                                   data_dir=data_dir)
                with autocast_ctx or contextlib.nullcontext():
                    e_ce, e_aux, e_z, e_st, e_sa, e_pr = model(ex, ey)
                ces.append(e_ce.item())
                auxes.append(e_aux.item())
                zes.append(e_z.item())
                if i == 0 and do_telemetry:
                    telemetry, expert_indices = routing_telemetry(ex)
        ce, aux, z = (sum(v) / n for v in (ces, auxes, zes))
        ev = {"t": time.time(), "step": step, "split": split,
              "ce": ce, "aux": aux, "z": z, "batches": n,
              "sticky": e_st.item(), "sticky_anchor": e_sa.item(),
              "prerouter": e_pr.item()}
        if telemetry:
            ev["telemetry"] = telemetry
            ev["switch_rate"] = (round(sum(t["switch_rate"]
                                            for t in telemetry) / len(telemetry), 4)
                                 if telemetry else None)
            hits = [t["cache_hit_rate"] for t in telemetry
                    if "cache_hit_rate" in t]
            if hits:
                ev["cache_hit_rate"] = round(sum(hits) / len(hits), 4)
        log_event(ev)
        if do_telemetry:
            layers = telemetry or []
            frame = {"t": time.time(), "step": step, "split": "telemetry",
                     "layers": layers,
                     "switch_rate": (round(sum(l["switch_rate"] for l in layers)
                                           / len(layers), 4) if layers else None),
                     "cache_hit_rate": (round(sum(l["cache_hit_rate"]
                                                  for l in layers
                                                  if "cache_hit_rate" in l)
                                              / max(1, sum(1 for l in layers
                                                           if "cache_hit_rate" in l)), 4)
                                        if layers else None),
                     "expert_indices": expert_indices,
                     "expert_count": cfg.n_experts + cfg.n_big_experts,
                     "layer_count": cfg.n_layer,
                     "val_ce_std": (round(statistics.pstdev(ces), 4)
                                    if split == "val" and len(ces) > 1 else 0.0),
                     "grads": [g for g in pending_grads if g["layer"] >= 0]
                              if split == "val" else []}
            if last_grad_norm is not None:
                frame["grad_norm"] = last_grad_norm
            if cfg.capture_attention and split == "val":
                for li, blk in enumerate(getattr(model, "blocks", [])):
                    attn = getattr(blk.attn, "last_attn", None)
                    if attn is not None:
                        frame["attention"] = [[round(v, 3) for v in row]
                                              for row in attn.tolist()]
                        frame["attention_source"] = {"layer": li,
                                                     "mixer": blk.mixer_kind}
                        break
            log_event(frame)
        pending_grads.clear()
        model.train()
        return ce, aux, z

    tok_cache: dict = {}

    def gen_sample(step: int) -> None:
        """Short sample using the dataset's tokenizer for qualitative checks."""
        try:
            def enc_dec():
                if dataset_tokenizer in ("qwen2", "qwen2-restricted"):
                    tokp = data_dir / "tokenizer.json"
                    if not tokp.exists():
                        raise FileNotFoundError(
                            f"{tokp} missing (re-run preprocess with "
                            f"--tokenizer {dataset_tokenizer})")
                    if "qtok" not in tok_cache:
                        from tokenizers import Tokenizer
                        tok_cache["qtok"] = Tokenizer.from_file(str(tokp))
                    tk = tok_cache["qtok"]
                    return tk.encode("The meaning of life is").ids, tk.decode
                if "tok" not in tok_cache:
                    from transformers import GPT2TokenizerFast
                    tok_cache["tok"] = GPT2TokenizerFast.from_pretrained("gpt2")
                tk = tok_cache["tok"]
                return tk.encode("The meaning of life is"), tk.decode
            prompt, decode = enc_dec()
            idx = torch.tensor([prompt], device=device)
            model.eval()
            try:
                out_ids = model.generate(idx, max_new_tokens=12,
                                         temperature=1.0)[0].tolist()
            finally:
                model.train()
            text = decode(out_ids)
            log_event({"t": time.time(), "step": step, "split": "sample",
                       "sample": text})
            print(f"[sample] step {step}: {text!r}")
        except Exception as e:  # tokenizer offline etc. - not critical
            print(f"[sample] skipped ({e})")

    eval_split("val", resume_step)  # baseline at init (random ~ ln(vocab))
    print(f"[val ] baseline (step {resume_step})")

    losses = []
    stopped = False
    final_step = resume_step + args.steps
    step = resume_step
    spike_window = 20              # rolling-median window for spike detection
    spike_warned = False
    spike_rollbacks = 0
    SPIKE_MAX_ROLLBACKS = 5

    def rollback() -> int | None:
        """Restore the last rolling checkpoint. Returns its step or None."""
        path = CHECKPOINT_DIR / f"{run_name}.pt"
        if not path.exists():
            return None
        try:
            ck = torch.load(path, mmap=True, map_location="cpu",
                            weights_only=True)
        except (RuntimeError, ValueError, TypeError, EOFError,
                pickle.UnpicklingError) as e:
            print(f"[spike] checkpoint load failed ({e.__class__.__name__}: {e}); "
                  f"falling back to full load")
            try:
                ck = torch.load(path, map_location="cpu", weights_only=False)
            except Exception as e2:
                print(f"[spike] checkpoint unloadable ({e2}); no rollback")
                return None
        model.load_state_dict(ck["model_state"])
        # torch's Optimizer.load_state_dict ALIASES same-dtype/device tensors
        # (Tensor.to returns self), so the optimizer moments would point into
        # the mmap'd checkpoint file - which the next periodic save truncates
        # while still serializing those aliases => SIGBUS. Clone everything
        # into owned memory before dropping the checkpoint object.
        load_optimizer_state(optimizer, ck["optimizer_state"])
        materialize_owned_states(optimizer)
        rb = int(ck["step"])
        del ck
        gc.collect()
        return rb

    while step < final_step:
        step += 1
        local_step = step - resume_step  # tokens + LR schedule: the new steps
        stopped = poll_control(step)
        if stopped:
            out = save_checkpoint(model, optimizer, step - 1)
            set_status("stopped", step - 1)
            print(f"[ctrl] training stopped at step {step - 1}; "
                  f"checkpoint -> {out}")
            break
        step_lr = lr_at(local_step, args.lr, args.warmup_steps, args.steps,
                        args.min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = step_lr
        x, y = get_batch("train", batch_size=args.batch_size,
                         block_size=cfg.block_size, device=device,
                         data_dir=data_dir)
        t0 = time.perf_counter()
        with autocast_ctx or contextlib.nullcontext():
            ce_loss, aux_loss, z_loss, sticky_loss, anchor_loss, pr_loss = \
                model(x, y)
            loss = compute_total_loss(spec=spec, ce=ce_loss, aux=aux_loss, z=z_loss,
                                      sticky=sticky_loss, anchor=anchor_loss,
                                      prerouter=pr_loss, aux_coef=aux_coef,
                                      z_coef=z_coef, sticky_coef=sticky_coef,
                                      anchor_coef=anchor_coef,
                                      prerouter_coef=prerouter_coef)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            last_grad_norm = round(float(torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0)), 6)
            pending_grads = grad_summary() if telemetry_due(step) else []
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            last_grad_norm = round(float(torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0)), 6)
            pending_grads = grad_summary() if telemetry_due(step) else []
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        dt = time.perf_counter() - t0
        tokens = args.batch_size * cfg.block_size
        ce = ce_loss.item()
        losses.append(ce)
        log_event({"t": time.time(), "step": step, "split": "train",
                   "ce": ce, "aux": aux_loss.item(),
                   "z": z_loss.item(),
                   "sticky": sticky_loss.item(),
                   "sticky_anchor": anchor_loss.item(),
                   "prerouter": pr_loss.item(),
                    "loss": loss.item(), "lr": step_lr,
                    "grad_norm": last_grad_norm,
                    "s_per_step": dt, "tok_s": tokens / dt, "rss_gib": rss_gib(),

                   "tokens": local_step * tokens})
        if local_step == 1:
            print(f"[opt ] measured Adam states: {optimizer_states_gib(optimizer):.2f} GiB "
                  f"| peak rss {rss_gib():.2f} GiB")
        extra = ""
        if sticky_coef or anchor_coef:
            extra += f" | sticky {sticky_loss.item():.4f}/{sticky_coef:g}"
            if anchor_coef:
                extra += f"+{anchor_coef:g}w"
        if prerouter_coef:
            extra += f" | prerouter {pr_loss.item():.4f}/{prerouter_coef:g}"
        print(f"[train] step {step:>3} ({local_step}/{args.steps}) | ce {ce:.4f} "
              f"| aux {aux_loss.item():.4f} | z {z_loss.item():.3f} "
              f"| lr {step_lr:.2e} "
              f"| {dt:.2f}s/step | {tokens/dt:,.0f} tok/s | rss {rss_gib():.2f} GiB"
              f"{extra}")
        if args.spike_factor and len(losses) > spike_window + 2:
            med = statistics.median(losses[-(spike_window + 1):-1])
            if ce > args.spike_factor * med:
                rb = rollback()
                if rb is not None and rb < step:
                    spike_rollbacks += 1
                    if spike_rollbacks > SPIKE_MAX_ROLLBACKS:
                        # instability we can't recover from: stop here and
                        # keep the last good checkpoint on disk untouched
                        print(f"[spike] step {step}: rollback budget exhausted "
                              f"({SPIKE_MAX_ROLLBACKS}) - training unstable, "
                              f"stopping; last good checkpoint kept")
                        set_status("stopped", step)
                        stopped = True
                        break
                    print(f"[spike] step {step}: ce {ce:.4f} > "
                          f"{args.spike_factor}x rolling median {med:.4f} "
                          f"-> auto-rollback to checkpoint step {rb} "
                          f"({spike_rollbacks}/{SPIKE_MAX_ROLLBACKS})")
                    step = rb
                    losses = []
                    set_status("running", step)
                    continue
                if not spike_warned:
                    print(f"[spike] step {step}: ce {ce:.4f} > "
                          f"{args.spike_factor}x rolling median {med:.4f} "
                          f"(no earlier checkpoint saved yet - set --save-every "
                          f"to enable auto-rollback); continuing")
                    spike_warned = True
            else:
                spike_warned = False
        if args.save_every and step % args.save_every == 0:
            out = save_checkpoint(model, optimizer, step)
            print(f"[save] periodic checkpoint (step {step}) -> {out}")
        if args.eval_every and local_step % args.eval_every == 0:
            v_ce, v_aux, v_z = eval_split("val", step)
            print(f"[val]   step {step}: next-token loss {v_ce:.4f} "
                  f"| aux {v_aux:.4f} | z {v_z:.3f}")
        if args.sample_every and local_step % args.sample_every == 0:
            gen_sample(step)
        set_status("running", step)

    if not stopped:
        model.eval()
        final_step = resume_step + args.steps
        v_ce, v_aux, v_z = eval_split("val", final_step)
        print(f"[val]   final next-token loss {v_ce:.4f} "
              f"(random-init baseline ~{torch.log(torch.tensor(float(cfg.vocab_size))):.2f}) "
              f"| aux {v_aux:.4f} | z {v_z:.3f}")
        print(f"[train] ce-loss trend: {[f'{l:.3f}' for l in losses]}")
        if args.save:
            out = save_checkpoint(model, optimizer, final_step)
            print(f"[save] checkpoint -> {out}")
        set_status("finished", final_step)

    gen_sample(final_step)  # qualitative end-of-run sample (logged too)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        record_fatal(_STATUS_PATH, exc)
        raise
