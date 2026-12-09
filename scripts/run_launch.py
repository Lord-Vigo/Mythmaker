"""Build a validated training run launch plan.

Shared by dashboard and train CLI adapters.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

SCRIPTS_DIR = Path(__file__).resolve().parent
MODELS_DIR = SCRIPTS_DIR.parent / "models"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))

from dataset_artifacts import validate_training_request
from device_support import device_name, resolve_device
from graph_plan import GRAPH_PLAN_VERSION, apply_graph_plan, validate_graph_plan
from moe_gpt import MoEConfig
from presets import (ARCH_BOOLS, ARCH_ENUMS, ARCH_KEYS, ARCH_STRINGS, ARCH_ZERO_OK,
                     PRESETS, activation_estimate, build_config,
                     resolve_mixer_plan, summarize_config)

TRAIN_SETTING_KEYS = {
    "preset", "steps", "batch_size", "block_size", "lr", "warmup_steps",
    "weight_decay", "min_lr_ratio", "eval_every", "eval_batches",
    "spike_factor", "run_name", "seed", "device", "sample_every", "save_every",
    "z_loss_coef", "aux_loss_coef", "sticky_loss_coef", "sticky_anchor_coef",
    "prerouter_loss_coef", "sticky_window", "cache_experts", "telemetry_detail",
    "telemetry_every", "telemetry_grad_samples", "telemetry_attn_tokens",
    "dropout", "rope_scale", "ce_chunk", "amp", "grad_ckpt", "adam_states",
    "adam_states_dtype", "dataset", "resume", "graph_plan", "vocab_size",
    "blueprint",
}
ARCH_SETTING_KEYS = (*ARCH_KEYS, *ARCH_ZERO_OK, *ARCH_BOOLS, *ARCH_ENUMS, *ARCH_STRINGS)


def _opt_float(settings: dict, key: str):
    v = settings.get(key)
    return None if v in (None, "") else float(v)


def _opt_int(settings: dict, key: str):
    v = settings.get(key)
    return None if v in (None, "") else int(v)


def normalize_settings(settings: dict) -> dict:
    preset = settings.get("preset")
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}")
    out: dict[str, Any] = {"preset": preset}
    out["steps"] = max(1, int(settings["steps"]))
    out["batch_size"] = max(1, int(settings["batch_size"]))
    out["block_size"] = max(16, int(settings["block_size"]))
    out["lr"] = float(settings["lr"])
    out["warmup_steps"] = max(0, int(settings.get("warmup_steps", 200)))
    out["weight_decay"] = float(settings.get("weight_decay", 0.1))
    out["min_lr_ratio"] = float(settings.get("min_lr_ratio", 0.1))
    out["z_loss_coef"] = _opt_float(settings, "z_loss_coef")
    out["aux_loss_coef"] = _opt_float(settings, "aux_loss_coef")
    out["sticky_loss_coef"] = _opt_float(settings, "sticky_loss_coef")
    out["sticky_anchor_coef"] = _opt_float(settings, "sticky_anchor_coef")
    out["prerouter_loss_coef"] = _opt_float(settings, "prerouter_loss_coef")
    sticky_window = _opt_int(settings, "sticky_window")
    out["sticky_window"] = None if sticky_window is None else max(0, sticky_window)
    cache_experts = _opt_int(settings, "cache_experts")
    out["cache_experts"] = None if cache_experts is None else max(0, cache_experts)
    telemetry_detail = settings.get("telemetry_detail") or "compact"
    out["telemetry_detail"] = telemetry_detail if telemetry_detail in ("off", "compact", "full") else "compact"
    telemetry_every = _opt_int(settings, "telemetry_every")
    out["telemetry_every"] = None if telemetry_every is None else max(0, telemetry_every)
    telemetry_grad_samples = _opt_int(settings, "telemetry_grad_samples")
    out["telemetry_grad_samples"] = None if telemetry_grad_samples is None else max(0, telemetry_grad_samples)
    telemetry_attn_tokens = _opt_int(settings, "telemetry_attn_tokens")
    out["telemetry_attn_tokens"] = None if telemetry_attn_tokens is None else max(0, telemetry_attn_tokens)
    out["dropout"] = _opt_float(settings, "dropout")
    out["rope_scale"] = _opt_float(settings, "rope_scale")
    ce_chunk = settings.get("ce_chunk")
    out["ce_chunk"] = None if ce_chunk in (None, "") else max(1, int(ce_chunk))
    out["seed"] = 1337 if settings.get("seed") in (None, "") else int(settings["seed"])
    amp = settings.get("amp") or "auto"
    out["amp"] = amp if amp in ("auto", "fp16", "bf16", "off") else "auto"
    out["grad_ckpt"] = bool(settings.get("grad_ckpt", True))
    out["save"] = bool(settings.get("save", True))
    out["eval_batches"] = max(1, int(settings.get("eval_batches", 1)))
    out["sample_every"] = max(0, int(settings.get("sample_every", 0)))
    out["save_every"] = max(0, int(settings.get("save_every", 0)))
    out["spike_factor"] = max(0.0, float(settings.get("spike_factor", 2.0)))
    out["eval_every"] = max(0, int(settings["eval_every"]))
    states = settings.get("adam_states", settings.get("adam_states_dtype", "int8"))
    if states not in ("fp32", "bf16", "int8"):
        raise ValueError("invalid adam states")
    out["adam_states"] = states
    out["dataset"] = str(settings.get("dataset") or "processed")
    out["run_name"] = str(settings.get("run_name") or "").strip()
    out["resume"] = str(settings.get("resume") or "").strip() or None
    out["device"] = str(settings.get("device") or "auto")

    arch = {}
    for k in (*ARCH_KEYS, *ARCH_ZERO_OK):
        if settings.get(k) not in (None, ""):
            arch[k] = int(settings[k])
    for k in ARCH_BOOLS:
        if settings.get(k) not in (None, ""):
            arch[k] = bool(int(settings[k]))
    for k in (*ARCH_ENUMS, *ARCH_STRINGS):
        if settings.get(k) not in (None, ""):
            arch[k] = str(settings[k])
    out["arch"] = arch
    out["graph_plan"] = settings.get("graph_plan")
    out["blueprint"] = settings.get("blueprint") if isinstance(settings.get("blueprint"), dict) else None
    return out


def normalize_graph_plan(graph_plan: Any, *, n_layer: int) -> dict | None:
    if graph_plan is None:
        return None
    if isinstance(graph_plan, str):
        graph_plan = json.loads(graph_plan)
    if graph_plan is None:
        raise ValueError("graph_plan must be an object")
    layers = validate_graph_plan(graph_plan, n_layer, GRAPH_PLAN_VERSION)
    return {"version": GRAPH_PLAN_VERSION, "layers": layers}


def resolve_run_device(device_mode: str) -> tuple[str, str]:
    device = resolve_device(device_mode)
    return device, device_name(device)


def estimate_required_gib(summary: dict | None, cfg: MoEConfig | None, *,
                          adam_states: str, batch_size: int, block_size: int) -> float | None:
    if not summary or cfg is None:
        return None
    need = (summary["mem_fp32_adam_int8_states"] if adam_states == "int8"
            else summary["mem_fp32_adam_bf16_states"] if adam_states == "bf16"
            else summary["mem_fp32_adam"])
    act = activation_estimate(cfg, summary.get("effective_mixer_plan"), batch_size, block_size)
    return float(need) + float(act["activation_estimate_gib"])


def build_run_argv(*, python_exe: str, train_script: Path, settings: dict,
                   run_name: str, resume: str | None) -> list[str]:
    cmd = [python_exe, "-u", "-B", str(train_script),
           "--preset", settings["preset"], "--steps", str(settings["steps"]),
           "--batch-size", str(settings["batch_size"]), "--block-size", str(settings["block_size"]),
           "--lr", str(settings["lr"]), "--warmup-steps", str(settings["warmup_steps"]),
           "--weight-decay", str(settings["weight_decay"]), "--min-lr-ratio", str(settings["min_lr_ratio"]),
           "--eval-every", str(settings["eval_every"]),
           "--eval-batches", str(settings["eval_batches"]),
           "--spike-factor", str(settings["spike_factor"]), "--run-name", run_name,
           "--seed", str(settings["seed"])]
    cmd += ["--device", settings["device"]]
    if settings["sample_every"]:
        cmd += ["--sample-every", str(settings["sample_every"])]
    if settings["save_every"]:
        cmd += ["--save-every", str(settings["save_every"])]
    for key, flag in (("z_loss_coef", "--z-loss-coef"),
                      ("aux_loss_coef", "--aux-loss-coef"),
                      ("sticky_loss_coef", "--sticky-loss-coef"),
                      ("sticky_anchor_coef", "--sticky-anchor-coef"),
                      ("prerouter_loss_coef", "--prerouter-loss-coef"),
                      ("sticky_window", "--sticky-window"),
                      ("cache_experts", "--cache-experts"),
                      ("telemetry_every", "--telemetry-every"),
                      ("telemetry_grad_samples", "--telemetry-grad-samples"),
                      ("telemetry_attn_tokens", "--telemetry-attn-tokens"),
                      ("dropout", "--dropout")):
        if settings.get(key) is not None:
            cmd += [flag, str(settings[key])]
    cmd += ["--telemetry-detail", settings["telemetry_detail"]]
    if settings["ce_chunk"] is not None:
        cmd += ["--ce-chunk", str(settings["ce_chunk"])]
    if settings["adam_states"] == "int8":
        cmd.append("--int8-states")
    elif settings["adam_states"] == "bf16":
        cmd += ["--adam-states-dtype", "bf16"]
    if settings["amp"] != "auto":
        cmd += ["--amp", settings["amp"]]
    if not settings["grad_ckpt"]:
        cmd += ["--no-grad-ckpt"]
    if resume:
        # --rope-scale is a context-extension override train.py only honours on resume
        if settings.get("rope_scale") is not None:
            cmd += ["--rope-scale", str(settings["rope_scale"])]
        cmd += ["--resume", resume]
    if settings.get("save", True):
        cmd.append("--save")
    for k in (*ARCH_KEYS, *ARCH_ZERO_OK):
        if settings["arch"].get(k) is not None:
            cmd += ["--" + k.replace("_", "-"), str(settings["arch"][k])]
    for k in ARCH_BOOLS:
        if settings["arch"].get(k) is not None:
            cmd += ["--" + k.replace("_", "-"), "1" if settings["arch"][k] else "0"]
    for k in (*ARCH_ENUMS, *ARCH_STRINGS):
        if settings["arch"].get(k) is not None:
            cmd += ["--" + k.replace("_", "-"), str(settings["arch"][k])]
    if settings.get("graph_plan") is not None:
        cmd += ["--graph-plan", json.dumps(settings["graph_plan"])]
    dataset = settings.get("dataset") or "processed"
    if dataset != "processed":
        # named datasets from Pre-Process live under data/<dataset>; the legacy
        # 'processed' dir is train.py's default so the flag stays off for it
        cmd += ["--data-dir", str(SCRIPTS_DIR.parent / "data" / dataset)]
    return cmd
