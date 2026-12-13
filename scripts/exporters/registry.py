import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

CAPABILITY_TARGET_IDS = ("checkpoint_pt", "gguf_qwen2moe", "gguf_gpt",
                         "gguf_qwen2_dense", "gguf_gpt2moe",
                         "hf_safetensors")
TARGET_IDS = tuple(t for t in CAPABILITY_TARGET_IDS if t != "checkpoint_pt")
GGUF_TARGETS = ("gguf_qwen2moe", "gguf_gpt", "gguf_qwen2_dense",
                "gguf_gpt2moe")
UNIMPLEMENTED_REASON = "target exporter not implemented yet"

_LABELS = {
    "checkpoint_pt": "PyTorch checkpoint",
    "gguf_qwen2moe": "GGUF / qwen2moe",
    "gguf_gpt": "GGUF / GPT-2",
    "gguf_qwen2_dense": "GGUF / dense Qwen2",
    "gguf_gpt2moe": "GGUF / GPT-2 MoE (experimental)",
    "hf_safetensors": "HF safetensors",
}

_EXTENSIONS = {
    "checkpoint_pt": ".pt",
    "gguf_qwen2moe": ".gguf",
    "gguf_gpt": ".gguf",
    "gguf_qwen2_dense": ".gguf",
    "gguf_gpt2moe": ".gguf",
    "hf_safetensors": "",
}


def target_label(target_id):
    return _LABELS.get(target_id, target_id)


def target_extension(target_id):
    return _EXTENSIONS.get(target_id, "")


def _resolve_cfg(cfg, spec):
    if cfg is None and spec is not None and spec.get("config"):
        from moe_gpt import MoEConfig
        cfg = MoEConfig(**spec["config"])
    return cfg


def _blockers(cfg, spec):
    if spec is not None:
        return list(spec.get("blockers") or [])
    if cfg is not None:
        from runnable_spec import blockers_for_config
        return blockers_for_config(cfg)
    return []


def check_target(target_id, cfg=None, *, spec=None):
    if target_id not in CAPABILITY_TARGET_IDS:
        raise ValueError(f"unknown export target: {target_id!r}")
    if target_id == "checkpoint_pt":
        return []
    cfg = _resolve_cfg(cfg, spec)
    blockers = _blockers(cfg, spec)
    if blockers:
        return blockers
    if target_id == "gguf_qwen2moe":
        from gguf_writer import check_exportable
        return check_exportable(cfg)
    if target_id == "gguf_qwen2_dense":
        from exporters.qwen2_dense import check_exportable
        return check_exportable(cfg)
    if target_id == "gguf_gpt":
        from exporters.gpt2_dense import check_exportable
        return check_exportable(cfg)
    if target_id == "gguf_gpt2moe":
        from exporters.gpt2_moe import check_exportable
        return check_exportable(cfg)
    if target_id == "hf_safetensors":
        from exporters.hf_safetensors import check_exportable
        return check_exportable(cfg)
    raise ValueError(f"unknown export target: {target_id!r}")


def writer_for(target_id):
    if target_id == "gguf_qwen2moe":
        from gguf_writer import write_gguf
        return write_gguf
    if target_id == "gguf_qwen2_dense":
        from exporters.qwen2_dense import write_gguf
        return write_gguf
    if target_id == "gguf_gpt":
        from exporters.gpt2_dense import write_gguf
        return write_gguf
    if target_id == "gguf_gpt2moe":
        from exporters.gpt2_moe import write_gguf
        return write_gguf
    if target_id == "hf_safetensors":
        from exporters.hf_safetensors import write_hf
        return write_hf
    raise ValueError(f"unknown export target: {target_id!r}")


def capabilities(cfg=None, errors=None, *, spec=None):
    errors = list(errors or [])
    cfg = _resolve_cfg(cfg, spec)
    ok = not errors
    compile_reason = ("blueprint has compile errors; fix errors before export"
                      if errors else None)
    reasons = {}
    for target in CAPABILITY_TARGET_IDS:
        if target == "checkpoint_pt":
            reasons[target] = []
            continue
        target_reasons = [compile_reason] if compile_reason else []
        if cfg is not None:
            target_reasons.extend(check_target(target, cfg, spec=spec))
        reasons[target] = target_reasons
    caps = {
        "trainable": ok,
        "resume_compatible": ok,
        "checkpoint_pt": ok,
    }
    for target in TARGET_IDS:
        caps[target] = ok and not reasons[target]
    caps["reasons"] = reasons
    return caps
