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


def _spec_or_none(spec, cfg):
    if spec is not None:
        return spec
    if cfg is None:
        return None
    from runnable_spec import runnable_spec_from_config
    return runnable_spec_from_config(cfg)


def _contract_blockers(target_id, spec):
    if target_id == "checkpoint_pt":
        return []
    from runnable_spec import export_contract
    contract = export_contract(target_id)
    reasons = []
    cfg = (spec or {}).get("config") or {}
    authored_graph = cfg.get("graph_plan") is not None
    component_plan = (spec or {}).get("component_plan")
    if authored_graph and not contract.get("supports_graph_module_plan", False):
        reasons.append(f"{contract.get('label', target_id)} export is checkpoint-only for graph-defined module plans")
    if component_plan is not None and not contract.get("supports_component_plan", False):
        reasons.append(f"{contract.get('label', target_id)} export is checkpoint-only for graph-defined component plans")
    return reasons


def check_target(target_id, cfg=None, *, spec=None):
    if target_id not in CAPABILITY_TARGET_IDS:
        raise ValueError(f"unknown export target: {target_id!r}")
    if target_id == "checkpoint_pt":
        return []
    spec = _spec_or_none(spec, cfg)
    cfg = _resolve_cfg(cfg, spec)
    # Eligibility is decided from lowered plan/spec before writer dispatch.
    blockers = list((spec or {}).get("blockers") or [])
    blockers.extend(_contract_blockers(target_id, spec))
    if blockers:
        # Keep target-specific contract reasons too when no structural blocker? no: blockers are authoritative.
        # But compile errors are in blockers; still include target checks only when no blockers.
        return blockers
    if cfg is None:
        return ["missing resolved model config"]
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
    if spec is None and cfg is not None:
        from runnable_spec import runnable_spec_from_config
        spec = runnable_spec_from_config(cfg, errors=errors)
        cfg = _resolve_cfg(cfg, spec)
    else:
        cfg = _resolve_cfg(cfg, spec)
    ok = not errors and not list((spec or {}).get("blockers") or [])
    compile_reason = ("blueprint has compile errors; fix errors before export"
                      if errors else None)
    reasons = {}
    for target in CAPABILITY_TARGET_IDS:
        if target == "checkpoint_pt":
            reasons[target] = []
            continue
        target_reasons = [compile_reason] if compile_reason else []
        if cfg is not None or spec is not None:
            target_reasons.extend(check_target(target, cfg, spec=spec))
        elif not compile_reason:
            target_reasons.append("missing resolved model config")
        reasons[target] = target_reasons
    caps = {
        "trainable": ok,
        "resume_compatible": ok,
        "checkpoint_pt": True if (cfg is not None or spec is not None) else ok,
    }
    for target in TARGET_IDS:
        caps[target] = (not compile_reason) and not reasons[target]
    caps["reasons"] = reasons
    return caps
