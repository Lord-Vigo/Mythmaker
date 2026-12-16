"""Compiler-owned Runnable Spec and Module Plan normalization.

The Runnable Spec is the single handoff the dashboard, training, and export
paths consume. It carries the resolved model config, a normalized versioned
Module Plan (the trivial homogeneous/parallel case and the authored graph-plan
case share one shape), the effective mixer/combine layout, the model summary,
export capabilities/blockers, the compile fingerprint, and the versions it was
built from.

``compiled`` remains a serialized derived cache of this spec. Nothing here
changes blueprint compilation semantics or the fingerprint input.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
MODELS_DIR = SCRIPTS_DIR.parent / "models"
for _dir in (SCRIPTS_DIR, MODELS_DIR):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

from graph_plan import (GRAPH_MODULE_PLAN_BLOCKER, GRAPH_PLAN_VERSION,
                        apply_graph_plan, validate_graph_plan)
from moe_gpt import MoEConfig, config_dict, resolve_mixer_plan
import presets

RUNNABLE_SPEC_VERSION = 1
TRAINING_PLAN_VERSION = 1
INIT_POLICY_VERSION = 1


def _digest(data) -> str:
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _compiler_versions() -> dict:
    import blueprint as blueprint_module

    return {
        "blueprint": blueprint_module.BLUEPRINT_VERSION,
        "ir": blueprint_module.IR_VERSION,
        "compiler": blueprint_module.COMPILER_VERSION,
        "graph_plan": GRAPH_PLAN_VERSION,
    }


def _resolved_fingerprint(config, module_plan, versions,
                          component_plan=None) -> str:
    # Fingerprint stays scoped to resolved model identity (config/module/component/versions)
    # for parity/backward-compat; training/init are additive spec/metadata fields.
    return _digest({
        **versions,
        "config": config,
        "module_plan": module_plan,
        "component_plan": component_plan,
    })


def _canonical_module_plan(plan) -> dict:
    if isinstance(plan, str):
        plan = json.loads(plan)
    if not isinstance(plan, dict):
        raise ValueError("module_plan must be an object")
    layers = plan.get("layers")
    if not isinstance(layers, list):
        raise ValueError("module_plan layers must be a list")
    return {
        "version": int(plan.get("version", GRAPH_PLAN_VERSION)),
        "layers": [dict(layer) for layer in layers],
    }


def normalize_module_plan(plan, *, n_layer: int) -> dict | None:
    """Normalize a graph-plan-shaped Module Plan to ``{version, layers}``.

    Accepts a dict (or JSON string) and applies the same validation used by
    training/launch. ``None`` stays ``None`` (no authored plan).
    """
    if plan is None:
        return None
    if isinstance(plan, str):
        plan = json.loads(plan)
    if plan is None:
        raise ValueError("graph_plan must be an object")
    layers = validate_graph_plan(plan, n_layer, GRAPH_PLAN_VERSION)
    return {"version": GRAPH_PLAN_VERSION, "layers": layers}


def apply_module_plan(cfg: MoEConfig, plan) -> dict:
    """Normalize and apply a Module Plan to ``cfg`` (training launch path)."""
    normalized = normalize_module_plan(plan, n_layer=cfg.n_layer)
    return apply_graph_plan(cfg, normalized)


def module_plan_from_config(cfg: MoEConfig, summary: dict | None = None) -> dict:
    """Lower a resolved config to the canonical versioned Module Plan.

    Authored graph plans are normalized through ``validate_graph_plan``. The
    trivial homogeneous/hybrid/parallel case is projected from the resolved
    mixer plan so every model has one plan shape.
    """
    if getattr(cfg, "graph_plan", None) is not None:
        layers = validate_graph_plan(cfg.graph_plan, cfg.n_layer,
                                     cfg.graph_schema_version)
        return {"version": GRAPH_PLAN_VERSION, "layers": layers}
    mixers = (list(summary["effective_mixer_plan"])
              if summary and summary.get("effective_mixer_plan")
              else list(resolve_mixer_plan(cfg)))
    layers = []
    for mixer in mixers:
        layer = {"mixer": mixer}
        if mixer == "parallel":
            layer["combine"] = cfg.mamba_parallel_combine
        layers.append(layer)
    return {"version": GRAPH_PLAN_VERSION, "layers": layers}


def effective_layout_from_summary(summary: dict | None,
                                  module_plan: dict | None = None) -> dict | None:
    if summary is None:
        return None
    layout = {
        "mixer_plan": list(summary.get("effective_mixer_plan") or []),
        "mixer_type": summary.get("effective_mixer_type"),
        "model_family": summary.get("effective_model_family"),
        "mixer_breakdown": [dict(group)
                            for group in summary.get("mixer_breakdown") or []],
    }
    if module_plan is not None:
        layers = [dict(layer) for layer in module_plan.get("layers") or []]
        layout["layers"] = layers
        layout["combines"] = [layer.get("combine") for layer in layers]
    return layout

def default_training_plan() -> dict:
    # Deterministic phase-b lowering: training semantics are explicit but
    # optimizer/schedule/data remain config-driven (not graph nodes).
    return {
        "version": TRAINING_PLAN_VERSION,
        "phase": "b",
        "loss": {
            "kind": "cross_entropy",
            "target": "tokens.next",
            "prediction": "logits",
        },
        "aux_aggregation": {"kind": "sum", "source": "model.named_aux_terms"},
        "total_loss": {
            "expr": "ce + aux_coef * aux + z_coef * z + sticky_coef * sticky + anchor_coef * anchor + prerouter_coef * prerouter",
            "terms": {
                "ce": {"source": "loss.ce", "coef": 1.0},
                "aux": {"source": "aux.total", "coef_source": "config.aux_loss_coef"},
                "z": {"source": "aux.router_z", "coef_source": "config.z_loss_coef"},
                "sticky": {"source": "aux.sticky", "coef_source": "config.sticky_loss_coef"},
                "anchor": {"source": "aux.anchor", "coef_source": "config.sticky_anchor_coef"},
                "prerouter": {"source": "aux.prerouter", "coef_source": "config.prerouter_loss_coef"},
            },
        },
        "optimizer": {"kind": "config_driven", "source": "run_settings"},
        "schedule": {"kind": "config_driven", "source": "run_settings"},
        "data": {"kind": "config_driven", "source": "run_settings"},
    }


def normalize_training_plan(plan=None) -> dict:
    if plan is None:
        return default_training_plan()
    if not isinstance(plan, dict):
        raise ValueError("training_plan must be an object")
    out = default_training_plan()
    # shallow merge for known top-level keys; unknown keys preserved additively
    for key, value in plan.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            merged = dict(out[key])
            merged.update(value)
            out[key] = merged
        else:
            out[key] = copy.deepcopy(value)
    out["version"] = int(out.get("version", TRAINING_PLAN_VERSION))
    out["phase"] = "b"
    return out


def _init_module_entry(name: str, kind: str, **extra) -> dict:
    entry = {"name": name, "kind": kind, "init": {"kind": "normal", "std": 0.02}}
    entry.update(extra)
    return entry


def default_init_policy(cfg: MoEConfig | None = None) -> dict:
    cfg = cfg or MoEConfig()
    modules = [
        _init_module_entry("token_embedding", "embedding"),
        _init_module_entry("lm_head", "lm_head", tied_to="token_embedding" if cfg.tie_weights else None),
        _init_module_entry("transformer_blocks", "stack", per_layer=True),
        _init_module_entry("attention", "attention", per_layer=True),
        _init_module_entry("ffn", "ffn", per_layer=True),
        _init_module_entry("norms", "norm", per_layer=True),
        _init_module_entry("router", "router", per_layer=True, conditional="moe"),
    ]
    # remove None tied_to for untied case to keep it explicit
    for m in modules:
        if m.get("tied_to") is None:
            m.pop("tied_to", None)
    return {
        "version": INIT_POLICY_VERSION,
        "apply_on": "fresh_build_only",
        "tie_weights": bool(cfg.tie_weights),
        "default": {"kind": "normal", "std": 0.02, "bias": "zeros"},
        "modules": modules,
    }


def normalize_init_policy(policy=None, *, cfg: MoEConfig | None = None) -> dict:
    if policy is None:
        policy = default_init_policy(cfg)
    if not isinstance(policy, dict):
        raise ValueError("init_policy must be an object")
    out = default_init_policy(cfg)
    # preserve explicit fields; deep-merge modules by replacement when provided
    for k, v in policy.items():
        if k == "modules" and isinstance(v, list):
            out["modules"] = copy.deepcopy(v)
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            merged = dict(out[k]); merged.update(v); out[k] = merged
        else:
            out[k] = copy.deepcopy(v)
    out["version"] = int(out.get("version", INIT_POLICY_VERSION))
    out["apply_on"] = "fresh_build_only"
    if cfg is not None:
        out["tie_weights"] = bool(cfg.tie_weights)
    return out


def export_contract(target_id: str) -> dict:
    # Per-target lowering/export contract metadata. Eligibility is decided from
    # lowered Runnable Spec (module_plan/config) against this contract before
    # writer dispatch. Writers must not gate on graph plans.
    from exporters.registry import target_label
    contracts = {
        "gguf_qwen2moe": {
            "target": target_id, "label": target_label(target_id),
            "kind": "gguf", "supports_graph_module_plan": False,
            "supports_component_plan": False,
            "requires": {"model_family": "moe_attention"},
        },
        "gguf_gpt": {
            "target": target_id, "label": target_label(target_id),
            "kind": "gguf", "supports_graph_module_plan": False,
            "supports_component_plan": False,
            "requires": {"model_family": "dense_attention", "dense_target": "gpt2"},
        },
        "gguf_qwen2_dense": {
            "target": target_id, "label": target_label(target_id),
            "kind": "gguf", "supports_graph_module_plan": False,
            "supports_component_plan": False,
            "requires": {"model_family": "dense_attention", "dense_target": "qwen2"},
        },
        "gguf_gpt2moe": {
            "target": target_id, "label": target_label(target_id),
            "kind": "gguf", "supports_graph_module_plan": False,
            "supports_component_plan": False,
            "requires": {"model_family": "moe_attention"},
        },
        "hf_safetensors": {
            "target": target_id, "label": target_label(target_id),
            "kind": "hf", "supports_graph_module_plan": False,
            "supports_component_plan": False,
            "requires": {"model_family": ["moe_attention", "dense_attention"]},
        },
        "checkpoint_pt": {
            "target": target_id, "label": target_label(target_id),
            "kind": "checkpoint", "supports_graph_module_plan": True,
            "supports_component_plan": True,
            "requires": {},
        },
    }
    return copy.deepcopy(contracts.get(target_id, {"target": target_id, "label": target_id,
                                                  "kind": "unknown", "supports_graph_module_plan": False,
                                                  "supports_component_plan": False, "requires": {}}))



def blockers_for_config(cfg: MoEConfig | None, errors=None) -> list[str]:
    # Export eligibility is per-target (see export_contracts); top-level blockers
    # remain compile/runtime errors only. Graph-defined plans are represented as
    # per-target export blockers while checkpoint_pt stays available.
    blockers = []
    blockers.extend(errors or [])
    return blockers


def build_runnable_spec(*, config=None, summary=None, module_plan=None,
                        effective_layout=None, capabilities=None,
                        blockers=None, fingerprint=None, errors=None,
                        warnings=None, versions=None, blueprint_version=None,
                        ir_version=None, compiler_version=None,
                        graph_plan_version=None, typed_ir=None,
                        component_plan=None, training_plan=None,
                        init_policy=None) -> dict:
    """Build the canonical Runnable Spec from already-resolved pieces."""
    errors = list(errors or [])
    warnings = list(warnings or [])
    defaults = _compiler_versions()
    source_versions = dict(versions or {})
    resolved_versions = {
        "blueprint": source_versions.get(
            "blueprint",
            blueprint_version if blueprint_version is not None
            else defaults["blueprint"]),
        "ir": source_versions.get(
            "ir", ir_version if ir_version is not None else defaults["ir"]),
        "compiler": source_versions.get(
            "compiler",
            compiler_version if compiler_version is not None
            else defaults["compiler"]),
        "graph_plan": source_versions.get(
            "graph_plan",
            graph_plan_version if graph_plan_version is not None
            else defaults["graph_plan"]),
    }
    if module_plan is not None:
        module_plan = _canonical_module_plan(module_plan)
    training_plan = normalize_training_plan(training_plan)
    cfg_obj = None
    if config is not None:
        try:
            cfg_obj = config if isinstance(config, MoEConfig) else MoEConfig(**config)
        except Exception:
            cfg_obj = None
    init_policy = normalize_init_policy(init_policy, cfg=cfg_obj)
    if effective_layout is None and summary is not None:
        effective_layout = effective_layout_from_summary(summary, module_plan)
    if blockers is None:
        blockers = list(errors)
    if fingerprint is None and config is not None:
        fingerprint = _resolved_fingerprint(config, module_plan,
                                            resolved_versions, component_plan)
    spec = {
        "version": RUNNABLE_SPEC_VERSION,
        "versions": resolved_versions,
        "config": config,
        "module_plan": module_plan,
        "effective_layout": effective_layout,
        "summary": summary,
        "capabilities": capabilities,
        "blockers": list(blockers),
        "fingerprint": fingerprint,
        "errors": errors,
        "warnings": warnings,
        "typed_ir": typed_ir,
        "training_plan": training_plan,
        "init_policy": init_policy,
    }
    if component_plan is not None:
        spec["component_plan"] = component_plan
    return spec


def compiled_cache_from_spec(spec: dict, *, arch_overrides=None,
                             train_settings=None, graph=None,
                             graph_plan=None) -> dict:
    """Serialize ``compiled`` as a derived cache of the Runnable Spec."""
    return {
        "arch_overrides": arch_overrides,
        "train_settings": train_settings,
        "summary": spec["summary"],
        "config": spec["config"],
        "graph": graph,
        "graph_plan": graph_plan,
        "warnings": spec["warnings"],
        "errors": spec["errors"],
        "export_capabilities": spec["capabilities"],
        "fingerprint": spec["fingerprint"],
        "runnable_spec": spec,
    }


def normalize_runnable_spec(data, *, summary=None, module_plan=None,
                            fingerprint=None, errors=None,
                            warnings=None) -> dict:
    """Canonicalize a serialized spec or upgrade a bare model config to one."""
    if not isinstance(data, dict):
        raise ValueError("runnable spec must be an object")
    if {"config", "module_plan", "versions", "effective_layout"} & set(data):
        return build_runnable_spec(
            config=data.get("config"),
            summary=summary if summary is not None else data.get("summary"),
            module_plan=(module_plan if module_plan is not None
                         else data.get("module_plan")),
            effective_layout=data.get("effective_layout"),
            capabilities=data.get("capabilities"),
            blockers=data.get("blockers"),
            fingerprint=(fingerprint if fingerprint is not None
                         else data.get("fingerprint")),
            errors=errors if errors is not None else data.get("errors"),
            warnings=warnings if warnings is not None else data.get("warnings"),
            versions=data.get("versions"),
            typed_ir=data.get("typed_ir"),
            component_plan=data.get("component_plan"),
            training_plan=data.get("training_plan"),
            init_policy=data.get("init_policy"),
        )
    return runnable_spec_from_config(data, summary=summary, errors=errors,
                                     warnings=warnings,
                                     fingerprint=fingerprint)


def _spec_from_cfg(cfg: MoEConfig, *, summary=None, preset=None,
                   ir_version=None, capabilities=None, fingerprint=None,
                   errors=None, warnings=None, module_plan=None,
                   component_plan=None, versions=None,
                   training_plan=None, init_policy=None) -> dict:
    errors = list(errors or [])
    if summary is None:
        summary = presets.summarize_config(cfg, preset)
    if module_plan is None:
        module_plan = module_plan_from_config(cfg, summary=summary)
    training_plan = normalize_training_plan(training_plan)
    init_policy = normalize_init_policy(init_policy, cfg=cfg)
    if capabilities is None:
        from exporters.registry import capabilities as export_capabilities

        spec_for_caps = build_runnable_spec(
            config=config_dict(cfg), summary=summary, module_plan=module_plan,
            capabilities=None, blockers=blockers_for_config(cfg, errors),
            fingerprint=fingerprint, errors=errors, warnings=warnings,
            ir_version=ir_version, component_plan=component_plan,
            versions=versions, training_plan=training_plan, init_policy=init_policy)
        capabilities = export_capabilities(spec=spec_for_caps)
    blockers = blockers_for_config(cfg, errors)
    return build_runnable_spec(
        config=config_dict(cfg),
        summary=summary,
        module_plan=module_plan,
        capabilities=capabilities,
        blockers=blockers,
        fingerprint=fingerprint,
        errors=errors,
        warnings=warnings,
        ir_version=ir_version,
        component_plan=component_plan,
        versions=versions,
        training_plan=training_plan,
        init_policy=init_policy,
    )


def runnable_spec_from_config(config, *, summary=None, preset=None,
                              ir_version=None, capabilities=None,
                              fingerprint=None, errors=None,
                              warnings=None, module_plan=None,
                              component_plan=None, versions=None,
                              training_plan=None, init_policy=None) -> dict:
    """Build a Runnable Spec from a resolved model config dict or ``MoEConfig``.

    ``module_plan``/``component_plan``/``versions`` are additive overrides used
    when rehydrating a checkpoint whose resolved plan is stored in its
    metadata; when omitted the spec is derived from ``cfg`` as before.
    """
    cfg = config if isinstance(config, MoEConfig) else MoEConfig(**config)
    resolve_mixer_plan(cfg)
    return _spec_from_cfg(cfg, summary=summary, preset=preset,
                          ir_version=ir_version, capabilities=capabilities,
                          fingerprint=fingerprint, errors=errors,
                          warnings=warnings, module_plan=module_plan,
                          component_plan=component_plan, versions=versions,
                          training_plan=training_plan, init_policy=init_policy)


def runnable_spec_from_preset(preset: str, *, overrides=None,
                              block_size=None, module_plan=None,
                              preset_label=None, summary=None,
                              fingerprint=None, errors=None,
                              warnings=None, training_plan=None,
                              init_policy=None) -> dict:
    """Build a Runnable Spec from a preset plus overrides/Module Plan."""
    cfg = presets.build_config(preset, block_size=block_size, overrides=overrides)
    if module_plan is not None:
        apply_module_plan(cfg, module_plan)
    return _spec_from_cfg(cfg, summary=summary, preset=preset_label,
                          fingerprint=fingerprint, errors=errors,
                          warnings=warnings, training_plan=training_plan,
                          init_policy=init_policy)


def runnable_spec_from_settings(settings: dict) -> dict:
    """Build a Runnable Spec from normalized run settings (dashboard/start)."""
    preset = settings.get("preset")
    if preset not in presets.PRESETS:
        raise ValueError(f"unknown preset {preset!r}")
    arch = settings.get("arch") or {}
    module_plan = settings.get("graph_plan")
    preset_label = (None if arch or module_plan is not None else preset)
    return runnable_spec_from_preset(
        preset,
        overrides=arch or None,
        block_size=settings.get("block_size"),
        module_plan=module_plan,
        preset_label=preset_label,
    )


def runnable_spec_from_blueprint(data) -> dict:
    """Compile a blueprint and return the compiler-owned Runnable Spec."""
    import blueprint as blueprint_module

    result = blueprint_module.compile_blueprint(data)
    return result["compiled"]["runnable_spec"]


CHECKPOINT_METADATA_KEY = "runtime_metadata"


def checkpoint_fingerprint(spec: dict) -> str:
    """Fingerprint the resolved runtime inputs stored in a checkpoint."""
    return _resolved_fingerprint(
        spec.get("config"),
        spec.get("module_plan"),
        dict(spec.get("versions") or {}),
        spec.get("component_plan"),
    )


def checkpoint_metadata_from_spec(spec: dict) -> dict:
    """Build the additive, primitive-only metadata stored with a checkpoint."""
    meta = {
        "module_plan": copy.deepcopy(spec.get("module_plan")),
        "component_plan": copy.deepcopy(spec.get("component_plan")),
        "versions": dict(spec.get("versions") or {}),
        "fingerprint": checkpoint_fingerprint(spec),
    }
    # Additive phase-b/init metadata (no schema break; old loaders ignore).
    if spec.get("training_plan") is not None:
        meta["training_plan"] = copy.deepcopy(spec.get("training_plan"))
    if spec.get("init_policy") is not None:
        meta["init_policy"] = copy.deepcopy(spec.get("init_policy"))
    return meta


def _checkpoint_spec(ckpt: dict) -> dict:
    metadata = ckpt.get(CHECKPOINT_METADATA_KEY) or {}
    # Reconstruct resolved spec for stored plan identity. Versions intentionally
    # default to current compiler versions so stored-vs-current version drift is
    # detected by compat checks; training/init metadata are compared additively.
    return runnable_spec_from_config(
        ckpt["config"],
        module_plan=metadata.get("module_plan"),
        component_plan=metadata.get("component_plan"),
        training_plan=metadata.get("training_plan"),
        init_policy=metadata.get("init_policy"),
    )


def checkpoint_compat_errors(metadata, spec: dict, *,
                             action: str = "resume") -> list[str]:
    """Return refusal errors for a checkpoint's resolved runtime metadata."""
    if not metadata:
        return []
    errors: list[str] = []
    stored_versions = dict(metadata.get("versions") or {})
    current_versions = dict(spec.get("versions") or {})
    if stored_versions and stored_versions != current_versions:
        errors.append(
            f"{action} refused: checkpoint versions {stored_versions} do not "
            f"match current {current_versions}"
        )
    stored_fingerprint = metadata.get("fingerprint")
    if stored_fingerprint is not None and stored_fingerprint != checkpoint_fingerprint(spec):
        errors.append(
            f"{action} refused: checkpoint fingerprint "
            f"{stored_fingerprint!r} does not match resolved "
            f"{checkpoint_fingerprint(spec)!r}"
        )
    if metadata.get("module_plan") != spec.get("module_plan"):
        errors.append(
            f"{action} refused: checkpoint module plan does not match "
            "the resolved plan"
        )
    if metadata.get("component_plan") != spec.get("component_plan"):
        errors.append(
            f"{action} refused: checkpoint component plan does not match "
            "the resolved plan"
        )
    # Additive fields: refuse only when both sides specify and differ.
    for key in ("training_plan", "init_policy"):
        stored = metadata.get(key)
        current = spec.get(key)
        if stored is not None and current is not None and stored != current:
            errors.append(f"{action} refused: checkpoint {key} does not match the resolved plan")
    return errors


def checkpoint_resume_errors(ckpt: dict) -> list[str]:
    """Refusal errors for resuming training from ``ckpt`` (empty = allowed)."""
    metadata = (ckpt or {}).get(CHECKPOINT_METADATA_KEY)
    if not metadata:
        return []
    try:
        spec = _checkpoint_spec(ckpt)
    except (KeyError, TypeError, ValueError) as exc:
        return [f"resume refused: checkpoint runtime plan is unresolvable: {exc}"]
    return checkpoint_compat_errors(metadata, spec, action="resume")


def checkpoint_export_errors(ckpt: dict) -> list[str]:
    """Refusal errors for exporting ``ckpt`` (empty = allowed)."""
    metadata = (ckpt or {}).get(CHECKPOINT_METADATA_KEY)
    if not metadata:
        return []
    try:
        spec = _checkpoint_spec(ckpt)
    except (KeyError, TypeError, ValueError) as exc:
        return [f"export refused: checkpoint runtime plan is unresolvable: {exc}"]
    if metadata.get("component_plan") is not None:
        return [
            "export refused: graph-defined forward models are checkpoint-only; "
            "this checkpoint cannot be exported by this target"
        ]
    # Only authored graph plans block export; the canonical module plan is
    # always present for resolved models.
    cfg = (ckpt or {}).get("config") or {}
    if cfg.get("graph_plan") is not None:
        return [
            "export refused: graph-defined module plans are checkpoint-only; "
            "this checkpoint cannot be exported by this target"
        ]
    return checkpoint_compat_errors(metadata, spec, action="export")


def require_checkpoint_compatible(ckpt: dict, *, action: str = "resume") -> None:
    errors = (checkpoint_export_errors(ckpt) if action == "export"
              else checkpoint_resume_errors(ckpt))
    if errors:
        raise ValueError("; ".join(errors))
