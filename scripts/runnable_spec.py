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


def blockers_for_config(cfg: MoEConfig | None, errors=None) -> list[str]:
    blockers = []
    if cfg is not None and getattr(cfg, "graph_plan", None) is not None:
        blockers.append(GRAPH_MODULE_PLAN_BLOCKER)
    blockers.extend(errors or [])
    return blockers


def build_runnable_spec(*, config=None, summary=None, module_plan=None,
                        effective_layout=None, capabilities=None,
                        blockers=None, fingerprint=None, errors=None,
                        warnings=None, versions=None, blueprint_version=None,
                        ir_version=None, compiler_version=None,
                        graph_plan_version=None, typed_ir=None,
                        component_plan=None) -> dict:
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
        )
    return runnable_spec_from_config(data, summary=summary, errors=errors,
                                     warnings=warnings,
                                     fingerprint=fingerprint)


def _spec_from_cfg(cfg: MoEConfig, *, summary=None, preset=None,
                   ir_version=None, capabilities=None, fingerprint=None,
                   errors=None, warnings=None, module_plan=None,
                   component_plan=None, versions=None) -> dict:
    errors = list(errors or [])
    if summary is None:
        summary = presets.summarize_config(cfg, preset)
    if module_plan is None:
        module_plan = module_plan_from_config(cfg, summary=summary)
    if capabilities is None:
        from exporters.registry import capabilities as export_capabilities

        capabilities = export_capabilities(cfg if not errors else None, errors)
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
    )


def runnable_spec_from_config(config, *, summary=None, preset=None,
                              ir_version=None, capabilities=None,
                              fingerprint=None, errors=None,
                              warnings=None, module_plan=None,
                              component_plan=None, versions=None) -> dict:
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
                          component_plan=component_plan, versions=versions)


def runnable_spec_from_preset(preset: str, *, overrides=None,
                              block_size=None, module_plan=None,
                              preset_label=None, summary=None,
                              fingerprint=None, errors=None,
                              warnings=None) -> dict:
    """Build a Runnable Spec from a preset plus overrides/Module Plan."""
    cfg = presets.build_config(preset, block_size=block_size, overrides=overrides)
    if module_plan is not None:
        apply_module_plan(cfg, module_plan)
    return _spec_from_cfg(cfg, summary=summary, preset=preset_label,
                          fingerprint=fingerprint, errors=errors,
                          warnings=warnings)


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
    return {
        "module_plan": copy.deepcopy(spec.get("module_plan")),
        "component_plan": copy.deepcopy(spec.get("component_plan")),
        "versions": dict(spec.get("versions") or {}),
        "fingerprint": checkpoint_fingerprint(spec),
    }


def _checkpoint_spec(ckpt: dict) -> dict:
    metadata = ckpt.get(CHECKPOINT_METADATA_KEY) or {}
    return runnable_spec_from_config(
        ckpt["config"],
        module_plan=metadata.get("module_plan"),
        component_plan=metadata.get("component_plan"),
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
    return checkpoint_compat_errors(metadata, spec, action="export")


def require_checkpoint_compatible(ckpt: dict, *, action: str = "resume") -> None:
    errors = (checkpoint_export_errors(ckpt) if action == "export"
              else checkpoint_resume_errors(ckpt))
    if errors:
        raise ValueError("; ".join(errors))
