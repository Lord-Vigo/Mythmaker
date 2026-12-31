"""Quick Tuning projection and write-back over the canonical Blueprint (#67).

These tests sit on the public Quick Tuning seams in ``scripts/blueprint.py``:

* ``project_quick_tuning`` projects exactly the coarse knob subset.
* ``apply_quick_tuning`` patches the open canonical document in place while
  preserving topology, non-subset config, metadata, unknown fields, and the
  derived compiled cache (recomputed only as save/load would).
* preset changes rebase defaults with keep/collapse override behavior.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "models"))

import blueprint  # noqa: E402
import presets  # noqa: E402

READ_ONLY_KEYS = {"name", "id", "compiled"}


def _node(doc: dict, node_id: str) -> dict:
    return next(node for node in doc["nodes"] if node["id"] == node_id)


def _node_by_type(doc: dict, node_type: str) -> dict:
    return next(node for node in doc["nodes"] if node["type"] == node_type)


def _noisy_document() -> dict:
    """A canonical document with topology, extra nodes, and unknown fields."""
    bp = blueprint.new_blueprint("qt-lens", "demo")
    preset = _node(bp, "preset")
    preset["config"]["note"] = "preset-only metadata"
    preset["ui"] = {"collapsed": False}
    core = _node(bp, "core")
    core["config"] = {"n_layer": 6, "n_heads": 8, "debug": {"keep": True}}
    core["position"] = {"x": 111, "y": 222}
    other = {
        "id": "attention-1",
        "type": "Attention",
        "config": {"d_model": 999, "n_layer": 3},
        "position": {"x": 10, "y": 20},
    }
    bp["nodes"].append(other)
    bp["edges"] = [
        {
            "from_node": "preset",
            "from_port": "config",
            "to_node": "core",
            "to_port": "config",
            "label": "keep me",
        },
        {
            "from_node": "core",
            "from_port": "config",
            "to_node": "attention-1",
            "to_port": "config",
        },
    ]
    bp["train_settings"] = {"block_size": 96, "warmup": 7, "lr": 0.001}
    bp["viewport"] = {"x": 4, "y": 5, "zoom": 1.5, "grid": 12}
    bp["metadata"]["origin"] = "quick-tuning-test"
    bp["vendor_extension"] = {"keep": [1, 2, 3]}
    bp["compiled"] = blueprint.compile_blueprint(bp)["compiled"]
    return bp


def test_projection_returns_only_the_coarse_knob_subset():
    doc = _noisy_document()

    projection = blueprint.project_quick_tuning(doc)

    expected = {
        "name",
        "id",
        "base_preset",
        "preset",
        "block_size",
        "compiled",
        "n_layer",
        "n_heads",
    }
    assert set(projection) == expected
    assert projection["base_preset"] == "demo"
    assert projection["preset"] == "demo"
    assert projection["block_size"] == 96
    assert projection["n_layer"] == 6
    assert projection["n_heads"] == 8
    assert projection["name"] == doc["name"]
    assert projection["id"] == doc["id"]
    assert projection["compiled"]["fingerprint"] == doc["compiled"]["fingerprint"]

    # Nothing outside the subset leaks through.
    assert projection.get("debug") is None
    assert projection.get("d_model") is None
    assert projection.get("warmup") is None
    assert projection.get("lr") is None
    assert projection.get("vendor_extension") is None
    assert projection.get("viewport") is None
    assert projection.get("edges") is None
    arch_keys = (
        set(projection) - READ_ONLY_KEYS - {"base_preset", "preset", "block_size"}
    )
    assert arch_keys <= set(blueprint.ARCH_INPUT_KEYS)


def test_projection_does_not_mutate_the_document():
    doc = _noisy_document()
    snapshot = json.dumps(doc, sort_keys=True)

    blueprint.project_quick_tuning(doc)

    assert json.dumps(doc, sort_keys=True) == snapshot


def test_write_back_preserves_topology_unknown_fields_and_compiled_noop():
    doc = _noisy_document()
    snapshot = copy.deepcopy(doc)
    projection = blueprint.project_quick_tuning(doc)

    result = blueprint.apply_quick_tuning(doc, projection)
    patched = result["blueprint"]

    assert result["notices"] == []
    assert result["preset_changed"] is False
    # Input stays put; write-back is a patch copy.
    assert doc == snapshot
    assert patched["edges"] == doc["edges"]
    assert [n["id"] for n in patched["nodes"]] == [n["id"] for n in doc["nodes"]]
    assert [n["type"] for n in patched["nodes"]] == [n["type"] for n in doc["nodes"]]
    assert _node(patched, "core")["config"] == _node(doc, "core")["config"]
    assert _node(patched, "attention-1")["config"] == {"d_model": 999, "n_layer": 3}
    assert _node(patched, "preset")["config"] == _node(doc, "preset")["config"]
    assert _node(patched, "core")["position"] == {"x": 111, "y": 222}
    assert _node(patched, "preset")["ui"] == {"collapsed": False}
    assert patched["viewport"] == doc["viewport"]
    assert patched["metadata"] == doc["metadata"]
    assert patched["vendor_extension"] == doc["vendor_extension"]
    assert patched["train_settings"] == doc["train_settings"]
    # A no-op patch leaves the derived cache fingerprint unchanged.
    assert patched["compiled"]["fingerprint"] == doc["compiled"]["fingerprint"]


def test_write_back_upserts_only_the_subset_and_recomputes_cache():
    doc = _noisy_document()

    result = blueprint.apply_quick_tuning(
        doc, {"preset": "spec32", "n_layer": 10, "block_size": 128}
    )
    patched = result["blueprint"]

    assert result["preset_changed"] is True
    assert patched["base_preset"] == "spec32"
    assert _node(patched, "preset")["config"]["preset"] == "spec32"
    assert _node(patched, "preset")["config"]["note"] == "preset-only metadata"
    # n_heads override and the unknown Core debug key survive; n_layer upserts.
    assert _node(patched, "core")["config"] == {
        "n_layer": 10,
        "n_heads": 8,
        "debug": {"keep": True},
    }
    assert _node(patched, "attention-1")["config"] == {"d_model": 999, "n_layer": 3}
    assert patched["train_settings"]["block_size"] == 128
    assert patched["train_settings"]["warmup"] == 7
    assert patched["edges"] == doc["edges"]
    assert patched["vendor_extension"] == doc["vendor_extension"]
    # The cache matches the patched document exactly.
    fresh = blueprint.compile_blueprint(patched)["compiled"]
    assert patched["compiled"] == fresh
    # The preserved Attention node still feeds the compiler, as before; the
    # Quick Tuning patch itself only touched the Core subset.
    assert fresh["arch_overrides"] == {"n_layer": 3, "n_heads": 8, "d_model": 999}
    assert fresh["train_settings"] == {"block_size": 128}


def test_out_of_subset_form_values_are_ignored_with_notices():
    doc = _noisy_document()
    snapshot = copy.deepcopy(doc)

    result = blueprint.apply_quick_tuning(
        doc,
        {
            "preset": "demo",
            "n_layer": 7,
            "steps": 250,
            "compat_target": "gguf_qwen2moe",
            "learning_rate": 0.001,
        },
    )
    patched = result["blueprint"]

    assert doc == snapshot
    assert _node(patched, "core")["config"]["n_layer"] == 7
    assert "steps" not in patched
    assert "compat_target" not in patched
    assert "learning_rate" not in patched
    assert _node(patched, "core")["config"].get("steps") is None
    joined = " ".join(result["notices"])
    for key in ("steps", "compat_target", "learning_rate"):
        assert key in joined


def test_preset_change_keep_preserves_explicit_overrides():
    doc = blueprint.new_blueprint("keep-overrides", "demo")
    _node(doc, "core")["config"] = {"n_layer": 24, "n_heads": 10}
    doc["compiled"] = blueprint.compile_blueprint(doc)["compiled"]

    result = blueprint.apply_quick_tuning(doc, {"preset": "spec32"}, rebase="keep")
    patched = result["blueprint"]

    assert patched["base_preset"] == "spec32"
    assert _node(patched, "core")["config"] == {"n_layer": 24, "n_heads": 10}
    fresh = blueprint.compile_blueprint(patched)["compiled"]
    assert fresh["arch_overrides"] == {"n_layer": 24, "n_heads": 10}


def test_preset_change_collapse_drops_overrides_equal_to_new_defaults():
    doc = blueprint.new_blueprint("collapse-overrides", "demo")
    # n_layer=24 equals spec32's default; n_heads=10 is still an explicit delta.
    _node(doc, "core")["config"] = {"n_layer": 24, "n_heads": 10}
    doc["compiled"] = blueprint.compile_blueprint(doc)["compiled"]

    result = blueprint.apply_quick_tuning(doc, {"preset": "spec32"}, rebase="collapse")
    patched = result["blueprint"]

    assert patched["base_preset"] == "spec32"
    assert _node(patched, "core")["config"] == {"n_heads": 10}
    fresh = blueprint.compile_blueprint(patched)["compiled"]
    assert fresh["arch_overrides"] == {"n_heads": 10}
    assert fresh["config"]["n_layer"] == presets.PRESETS["spec32"]["n_layer"]


def test_collapse_also_drops_form_values_equal_to_new_defaults():
    doc = blueprint.new_blueprint("collapse-form", "demo")

    result = blueprint.apply_quick_tuning(
        doc,
        {"preset": "spec32", "n_heads": 12, "n_layer": 8},
        rebase="collapse",
    )
    patched = result["blueprint"]

    # n_heads 12 is spec32's default, n_layer 8 is an explicit delta.
    assert _node(patched, "core")["config"] == {"n_layer": 8}


def test_legacy_document_is_tolerated_and_stays_legacy():
    doc = blueprint.new_blueprint("legacy-qt", "demo")
    doc.pop("ir_version")
    doc.pop("compiled")
    _node(doc, "core")["config"] = {"n_layer": 5}
    doc["train_settings"] = {"block_size": 64}
    doc["vendor_extension"] = {"keep": "legacy"}

    projection = blueprint.project_quick_tuning(doc)
    assert projection["base_preset"] == "demo"
    assert projection["n_layer"] == 5
    assert projection["block_size"] == 64

    result = blueprint.apply_quick_tuning(doc, {"preset": "demo", "n_layer": 6})
    patched = result["blueprint"]

    assert patched["ir_version"] == blueprint.LEGACY_IR_VERSION
    assert patched["vendor_extension"] == {"keep": "legacy"}
    assert _node(patched, "core")["config"] == {"n_layer": 6}
    assert blueprint.compile_blueprint(patched)["ok"] is True


def test_round_trip_quick_tuning_projection_has_no_drift():
    doc = _noisy_document()
    first = blueprint.project_quick_tuning(doc)

    patched = blueprint.apply_quick_tuning(doc, first)["blueprint"]
    second = blueprint.project_quick_tuning(patched)

    assert second == first
    assert patched["edges"] == doc["edges"]
    assert patched["vendor_extension"] == doc["vendor_extension"]
    assert patched["metadata"] == doc["metadata"]
    assert _node(patched, "attention-1") == _node(doc, "attention-1")


def test_apply_regenerates_compiled_but_not_topology():
    doc = _noisy_document()
    node_ids = [n["id"] for n in doc["nodes"]]
    edge_snapshot = copy.deepcopy(doc["edges"])

    patched = blueprint.apply_quick_tuning(doc, {"n_layer": 10, "block_size": 32})[
        "blueprint"
    ]

    assert [n["id"] for n in patched["nodes"]] == node_ids
    assert patched["edges"] == edge_snapshot
    assert patched["compiled"]["fingerprint"] != doc["compiled"]["fingerprint"]
    assert patched["compiled"] == blueprint.compile_blueprint(patched)["compiled"]


def test_synthesis_still_creates_a_fresh_starter_blueprint():
    # Explicit synthesis (the "From Quick Tuning" path) keeps the existing
    # blueprint_from_form behavior: a fresh starter document, not a patch.
    synthesized = blueprint.blueprint_from_form(
        {"name": "qt-new", "preset": "demo", "n_layer": 5, "block_size": 64}
    )
    assert synthesized["name"] == "qt-new"
    assert synthesized["edges"] == []
    assert _node_by_type(synthesized, "Core")["config"] == {"n_layer": 5}
    assert synthesized["train_settings"] == {"block_size": 64}
    assert blueprint.compile_blueprint(synthesized)["ok"] is True
