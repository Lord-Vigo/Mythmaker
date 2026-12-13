"""Canonical Blueprint document round-trip and preset synthesis (ticket #63).

These tests sit on the public document seams: ``normalize_blueprint``,
``save_blueprint``/``load_blueprint``, ``blueprint_from_preset``, and
``compile_blueprint``. They assert lossless unknown-field round-trip, additive
legacy normalization, atomic saves, and deterministic preset synthesis.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "models"))

import blueprint  # noqa: E402
import presets  # noqa: E402


def _core(bp: dict) -> dict:
    return next(node for node in bp["nodes"] if node["type"] == "Core")


def _write_raw(root: Path, name: str, data: dict) -> Path:
    directory = blueprint.blueprint_dir(root)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    path.write_text(json.dumps(data, indent=2))
    return path


def test_unknown_fields_round_trip_through_normalize_and_save(tmp_path):
    bp = blueprint.new_blueprint("roundtrip", "demo")
    bp["vendor_extension"] = {"keep": [1, 2, 3]}
    bp["nodes"][0]["ui"] = {"collapsed": True}
    bp["edges"] = [
        {
            "from_node": "preset",
            "from_port": "config",
            "to_node": "core",
            "to_port": "config",
            "label": "config link",
        }
    ]
    bp["metadata"]["origin"] = "unit-test"
    bp["viewport"]["grid"] = 12
    bp["train_settings"]["warmup"] = 7

    normalized = blueprint.normalize_blueprint(json.loads(json.dumps(bp)))
    assert normalized["vendor_extension"] == {"keep": [1, 2, 3]}
    assert normalized["nodes"][0]["ui"] == {"collapsed": True}
    assert normalized["edges"][0]["label"] == "config link"
    assert normalized["metadata"]["origin"] == "unit-test"
    assert normalized["viewport"]["grid"] == 12
    assert normalized["train_settings"]["warmup"] == 7

    path = blueprint.save_blueprint(bp, tmp_path)
    saved = json.loads(path.read_text())
    assert saved["vendor_extension"] == {"keep": [1, 2, 3]}
    assert saved["nodes"][0]["ui"] == {"collapsed": True}
    assert saved["edges"][0]["label"] == "config link"
    assert saved["metadata"]["origin"] == "unit-test"
    assert saved["viewport"]["grid"] == 12
    assert saved["train_settings"]["warmup"] == 7

    loaded = blueprint.load_blueprint("roundtrip", tmp_path)
    assert loaded["vendor_extension"] == {"keep": [1, 2, 3]}
    assert loaded["edges"][0]["label"] == "config link"
    assert loaded["train_settings"]["warmup"] == 7


def test_save_does_not_mutate_the_input_document(tmp_path):
    bp = blueprint.new_blueprint("no-mutate", "demo")
    bp["vendor_extension"] = {"keep": True}
    bp["metadata"]["origin"] = "authored"
    snapshot = json.dumps(bp, sort_keys=True)

    blueprint.save_blueprint(bp, tmp_path)

    assert json.dumps(bp, sort_keys=True) == snapshot


def test_legacy_v1_loads_without_migration_and_saves_additively(tmp_path):
    legacy = blueprint.new_blueprint("legacy-doc", "demo")
    legacy.pop("ir_version")
    legacy["vendor_extension"] = {"keep": "legacy"}
    legacy["metadata"]["origin"] = "hand-written"
    raw_path = _write_raw(tmp_path, "legacy-doc", legacy)

    loaded = blueprint.load_blueprint("legacy-doc", tmp_path)
    assert loaded["ir_version"] == blueprint.LEGACY_IR_VERSION
    assert loaded["vendor_extension"] == {"keep": "legacy"}
    assert loaded["nodes"] == legacy["nodes"]
    assert loaded["edges"] == legacy["edges"]
    before_fingerprint = blueprint.compile_blueprint(loaded)["compiled"]["fingerprint"]

    raw_path.write_text(json.dumps(loaded, indent=2))
    blueprint.save_blueprint(loaded, tmp_path)
    saved = json.loads(raw_path.read_text())

    assert saved["blueprint_version"] == blueprint.BLUEPRINT_VERSION
    assert saved["ir_version"] == blueprint.LEGACY_IR_VERSION
    assert saved["vendor_extension"] == {"keep": "legacy"}
    assert saved["nodes"] == legacy["nodes"]
    assert saved["edges"] == legacy["edges"]
    assert saved["base_preset"] == legacy["base_preset"]
    assert saved["name"] == legacy["name"]
    assert saved["id"] == legacy["id"]
    assert saved["metadata"]["origin"] == "hand-written"
    assert (
        blueprint.compile_blueprint(saved)["compiled"]["fingerprint"]
        == before_fingerprint
    )


def test_blueprint_from_preset_is_deterministic_and_leaves_presets_alone():
    presets_before = json.dumps(presets.PRESETS, sort_keys=True)
    overrides = {"n_layer": 6, "n_heads": 8}
    settings = {"block_size": 96}

    first = blueprint.blueprint_from_preset("synth", "demo", overrides, settings)
    second = blueprint.blueprint_from_preset("synth", "demo", overrides, settings)

    assert first["base_preset"] == "demo"
    assert first["blueprint_version"] == blueprint.BLUEPRINT_VERSION
    assert first["ir_version"] == blueprint.IR_VERSION
    assert _core(first)["config"] == overrides
    preset_node = next(node for node in first["nodes"] if node["type"] == "Preset/Base")
    assert preset_node["config"] == {"preset": "demo"}
    export_node = next(
        node for node in first["nodes"] if node["type"] == "Export Target"
    )
    assert export_node["config"] == {"targets": ["checkpoint_pt"]}
    assert first["edges"] == []
    assert first["train_settings"] == {"block_size": 96}
    assert first["compiled"]["fingerprint"] == second["compiled"]["fingerprint"]
    assert json.dumps(presets.PRESETS, sort_keys=True) == presets_before

    result = blueprint.compile_blueprint(first)
    assert result["ok"], result["errors"]
    assert result["compiled"]["arch_overrides"] == overrides
    assert result["compiled"]["train_settings"] == {"block_size": 96}


def test_synthesized_blueprint_saves_and_reloads_identically(tmp_path):
    synthesized = blueprint.blueprint_from_preset(
        "synth-save", "demo", {"n_layer": 5}, {"block_size": 64}
    )

    path = blueprint.save_blueprint(synthesized, tmp_path)
    loaded = blueprint.load_blueprint("synth-save", tmp_path)
    saved = json.loads(path.read_text())

    assert _core(loaded)["config"] == {"n_layer": 5}
    assert loaded["train_settings"] == {"block_size": 64}
    assert loaded["compiled"]["fingerprint"] == synthesized["compiled"]["fingerprint"]
    assert saved["compiled"]["fingerprint"] == synthesized["compiled"]["fingerprint"]


def test_canvas_and_json_edits_share_one_document(tmp_path):
    bp = blueprint.new_blueprint("shared-doc", "demo")
    bp["nodes"][0]["position"] = {"x": 12, "y": 34}
    bp["nodes"][1]["config"]["n_layer"] = 6
    bp["vendor_extension"] = {"note": "keep"}

    blueprint.save_blueprint(bp, tmp_path)
    loaded = blueprint.load_blueprint("shared-doc", tmp_path)

    assert loaded["nodes"][0]["position"] == {"x": 12, "y": 34}
    assert loaded["nodes"][1]["config"]["n_layer"] == 6
    assert loaded["vendor_extension"] == {"note": "keep"}
    assert blueprint.compile_blueprint(loaded)["compiled"]["arch_overrides"] == {
        "n_layer": 6
    }


def test_save_is_atomic(tmp_path, monkeypatch):
    bp = blueprint.new_blueprint("atomic", "demo")
    real_replace = blueprint.os.replace
    calls = []

    def spy_replace(src, dst):
        calls.append((Path(src), Path(dst)))
        assert Path(src).exists()
        real_replace(src, dst)

    monkeypatch.setattr(blueprint.os, "replace", spy_replace)
    path = blueprint.save_blueprint(bp, tmp_path)

    assert calls == [(path.with_suffix(".tmp"), path)]
    assert not path.with_suffix(".tmp").exists()
