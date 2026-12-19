import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dashboard

PAGE = dashboard.PAGE


def test_v2_toggle_default_on_with_local_rollback():
    assert 'const BP_V2_KEY = "blueprint_editor_v2";' in PAGE
    # default-on when unset; explicit "0" rolls back to legacy
    assert 'localStorage.getItem(BP_V2_KEY) !== "0"' in PAGE
    assert 'id="bp_v2_toggle"' in PAGE
    assert "default on" in PAGE.lower() or "default-on" in PAGE.lower()
    assert "rollback" in PAGE.lower() or "legacy editor" in PAGE.lower()


def test_v2_three_region_layout_and_panels():
    for ident in [
        "bp_v2_shell",
        "bp_v2_palette",
        "bp_v2_canvas_viewport",
        "bp_v2_inspector",
        "bp_v2_status",
        "bp_v2_palette_toggle",
        "bp_v2_inspector_toggle",
    ]:
        assert f'id="{ident}"' in PAGE
    assert 'data-region="palette"' in PAGE
    assert 'data-region="canvas"' in PAGE
    assert 'data-region="inspector"' in PAGE


def test_v2_palette_search_taxonomy_create():
    assert 'id="bp_v2_search"' in PAGE
    assert 'id="bp_v2_palette_list"' in PAGE
    assert "BP_V2_GROUPS" in PAGE
    assert "dragstart" in PAGE
    assert "bpV2CreateNode" in PAGE


def test_v2_wiring_keyboard_and_compat():
    assert "bpV2ConnectStart" in PAGE
    assert "bpV2ConnectComplete" in PAGE
    assert "incompatible" in PAGE
    assert "aria-keyshortcuts" in PAGE


def test_v2_inspector_unknown_fields_read_only():
    assert "bpV2RenderInspector" in PAGE
    assert "Unknown fields (read-only)" in PAGE
    assert "bp-v2-readonly" in PAGE


def test_v2_editor_commands():
    for name in [
        "bpV2Undo",
        "bpV2Redo",
        "bpV2DeleteSelection",
        "bpV2DuplicateSelection",
        "bpV2CopySelection",
        "bpV2PasteSelection",
        "bpV2FitView",
        "bpV2AutoLayout",
        "bpV2ToggleSnap",
    ]:
        assert f"function {name}(" in PAGE
    assert 'id="bp_v2_undo"' in PAGE
    assert 'id="bp_v2_redo"' in PAGE
    assert 'id="bp_v2_fit"' in PAGE
    assert 'id="bp_v2_autolayout"' in PAGE


def test_v2_dirty_save_load_and_json_toggle_same_document():
    assert "bpV2MarkDirty" in PAGE
    assert "bpV2Save" in PAGE
    assert "bpV2Load" in PAGE
    assert "Unsaved Blueprint changes" in PAGE
    assert 'id="bp_v2_toggle_json"' in PAGE
    assert "bpV2SyncJsonFromDoc" in PAGE
    assert "bpV2LoadJsonToDoc" in PAGE


def test_v2_compile_validate_error_list():
    assert 'id="bp_v2_validate"' in PAGE
    assert 'id="bp_v2_errors"' in PAGE
    assert "bpV2ShowValidation" in PAGE
    assert "tabIndex" in PAGE


def test_v2_json_only_fallback_cap():
    assert "JSON-only mode" in PAGE
    assert "BP_UI_NODE_LIMIT" in PAGE
    assert "BP_UI_EDGE_LIMIT" in PAGE


def test_quick_tuning_still_present():
    assert 'id="subtab_create_quick"' in PAGE
    assert 'id="b_bp_from_quick"' in PAGE
    assert "function bpPushQuickTuning()" in PAGE


def test_python_blueprint_validate_action_alias():
    # dashboard server handles validate same as compile
    src = Path(dashboard.__file__).read_text()
    assert '"validate"' in src
