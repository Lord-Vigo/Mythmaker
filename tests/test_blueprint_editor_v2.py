import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "models"))
import dashboard
from exporters.registry import CAPABILITY_TARGET_IDS
from graph_plan import GRAPH_COMBINES
from moe_gpt import MoEConfig
from presets import ARCH_ENUMS, PRESETS

PAGE = dashboard.PAGE
SCHEMA_LITERAL = re.search(r"const BP_CONFIG_SCHEMA = (\{.*?\});\n", PAGE, re.S).group(
    1
)
CONFIG_SCHEMA = json.loads(SCHEMA_LITERAL)


def _page_script():
    return PAGE.split("<script>", 1)[1].split("</script>", 1)[0]


def _js_function(name):
    start = PAGE.index(f"function {name}(")
    quote = None
    escaped = False
    depth = 0
    for i in range(start, len(PAGE)):
        ch = PAGE[i]
        if quote:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in "\"'`":
            quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return PAGE[start : i + 1]
    raise AssertionError(f"unbalanced function {name}")


def _help_functions():
    return "\n".join(
        _js_function(name)
        for name in ("bpV2HelpText", "bpV2NodeHelp", "bpV2FieldHelp", "bpV2PortHelp")
    )


def _run_node(cmd):
    node = shutil.which("node")
    assert node, "node is required for the dashboard DOM harness"
    proc = subprocess.run([node, "-e", cmd], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def _inspector_functions():
    names = [
        "bpV2Clone",
        "bpV2EnsureHistoryBaseline",
        "bpV2PushHistory",
        "bpV2RestoreHistory",
        "bpV2Undo",
        "bpV2Redo",
        "bpV2NodeConfigSpec",
        "bpV2ConfigDisplayValue",
        "bpV2FieldMeta",
        "bpV2RenderInspector",
    ]
    return "\n".join(_js_function(name) for name in names) + "\n" + _help_functions()


def _inspector_harness_prelude():
    return """
"use strict";
const BP_CONFIG_SCHEMA = __SCHEMA__;
const BP_HELP = __HELP__;
const CASES = __CASES__;
let BP = null;
let bpV2Selection = [];
let bpV2History = [];
let bpV2HistoryIndex = -1;
let bpDirty = false;
let bpV2Dirty = false;
let pushLabels = [];
let dirtyCalls = 0;
let syncCalls = 0;
let renderCalls = 0;
let messages = [];
const body = { innerHTML: "" };
const badge = { textContent: "", className: "" };
let controls = [];
function el(id) {
  if (id === "bp_v2_inspector_body") return body;
  if (id === "bp_v2_dirty_badge" || id === "bp_v2_status_dirty") return badge;
  return null;
}
function bpShow(msg) { messages.push(msg); }
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c =>
    ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"})[c]);
}
function bpV2SelectedNodes() {
  return (BP && BP.nodes || []).filter(n => bpV2Selection.includes(n.id));
}
function bpV2SyncJsonFromDoc() { syncCalls++; }
function bpV2MarkDirty() {
  dirtyCalls++;
  bpDirty = true;
  bpV2Dirty = true;
}
function bpV2Render() { renderCalls++; }
function parseControls(html) {
  const found = [];
  const re = /<(input|select|textarea)\\b([^>]*)>/g;
  let m;
  while ((m = re.exec(html)) !== null) {
    const tag = m[1];
    const attrs = m[2];
    if (attrs.indexOf('class="bp-v2-cfg"') < 0) continue;
    const attr = name => {
      const hit = attrs.match(new RegExp(name + '="([^"]*)"'));
      return hit ? hit[1] : "";
    };
    const ctl = {
      tag: tag,
      dataset: { k: attr("data-k"), t: attr("data-t") },
      type: attr("type"),
      min: attr("min"),
      max: attr("max"),
      step: attr("step"),
      placeholder: attr("placeholder"),
      options: [],
      value: attr("value")
    };
    if (tag === "textarea") {
      const start = m.index + m[0].length;
      ctl.value = html.slice(start, html.indexOf("</textarea>", start));
    }
    if (tag === "select") {
      const end = html.indexOf("</select>", m.index);
      const oRe = /<option value="([^"]*)"([^>]*)>/g;
      let om;
      while ((om = oRe.exec(html.slice(m.index, end))) !== null) {
        ctl.options.push(om[1]);
        if (om[2].indexOf("selected") >= 0) ctl.value = om[1];
      }
    }
    found.push(ctl);
  }
  return found;
}
body.querySelectorAll = function() {
  controls = parseControls(this.innerHTML);
  return controls;
};
"""


def _run_inspector_harness(cases):
    script = (
        _inspector_harness_prelude()
        + _inspector_functions()
        + """
const rawPush = bpV2PushHistory;
bpV2PushHistory = function(label) { pushLabels.push(label); rawPush(label); };
const results = [];
for (let i = 0; i < CASES.length; i++) {
  const c = CASES[i];
  const id = "n" + i;
  BP = { nodes: [{ id: id, type: c.type, config: c.config }], edges: [] };
  bpV2Selection = [id];
  bpV2History = [];
  bpV2HistoryIndex = -1;
  pushLabels = [];
  dirtyCalls = 0;
  syncCalls = 0;
  renderCalls = 0;
  messages = [];
  bpV2RenderInspector();
  const html = body.innerHTML;
  const before = JSON.parse(JSON.stringify(BP));
  if (c.edit) {
    const ctl = controls.find(x => x.dataset.k === c.edit.k);
    if (!ctl) throw new Error("missing control for " + c.edit.k);
    ctl.value = c.edit.value;
    ctl.onchange();
  }
  const afterEdit = JSON.parse(JSON.stringify(BP));
  const historyAfterEdit = { length: bpV2History.length, index: bpV2HistoryIndex };
  const callsAfterEdit = {
    dirty: dirtyCalls, sync: syncCalls, render: renderCalls, dirtyFlag: bpDirty
  };
  if (c.edit) bpV2Undo();
  const afterUndo = JSON.parse(JSON.stringify(BP));
  if (c.edit) bpV2Redo();
  results.push({
    type: c.type,
    html: html,
    controls: controls.map(x => ({
      k: x.dataset.k, t: x.dataset.t, tag: x.tag, type: x.type,
      min: x.min, max: x.max, placeholder: x.placeholder,
      options: x.options, value: x.value
    })),
    before: before,
    afterEdit: afterEdit,
    afterUndo: afterUndo,
    afterRedo: JSON.parse(JSON.stringify(BP)),
    pushLabels: pushLabels.slice(),
    historyAfterEdit: historyAfterEdit,
    callsAfterEdit: callsAfterEdit,
    historyLength: bpV2History.length,
    historyIndex: bpV2HistoryIndex,
    dirtyCalls: dirtyCalls,
    syncCalls: syncCalls,
    renderCalls: renderCalls,
    dirty: bpDirty,
    messages: messages
  });
}
console.log(JSON.stringify(results));
"""
    )
    script = script.replace("__SCHEMA__", json.dumps(CONFIG_SCHEMA))
    script = script.replace("__HELP__", json.dumps(_help_registry()))
    script = script.replace("__CASES__", json.dumps(cases))
    return json.loads(_run_node(script))


def _run_canvas_harness(cases):
    script = (
        """
"use strict";
const BP_CONFIG_SCHEMA = __SCHEMA__;
const BP_HELP = __HELP__;
const CASES = __CASES__;
const BP_UI_NODE_LIMIT = 512;
const BP_UI_EDGE_LIMIT = 2048;
let BP = null;
let bpV2Selection = [];
let bpV2Errors = [];
let bpV2Connect = null;
let bpV2ShowJson = false;
function fakeElement(tag) {
  return {
    tagName: tag, innerHTML: "", style: {}, dataset: {}, children: [],
    className: "", tabIndex: 0, textContent: "",
    appendChild(child) { this.children.push(child); },
    setAttribute() {}, querySelectorAll() { return []; },
    addEventListener() {}, setPointerCapture() {}, releasePointerCapture() {},
    removeEventListener() {}, closest() { return null; }
  };
}
const nodesEl = fakeElement("div");
const edgesEl = fakeElement("svg");
const fallback = fakeElement("div");
const badge = { textContent: "", className: "" };
globalThis.document = {
  createElement: fakeElement,
  createElementNS: function(ns, tag) { return fakeElement(tag); }
};
function el(id) {
  if (id === "bp_v2_nodes") return nodesEl;
  if (id === "bp_v2_edges") return edgesEl;
  if (id === "bp_v2_fallback") return fallback;
  if (id === "bp_v2_status_mode" || id === "bp_v2_dirty_badge") return badge;
  return null;
}
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c =>
    ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"})[c]);
}
function bpPortNames(ports) {
  return (ports || []).map(p => typeof p === "string" ? p : p.name);
}
function bpNodePorts() {
  return { inputs: [{ name: "tokens" }], outputs: [{ name: "hidden" }] };
}
function bpEdgeEndpoints() { return {}; }
function bpEdgeIsValid() { return true; }
function bpV2SetStatusMode() {}
function bpV2ApplyWorldTransform() {}
function bpV2NodeConfigSpec(node) {
  return (BP_CONFIG_SCHEMA && BP_CONFIG_SCHEMA[node.type]) || {};
}
const results = [];
for (const c of CASES) {
  nodesEl.innerHTML = "";
  edgesEl.innerHTML = "";
  BP = { nodes: [{ id: "n1", type: c.type, config: c.config }], edges: [] };
  bpV2Selection = ["n1"];
  __RENDER_CANVAS__
  results.push({ type: c.type, card: nodesEl.children[0].innerHTML, ports: edgesEl.children.length });
}
console.log(JSON.stringify(results));
"""
        + _help_functions()
        + "\n"
        + _js_function("bpV2RenderCanvas")
    )
    script = script.replace("__SCHEMA__", json.dumps(CONFIG_SCHEMA))
    script = script.replace("__HELP__", json.dumps(_help_registry()))
    script = script.replace("__CASES__", json.dumps(cases))
    script = script.replace("__RENDER_CANVAS__", "bpV2RenderCanvas();")
    return json.loads(_run_node(script))


def _run_palette_harness(ops):
    script = """
"use strict";
const BP_HELP = __HELP__;
const OPS = __OPS__;
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c =>
    ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"})[c]);
}
function fakeElement(tag) {
  return {
    tagName: tag, className: "", innerHTML: "", textContent: "", draggable: false,
    title: "", attrs: {}, children: [],
    setAttribute(k, v) { this.attrs[k] = v; },
    appendChild(child) { this.children.push(child); }
  };
}
const root = fakeElement("div");
globalThis.document = { createElement: fakeElement };
function el(id) { return id === "bp_v2_palette_list" ? root : { value: "" }; }
function bpV2AllOps() { return [{ name: "Test", ops: OPS }]; }
function bpV2CreateNode() {}
"""
    script += (
        _help_functions()
        + "\n"
        + _js_function("bpV2RenderPalette")
        + r"""
bpV2RenderPalette();
const items = root.children[0].children[1].children;
console.log(JSON.stringify(items.map(b => ({
  text: b.innerHTML, title: b.title, aria: b.attrs["aria-label"], cls: b.className
}))));
"""
    )
    script = script.replace("__HELP__", json.dumps(_help_registry()))
    script = script.replace("__OPS__", json.dumps(ops))
    return json.loads(_run_node(script))


def test_dashboard_js_is_valid_and_placeholders_are_substituted(tmp_path):
    assert "__BP_" not in PAGE
    assert f"const BP_CONFIG_SCHEMA = {SCHEMA_LITERAL};" in PAGE
    script = tmp_path / "dashboard.js"
    script.write_text(_page_script())
    node = shutil.which("node")
    assert node, "node is required to check generated dashboard JS"
    proc = subprocess.run(
        [node, "--check", str(script)], capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr


def test_config_schema_covers_every_supported_config_key():
    assert set(CONFIG_SCHEMA) == set(dashboard.OP_REGISTRY)
    for op, spec in dashboard.OP_REGISTRY.items():
        assert set(CONFIG_SCHEMA[op]) == set(spec.config_types)
        for meta in CONFIG_SCHEMA[op].values():
            assert "type" in meta


def test_config_schema_uses_registry_defaults_bounds_and_choices():
    defaults = MoEConfig()
    core = CONFIG_SCHEMA["Core"]
    assert core["model_family"]["choices"] == list(ARCH_ENUMS["model_family"])
    assert core["d_model"]["default"] == defaults.d_model
    assert core["d_model"]["min"] == 1
    assert core["n_big_experts"]["min"] == 0
    assert core["sticky_loss_coef"]["min"] == 0
    assert core["n_layer"]["max"] == dashboard.MAX_N_LAYER
    assert CONFIG_SCHEMA["Preset/Base"]["preset"]["choices"] == sorted(PRESETS)
    assert CONFIG_SCHEMA["Export Target"]["targets"]["choices"] == list(
        CAPABILITY_TARGET_IDS
    )
    assert CONFIG_SCHEMA["Parallel Mixer"]["combine"]["choices"] == list(GRAPH_COMBINES)
    assert CONFIG_SCHEMA["Block Repeat"]["count"]["min"] == 1
    assert CONFIG_SCHEMA["SSM Mixer"]["d_state"]["default"] == (defaults.mamba_d_state)
    assert CONFIG_SCHEMA["LM Head"]["tie_weights"]["default"] == (defaults.tie_weights)


def test_inspector_exposes_all_keys_on_unset_configs():
    cases = [{"type": op, "config": {}, "edit": None} for op in dashboard.OP_REGISTRY]
    for result in _run_inspector_harness(cases):
        assert {c["k"] for c in result["controls"]} == set(
            CONFIG_SCHEMA[result["type"]]
        )
        assert result["html"].count(", unset") >= len(CONFIG_SCHEMA[result["type"]])


def test_inspector_controls_use_schema_types_defaults_bounds_and_choices():
    results = {
        r["type"]: r
        for r in _run_inspector_harness(
            [
                {"type": "Core", "config": {}, "edit": None},
                {"type": "Export Target", "config": {}, "edit": None},
                {"type": "Parallel Mixer", "config": {}, "edit": None},
                {"type": "Attention Core", "config": {}, "edit": None},
            ]
        )
    }
    core = results["Core"]
    controls = {c["k"]: c for c in core["controls"]}
    assert controls["model_family"]["tag"] == "select"
    assert controls["model_family"]["options"] == [""] + [
        str(x) for x in ARCH_ENUMS["model_family"]
    ]
    assert controls["rms_norm"]["tag"] == "select"
    assert controls["rms_norm"]["options"] == ["", "true", "false"]
    assert controls["n_layer"]["tag"] == "input"
    assert controls["n_layer"]["type"] == "number"
    assert controls["n_layer"]["min"] == "1"
    assert controls["n_layer"]["max"] == str(dashboard.MAX_N_LAYER)
    assert "default: 24" in core["html"]
    assert f"max: {dashboard.MAX_N_LAYER}" in core["html"]
    assert "min: 1" in core["html"]
    assert controls["d_model"]["placeholder"] == "unset"
    targets = results["Export Target"]["controls"][0]
    assert targets["tag"] == "select"
    assert targets["options"] == [str(x) for x in CAPABILITY_TARGET_IDS]
    assert "choices:" in results["Export Target"]["html"]
    assert {c["k"] for c in results["Parallel Mixer"]["controls"]} == {"combine"}
    assert results["Parallel Mixer"]["controls"][0]["options"] == [""] + list(
        GRAPH_COMBINES
    )
    assert {c["k"] for c in results["Attention Core"]["controls"]} == {
        "n_heads",
        "head_dim",
        "causal",
        "rope",
    }


def test_inspector_edit_preserves_unknown_fields_and_supports_undo():
    config = {"d_model": 512, "custom": {"keep": [1, 2]}}
    result = _run_inspector_harness(
        [
            {
                "type": "Core",
                "config": config,
                "edit": {"k": "n_layer", "value": "12"},
            }
        ]
    )[0]
    edited = result["afterEdit"]["nodes"][0]["config"]
    assert edited["n_layer"] == 12
    assert edited["custom"] == config["custom"]
    assert result["afterUndo"] == result["before"]
    assert result["afterRedo"] == result["afterEdit"]
    assert result["pushLabels"] == ["config"]
    assert result["callsAfterEdit"]["dirtyFlag"]
    assert result["callsAfterEdit"]["dirty"] == 1
    assert result["callsAfterEdit"]["sync"] == 1
    assert result["callsAfterEdit"]["render"] == 1
    assert "Unknown fields (read-only)" in result["html"]
    assert 'class="bp-v2-readonly" readonly' in result["html"]


def test_inspector_empty_input_clears_config_key():
    result = _run_inspector_harness(
        [
            {
                "type": "Core",
                "config": {"d_model": 512},
                "edit": {"k": "d_model", "value": ""},
            }
        ]
    )[0]
    assert "d_model" not in result["afterEdit"]["nodes"][0]["config"]
    assert result["afterUndo"] == result["before"]


def test_inspector_validates_bounds_choices_and_list_fields():
    invalid = _run_inspector_harness(
        [
            {"type": "Core", "config": {}, "edit": {"k": "n_layer", "value": "0"}},
            {"type": "Core", "config": {}, "edit": {"k": "n_layer", "value": "999"}},
            {
                "type": "Core",
                "config": {},
                "edit": {"k": "model_family", "value": "bogus"},
            },
            {
                "type": "Export Target",
                "config": {},
                "edit": {"k": "targets", "value": ["bogus"]},
            },
            {
                "type": "Export Target",
                "config": {"targets": [CAPABILITY_TARGET_IDS[0]]},
                "edit": {"k": "targets", "value": [CAPABILITY_TARGET_IDS[0]]},
            },
        ]
    )
    for result in invalid[:4]:
        assert result["afterEdit"] == result["before"]
        assert result["messages"]
        assert result["callsAfterEdit"]["dirty"] == 0
    assert invalid[4]["afterEdit"]["nodes"][0]["config"]["targets"] == [
        CAPABILITY_TARGET_IDS[0]
    ]
    assert invalid[4]["callsAfterEdit"]["dirty"] == 1


def test_inspector_displays_legacy_values_and_accessible_labels():
    result = _run_inspector_harness(
        [
            {
                "type": "Export Target",
                "config": {"targets": ["legacy-target"]},
                "edit": None,
            },
            {
                "type": "Core",
                "config": {"model_family": "legacy-family"},
                "edit": None,
            },
        ]
    )[0]
    assert "legacy-target (legacy)" in result["html"]
    assert 'for="bp_v2_cfg_targets"' in result["html"]
    assert 'id="bp_v2_cfg_targets"' in result["html"]
    assert 'aria-label="targets:' in result["html"]
    assert "multiple" in result["html"]


def test_help_registry_covers_all_config_fields_and_learn_more_lists_them():
    expected = dashboard._bp_help_registry()
    all_keys = {k for fields in CONFIG_SCHEMA.values() for k in fields}
    assert all_keys <= set(expected["fields"])
    results = _run_inspector_harness(
        [
            {"type": "Core", "config": {}, "edit": None},
            {"type": "Dense FeedForward", "config": {}, "edit": None},
        ]
    )
    assert "Field help" in results[0]["html"]
    assert 'data-field="sticky_window"' in results[0]["html"]
    assert 'data-field="activation"' in results[1]["html"]


def test_node_cards_show_config_summary_without_losing_port_summaries():
    card = _run_canvas_harness(
        [
            {
                "type": "Core",
                "config": {"d_model": 512, "n_layer": 12},
            }
        ]
    )[0]["card"]
    assert 'class="bp-v2-node-cfg"' in card
    assert (
        '<span class="k">d_model</span><span class="v" title="512">512</span>' in card
    )
    assert '<span class="k">n_layer</span><span class="v" title="12">12</span>' in card
    assert "bp-v2-port-in" in card and "bp-v2-port-out" in card
    assert 'class="bp-v2-port-row"' in card
    assert 'class="bp-v2-port-col in"' in card and 'class="bp-v2-port-col out"' in card
    assert 'class="sub bp-v2-node-cfg-empty"' not in card


def test_node_cards_show_unknown_legacy_config_keys_after_known_keys():
    card = _run_canvas_harness(
        [
            {
                "type": "Core",
                "config": {"legacy_knob": 7, "d_model": 512, "n_layer": 12},
            }
        ]
    )[0]["card"]
    assert '<span class="k">d_model</span>' in card
    assert '<span class="k">n_layer</span>' in card
    assert (
        '<span class="k">legacy_knob</span><span class="v" title="7">7</span>' in card
    )
    assert "+1 more" not in card


def test_tooltip_portal_avoids_clipping_and_preserves_css_fallbacks():
    assert ".bp-v2-tip-open" in PAGE
    assert "document.body.appendChild(tip)" in PAGE
    assert '"pointerover"' in PAGE and '"focusin"' in PAGE
    assert ".bp-v2-help-wrap:hover .bp-tip" in PAGE
    assert ".bp-v2-help-wrap:focus .bp-tip" in PAGE


def test_node_card_summary_css_is_compact():
    assert ".bp-v2-node-cfg {" in PAGE
    assert ".bp-v2-kv {" in PAGE
    assert ".bp-v2-kv .v {" in PAGE
    assert "text-overflow:ellipsis" in PAGE


def test_v2_toggle_default_on_with_local_rollback():
    assert 'const BP_V2_KEY = "blueprint_editor_v2";' in PAGE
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
    src = Path(dashboard.__file__).read_text()
    assert '"validate"' in src


def _help_registry():
    m = re.search(r"const BP_HELP = (\{.*?\});\nfunction bpV2AllOps", PAGE, re.S)
    assert m, "missing BP_HELP registry"
    return json.loads(m.group(1))


def test_help_registry_is_centralized_and_keyed():
    reg = _help_registry()
    assert set(reg["nodes"]).issuperset({"Core", "Routed MoE", "Transformer Block"})
    core = reg["nodes"]["Core"]
    assert core["summary"]
    assert "d_model" in reg["fields"]
    assert reg["fields"]["d_model"]["short"]
    assert "n_heads" in reg["fields"]
    assert "config" in reg["ports"]
    all_ports = {
        p.name
        for spec in dashboard.OP_REGISTRY.values()
        for p in (*spec.inputs, *spec.outputs)
    }
    assert all_ports <= set(reg["ports"])
    assert set(reg["nodes"]) == set(dashboard.OP_REGISTRY)
    assert reg["nodes"].get("UnknownType") is None


def test_palette_has_accessible_tooltips_from_registry():
    reg = _help_registry()
    assert ".bp-v2-help-wrap:hover .bp-tip" in PAGE
    assert ".bp-v2-help-wrap:focus .bp-tip" in PAGE
    assert ".bp-v2-help-wrap:focus-visible .bp-tip" in PAGE
    items = {
        b["aria"]: b for b in _run_palette_harness(["Core", "Routed MoE", "UnknownOp"])
    }
    core = items[f"Core. {reg['nodes']['Core']['summary']}"]
    assert "bp-v2-item bp-v2-help-wrap" in core["cls"]
    assert 'role="tooltip"' in core["text"]
    assert reg["nodes"]["Core"]["summary"] in core["text"]
    fallback = items["UnknownOp. No help available yet."]
    assert "UnknownOp" in fallback["text"]
    assert "No help available yet." in fallback["text"]


def test_node_ports_have_tooltips_and_keyboard_focus():
    reg = _help_registry()
    cards = {
        r["type"]: r["card"]
        for r in _run_canvas_harness(
            [
                {"type": "Core", "config": {}},
                {"type": "Attention Core", "config": {}},
                {"type": "UnknownOp", "config": {}},
            ]
        )
    }
    core = cards["Core"]
    assert reg["ports"]["tokens"]["short"] in core
    assert "data-help=" in core and 'role="tooltip"' in core
    assert reg["nodes"]["Core"]["summary"] in core
    assert 'tabindex="0"' in core and 'aria-label="Core.' in core
    assert reg["ports"]["hidden"]["short"] in cards["Attention Core"]
    assert 'pel.setAttribute("role","button");' in PAGE
    assert "pel.tabIndex = 0;" in PAGE


def test_inspector_renders_field_help_and_learn_more_panel():
    names = [
        "bpV2Clone",
        "bpV2EnsureHistoryBaseline",
        "bpV2PushHistory",
        "bpV2RestoreHistory",
        "bpV2Undo",
        "bpV2Redo",
        "bpV2NodeConfigSpec",
        "bpV2ConfigDisplayValue",
        "bpV2FieldMeta",
        "bpV2HelpText",
        "bpV2NodeHelp",
        "bpV2FieldHelp",
        "bpV2RenderInspector",
    ]
    funcs = "\n".join(_js_function(name) for name in names)
    script = (
        _inspector_harness_prelude()
        + funcs
        + r"""
const results = [];
for (const c of CASES) {
  BP = { nodes: [{ id: "n1", type: c.type, config: c.config || {} }], edges: [] };
  bpV2Selection = ["n1"]; bpV2History=[]; bpV2HistoryIndex=-1;
  bpV2RenderInspector();
  results.push({ html: body.innerHTML, controls: parseControls(body.innerHTML) });
}
console.log(JSON.stringify(results));
"""
    )
    script = script.replace("__SCHEMA__", json.dumps(CONFIG_SCHEMA))
    script = script.replace("__HELP__", json.dumps(_help_registry()))
    script = script.replace(
        "__CASES__",
        json.dumps(
            [
                {"type": "Core", "config": {}},
                {"type": "Transformer Block", "config": {}},
                {"type": "UnknownOp", "config": {"mystery": 1}},
            ]
        ),
    )
    out = json.loads(_run_node(script))
    core = out[0]["html"]
    assert "bp-v2-learn-more" in core
    assert "Learn more" in core
    assert "Model width" in core or "d_model" in core
    assert "bp-v2-field-help" in core
    assert "Technical" in core or "technical" in core
    unknown = out[2]["html"]
    assert "No help available" in unknown or "bp-v2-learn-more" in unknown
    assert any(c["dataset"]["k"] == "d_model" for c in out[0]["controls"])


def test_dashboard_completeness_help_registry():
    page = dashboard.PAGE
    assert "__BP_HELP_REGISTRY__" not in page
    expected = dashboard._bp_help_registry()
    literal = json.dumps(expected, separators=(",", ":"))
    assert f"const BP_HELP = {literal};" in page
    assert set(expected["nodes"]) == set(dashboard.OP_REGISTRY)
    all_keys = {k for fields in CONFIG_SCHEMA.values() for k in fields}
    assert set(expected["fields"]) <= all_keys
