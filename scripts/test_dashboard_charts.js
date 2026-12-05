// Regression harness for dashboard updateCharts(): stubs the DOM + Chart.js,
// runs the real served JS, and asserts every chart got populated.
//
// Usage:
//   curl -s http://localhost:8000/ | sed -n '/<script>/,/<\/script>/p' \
//     | sed '1d;$d' > /tmp/dash.js
//   node scripts/test_dashboard_charts.js runs/<run>/metrics.jsonl
// (override the JS source with DASH_JS=/path/to/dash.js; a missing element
//  is treated as missing in the real DOM, so this harness catches the
//  "chart created for a canvas that no longer exists" class of bug)
const fs = require("fs");

const metricsPath = process.argv[2];
if (!metricsPath) { console.error("usage: node test_updatecharts.js <metrics.jsonl>"); process.exit(2); }

// --- stub DOM ---
const idsWithEl = new Set([
  "badge", "subtitle", "f_preset", "f_train_preset", "f_train_preset_info",
  "f_resume", "f_states", "f_batch", "f_block",
   "f_d_model", "f_layers", "f_heads", "f_head_dim", "f_experts",
   "f_topk", "f_edff", "f_shexperts", "f_shdff",
    "f_vocab", "f_bigexperts", "f_bigdff", "f_prerhidden", "f_dropout",
    "f_model_family", "f_mixer_type", "f_mixer_pattern", "f_mamba_norm",
    "f_mamba_state", "f_mamba_conv", "f_mamba_expand", "f_mamba_dtrank",
    "f_mamba_combine", "f_dense_target", "f_position_type", "f_dense_dff",
   "f_compat_target", "arch_compat",

   "f_device", "f_device_info", "f_run_name", "f_anchor", "f_auxcoef",
   "f_cechunk", "f_eval", "f_evalb", "f_gradckpt", "f_lr", "f_minlr",
   "f_prer", "f_ropescale", "f_sample", "f_save", "f_saveevery", "f_seed",
   "f_spike", "f_steps", "f_sticky", "f_stickywin", "f_warmup", "f_wd",
   "f_zcoef", "f_amp", "ckpts",

   "f_cache", "f_telemetry", "f_televery", "f_telegrad", "f_teleattn",
   "f_rms", "f_shexgate", "f_attnbias", "f_renorm",

  "b_start", "b_pause", "b_save", "b_stop", "b_quit", "b_savepreset", "b_updatepreset", "b_delpreset", "ctl_msg",
  "c_loss", "c_lr", "c_aux", "c_router", "c_entropy", "c_grad",
  "c_tp", "c_rss", "c_loc", "c_experts", "c_heat", "c_iso", "c_attn", "c_land",
  "c_gradbox",
  "i_frame", "b_diag_prev", "b_diag_next", "b_iso_mode", "b_iso_rot", "b_iso_play",
  "b_replay", "b_land_load", "diag_label",
  "k_ce", "k_val", "k_gap", "k_lr", "k_aux", "k_z", "k_sw", "k_ent", "k_cv",
  "k_tok", "k_tflops", "k_ratio", "k_rss",
  "bar", "s_step", "s_tokens", "s_eta", "s_elap", "s_lr", "s_rss",
  "last_sample",
  // tabs
  "tabbtn_training", "tabbtn_create", "tabbtn_preproc",
  "view_training", "view_create", "view_preproc",
  "subtab_create_quick", "subtab_create_blueprint",
  "create_quick", "create_blueprint", "create_status",
  "bp_name", "bp_base", "bp_list", "bp_json", "bp_status",
  "b_bp_new", "b_bp_from_quick", "b_bp_load", "b_bp_delete",
  "b_bp_compile", "b_bp_save", "b_bp_train",
  "bp_graph_op", "bp_graph_add", "bp_graph_clear", "bp_graph_canvas",
  "bp_graph_edges", "bp_graph_nodes", "bp_edge_from", "bp_edge_from_port",
  "bp_edge_to", "bp_edge_to_port", "bp_edge_add", "bp_edge_list",
  // pre-process tab
  "pp_badge", "pp_log", "pp_run_line", "pp_phase_line", "pp_bar",
   "pp_bar_fill", "pp_msg", "pp_guard",
   "b_pp_run", "b_pp_dry", "b_pp_stop",
   "f_pp_target", "f_pp_valfrac", "f_pp_seed", "f_pp_dedup", "f_pp_resume",
   "f_pp_include", "f_pp_exclude", "f_pp_budget", "f_pp_out",
   "f_pp_mode", "f_pp_tokenizer", "f_pp_vocab", "f_pp_tokchars",
   "pp_layout", "pp_path_tools", "pp_legacy_hint", "pp_fs_up", "pp_fs_path",
   "pp_fs_roots", "pp_fs_list", "pp_drop", "pp_selected", "pp_clear_sel",
   "pp_fs_add",

   "pp_domain_chips", "pp_domains", "pp_dataset", "pp_domain_rows",
   "f_dataset", "f_dataset_info", "pp_ds_sel",
  "tbl", "model_info",
]);
function makeCtx() { return {}; }
function makeEl(id, tagName) {
  if (!idsWithEl.has(id) && id !== "dynamic") return null;
  const classes = new Set();
  const node = {
    id, tagName: String(tagName || "div").toUpperCase(), title: "", disabled: false,
    style: {}, value: "", checked: false, options: [], dataset: {}, attributes: {},
    children: [], listeners: {}, parentNode: null, tabIndex: -1, captures: 0,
    releases: 0, onclick: null, className: "", tBodies: [{innerHTML: ""}],
    classList: {
      add(name) { classes.add(name); },
      remove(name) { classes.delete(name); },
      contains(name) { return classes.has(name); },
      toggle(name, force) {
        const on = force === undefined ? !classes.has(name) : !!force;
        if (on) classes.add(name); else classes.delete(name);
        return on;
      },
    },
    addEventListener(type, fn) {
      (this.listeners[type] ||= []).push(fn);
    },
    removeEventListener(type, fn) {
      this.listeners[type] = (this.listeners[type] || []).filter(f => f !== fn);
    },
    dispatchEvent(ev) {
      const event = {...ev, type: ev.type, target: ev.target || this,
        preventDefault() { event.defaultPrevented = true; },
        stopPropagation() { event.propagationStopped = true; }};
      let current = this;
      while (current && !event.propagationStopped) {
        for (const fn of current.listeners?.[event.type] || []) fn(event);
        current = current.parentNode;
      }
      return !event.defaultPrevented;
    },
    appendChild(child) { child.parentNode = this; this.children.push(child); return child; },
    setAttribute(key, value) {
      this.attributes[key] = String(value);
      if (key === "tabindex") this.tabIndex = Number(value);
    },
    getAttribute(key) { return this.attributes[key] ?? null; },
    focus() { global.document.activeElement = this; },
    setPointerCapture() { this.captures++; },
    releasePointerCapture() { this.releases++; },
    remove() {
      if (!this.parentNode) return;
      this.parentNode.children = this.parentNode.children.filter(c => c !== this);
      this.parentNode = null;
    },
    closest(selector) {
      let current = this;
      while (current) {
        if (selector === "button[data-edge-index]"
              && current.tagName === "BUTTON"
              && current.dataset.edgeIndex !== undefined) return current;
        if (selector === "[data-path]" && current.dataset.path !== undefined)
          return current;
        if (selector === "[data-root]" && current.dataset.root !== undefined)
          return current;
        if (selector === "[data-i]" && current.dataset.i !== undefined)
          return current;
        current = current.parentNode;
      }
      return null;
    },
    querySelectorAll(selector) {
      const cls = selector.startsWith(".") ? selector.slice(1) : null;
      const found = [];
      const walk = parent => {
        for (const child of parent.children) {
          if (cls === null || child.classList.contains(cls)) found.push(child);
          walk(child);
        }
      };
      walk(this);
      return found;
    },
  };
  if (id.startsWith("c_")) node.getContext = makeCtx;
  Object.defineProperty(node, "innerHTML", {
    configurable: true,
    get() { return node._innerHTML || ""; },
    set(value) { node._innerHTML = String(value); node.children = []; },
  });
  Object.defineProperty(node, "textContent", {
    configurable: true,
    get() { return node._textContent || ""; },
    set(value) { node._textContent = String(value); node.children = []; },
  });
  return node;
}
const els = {};
if (process.env.DASH_HTML) {
  const html = fs.readFileSync(process.env.DASH_HTML, "utf8");
  const missing = [...idsWithEl].filter(id => !html.includes(`id="${id}"`));
  if (missing.length) {
    console.log("FAIL: stubbed ids missing from page HTML:", missing.join(", "));
    process.exit(1);
  }
}
const documentListeners = {};
global.document = {
  children: [],
  getElementById: (id) => els[id] ??= makeEl(id),
  createElement: (tag) => makeEl("dynamic", tag),
  createElementNS: (_ns, tag) => makeEl("dynamic", tag),
  querySelectorAll(selector) {
    const cls = selector.startsWith(".") ? selector.slice(1) : null;
    const found = [];
    const walk = parent => {
      for (const child of parent.children) {
        if (cls === null || child.classList.contains(cls)) found.push(child);
        walk(child);
      }
    };
    walk(this);
    return found;
  },
  addEventListener(type, fn) { (documentListeners[type] ||= []).push(fn); },
  removeEventListener(type, fn) {
    documentListeners[type] = (documentListeners[type] || []).filter(f => f !== fn);
  },
  dispatchEvent(ev) {
    const event = {...ev, type: ev.type, target: ev.target || this,
      preventDefault() { event.defaultPrevented = true; }};
    for (const fn of documentListeners[event.type] || []) fn(event);
    return !event.defaultPrevented;
  },
};

// --- stub Chart.js that records datasets ---
const created = [];
class Chart {
  constructor(ctx, cfg) { this.data = cfg.data; created.push(this); }
  update() {}
}
global.Chart = Chart;
global.window = {};
global.localStorage = { getItem: () => null, setItem() {} };
global.fetch = async () => ({ ok: false, json: async () => ({}) });
global.requestAnimationFrame = fn => { fn(); return 1; };

// --- load the real dashboard JS, minus boot code that runs on load ---
let src = fs.readFileSync(process.env.DASH_JS || "/tmp/opencode/dash.js", "utf8");
// syntax-check the untouched page JS FIRST: the stripping below removes
// whole function bodies (refresh), which would hide syntax errors in them
try { new Function(src); }
catch (e) { console.log("FAIL: page JS has a syntax error:", e.message); process.exit(1); }
src = src.replace(/el\("b_start"\)\.onclick[\s\S]*?^};/m, "");   // start handler
src = src.replace(/el\("b_pause"\)\.onclick[\s\S]*?};/, "");     // pause
src = src.replace(/el\("b_save"\)\.onclick[\s\S]*?};/, "");      // save
src = src.replace(/el\("b_stop"\)\.onclick[\s\S]*?};/, "");      // stop
src = src.replace(/el\("b_quit"\)\.onclick[\s\S]*?};/, "");      // quit
src = src.replace(/el\("f_preset"\)\.onchange[^\n]*\n/, "");      // preset change
src = src.replace(/el\("f_train_preset"\)\.onchange[^\n]*\n/, ""); // preset change
src = src.replace(/for \(const id of ARCH_IDS\) el\(id\)\.addEventListener[^;]*;/, "");
src = src.replace(/refresh\(\);/, "");
src = src.replace(/setInterval\(refresh, 2000\);/, "");
// stub fetch-dependent functions instead of exercising them
src = src.replace(/async function refresh\(\)[\s\S]*?\n}\n/, "async function refresh() {}\n");
src = src.replace(/async function post\(\w+, \w+\)[\s\S]*?\n}\n/, "async function post() {}\n");

const events = fs.readFileSync(metricsPath, "utf8").trim().split("\n")
  .map(l => JSON.parse(l));

const run = new Function(src + `
return { updateCharts, fillModelInfo, mkChart, charts, currentPreset, setPreset,
  bpShow, bpGraphLoad, bpGraphAddNode, bpGraphAddEdge, bpGraphDeleteEdge,
  bpGraphDeleteNode, bpGraphMoveNode, bpGraphRender, bpGraphRedrawEdges,
  bpGraphSelect, bpRefreshEdgeSelectors, bpRead, switchCreateSubtab,
  fsList, fetchSummary, scheduleSummary,
  applyCompatTarget, applyFamilyMixerCoupling, refreshArchUI,
  compatTarget, archContext, exportBlockers,
  getFs: () => PP_FS, getSelected: () => PP_SELECTED,
  getSummaryAttempted: () => summaryAttempted,
  getSummaryInflight: () => summaryInflight,
  getSummaryQueued: () => summaryQueued,
  getSummaryFailed: () => summaryFailed,
  getSummaryError: () => summaryError,
  setHub: (value) => { HUB = value; },
  startReplay, stopReplay, replayTick,
  setTelemetry: (frames) => { TELEMETRY = frames; DIAG_INDEX = 0; },
  setDiagIndex: (value) => { DIAG_INDEX = value; },
  getDiagIndex: () => DIAG_INDEX,
  getReplayEnd: () => REPLAY_END };
`)();

// preset selectors in Training and Create must stay synchronized
const presetA = document.getElementById("f_preset");
const presetB = document.getElementById("f_train_preset");
presetA.value = "spec32";
presetB.value = "spec32";
run.setPreset("demo");
if (presetA.value !== "demo" || presetB.value !== "demo") {
  console.log("FAIL: preset selectors did not synchronize");
  process.exit(1);
}

const caps = {
  trainable: true, resume_compatible: true, checkpoint_pt: true,
  gguf_qwen2moe: true, gguf_qwen2_dense: false, gguf_gpt: false,
  hf_safetensors: false,
  reasons: {
    checkpoint_pt: [], gguf_qwen2moe: [],
    gguf_qwen2_dense: ["dense_target must be qwen2"],
    gguf_gpt: ["dense_target must be gpt2"],
    hf_safetensors: ["target exporter not implemented yet"],
  },
};
run.bpShow({ ok: true, compiled: { export_capabilities: caps,
  fingerprint: "x", summary: { total_params: 1000 } }, warnings: [] });
const bpText = document.getElementById("bp_status").textContent;
for (const key of ["gguf_qwen2moe", "gguf_qwen2_dense", "gguf_gpt", "hf_safetensors"]) {
  if (!bpText.includes(key)) {
    console.log("FAIL: blueprint status omitted export target", key);
    process.exit(1);
  }
}

const graphBp = {
  blueprint_version: 1, ir_version: 2, id: "bp-editor-test",
  name: "editor-test", base_preset: "demo",
  nodes: [
    {id: "preset", type: "Preset/Base", config: {preset: "demo"}, position: {x: 20, y: 20}},
    {id: "core", type: "Core", config: {}, position: {x: 240, y: 20}},
    {id: "export", type: "Export Target", config: {targets: ["checkpoint_pt"]}, position: {x: 460, y: 20}},
  ],
  edges: [], viewport: {x: 0, y: 0, zoom: 1}, metadata: {}, train_settings: {}, compiled: {},
};
const bpJsonEl = document.getElementById("bp_json");
bpJsonEl.value = JSON.stringify(graphBp);
let graphThrew = null;
try {
  run.bpGraphLoad();
  run.bpGraphRender();
  document.getElementById("bp_graph_op").value = "Attention Mixer";
  run.bpGraphAddNode();
  run.bpGraphMoveNode("core", 123, 456);
  document.getElementById("bp_edge_from").value = "core";
  document.getElementById("bp_edge_from_port").value = "config";
  document.getElementById("bp_edge_to").value = "export";
  document.getElementById("bp_edge_to_port").value = "config";
  run.bpGraphAddEdge();
} catch (e) { graphThrew = e; }
if (graphThrew) {
  console.log("FAIL: blueprint graph editor threw:", graphThrew.message);
  process.exit(1);
}
const edited = JSON.parse(bpJsonEl.value);
if (edited.nodes.length !== 4 || edited.nodes[3].type !== "Attention Mixer") {
  console.log("FAIL: graph editor did not add a node");
  process.exit(1);
}
const core = edited.nodes.find(n => n.id === "core");
if (!core || core.position.x !== 123 || core.position.y !== 456) {
  console.log("FAIL: graph editor did not move a node");
  process.exit(1);
}
if (edited.edges.length !== 1 || edited.edges[0].to_node !== "export") {
  console.log("FAIL: graph editor did not add an edge");
  process.exit(1);
}
run.bpGraphDeleteEdge(0);
if (JSON.parse(bpJsonEl.value).edges.length !== 0) {
  console.log("FAIL: graph editor did not delete an edge");
  process.exit(1);
}
console.log("PASS: blueprint graph editor node/edge/move/json sync");

function graphFail(message) {
  console.log("FAIL: " + message);
  process.exit(1);
}
function setBp(bp) {
  bpJsonEl.value = JSON.stringify(bp);
  run.bpGraphLoad();
  run.bpGraphRender();
}
function bpNodesEl() { return document.getElementById("bp_graph_nodes"); }
function bpCard(id) {
  return bpNodesEl().children.find(card => card.dataset.node === id);
}
function setEdgeSel(from, fromPort, to, toPort) {
  document.getElementById("bp_edge_from").value = from;
  document.getElementById("bp_edge_from_port").value = fromPort;
  document.getElementById("bp_edge_to").value = to;
  document.getElementById("bp_edge_to_port").value = toPort;
}
function bpPath() {
  return document.getElementById("bp_graph_edges").children[0]?.getAttribute("d") || "";
}
function node(id, type, config, x, y) {
  return {id, type, config: config || {}, position: {x, y}};
}
function edge(from, fromPort, to, toPort) {
  return {from_node: from, from_port: fromPort, to_node: to, to_port: toPort};
}
function baseGraph(nodes, edges) {
  return {blueprint_version: 1, ir_version: 2, id: "bp-editor-test",
    name: "editor-test", base_preset: "demo", nodes, edges: edges || [],
    viewport: {x: 0, y: 0, zoom: 1}, metadata: {}, train_settings: {},
    compiled: {}};
}

setBp(baseGraph([
  node("preset", "Preset/Base", {}, 10, 10),
  node("core", "Core", {}, 200, 20),
], [edge("preset", "preset", "core", "config")]));
const invalidPath = document.getElementById("bp_graph_edges").children[0];
if (!invalidPath || invalidPath.getAttribute("stroke") !== "#f66" ||
    invalidPath.getAttribute("stroke-dasharray") !== "6 4" ||
    invalidPath.getAttribute("aria-label") !== "invalid edge")
  graphFail("invalid edge was not marked in the graph");
const invalidLabel = document.getElementById("bp_edge_list").children[0].children[0];
if (!invalidLabel.textContent.includes("(invalid)"))
  graphFail("invalid edge was not marked in the edge list");
setBp(baseGraph([
  node("preset", "Preset/Base", {}, 10, 10),
  node("core", "Core", {}, 200, 20),
], [edge("preset", "config", "missing", "config")]));
if (document.getElementById("bp_graph_edges").children.length !== 0)
  graphFail("dangling edge was not omitted");

let bpSrc = baseGraph([
  node("src1", "Input", {}, 10, 10),
  node("src2", "Input", {}, 10, 100),
  node("target", "Core", {}, 200, 20),
]);
setBp(bpSrc);
setEdgeSel("src1", "config", "target", "config");
if (!run.bpGraphAddEdge()) graphFail("non-repeatable edge was not added");
setEdgeSel("src2", "config", "target", "config");
if (run.bpGraphAddEdge()) graphFail("duplicate non-repeatable input was accepted");
if (!document.getElementById("bp_status").textContent.includes("already connected"))
  graphFail("duplicate input was not reported");
if (JSON.parse(bpJsonEl.value).edges.length !== 1)
  graphFail("duplicate input changed edges");

bpSrc = baseGraph([
  node("b1", "Transformer Block", {index: 0}, 10, 10),
  node("b2", "Transformer Block", {index: 1}, 10, 100),
  node("stack", "Block Stack", {}, 220, 40),
]);
setBp(bpSrc);
setEdgeSel("b1", "block", "stack", "blocks");
if (!run.bpGraphAddEdge()) graphFail("first block stack edge was rejected");
setEdgeSel("b2", "block", "stack", "blocks");
if (!run.bpGraphAddEdge()) graphFail("repeatable block stack edge was rejected");
if (JSON.parse(bpJsonEl.value).edges.length !== 2)
  graphFail("block stack fan-in was not preserved");

bpSrc = baseGraph([
  node("p1", "Preset/Base", {}, 10, 10),
  node("p2", "Preset/Base", {}, 10, 100),
  node("par", "Parallel Mixer", {combine: "add"}, 220, 40),
]);
setBp(bpSrc);
document.getElementById("bp_edge_from").value = "p1";
document.getElementById("bp_edge_from_port").value = "config";
document.getElementById("bp_edge_from").dispatchEvent({type: "change"});
document.getElementById("bp_edge_from").value = "p2";
document.getElementById("bp_edge_from").dispatchEvent({type: "change"});
if (document.getElementById("bp_edge_from_port").value !== "config")
  graphFail("valid source port was not preserved when node changed");
document.getElementById("bp_edge_from_port").value = "stale";
document.getElementById("bp_edge_from").dispatchEvent({type: "change"});
if (document.getElementById("bp_edge_from_port").value !== "preset")
  graphFail("stale source port was not replaced");
document.getElementById("bp_edge_to").value = "par";
document.getElementById("bp_edge_to_port").value = "mamba";
document.getElementById("bp_edge_to").dispatchEvent({type: "change"});
if (document.getElementById("bp_edge_to_port").value !== "mamba")
  graphFail("valid target port was not preserved");
document.getElementById("bp_edge_to_port").value = "stale";
document.getElementById("bp_edge_to").dispatchEvent({type: "change"});
if (document.getElementById("bp_edge_to_port").value !== "attention")
  graphFail("stale target port was not replaced");

bpSrc = baseGraph([
  node("preset", "Preset/Base", {}, 10, 10),
  node("core", "Core", {}, 200, 20),
], [edge("preset", "config", "core", "config")]);
setBp(bpSrc);
const nodeCard = bpCard("core");
if (nodeCard.tabIndex !== 0 || nodeCard.getAttribute("aria-label") !== "Node core: Core")
  graphFail("node card is not accessible");
const deleteBtn = nodeCard.children.find(child => child.tagName === "BUTTON");
if (!deleteBtn || deleteBtn.getAttribute("aria-label") !== "Delete node core")
  graphFail("delete button is not accessible");
deleteBtn.dispatchEvent({type: "pointerdown", pointerId: 9, clientX: 0, clientY: 0,
  target: deleteBtn});
if (nodeCard.captures !== 0) graphFail("drag started from delete button");
const pathBefore = bpPath();
const jsonBeforeDrag = bpJsonEl.value;
nodeCard.dispatchEvent({type: "pointerdown", pointerId: 1, clientX: 100, clientY: 100,
  button: 0, target: nodeCard});
if (nodeCard.captures !== 1) graphFail("pointer capture was not set");
nodeCard.dispatchEvent({type: "pointermove", pointerId: 1, clientX: 140, clientY: 130,
  target: nodeCard});
if (nodeCard.style.left !== "240px" || nodeCard.style.top !== "50px")
  graphFail("drag did not update node position visually");
if (bpJsonEl.value !== jsonBeforeDrag) graphFail("drag committed before pointerup");
if (bpPath() === pathBefore) graphFail("edges did not follow drag");
nodeCard.dispatchEvent({type: "pointerup", pointerId: 1, target: nodeCard});
let moved = JSON.parse(bpJsonEl.value).nodes.find(n => n.id === "core");
if (moved.position.x !== 240 || moved.position.y !== 50)
  graphFail("drag was not committed on pointerup");
if (nodeCard.releases !== 1) graphFail("pointer capture was not released");

setBp(bpSrc);
let cancelCard = bpCard("core");
cancelCard.dispatchEvent({type: "pointerdown", pointerId: 2, clientX: 100, clientY: 100,
  button: 0, target: cancelCard});
cancelCard.dispatchEvent({type: "pointermove", pointerId: 2, clientX: 150, clientY: 140,
  target: cancelCard});
cancelCard.dispatchEvent({type: "pointercancel", pointerId: 2, target: cancelCard});
if (bpJsonEl.value !== JSON.stringify(bpSrc))
  graphFail("pointercancel committed a drag");
if (cancelCard.style.left !== "200px" || cancelCard.style.top !== "20px")
  graphFail("pointercancel did not restore the node");

cancelCard.dispatchEvent({type: "pointerdown", pointerId: 3, clientX: 100, clientY: 100,
  button: 0, target: cancelCard});
cancelCard.dispatchEvent({type: "pointermove", pointerId: 3, clientX: 150, clientY: 140,
  target: cancelCard});
document.dispatchEvent({type: "keydown", key: "Escape", target: document});
if (bpJsonEl.value !== JSON.stringify(bpSrc)) graphFail("Escape committed a drag");
if (cancelCard.style.left !== "200px" || cancelCard.style.top !== "20px")
  graphFail("Escape did not restore the node");

document.dispatchEvent({type: "keydown", key: "ArrowRight", shiftKey: true,
  target: cancelCard});
if (bpJsonEl.value !== JSON.stringify(bpSrc)) graphFail("unfocused arrow key moved a node");
cancelCard.dispatchEvent({type: "keydown", key: "ArrowRight", shiftKey: true,
  target: cancelCard});
moved = JSON.parse(bpJsonEl.value).nodes.find(n => n.id === "core");
if (moved.position.x !== 220 || moved.position.y !== 20)
  graphFail("keyboard move did not commit through the graph editor");
if (!document.activeElement || document.activeElement.dataset.node !== "core")
  graphFail("keyboard move lost node focus");

setBp(bpSrc);
const edgeRow = document.getElementById("bp_edge_list").children[0];
const removeEdgeBtn = edgeRow.children.find(child => child.tagName === "BUTTON");
if (!removeEdgeBtn || removeEdgeBtn.dataset.edgeIndex !== "0")
  graphFail("edge delete control is missing");
removeEdgeBtn.dispatchEvent({type: "click", target: removeEdgeBtn});
if (JSON.parse(bpJsonEl.value).edges.length !== 0)
  graphFail("edge delete control did not remove the edge");
if (document.getElementById("bp_edge_list").textContent !== "No edges")
  graphFail("empty edge list state is wrong");

bpSrc = baseGraph([
  node("core", "Core", {n_layer: 3}, 200, 20),
  node("b0", "Transformer Block", {index: 0}, 10, 10),
  node("b1", "Transformer Block", {index: 1}, 10, 100),
  node("b2", "Transformer Block", {index: 2}, 10, 200),
]);
setBp(bpSrc);
run.bpGraphDeleteNode("b1");
document.getElementById("bp_graph_op").value = "Transformer Block";
if (!run.bpGraphAddNode()) graphFail("block was not added after deleting a middle block");
let indices = JSON.parse(bpJsonEl.value).nodes
  .filter(n => n.type === "Transformer Block")
  .map(n => n.config.index).sort((a, b) => a - b);
if (JSON.stringify(indices) !== "[0,1,2]")
  graphFail("block indices collided after delete/add: " + indices.join(","));
const addedBlock = JSON.parse(bpJsonEl.value).nodes.find(
  n => n.type === "Transformer Block" && n.config.index === 1);
if (!bpCard(addedBlock.id).innerHTML.includes("index: 1"))
  graphFail("block index is not shown on the card");

bpSrc = baseGraph([
  node("core", "Core", {n_layer: 2}, 200, 20),
  node("b0", "Transformer Block", {index: 0}, 10, 10),
  node("b1", "Transformer Block", {index: 1}, 10, 100),
]);
setBp(bpSrc);
document.getElementById("bp_graph_op").value = "Transformer Block";
if (run.bpGraphAddNode()) graphFail("block beyond n_layer was added");
if (!document.getElementById("bp_status").textContent.includes("no free Transformer Block index"))
  graphFail("block index exhaustion was not reported");

bpSrc = baseGraph([
  node("preset", "Preset/Base", {}, 10, 10),
  node("core", "Core", {n_layer: 777}, 200, 20),
]);
setBp(bpSrc);
bpSrc.nodes[1].position = {x: 777, y: 333};
bpJsonEl.value = JSON.stringify(bpSrc);
bpJsonEl.dispatchEvent({type: "input", target: bpJsonEl});
run.switchCreateSubtab("blueprint");
if (!bpCard("core") || bpCard("core").style.left !== "777px")
  graphFail("dirty JSON textarea is not the source of truth");
bpJsonEl.value = "{";
bpJsonEl.dispatchEvent({type: "input", target: bpJsonEl});
run.switchCreateSubtab("blueprint");
if (!document.getElementById("bp_status").textContent.includes("invalid blueprint JSON"))
  graphFail("invalid JSON was not reported");
if (!bpNodesEl().textContent.includes("invalid or missing blueprint JSON"))
  graphFail("invalid JSON did not clear stale visual state");
setBp(bpSrc);
if (!bpCard("core")) graphFail("valid graph did not recover after parse error");
bpJsonEl.value = "{";
run.bpGraphLoad();
if (!bpNodesEl().textContent.includes("invalid or missing blueprint JSON"))
  graphFail("load did not clear stale visual state on parse error");
setBp(bpSrc);

bpSrc = baseGraph([
  node("core", "Core", {}, 200, 20),
  node("bp-graph-77", "Attention Mixer", {}, 10, 10),
], [edge("bp-graph-77", "mixer", "core", "config")]);
setBp(bpSrc);
document.getElementById("bp_graph_clear").onclick();
const cleared = JSON.parse(bpJsonEl.value);
if (!cleared.nodes.some(n => n.id === "core") ||
    cleared.nodes.some(n => String(n.id).startsWith("bp-graph-")))
  graphFail("clear removed template nodes or kept added nodes");
if (cleared.edges.length !== 0) graphFail("clear kept edges for removed nodes");
if (!bpCard("core")) graphFail("clear removed the template node card");

bpSrc = baseGraph(Array.from({length: 513}, (_, i) =>
  node(`n${i}`, "Core", {}, i * 10, i * 10)), []);
setBp(bpSrc);
if (bpNodesEl().children.length !== 0 ||
    !bpNodesEl().textContent.includes("graph too large for visual editor"))
  graphFail("large graph render guard did not engage");
if (!document.getElementById("bp_graph_add").disabled)
  graphFail("large graph controls were not disabled");
console.log("PASS: blueprint graph editor fixes");

function fsFail(message) {
  console.log("FAIL: " + message);
  process.exit(1);
}
async function testSummaryGuard() {
  for (let i = 0; i < 50 && (run.getSummaryInflight() || run.getSummaryQueued()); i++)
    await new Promise(resolve => setTimeout(resolve, 5));
  let calls = 0;
  global.fetch = async () => {
    calls++;
    await new Promise(resolve => setTimeout(resolve, 20));
    return {ok: true, json: async () => ({summary: {}})};
  };
  const first = run.fetchSummary();
  const second = run.fetchSummary();
  await new Promise(resolve => setTimeout(resolve, 5));
  if (calls !== 1 || !run.getSummaryInflight())
    fsFail("duplicate summary request started while one was in flight");
  await Promise.all([first, second]);
  await new Promise(resolve => setTimeout(resolve, 60));
  if (calls !== 2)
    fsFail("queued summary request was not sent after the first completed");
  if (!run.getSummaryAttempted())
    fsFail("summary attempt was not recorded");
  console.log("PASS: summary request coalescing");
}
async function testSummaryFailure() {
  global.fetch = async () => ({ok: false, status: 500,
                              json: async () => ({})});
  await run.fetchSummary();
  if (!run.getSummaryFailed() || run.getSummaryError() !== "unavailable")
    fsFail("failed summary did not set the fallback state");
  run.setHub({summaries: {}});
  run.fillModelInfo({summaries: {}}, null);
  const text = document.getElementById("model_info").textContent;
  if (text.includes("computing") || !text.includes("summary unavailable"))
    fsFail("failed summary kept the computing placeholder");
  console.log("PASS: summary failure fallback");
}
async function testBuildStatus() {
  const status = document.getElementById("create_status");
  const set = (id, value) => { document.getElementById(id).value = String(value); };
  const seen = [];
  set("f_d_model", 1024);
  set("f_experts", 32);
  set("f_edff", 256);
  global.fetch = async url => {
    const q = new URLSearchParams(url.split("?", 2)[1] || "");
    const arch = {
      d_model: q.get("d_model"),
      n_experts: q.get("n_experts"),
      expert_d_ff: q.get("expert_d_ff"),
    };
    seen.push(arch);
    const ok = arch.d_model === "2048";
    return {ok: true, json: async () => ({summary: {
      total_params: ok ? 200000000 : 100000000,
      export_capabilities: {
        trainable: true, resume_compatible: true, checkpoint_pt: true,
        gguf_qwen2moe: ok,
        reasons: {gguf_qwen2moe: ok ? [] : ["head_dim mismatch"]},
      },
    }})};
  };
  await run.fetchSummary();
  let text = status.textContent;
  if (!text.includes("100.0M") || !text.includes("status: 1 export blocker"))
    fsFail("build status did not follow the first live summary");
  set("f_d_model", 2048);
  set("f_experts", 64);
  set("f_edff", 512);
  await run.fetchSummary();
  text = status.textContent;
  if (!text.includes("200.0M") || !text.includes("gguf_qwen2moe") ||
      !text.includes("status: ready"))
    fsFail("build status did not update after architecture edits");
  const [first, second] = seen;
  if (!first || first.d_model !== "1024" || first.n_experts !== "32" ||
      first.expert_d_ff !== "256" || !second || second.d_model !== "2048" ||
      second.n_experts !== "64" || second.expert_d_ff !== "512")
    fsFail("summary request did not include edited architecture fields");
  console.log("PASS: build status follows live summary");
}
async function testPpBrowser() {
  const list = document.getElementById("pp_fs_list");
  const up = document.getElementById("pp_fs_up");
  const drop = document.getElementById("pp_drop");
  const tok = document.getElementById("f_pp_tokenizer");
  const chars = document.getElementById("f_pp_tokchars");
  for (const value of ["custom-bpe", "qwen2-restricted", "gpt2", "qwen2"]) {
    tok.value = value;
    tok.dispatchEvent({type: "change", target: tok});
    if (chars.disabled !== false)
      fsFail("custom sample chars is disabled for " + value);
  }
  const calls = [];
  const rootPage = {
    roots: ["/browse"], path: "/browse", parent: null,
    entries: [
      {name: "data", path: "/browse/data", is_dir: true, size: 0},
      {name: "sample.txt", path: "/browse/sample.txt", is_dir: false, size: 12},
    ],
  };
  const childPage = {
    roots: ["/browse"], path: "/browse/data", parent: "/browse", entries: [],
  };
  global.fetch = async url => {
    calls.push(url);
    if (url === "/fs?path=%2Fbrowse")
      return {ok: true, json: async () => rootPage};
    if (url === "/fs?path=%2Fbrowse%2Fdata")
      return {ok: true, json: async () => childPage};
    return {ok: false, json: async () => ({error: "unexpected /fs request"})};
  };
  await run.fsList("/browse");
  if (up.disabled !== true) fsFail("up is enabled at the browse root");
  if (!list.innerHTML.includes('data-path="/browse/sample.txt"'))
    fsFail("file browser did not render selectable rows");

  const fileRow = document.createElement("div");
  fileRow.classList.add("pp-fs-entry");
  fileRow.dataset.path = "/browse/sample.txt";
  fileRow.dataset.dir = "0";
  const dirRow = document.createElement("div");
  dirRow.classList.add("pp-fs-entry");
  dirRow.dataset.path = "/browse/data";
  dirRow.dataset.dir = "1";
  list.appendChild(fileRow);
  list.appendChild(dirRow);
  list.onclick({target: fileRow});
  if (!fileRow.classList.contains("selected") ||
      dirRow.classList.contains("selected"))
    fsFail("single click did not select only the clicked row");
  list.onclick({target: dirRow});
  if (!dirRow.classList.contains("selected") ||
      fileRow.classList.contains("selected"))
    fsFail("single click did not move the selection");
  if (run.getSelected().length !== 0)
    fsFail("single click added an input without a drop or double-click");

  list.onclick({target: fileRow, detail: 2});
  const selected = run.getSelected();
  if (selected.length !== 1 || selected[0].path !== "/browse/sample.txt")
    fsFail("double-click did not add a file");

  const dragData = {setData(key, value) { this.value = value; },
    preventDefault() { this.prevented = true; }};
  list.onpointerdown({target: dirRow, clientX: 10, clientY: 10});
  list.ondragstart({target: dirRow, clientX: 30, clientY: 30,
    dataTransfer: dragData});
  if (dragData.prevented || !dragData.value ||
      !dragData.value.includes("/browse/data"))
    fsFail("real drag did not carry the file browser item");
  const jitterEvent = {target: dirRow, clientX: 11, clientY: 11,
    dataTransfer: {}, preventDefault() { this.prevented = true; }};
  list.onpointerdown({target: dirRow, clientX: 10, clientY: 10});
  list.ondragstart(jitterEvent);
  if (!jitterEvent.prevented) fsFail("click jitter started a drag");
  drop.ondrop({preventDefault() {}, currentTarget: drop,
    dataTransfer: {getData: () => dragData.value}});
  if (run.getSelected().length !== 2 ||
      !run.getSelected().some(item => item.path === "/browse/data"))
    fsFail("drop did not add the dragged folder");

  list.onclick({target: dirRow, detail: 2});
  await new Promise(resolve => setTimeout(resolve, 0));
  if (!calls.includes("/fs?path=%2Fbrowse%2Fdata"))
    fsFail("double-click did not enter the folder");
  if (up.disabled !== false) fsFail("up stayed disabled inside a subfolder");
  up.onclick();
  await new Promise(resolve => setTimeout(resolve, 0));
  if (!calls.includes("/fs?path=%2Fbrowse"))
    fsFail("up did not navigate to the parent folder");
  if (up.disabled !== true) fsFail("up was not disabled after returning to root");
  const addFolder = document.getElementById("pp_fs_add");
  const beforeAdd = run.getSelected().length;
  addFolder.onclick();
  const withFolder = run.getSelected();
  if (withFolder.length !== beforeAdd + 1 ||
      !withFolder.some(item => item.path === "/browse" && item.is_dir))
    fsFail("Add this folder did not add the open folder recursively");
  addFolder.onclick();
  if (run.getSelected().length !== withFolder.length)
    fsFail("Add this folder added a duplicate");
  const markedDir = document.createElement("div");
  markedDir.classList.add("pp-fs-entry");
  markedDir.dataset.path = "/browse/other";
  markedDir.dataset.dir = "1";
  list.appendChild(markedDir);
  list.onclick({target: markedDir});
  const beforeMarked = run.getSelected().length;
  addFolder.onclick();
  const withMarked = run.getSelected();
  if (withMarked.length !== beforeMarked + 1 ||
      !withMarked.some(item => item.path === "/browse/other" && item.is_dir))
    fsFail("Add this folder ignored the highlighted folder row");
  console.log("PASS: pre-process file browser interactions");
}

function archFail(message) {
  console.log("FAIL: " + message);
  process.exit(1);
}
function testArchAutofix() {
  const val = id => document.getElementById(id).value;
  const set = (id, value) => { document.getElementById(id).value = String(value); };
  set("f_d_model", 1024);
  set("f_head_dim", 64);
  set("f_heads", 8);
  set("f_experts", 32);
  set("f_topk", 99);
  set("f_bigexperts", 2);
  set("f_bigdff", 512);
  set("f_model_family", "dense_attention");
  set("f_mixer_type", "mamba");
  set("f_compat_target", "gguf_qwen2moe");
  run.applyCompatTarget();
  for (const [id, expected] of [
    ["f_model_family", "moe_attention"], ["f_mixer_type", "attention"],
    ["f_rms", "1"], ["f_shexgate", "1"], ["f_attnbias", "0"],
    ["f_renorm", "0"], ["f_heads", "16"], ["f_topk", "32"],
    ["f_bigexperts", "0"], ["f_bigdff", ""],
  ]) {
    if (val(id) !== expected) archFail(`${id}=${val(id)}, expected ${expected}`);
  }
  set("f_compat_target", "gguf_gpt2_dense");
  run.applyCompatTarget();
  for (const [id, expected] of [
    ["f_model_family", "dense_attention"], ["f_mixer_type", "attention"],
    ["f_dense_target", "gpt2"], ["f_position_type", "learned"],
    ["f_rms", "0"], ["f_attnbias", "1"],
  ]) {
    if (val(id) !== expected) archFail(`${id}=${val(id)}, expected ${expected}`);
  }
  set("f_mixer_type", "mamba");
  run.applyFamilyMixerCoupling();
  run.applyCompatTarget();
  if (val("f_mixer_type") !== "attention" || val("f_dense_target") !== "gpt2")
    archFail("dense target did not survive mixer auto-fix");
  set("f_compat_target", "checkpoint");
  set("f_model_family", "moe_hybrid_mamba");
  set("f_mixer_type", "attention");
  run.applyFamilyMixerCoupling();
  if (val("f_model_family") !== "moe_attention")
    archFail("attention mixer did not restore moe_attention family");
  console.log("PASS: quick tuning compatibility auto-fix");
}
async function testPresetFill() {
  for (let i = 0; i < 50 && (run.getSummaryInflight() || run.getSummaryQueued()); i++)
    await new Promise(resolve => setTimeout(resolve, 5));
  const set = (id, value) => { document.getElementById(id).value = String(value); };
  set("f_layers", 99); set("f_experts", 77); set("f_vocab", 111);
  set("f_rms", "0"); set("f_shexgate", "1");
  let seen = "";
  global.fetch = async url => {
    seen = url;
    return {ok: true, json: async () => ({summary: {
      preset: "demo", n_layer: 4, n_experts: 60, vocab_size: 50257,
      model_family: "moe_attention", mixer_type: "attention",
      config: {rms_norm: true, shared_expert_gate: false,
               attn_out_bias: false, expert_renorm: true},
    }})};
  };
  await run.setPreset("demo");
  const q = new URLSearchParams(seen.split("?", 2)[1] || "");
  if (q.get("preset") !== "demo" || q.has("n_layer") || q.has("rms_norm"))
    archFail("preset load sent edited values as overrides: " + seen);
  const expected = [["f_layers", "4"], ["f_experts", "60"], ["f_vocab", "50257"],
                    ["f_rms", "1"], ["f_shexgate", "0"], ["f_attnbias", "0"],
                    ["f_renorm", "1"]];
  for (const [id, want] of expected) {
    const got = String(document.getElementById(id).value);
    if (got !== want)
      archFail(`${id} did not load preset value: got ${got}, want ${want}`);
  }
  console.log("PASS: preset selection loads saved architecture values");
}
function testProgressStats() {
  const rows = [
    {split: "train", step: 1, ce: 9, aux: 1, z: 1, lr: 0.001,
     s_per_step: 5, tok_s: 20, rss_gib: 1, t: 1000, tokens: 100},
    {split: "train", step: 2, ce: 8, aux: 1, z: 1, lr: 0.001,
     s_per_step: 5, tok_s: 20, rss_gib: 1, t: 1005, tokens: 200},
    {split: "train", step: 3, ce: 7, aux: 1, z: 1, lr: 0.001,
     s_per_step: 5, tok_s: 20, rss_gib: 1, t: 1010, tokens: 300},
  ];
  const prog = (state, now, config) => ({run: "prog", events: rows,
    status: {status: state, step: 3, t: 1010}, now, config});
  const eta = () => document.getElementById("s_eta").textContent;
  const elapsed = () => document.getElementById("s_elap").textContent;
  run.updateCharts(prog("running", 1010, {steps: 103}));
  if (eta() !== "8m20s" || elapsed() !== "15s")
    archFail(`live progress: eta=${eta()}, elapsed=${elapsed()}`);
  run.updateCharts(prog("running", 1014, {steps: 103}));
  if (eta() !== "8m20s" || elapsed() !== "19s")
    archFail(`live progress did not tick: eta=${eta()}, elapsed=${elapsed()}`);
  run.updateCharts(prog("paused", 9999, {steps: 103}));
  if (eta() !== "8m20s" || elapsed() !== "15s")
    archFail(`paused progress did not freeze: eta=${eta()}, elapsed=${elapsed()}`);
  for (const state of ["stopped", "finished", "dead"]) {
    run.updateCharts(prog(state, 9999, {steps: 103}));
    if (eta() !== "0s" || elapsed() !== "15s")
      archFail(`${state} progress: eta=${eta()}, elapsed=${elapsed()}`);
    run.updateCharts(prog(state, 20000, {steps: 103}));
    if (eta() !== "0s" || elapsed() !== "15s")
      archFail(`${state} elapsed resumed counting: ${elapsed()}`);
  }
  run.updateCharts(prog("running", 1010, null));
  if (eta() !== "-") archFail("ETA should wait for config.json: " + eta());
  const bad = rows.map(e => ({...e, s_per_step: 0}));
  run.updateCharts({run: "bad-rate", events: bad,
    status: {status: "running", step: 3, t: 1010}, now: 1010,
    config: {steps: 103}});
  if (eta() !== "-") archFail("ETA should ignore invalid step rates: " + eta());
  console.log("PASS: progress elapsed freezes and ETA tracks step rate");
}
function testHistoryMerge() {
  const row = (step, split, ce, t) => ({split, step, t, ce, aux: 1, z: 1,
    lr: 0.001, s_per_step: 5, tok_s: 20, rss_gib: 1, tokens: step * 100});
  const history = [row(1, "train", 9, 1000), row(2, "train", 8, 1005),
    {split: "telemetry", step: 2, t: 1005, layers: [],
     grads: [{layer: 0, q90: 0.000003}], val_ce_std: 0.2}];
  const live = [row(3, "train", 7, 1010),
    {split: "sample", step: 3, t: 1011, sample: "resumed sample"}];
  run.updateCharts({run: "merged", events: live, history_events: history,
    status: {status: "running", step: 3, t: 1010}, now: 1010,
    config: {steps: 3, resume_step: 2}});
  const trainPts = created[0].data.datasets[0].data.length;
  if (trainPts !== 3)
    archFail(`history merge lost train points: ${trainPts}`);
  const step = document.getElementById("s_step").textContent;
  const eta = document.getElementById("s_eta").textContent;
  const elap = document.getElementById("s_elap").textContent;
  const sample = document.getElementById("last_sample").textContent;
  if (step !== "3/5" || eta !== "10s" || elap !== "15s")
    archFail(`lineage progress wrong: step=${step}, eta=${eta}, elapsed=${elap}`);
  if (sample !== "sample @3: resumed sample") archFail("history merge sample: " + sample);
  console.log("PASS: resumed charts merge history and keep lineage progress");
}
function testReplay() {
  const realRAF = global.requestAnimationFrame;
  const realCancel = global.cancelAnimationFrame;
  let rafCb = null, rafId = 0;
  const cancelled = [];
  global.requestAnimationFrame = (fn) => { rafCb = fn; return ++rafId; };
  global.cancelAnimationFrame = (id) => { cancelled.push(id); };
  const tick = (ms) => { const cb = rafCb; rafCb = null; cb(ms); };
  try {
    const frames = [10, 11, 12, 13].map(step => ({split: "telemetry", step,
      t: step, layers: [], grads: []}));
    const label = () => document.getElementById("diag_label").textContent;
    run.setTelemetry(frames);
    run.setDiagIndex(1);
    run.startReplay();
    if (rafId !== 1 || !label().includes("· replay"))
      archFail("replay did not schedule a frame: " + label());
    tick(1000);
    if (run.getDiagIndex() !== 1) archFail("replay advanced before 100ms");
    tick(1100);
    if (run.getDiagIndex() !== 2) archFail("replay did not advance one frame");
    tick(1200);
    if (run.getDiagIndex() !== 3 || !cancelled.includes(3))
      archFail("replay did not stop on last frame");
    if (label().includes("· replay")) archFail("replay label not cleared: " + label());

    run.setDiagIndex(1);
    run.startReplay();
    tick(2000);
    tick(2100);
    run.startReplay();
    if (!cancelled.includes(6) || rafId !== 7 || run.getDiagIndex() !== 2)
      archFail("re-press did not restart replay from current frame");
    if (run.getReplayEnd() !== 3) archFail("re-press lost replay end");
    tick(3000);
    tick(3100);
    if (run.getDiagIndex() !== 3 || !cancelled.includes(8))
      archFail("restarted replay did not finish");

    run.setDiagIndex(0);
    run.startReplay();
    tick(4000);
    tick(4100);
    document.getElementById("b_diag_prev").onclick();
    if (!cancelled.includes(11)) archFail("manual nav did not stop replay");
    run.setDiagIndex(3);
    run.startReplay();
    if (rafId !== 11) archFail("replay should no-op at the last frame");
  } finally {
    run.stopReplay();
    global.requestAnimationFrame = realRAF;
    global.cancelAnimationFrame = realCancel;
  }
  console.log("PASS: replay steps at 10fps via rAF and restarts on re-press");
}

(async () => {
  await testSummaryGuard();
  await testSummaryFailure();
  await testBuildStatus();
  await testPresetFill();
  testProgressStats();
  testHistoryMerge();
  testReplay();
  await testPpBrowser();
  testArchAutofix();

  // --- exercise updateCharts with the real data ---
  const metrics = { run: "test", events, status: { status: "dead", step: 600, t: 0 }, now: 0, config: { steps: 600 } };
  let threw = null;
  try { run.updateCharts(metrics); } catch (e) { threw = e; }

  const names = { 0: "c_loss", 1: "c_lr", 2: "c_aux", 3: "c_router",
                   4: "c_entropy", 5: "c_grad", 6: "c_tp", 7: "c_rss", 8: "c_loc" };
  const optional = new Set(["c_loc", "c_router", "c_entropy", "c_grad"]);
  const hasTelemetry = events.some(e => e.switch_rate != null || e.telemetry);
  const hasNewTelemetry = events.some(e => e.split === "telemetry");
  let fail = 0;
  if (threw) { console.log("FAIL: updateCharts threw:", threw.message); process.exit(1); }
  created.forEach((ch, i) => {
    const pts = ch.data.datasets.map(d => d.data.length);
    const empty = pts.every(n => n === 0);
    const unavailable = (names[i] === "c_entropy" || names[i] === "c_grad")
      ? !hasNewTelemetry : !hasTelemetry;
    if (empty && optional.has(names[i]) && unavailable) {
      console.log(`SKIP: chart[${i}] (${names[i]}) empty - no telemetry in metrics file`);
      return;
    }
    const ok = pts.some(n => n > 0);
    console.log(`${ok ? "PASS" : "FAIL"}: chart[${i}] (${names[i] || "?"}) datasets points: ${pts.join(", ")}`);
    if (!ok) fail++;
  });
  const gchart = created[5];
  const normMetrics = { run: "gradnorm", events: [
    {split: "train", step: 1, ce: 9, aux: 1, z: 2, lr: 0.001,
     grad_norm: 0.42, tok_s: 10, s_per_step: 0.1, rss_gib: 1},
    {split: "train", step: 2, ce: 8, aux: 1, z: 2, lr: 0.001,
     grad_norm: 1.75, tok_s: 10, s_per_step: 0.1, rss_gib: 1}
  ], status: {status: "dead", step: 2, t: 0}, now: 0, config: {steps: 2} };
  run.updateCharts(normMetrics);
  const gp = gchart.data.datasets[0].data;
  if (gp.length !== 2 || gp[0].y !== 0.42 || gp[1].y !== 1.75) {
    console.log("FAIL: c_grad did not plot grad_norm points"); fail++;
  }
  const cp = gchart.data.datasets[1].data;
  if (cp.length !== 2 || cp.some(p => p.y !== 1)) {
    console.log("FAIL: c_grad clip-cap line missing"); fail++;
  }
  const legacyMetrics = { run: "legacy", events: [
    {split: "telemetry", step: 1, layers: [], grads: [{layer: 0, q90: 0.000002}],
     val_ce_std: 0.2}
  ], status: {status: "dead", step: 1, t: 0}, now: 0, config: {steps: 1} };
  run.updateCharts(legacyMetrics);
  if (gchart.data.datasets[0].label !== "|g| p90 (old telemetry)" ||
      gchart.data.datasets[0].data.length !== 1 ||
      gchart.data.datasets[0].data[0].y !== 0.000002) {
    console.log("FAIL: c_grad old-telemetry fallback broken"); fail++;
  }
  if (gchart.data.datasets[1].hidden !== true) {
    console.log("FAIL: c_grad clip cap not hidden for old telemetry"); fail++;
  }
  console.log("PASS: gradient norm chart and old-telemetry fallback");
  if (created.length !== 9) { console.log(`FAIL: expected 9 charts created, got ${created.length}`); fail++; }
  console.log(fail ? "FAILURES: " + fail : "ALL CHARTS OK");
  process.exit(fail ? 1 : 0);
})();

