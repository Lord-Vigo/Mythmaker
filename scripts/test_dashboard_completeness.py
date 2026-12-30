import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard
import presets
import train


def write_json(path, data):
    path.write_text(json.dumps(data))


def make_dataset(root, name, meta, build=None, bin_mtime_offset=0.0):
    d = root / "data" / "datasets" / name
    d.mkdir(parents=True)
    (d / "train.bin").write_bytes(b"\x00" * 8)
    (d / "val.bin").write_bytes(b"\x00" * 4)
    write_json(d / "samples.json", {})
    if meta is not None:
        write_json(d / "meta.json", meta)
    if build is not None:
        write_json(d / "build.json", build)
    if bin_mtime_offset:
        future = time.time() + bin_mtime_offset
        os.utime(d / "train.bin", (future, future))
    return d


def main():
    page = dashboard.PAGE
    assert "const BP_UI_NODE_LIMIT = 512;" in page
    assert "const BP_UI_EDGE_LIMIT = 2048;" in page
    assert "graph too large for visual editor; edit JSON only" in page
    assert "__BP_UI_" not in page
    assert f"const BP_MAX_N_LAYER = {dashboard.MAX_N_LAYER};" in page
    assert "__BP_MAX_N_LAYER__" not in page
    assert "__BP_PORT_REGISTRY__" not in page
    assert "__BP_CONFIG_SCHEMA__" not in page
    expected_schema = dashboard._bp_config_schema()
    schema_literal = json.dumps(expected_schema, separators=(",", ":"))
    assert f"const BP_CONFIG_SCHEMA = {schema_literal};" in page
    expected_ports = {
        op: {"inputs": [{"name": p.name, "repeatable": p.repeatable,
                         "valueType": p.value_type}
                        for p in spec.inputs],
             "outputs": [{"name": p.name, "repeatable": p.repeatable,
                          "valueType": p.value_type}
                         for p in spec.outputs]}
        for op, spec in dashboard.OP_REGISTRY.items()}
    registry_literal = json.dumps(expected_ports, separators=(",", ":"))
    assert f"const BP_OP_PORTS = {registry_literal};" in page
    assert "const effFamily = info.effective_model_family || info.model_family;" in page
    assert "const effMixer = info.effective_mixer_type || info.mixer_type;" in page
    assert 'id="f_device"' in page
    assert 'id="f_device_info"' in page
    assert "function renderDeviceInfo(hub)" in page
    assert page.count('device: el("f_device").value,') == 2
    assert "GiB VRAM" in page
    dashboard_source = Path(dashboard.__file__).read_text()
    assert 'build_run_argv(' in dashboard_source
    assert 'run_protocol.write_control' in dashboard_source
    assert "avail = self._vram_gib()" in dashboard_source
    assert 'let bpDirty = false;' in page
    assert 'let BP_QT = null;' in page
    assert 'el("bp_json").addEventListener("input", () => { bpDirty = true; });' in page
    assert "if (bpDirty || !BP) bpGraphLoad();" in page
    assert "function bpQuickSubset()" in page
    assert "function bpApplyQuickTuning(projection)" in page
    assert "function scheduleQuickTuningSync()" in page
    assert 'action: "apply-form"' in page
    assert 'rebase: presetChanged ? "collapse" : "keep"' in page
    assert 'if (out.quick_tuning && (body || {}).action !== "apply-form")' in page
    assert "From Quick Tuning (regenerate)" in page
    assert "apply_quick_tuning(" in dashboard_source
    assert "project_quick_tuning(" in dashboard_source
    assert "addEventListener(\"pointerdown\", ev => bpStartDrag(node.id, ev));" in page
    assert "addEventListener(\"pointermove\", ev => bpMoveDrag(ev));" in page
    assert "addEventListener(\"pointerup\", ev => bpEndDrag(ev, true));" in page
    assert "addEventListener(\"pointercancel\", ev => bpEndDrag(ev, false));" in page
    assert "setPointerCapture" in page and "releasePointerCapture" in page
    assert "requestAnimationFrame" in page and "bpRedrawQueued" in page
    assert "if (!targetPort.repeatable && bp.edges.some" in page
    assert "bpRefreshEdgeSelectors" in page
    assert 'el("bp_edge_from").addEventListener("change", () => bpRefreshEdgeSelectors());' in page
    assert 'el("bp_edge_to").addEventListener("change", () => bpRefreshEdgeSelectors());' in page
    assert 'id="bp_edge_list" class="log" aria-label="Graph edges"' in page
    assert "remove.dataset.edgeIndex = String(index);" in page
    assert "bpGraphDeleteEdge(Number(index));" in page
    assert "no free Transformer Block index" in page
    assert "for (let i = 0; i < nLayer; i++)" in page
    assert "index: ${esc(node.config.index)}" in page
    assert 'el("pp_fs_list").onclick = e => {' in page
    assert 'row.classList.toggle("selected", row === n);' in page
    assert 'if (e.detail >= 2) {' in page
    assert 'el("pp_fs_list").ondblclick = e => {' not in page
    assert 'id="pp_fs_add"' in page
    assert 'el("pp_fs_add").onclick = () => {' in page
    assert 'const item = PP_FS_MARK && PP_FS_MARK.is_dir' in page
    assert 'PP_FS_MARK = item;' in page
    assert 'el("f_pp_tokchars").disabled = false;' in page
    assert 'chars.disabled' not in page
    assert 'id="pp_layout"' in page
    assert 'id="pp_selected" role="list"' in page
    assert 'el("pp_layout").classList.toggle("pp-no-inputs", !pathMode);' in page
    assert "let summaryAttempted = false, summaryInflight = false, summaryQueued = false;" in page
    assert "out.error || out.message || `HTTP ${r.status}`" in page
    assert "(DIAG_INDEX + 1) % TELEMETRY.length" not in page
    assert "function startDiagLive()" in page
    assert "DIAG_INDEX = TELEMETRY.length - 1;" in page
    assert "DIAG_INDEX = ISO_PLAY ? Math.max(0, tm.length - 1)" in page
    assert '<button id="b_replay">Replay</button>' in page
    assert "let REPLAY_TIMER = null;" in page
    assert "let REPLAY_END = 0;" in page
    assert "let REPLAY_LAST = 0;" in page
    assert "function stopReplay(" in page
    assert "function replayTick(now)" in page
    assert "function startReplay()" in page
    assert "elapsed >= 100" in page
    assert "requestAnimationFrame(replayTick)" in page
    assert 'bind("b_replay", "onclick", startReplay);' in page
    assert '(ISO_PLAY ? " · live" : (REPLAY_TIMER ? " · replay" : ""))' in page
    assert "if (quitting || refreshInflight || REPLAY_TIMER !== null) return;" in page
    assert "if (REPLAY_TIMER !== null) return;\n    HUB = hub;" in page
    assert 'bounds: "data"' in page
    assert '{label: "z", data: [], borderColor: "#c792ea", yAxisID: "y1"}' in page
    assert "function fmtSci(v)" in page
    assert "Number(v).toExponential(2)" in page
    assert 'if (n >= 1e3) return (n/1e3).toFixed(1)+"K";' in page
    assert 'label: "global |g| norm"' in page
    assert 'label: "clip cap (1.0)"' in page
    assert "function datasetVocab(d)" in page
    assert "function vocabMismatch()" in page
    assert "function syncDatasetFromVocab()" in page
    assert 'el("f_vocab").addEventListener("input", syncDatasetFromVocab);' in page
    assert "`vocab mismatch: run ${mismatch.vv}, dataset ${mismatch.dv}`" in page
    assert 'id="f_compat_target"' in page
    assert 'id="arch_compat"' in page
    assert '<option value="gguf_gpt2moe">GGUF GPT-2 MoE (experimental)</option>' in page
    assert '<option value="qwen2-restricted">qwen2-restricted</option>' in page
    assert 'const PP_RESTRICTED_VOCAB_DEFAULT = "50257";' in page
    assert 'target === "gguf_gpt2moe"' in page
    assert "function applyCompatTarget()" in page
    assert "function applyFamilyMixerCoupling()" in page
    assert "function applyArchContext()" in page
    assert "function updateArchCompat()" in page
    assert 'data-arch-group="profile"' in page
    assert 'data-arch-context="parallel"' in page
    assert (".form details.arch-section:hover,\n"
            "  .form details.arch-section:focus-within { overflow: visible; position: relative; z-index: 5; }") in page
    assert "if (summaryInflight) {" in page
    assert "} else if (SUMMARY === null && !summaryAttempted) {" in page
    assert "new AbortController()" in page
    assert "summaryFailed" in page
    assert "unavailable - change a setting to retry" in page
    assert "refreshInflight" in page
    assert "async function fetchSummary(fromPreset = false)" in page
    assert 'const rv = fromPreset ? "" : el("f_resume").value.trim();' in page
    assert "if (!fromPreset) {" in page
    assert "if (fromPreset && SUMMARY) fillArchFromSummary(SUMMARY);" in page
    assert "return fetchSummary(true);" in page
    assert "const presetCfg = s.config || s;" in page
    assert 'setArchValue(id, presetCfg[k] ? "1" : "0");' in page
    assert "function fmtProgressDur(s)" in page
    assert 'String(s%60).padStart(2, "0")' in page
    assert 'const terminal = st === "stopped" || st === "finished" || st === "dead";' in page
    assert '.filter(v => typeof v === "number" && isFinite(v) && v > 0);' in page
    assert 'const eta = terminal || (total && remaining === 0) ? 0' in page
    assert 'const elapsedEnd = live ? Math.max(last.t, nowApprox) : last.t;' in page
    assert 'const ev = (metrics.history_events || []).concat(metrics.events || []);' in page
    assert 'const resumeStep = Number.isFinite(configuredResume)' in page
    source = Path(dashboard.__file__).read_text()
    assert '"history_events": tail.history_events' in source
    assert "def _reload_history(self) -> None:" in source
    assert "tail.history_sig" in source
    assert "def _dataset_scan_key(self):" in source
    assert "dataset_artifacts.validate_training_request" in source
    da_source = (Path(dashboard.__file__).resolve().parent / "dataset_artifacts.py").read_text()
    assert "does not match dataset" in da_source
    assert "checkpoint vocab {ckpt_vocab} does not match" in da_source
    assert "checkpoint tokenizer {ckpt_tok!r} does not " in da_source
    assert "def parse_domain_budget(spec: str) -> dict[str, float]:" in source
    assert "from preprocess import parse_domain_budget" not in source
    assert "threading.Thread(target=self._compute_summaries" not in source
    assert "hub.summaries[preset] = s" in source
    assert 'id="b_savepreset"' in page
    assert 'id="b_updatepreset"' in page
    assert 'el("b_updatepreset").onclick' in page
    assert 'post("/preset", {action: "update", name, base: name,' in page
    assert 'id="b_delpreset"' in page
    assert 'el("b_delpreset").onclick' in page
    assert 'post("/preset", {action: "delete", name})' in page
    assert 'class="pp-dataset-table"' in page
    assert ".pp-dataset-table { max-height: 320px; overflow: auto;" in page
    assert "position: sticky; top: 0; z-index: 1;" in page
    assert '"user_presets": list(_load_user_presets())' in source
    assert "and preset in PRESETS" in source
    assert "def update_preset(self, req: dict)" in source
    assert 'action == "update"' in source
    assert "def delete_preset(self, req: dict)" in source
    assert 'action == "delete"' in source
    assert "def _reload_config(self) -> None:" in source
    assert "self._reload_config()" in source
    assert "never computed inside a request" in source
    assert "if ok and body is not None:" in source
    assert "from presets import PRESETS" in source
    assert "import dataset_artifacts" in source
    assert "dataset_artifacts.inspect_dataset" in source
    train_src = Path(dashboard.__file__).with_name("train.py").read_text()
    assert "METRICS_SCHEMA = 3" in train_src
    assert "round(float(vals[0]), 9)" in train_src
    assert '"grad_norm": last_grad_norm' in train_src
    assert 'frame["grad_norm"] = last_grad_norm' in train_src
    assert train_src.count("last_grad_norm = None") == 1
    assert (train_src.index("last_grad_norm = None") <
            train_src.index("def eval_split"))
    assert "def seed_chart_history(" in train_src
    assert '"history_from": history_from' in train_src
    assert '"resume_step": int((ckpt or {}).get("step", 0) or 0)' in train_src
    assert 'aria-label="Graph node type"' in page
    assert 'aria-label="Edge source node"' in page
    assert 'aria-label="Edge source port"' in page
    assert 'aria-label="Edge target node"' in page
    assert 'aria-label="Edge target port"' in page
    assert 'aria-label="Graph edges"' in page
    assert "card.tabIndex = 0;" in page
    assert 'card.setAttribute("aria-label", `Node ${node.id}: ${node.type}`);' in page
    assert 'del.setAttribute("aria-label", `Delete node ${node.id}`);' in page
    assert 'remove.setAttribute("aria-label", `Remove edge ${index}`);' in page
    assert ".bp-node:focus-visible" in page and ".sr-only" in page
    assert 'if (ev && ev.key === "Escape" && bpDrag) bpCancelDrag();' in page
    assert ">Clear added nodes</button>" in page
    assert "editor-created nodes and their edges" in page
    assert "function bpEdgeIsValid(edge)" in page
    assert 'path.setAttribute("stroke", valid ? "#6ce" : "#f66");' in page
    assert 'path.setAttribute("stroke-dasharray", valid ? "" : "6 4");' in page
    assert 'bpEdgeIsValid(edge) ? "" : " (invalid)"' in page
    static_ids = re.findall(r'\bid="([^"]+)"', page)
    duplicate_ids = [name for name, count in Counter(static_ids).items()
                     if count > 1]
    assert not duplicate_ids, duplicate_ids
    script_start = page.index("<script>\nconst BP_UI_NODE_LIMIT")
    script_end = page.index("</script>", script_start)
    with tempfile.TemporaryDirectory() as td:
        js_path = Path(td) / "dashboard.js"
        js_path.write_text(page[script_start + len("<script>"):script_end])
        checked = subprocess.run(["node", "--check", str(js_path)],
                                 capture_output=True, text=True)
        assert checked.returncode == 0, checked.stderr

    with tempfile.TemporaryDirectory() as td:
        run_dir = Path(td) / "cached-run"
        run_dir.mkdir()
        metrics_path = run_dir / "metrics.jsonl"
        metrics_path.write_text('{"t": 1, "step": 1}\n')
        tail = dashboard.RunTail(run_dir)
        fake_hub = SimpleNamespace(
            state={}, latest_run=lambda: "cached-run",
            tail_for=lambda run: tail, status_for=lambda run: None)
        dashboard.METRICS_CACHE.clear()

        def metrics_request():
            handler = dashboard.Handler.__new__(dashboard.Handler)
            handler.path = "/metrics?run=cached-run"
            handler.server = SimpleNamespace(hub=fake_hub)
            captured = {}

            def send(code, body, ctype):
                captured["code"] = code
                captured["raw"] = body
                captured["body"] = json.loads(body)
                captured["ctype"] = ctype

            handler._send = send
            handler.do_GET()
            return captured

        first = metrics_request()
        second = metrics_request()
        assert first["raw"] == second["raw"]
        assert len(first["body"]["events"]) == 1
        metrics_path.write_text('{"t": 1, "step": 1}\n{"t": 2, "step": 2}\n')
        third = metrics_request()
        assert third["raw"] != first["raw"]
        assert len(third["body"]["events"]) == 2
    dashboard.METRICS_CACHE.clear()

    with tempfile.TemporaryDirectory() as td:
        run_dir = Path(td) / "late-config"
        run_dir.mkdir()
        (run_dir / "metrics.jsonl").write_text(
            '{"t": 1, "step": 1, "split": "train"}\n')
        tail = dashboard.RunTail(run_dir)
        fake_hub = SimpleNamespace(
            state={}, latest_run=lambda: "late-config",
            tail_for=lambda run: tail, status_for=lambda run: None)
        dashboard.METRICS_CACHE.clear()

        def late_config_request():
            handler = dashboard.Handler.__new__(dashboard.Handler)
            handler.path = "/metrics?run=late-config"
            handler.server = SimpleNamespace(hub=fake_hub)
            captured = {}

            def send(code, body, ctype):
                captured["body"] = json.loads(body)

            handler._send = send
            handler.do_GET()
            return captured

        assert late_config_request()["body"]["config"] is None
        (run_dir / "config.json").write_text(json.dumps({"steps": 77}))
        tail.poll()
        assert late_config_request()["body"]["config"]["steps"] == 77
    dashboard.METRICS_CACHE.clear()

    with tempfile.TemporaryDirectory() as td:
        runs_dir = Path(td) / "runs"
        source = runs_dir / "source"
        dest = runs_dir / "dest"
        source.mkdir(parents=True)
        dest.mkdir()
        (source / "history.jsonl").write_text('{"step": 1, "tag": "old"}\n')
        (source / "metrics.jsonl").write_text(
            '{"step": 2, "tag": "mid"}\n{"partial"\n')
        ckpt = Path(td) / "models" / "checkpoints" / "source.pt"
        assert train.seed_chart_history(dest, str(ckpt), runs_dir) == "source"
        copied = [json.loads(line) for line in
                  (dest / "history.jsonl").read_text().splitlines()]
        assert [e["step"] for e in copied] == [1, 2]
        assert train.seed_chart_history(dest, None, runs_dir) is None
        assert train.seed_chart_history(dest, str(ckpt.with_name("ghost.pt")),
                                        runs_dir) is None

    with tempfile.TemporaryDirectory() as td:
        run_dir = Path(td) / "history-run"
        run_dir.mkdir()
        (run_dir / "history.jsonl").write_text(
            '{"step": 1, "split": "train", "ce": 9}\n')
        (run_dir / "metrics.jsonl").write_text(
            '{"step": 2, "split": "train", "ce": 8}\n')
        tail = dashboard.RunTail(run_dir)
        fake_hub = SimpleNamespace(
            state={}, latest_run=lambda: "history-run",
            tail_for=lambda run: tail, status_for=lambda run: None)
        dashboard.METRICS_CACHE.clear()

        def history_request():
            handler = dashboard.Handler.__new__(dashboard.Handler)
            handler.path = "/metrics?run=history-run"
            handler.server = SimpleNamespace(hub=fake_hub)
            captured = {}

            def send(code, body, ctype):
                captured["body"] = json.loads(body)

            handler._send = send
            handler.do_GET()
            return captured

        first = history_request()["body"]
        assert [e["step"] for e in first["history_events"]] == [1]
        assert [e["step"] for e in first["events"]] == [2]
        (run_dir / "history.jsonl").write_text(
            '{"step": 1, "split": "train", "ce": 9}\n'
            '{"step": 2, "split": "val", "ce": 8}\n')
        second = history_request()["body"]
        assert [e["step"] for e in second["history_events"]] == [1, 2]
    dashboard.METRICS_CACHE.clear()

    def summary_request(path):
        handler = dashboard.Handler.__new__(dashboard.Handler)
        handler.path = path
        handler.server = SimpleNamespace(hub=SimpleNamespace(
            summaries={}, resolve_ckpt=lambda value: None))
        captured = {}

        def send(code, body, ctype):
            captured["code"] = code
            captured["body"] = json.loads(body)
            captured["ctype"] = ctype

        handler._send = send
        handler.do_GET()
        return captured

    attention_plan = {"version": 1, "layers": [
        {"mixer": "attention"} for _ in range(4)]}
    mamba_plan = {"version": 1, "layers": [
        {"mixer": "mamba"} for _ in range(4)]}
    flat = summary_request("/summary?" + urlencode({"preset": "demo"}))
    assert flat["code"] == 200, flat
    assert flat["body"]["summary"]["effective_mixer_plan"] == \
        ["attention"] * 4
    assert flat["body"]["summary"]["activation_estimate_gib"] > 0
    attn = summary_request("/summary?" + urlencode({
        "preset": "demo", "n_layer": 4, "graph_plan": json.dumps(attention_plan)}))
    assert attn["code"] == 200, attn
    mamba = summary_request("/summary?" + urlencode({
        "preset": "demo", "n_layer": 4, "graph_plan": json.dumps(mamba_plan)}))
    assert mamba["code"] == 200, mamba
    assert mamba["body"]["summary"]["effective_mixer_plan"] == ["mamba"] * 4
    assert mamba["body"]["summary"]["effective_mixer_type"] == "mamba"
    assert mamba["body"]["summary"]["effective_model_family"] == "moe_hybrid_mamba"
    assert attn["body"]["summary"]["effective_mixer_type"] == "attention"
    assert attn["body"]["summary"]["effective_model_family"] == "moe_attention"
    assert (mamba["body"]["summary"]["activation_estimate_gib"]
            > attn["body"]["summary"]["activation_estimate_gib"])
    bad_plan = summary_request("/summary?" + urlencode({
        "preset": "demo", "graph_plan": "{}"}))
    assert bad_plan["code"] == 400, bad_plan
    original_summarize = presets.summarize_config
    try:
        presets.summarize_config = lambda cfg, preset=None: (_ for _ in ()).throw(
            RuntimeError("boom"))
        failed = summary_request("/summary?" + urlencode({
            "preset": "demo", "boom": "1"}))
    finally:
        presets.summarize_config = original_summarize
    assert failed["code"] == 400, failed
    assert "summary failed: boom" in failed["body"]["error"], failed
    dense_graph = summary_request("/summary?" + urlencode({

        "preset": "dense-qwen2-demo",
        "graph_plan": json.dumps(attention_plan)}))
    assert dense_graph["code"] == 400, dense_graph

    cache_path = "/summary?" + urlencode({"preset": "demo", "cachetest": "1"})
    coalesce_path = "/summary?" + urlencode({"preset": "demo", "coalesce": "1"})
    dashboard.SUMMARY_CACHE.clear()
    dashboard.SUMMARY_INFLIGHT.clear()
    original_summarize = presets.summarize_config
    calls = []
    try:
        presets.summarize_config = lambda cfg, preset=None: (
            calls.append(1) or {"effective_mixer_plan": ["attention"],
                                "activation_estimate_gib": 1})
        assert summary_request(cache_path)["code"] == 200
        assert summary_request(cache_path)["code"] == 200
        assert len(calls) == 1
        assert summary_request(cache_path + "&force=1")["code"] == 200
        assert len(calls) == 2

        calls.clear()
        entered = threading.Event()
        release = threading.Event()

        def slow_summarize(cfg, preset=None):
            calls.append(1)
            entered.set()
            assert release.wait(5)
            return {"effective_mixer_plan": ["attention"],
                    "activation_estimate_gib": 1}

        presets.summarize_config = slow_summarize
        results = [None] * 3

        def request(index):
            results[index] = summary_request(coalesce_path)

        threads = [threading.Thread(target=request, args=(index,))
                   for index in range(3)]
        for thread in threads:
            thread.start()
        assert entered.wait(5)
        time.sleep(0.2)
        release.set()
        for thread in threads:
            thread.join(5)
        assert len(calls) == 1
        assert all(result["code"] == 200 for result in results)
    finally:
        presets.summarize_config = original_summarize
        dashboard.SUMMARY_CACHE.clear()
        dashboard.SUMMARY_INFLIGHT.clear()

    validation_hub = dashboard.Hub.__new__(dashboard.Hub)
    validation_hub.preproc_state = {}
    validation_hub._preproc_proc = None
    validation_hub.busy = lambda: False
    ok, error = validation_hub.start_preprocess({"domain_budget": "Base-L"})
    assert not ok and "Name=fraction" in error, error
    assert "Output name" in error, error

    source = Path(dashboard.__file__).read_text()
    assert "def _preproc_signal(self, pid, sig) -> bool:" in source
    assert "os.killpg(pgid, sig)" in source
    assert "signal.SIGKILL" in source
    assert "PREPROC_STOP_GRACE_S" in source

    class StopProc:
        def __init__(self):
            self.pid = 424242
            self.returncode = None

        def poll(self):
            return self.returncode

    stop_hub = dashboard.Hub.__new__(dashboard.Hub)
    stop_hub.preproc_state = {"pid": 424242, "started": time.time() - 3,
                              "args": {"out": "Base-qwen65k"}}
    stop_hub._preproc_proc = StopProc()
    stop_signals = []
    def fake_signal(pid, sig):
        stop_signals.append((pid, sig))
        if sig == signal.SIGKILL:
            stop_hub._preproc_proc.returncode = -9
        return True
    old_signal = stop_hub._preproc_signal
    old_grace = dashboard.PREPROC_STOP_GRACE_S
    old_force = dashboard.PREPROC_STOP_FORCE_S
    old_poll = dashboard.PREPROC_STOP_POLL_S
    old_runs = dashboard.RUNS_DIR
    saved_state = None
    with tempfile.TemporaryDirectory() as td:
        dashboard.RUNS_DIR = Path(td)
        dashboard.PREPROC_STOP_GRACE_S = 0
        dashboard.PREPROC_STOP_FORCE_S = 0
        dashboard.PREPROC_STOP_POLL_S = 0
        stop_hub._preproc_signal = fake_signal
        try:
            ok, error = stop_hub.stop_preprocess()
            saved_state = json.loads((Path(td) / "preprocess" /
                                      "state.json").read_text())
        finally:
            dashboard.RUNS_DIR = old_runs
            dashboard.PREPROC_STOP_GRACE_S = old_grace
            dashboard.PREPROC_STOP_FORCE_S = old_force
            dashboard.PREPROC_STOP_POLL_S = old_poll
            stop_hub._preproc_signal = old_signal
    assert ok and "force-stopped" in error, error
    assert stop_signals == [(424242, signal.SIGTERM),
                            (424242, signal.SIGKILL)], stop_signals
    assert stop_hub.preproc_state["stopped"] == "forced"
    assert stop_hub.preproc_state["args"] == {"out": "Base-qwen65k"}
    assert "pid" not in stop_hub.preproc_state
    assert stop_hub._preproc_proc is None
    assert saved_state == stop_hub.preproc_state

    def fs_request(path, hub):
        handler = dashboard.Handler.__new__(dashboard.Handler)
        handler.path = "/fs" + ("?" + urlencode({"path": path}) if path else "")
        handler.server = SimpleNamespace(hub=hub)
        captured = {}

        def send(code, body, ctype):
            captured.update(code=code, body=json.loads(body), ctype=ctype)

        handler._send = send
        handler.do_GET()
        return captured

    with tempfile.TemporaryDirectory() as td:
        fs_root = Path(td) / "browse-root"
        fs_root.mkdir()
        (fs_root / "child").mkdir()
        tricky = fs_root / "literal%20plus+name"
        tricky.mkdir()
        old_roots = os.environ.get("PREPROCESS_ROOTS")
        os.environ["PREPROCESS_ROOTS"] = str(fs_root)
        try:
            hub = dashboard.Hub.__new__(dashboard.Hub)
            root_listing = fs_request("", hub)
            assert root_listing["code"] == 200, root_listing
            assert root_listing["body"]["parent"] is None
            child_listing = fs_request(str(fs_root / "child"), hub)
            assert child_listing["code"] == 200, child_listing
            assert child_listing["body"]["parent"] == str(fs_root)
            outside = fs_request(str(fs_root.parent), hub)
            assert outside["code"] == 400, outside
            encoded = fs_request(str(tricky), hub)
            assert encoded["code"] == 200, encoded
            assert encoded["body"]["path"] == str(tricky)
        finally:
            if old_roots is None:
                os.environ.pop("PREPROCESS_ROOTS", None)
            else:
                os.environ["PREPROCESS_ROOTS"] = old_roots

    old_root = dashboard.PROJECT_ROOT
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        dashboard.PROJECT_ROOT = root
        try:
            legacy = make_dataset(root, "good-legacy", {
                "status": "ok", "finished_at": 1.0, "tokenizer": "gpt2",
                "vocab_size": 50257, "eot_token_id": 50256,
                "dtype": "uint16",
            })
            (legacy / "tokenizer.json").write_text("{}")
            make_dataset(root, "good-build", {
                "status": "ok", "finished_at": 1.0, "tokenizer": "gpt2",
                "vocab_size": 50257,
                "dtype": "uint16",
            }, build={"status": "ok", "build_id": "abc"})
            make_dataset(root, "interrupted", {
                "status": "interrupted", "finished_at": 1.0, "incomplete": True,
                "incomplete_reason": "signal", "tokenizer": "gpt2",
                "vocab_size": 50257, "dtype": "uint16",
            }, build={"status": "interrupted", "build_id": "def"})
            make_dataset(root, "recovered", {
                "recovered": True, "recovered_reason": "old incomplete build",
                "tokenizer": "gpt2", "vocab_size": 50257, "dtype": "uint16",
            })
            make_dataset(root, "stale-bins", {
                "status": "ok", "finished_at": 1.0, "tokenizer": "gpt2",
                "vocab_size": 50257,
                "dtype": "uint16",
            }, bin_mtime_offset=10.0)
            make_dataset(root, "missing-meta", None,
                         build={"status": "building", "build_id": "ghi"})

            hub = dashboard.Hub.__new__(dashboard.Hub)
            hub.state = {}
            original_read_text = Path.read_text

            def guarded_read_text(self, *args, **kwargs):
                if self == legacy / "tokenizer.json":
                    raise AssertionError(f"unexpected tokenizer read: {self}")
                return original_read_text(self, *args, **kwargs)

            Path.read_text = guarded_read_text
            try:
                rows = hub.datasets()
                assert hub.datasets() is rows
            finally:
                Path.read_text = original_read_text
            assert not rows["datasets/good-legacy"].get("incomplete")
            assert not rows["datasets/good-build"].get("incomplete")
            assert rows["datasets/interrupted"].get("incomplete")
            assert "interrupted" in rows["datasets/interrupted"]["meta"]["incomplete_reason"]
            assert rows["datasets/recovered"].get("incomplete")
            assert rows["datasets/recovered"]["meta"]["incomplete_reason"]
            assert rows["datasets/stale-bins"].get("incomplete")
            assert "stale" in rows["datasets/stale-bins"]["meta"]["incomplete_reason"]
            assert rows["datasets/missing-meta"].get("incomplete")

            meta_path = legacy / "meta.json"
            changed = json.loads(meta_path.read_text())
            changed["tokenizer"] = "changed"
            write_json(meta_path, changed)
            future = time.time() + 1
            os.utime(meta_path, (future, future))
            rows = hub.datasets()
            assert rows["datasets/good-legacy"]["meta"]["tokenizer"] == "changed"

            old_runs = dashboard.RUNS_DIR
            dashboard.RUNS_DIR = root / "runs"
            dashboard.RUNS_DIR.mkdir()
            try:
                hub = dashboard.Hub.__new__(dashboard.Hub)
                hub.state = {}
                hub.summaries = {}
                hub.preproc_state = {}
                hub.datasets = lambda: {"processed": {"meta": {}}}
                hub.resolve_ckpt = lambda value: None
                base_settings = {
                    "steps": 1, "batch_size": 1, "block_size": 128,
                    "lr": 1e-3, "warmup_steps": 0, "weight_decay": 0,
                    "min_lr_ratio": 0.1, "eval_every": 0, "eval_batches": 1,
                    "adam_states": "int8", "dataset": "processed",
                    "resume": None,
                }
                ok, error = hub.start_run({**base_settings, "preset": "demo",
                                           "run_name": "bad-graph",
                                           "graph_plan": {}})
                assert not ok
                assert "invalid graph_plan" in error, error
                ok, error = hub.start_run({
                    **base_settings, "preset": "dense-qwen2-demo",
                    "run_name": "dense-graph", "graph_plan": attention_plan})
                assert not ok
                assert "invalid graph_plan/model settings" in error, error
                hub.datasets = lambda: {
                    "processed": {"meta": {}},
                    "ds-50k": {"meta": {"vocab_size": 50257}},
                    "ds-129k": {"meta": {"vocab_size": 129024}},
                }
                ok, error = hub.start_run({
                    **base_settings, "preset": "demo", "run_name": "vocab-bad",
                    "dataset": "ds-50k", "vocab_size": 129024})
                assert not ok
                assert "does not match dataset" in error, error
                hub.ckpt_run_summary = lambda path: {
                    "vocab": 50257, "config": {"vocab_size": 50257}}
                hub.resolve_ckpt = lambda value: "Alpha-X.pt" if value else None
                ok, error = hub.start_run({
                    **base_settings, "preset": "demo", "run_name": "resume-bad",
                    "dataset": "ds-129k", "resume": "Alpha-X.pt"})
                assert not ok
                assert "checkpoint vocab" in error, error
                if not dashboard.device_details()["cuda"]:
                    ok, error = hub.start_run({
                        **base_settings, "preset": "demo",
                        "run_name": "cuda-bad", "device": "cuda"})
                    assert not ok
                    assert "CUDA requested" in error, error
                    orig_resolve = dashboard.resolve_device
                    orig_name = dashboard.device_name
                    try:
                        dashboard.resolve_device = lambda requested: "cuda"
                        dashboard.device_name = lambda device: "Mock CUDA"
                        hub._vram_gib = lambda: 0.0
                        hub._available_gib = lambda: 999.0
                        ok, error = hub.start_run({
                            **base_settings, "preset": "demo",
                            "run_name": "vram-guard", "device": "cuda"})
                        assert not ok
                        assert "VRAM" in error and "Mock CUDA" in error, error
                    finally:
                        dashboard.resolve_device = orig_resolve
                        dashboard.device_name = orig_name
            finally:
                dashboard.RUNS_DIR = old_runs
        finally:
            dashboard.PROJECT_ROOT = old_root

    with tempfile.TemporaryDirectory() as td:
        user_dir = Path(td) / "user"
        user_dir.mkdir()
        user_path = user_dir / "tmp-delete-test.json"
        write_json(user_path, {"n_layer": 2})
        old_dir = presets.USER_PRESETS_DIR
        presets.USER_PRESETS_DIR = user_dir
        presets.PRESETS["tmp-delete-test"] = {"n_layer": 2}
        hub = dashboard.Hub.__new__(dashboard.Hub)
        hub.summaries = {"tmp-delete-test": {"n_layer": 2}}
        try:
            ok, msg = hub.update_preset({"name": "tmp-delete-test",
                                         "settings": {"n_layer": 3}})
            assert ok and "updated" in msg, msg
            assert json.loads(user_path.read_text())["n_layer"] == 3
            assert presets.PRESETS["tmp-delete-test"]["n_layer"] == 3
            ok, msg = hub.update_preset({"name": "spec32", "settings": {}})
            assert not ok and "not a user preset" in msg, msg
            ok, msg = hub.delete_preset({"name": "tmp-delete-test"})
            assert ok and "deleted" in msg, msg
            assert not user_path.exists()
            assert "tmp-delete-test" not in presets.PRESETS
            assert "tmp-delete-test" not in hub.summaries
            ok, msg = hub.delete_preset({"name": "spec32"})
            assert not ok and "not a user preset" in msg, msg
            ok, msg = hub.delete_preset({})
            assert not ok, msg
            ok, msg = hub.save_preset({"name": "template-moe-attention",
                                       "base": "spec32", "settings": {}})
            assert not ok and "template preset" in msg, msg
        finally:
            presets.USER_PRESETS_DIR = old_dir
            presets.PRESETS.pop("tmp-delete-test", None)

    def preset_request(payload, hub):
        body = json.dumps(payload).encode()
        handler = dashboard.Handler.__new__(dashboard.Handler)
        handler.path = "/preset"
        handler.headers = {"Content-Length": str(len(body))}
        handler.rfile = SimpleNamespace(read=lambda n: body)
        handler.server = SimpleNamespace(hub=hub)
        captured = {}
        handler._send = lambda code, body, ctype: captured.update(
            code=code, body=json.loads(body))
        handler.do_POST()
        return captured

    class RecordingHub:
        def __init__(self):
            self.calls = []

        def delete_preset(self, req):
            self.calls.append(("delete", req))
            return True, "deleted"

        def save_preset(self, req):
            self.calls.append(("save", req))
            return True, "saved"

        def update_preset(self, req):
            self.calls.append(("update", req))
            return True, "updated"

    recording = RecordingHub()
    deleted = preset_request({"action": "delete", "name": "tmp"}, recording)
    assert deleted["code"] == 200 and deleted["body"]["ok"], deleted
    assert recording.calls == [("delete", {"action": "delete", "name": "tmp"})]
    saved = preset_request({"name": "tmp", "base": "demo"}, recording)
    assert saved["code"] == 200 and saved["body"]["ok"], saved
    assert recording.calls[-1] == (
        "save", {"name": "tmp", "base": "demo"})
    updated = preset_request({"action": "update", "name": "tmp"}, recording)
    assert updated["code"] == 200 and updated["body"]["ok"], updated
    assert recording.calls[-1] == (
        "update", {"action": "update", "name": "tmp"})
    bad = preset_request({"action": "bogus"}, recording)
    assert bad["code"] == 400 and not bad["body"]["ok"], bad

    hub_read = SimpleNamespace(
        state={}, summaries={}, busy=lambda: False,
        active_status=lambda: None, active_run_summary=lambda: None,
        _available_gib=lambda: 0.0, _vram_gib=lambda: 0.0,
        devices={"cuda": False, "count": 0, "name": None},
        datasets=lambda: {}, checkpoints=lambda: [])
    handler = dashboard.Handler.__new__(dashboard.Handler)
    handler.path = "/hub"
    handler.server = SimpleNamespace(hub=hub_read)
    captured = {}
    handler._send = lambda code, body, ctype: captured.update(
        code=code, body=json.loads(body))
    handler.do_GET()
    assert captured["code"] == 200
    assert captured["body"]["user_presets"] == list(presets._load_user_presets())
    assert captured["body"]["devices"]["cuda"] is False
    assert captured["body"]["vram_gib"] is None

    print("dashboard completeness smoke tests passed")


if __name__ == "__main__":
    main()
