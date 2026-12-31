"""Mythmaker: browser dashboard that fully controls training.

- START a run from the settings panel (spawns a detached scripts/train.py)
- PAUSE / RESUME / SAVE / STOP the active run at step boundaries
- Live charts: CE/gap, LR, aux/z, router stability, gradients, throughput, RSS
- Layout: model info + controls on the left, charts center, settings right

Server: stdlib only. Charts: Chart.js + zoom vendored in scripts/vendor.
CLI: python scripts/dashboard.py [--run NAME | --latest] [--port 8000]
     (if neither --run/--latest is given, watches the hub's active run).
"""

import argparse
import json
import os
from dataclasses import MISSING, fields
import re
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, unquote_plus

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
MODELS_DIR = PROJECT_ROOT / "models"
RUNS_DIR = PROJECT_ROOT / "runs"
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(MODELS_DIR))

from blueprint import OP_REGISTRY
from exporters.registry import CAPABILITY_TARGET_IDS
from graph_plan import (GRAPH_COMBINES, GRAPH_PLAN_VERSION, MAX_N_LAYER,
                         UI_GRAPH_EDGE_LIMIT, UI_GRAPH_NODE_LIMIT)
from device_support import (device_details, device_name, free_vram_gib,
                            resolve_device)
from moe_gpt import MoEConfig
from presets import (ARCH_ENUMS, ARCH_FLOATS, ARCH_KEYS, ARCH_ZERO_OK, PRESETS)
import dataset_artifacts
from run_launch import build_run_argv, estimate_required_gib, normalize_graph_plan, normalize_settings
from runnable_spec import (apply_module_plan, runnable_spec_from_config,
                           runnable_spec_from_preset)
import run_protocol
from typed_ir import _forward_default_config

RUN_NAME_ARG_KEYS = ("preset", "steps", "batch_size", "block_size", "lr",
                     "warmup_steps", "weight_decay", "adam_states",
                     "adam_states_dtype", "eval_every", "save",
                     "min_lr_ratio", "z_loss_coef", "aux_loss_coef",
                     "dropout", "rope_scale", "seed", "amp", "grad_ckpt",
                     "ce_chunk", "eval_batches", "sample_every",
                     "save_every", "spike_factor", "telemetry_detail",
                     "telemetry_every", "telemetry_grad_samples",
                     "telemetry_attn_tokens")

SUMMARY_TTL = 60.0
SUMMARY_CACHE = {}
SUMMARY_INFLIGHT = {}
SUMMARY_LOCK = threading.Lock()
METRICS_CACHE = {}
METRICS_LOCK = threading.Lock()
PREPROC_STOP_GRACE_S = 5.0
PREPROC_STOP_FORCE_S = 1.0
PREPROC_STOP_POLL_S = 0.05


def parse_domain_budget(spec: str) -> dict[str, float]:
    overrides = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        name, sep, val = part.partition("=")
        name = name.strip()
        if not sep or not name:
            raise ValueError(f"invalid group budget {part!r}: expected "
                             "'Name=fraction', e.g. 'Info=0.4'")
        try:
            value = float(val)
        except ValueError:
            raise ValueError(f"invalid group budget {part!r}: fraction must be "
                             "numeric, e.g. 'Info=0.4'") from None
        if not 0 <= value <= 1:
            raise ValueError(f"invalid group budget {part!r}: fraction must be "
                             "in [0, 1]")
        overrides[name] = value
    return overrides


def summary_cache_key(path):
    sources = [SCRIPTS_DIR / "presets.py", SCRIPTS_DIR / "graph_plan.py",
               SCRIPTS_DIR / "blueprint.py", SCRIPTS_DIR / "gguf_writer.py",
               MODELS_DIR / "moe_gpt.py",
               SCRIPTS_DIR / "exporters" / "registry.py"]
    sources += sorted((SCRIPTS_DIR / "exporters").glob("*.py"))
    parts = []
    for source in sources:
        try:
            stat = source.stat()
            parts.append(f"{source}:{stat.st_mtime_ns}:{stat.st_size}")
        except OSError:
            parts.append(f"{source}:-")
    return "|".join(parts) + "|" + path


class RunTail:

    """Incrementally reads a run's metrics.jsonl, remembering the offset."""

    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.path = run_dir / "metrics.jsonl"
        self.history_path = run_dir / "history.jsonl"
        self.offset = 0
        self.events = []
        self.history_events = []
        self.history_sig = "-"
        self.config = None
        self._lock = threading.Lock()
        self._reload_config()
        self._reload_history()

    def _reload_config(self) -> None:
        try:
            self.config = json.loads((self.run_dir / "config.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            pass

    def _reload_history(self) -> None:
        try:
            stat = self.history_path.stat()
            sig = f"{stat.st_mtime_ns}:{stat.st_size}"
        except OSError:
            self.history_events = []
            self.history_sig = "-"
            return
        if sig == self.history_sig:
            return
        events = []
        try:
            for line in self.history_path.read_text(
                    errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        except OSError:
            return
        self.history_events = events
        self.history_sig = sig

    def poll(self) -> list[dict]:
        with self._lock:
            self._reload_config()
            self._reload_history()
            if not self.path.exists():
                return self.events
            with self.path.open("rb") as f:
                f.seek(self.offset)
                data = f.read()
            if not data:
                return self.events
            if not data.endswith(b"\n"):  # only consume complete lines
                cut = data.rfind(b"\n") + 1
                data, self.offset = data[:cut], self.offset + cut
            else:
                self.offset += len(data)
            for line in data.splitlines():
                try:
                    self.events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
            return self.events

    def status(self) -> dict | None:
        try:
            return json.loads((self.run_dir / "status.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None


class Hub:
    """Holds hub state (active run, last settings) and run tails."""

    def __init__(self):
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        self.state_path = RUNS_DIR / "hub.json"
        self.state = {"active_run": None, "active_started_at": 0, "last_settings": {}}
        try:
            self.state.update(json.loads(self.state_path.read_text()))
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        self.tails: dict[str, RunTail] = {}
        self.summaries: dict[str, dict] = {}
        self._preproc_proc = None
        self.preproc_state = self._load_preproc_state()
        self.devices = device_details()

    def _compute_summaries(self):
        from presets import PRESETS, summarize_preset
        for preset in PRESETS:
            try:
                self.summaries[preset] = summarize_preset(preset)
            except Exception as e:  # noqa: BLE001 - keep server alive
                self.summaries[preset] = {"error": str(e)}

    def save_state(self):
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2))
        os.replace(tmp, self.state_path)

    def tail_for(self, run: str) -> RunTail:
        if run not in self.tails:
            self.tails[run] = RunTail(RUNS_DIR / run)
        return self.tails[run]

    def latest_run(self) -> str | None:
        cfgs = sorted(RUNS_DIR.glob("*/config.json"), key=lambda p: p.stat().st_mtime)
        return cfgs[-1].parent.name if cfgs else None

    def active_run_summary(self) -> dict | None:
        """Cached active-run summary; never computed inside a request."""
        run = self.state.get("active_run")
        if not run:
            return None
        cached = getattr(self, "_asum", (None, None))
        return cached[1] if cached[0] == run else None

    def checkpoints(self) -> list[str]:
        """Saved checkpoint files (models/checkpoints/*.pt) for the resume box."""
        d = SCRIPTS_DIR.parent / "models" / "checkpoints"
        try:
            return sorted(p.name for p in d.glob("*.pt"))
        except OSError:
            return []

    def resolve_ckpt(self, val: str) -> str | None:
        """Resolve a resume reference to an existing checkpoint path."""
        if not val:
            return None
        ck = SCRIPTS_DIR.parent / "models" / "checkpoints"
        cands = [Path(val)]
        if not Path(val).is_absolute():
            cands += [PROJECT_ROOT / val, ck / val, ck / f"{val}.pt"]
        for c in cands:
            try:
                if c.is_file():
                    return str(c.resolve())
            except OSError:
                pass
        return None

    def ckpt_run_summary(self, ckpt_path: str) -> dict | None:
        """Summary for a checkpoint's OWN architecture, via the source run's
        config.json (models/checkpoints/<run>.pt <- runs/<run>/config.json).
        Avoids torch.load of the weights just for the memory guard."""
        stem = Path(ckpt_path).stem
        try:
            mc = json.loads((RUNS_DIR / stem / "config.json").read_text())
            if not mc.get("model_config"):
                return None
            from moe_gpt import MoEConfig
            from presets import summarize_config
            s = summarize_config(MoEConfig(**mc["model_config"]), None)
            s["resumed_from"] = stem
            return s
        except (OSError, json.JSONDecodeError, TypeError, KeyError,
                ValueError):  # noqa: BLE001 - guard must never crash
            return None

    def active_status(self) -> dict | None:
        """Status with dead-process detection: a stale/missing heartbeat whose
        pid is gone means the training process died (e.g. OOM-killed)."""
        run = self.state.get("active_run")
        if not run:
            return None
        st = run_protocol.read_status(RUNS_DIR / run)
        now = time.time()
        if st is None:
            pid = self.state.get("active_pid")
            if pid and not self._pid_alive(pid):
                return {"status": "dead", "step": 0, "pid": pid, "t": now}
            if pid is None and now - self.state.get("active_started_at", 0) > 120:
                return {"status": "dead", "step": 0, "pid": None, "t": now}
            return None
        status = run_protocol.classify_status(st, now=now, pid_alive=self._pid_alive)
        if status != st.get("status"):
            out = dict(st)
            out["status"] = status
            out["t"] = now
            return out
        return st

    def status_for(self, run: str) -> dict | None:
        """Status for any viewed run, including stale heartbeats from dead pids."""
        active = self.state.get("active_run") == run
        st = self.active_status() if active else run_protocol.read_status(RUNS_DIR / run)
        status = run_protocol.classify_status(st, pid_alive=self._pid_alive)
        if st is None:
            return None
        if status != st.get("status"):
            out = dict(st)
            out["status"] = status
            out["t"] = time.time()
            return out
        return st

    @staticmethod
    def _pid_alive(pid) -> bool:
        return run_protocol.pid_is_live_training(pid)

    def _reap_active(self) -> None:
        """Reap the active child so it cannot linger as a zombie (a zombie
        keeps /proc/<pid> alive and would defeat the dead-process check)."""
        proc = getattr(self, "_active_proc", None)
        if proc is not None and proc.poll() is not None:
            self._active_proc = None

    @staticmethod
    def _available_gib() -> float:
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) / 2**20
        except OSError:
            pass
        return 8.0

    @staticmethod
    def _vram_gib() -> float:
        value = free_vram_gib()
        return value if value is not None else 0.0

    def busy(self) -> bool:
        """True while a run is starting/running/paused (controls apply to it)."""
        run = self.state.get("active_run")
        if not run:
            return False
        self._reap_active()  # collect exited children (zombie prevention)
        st = self.active_status()
        status = run_protocol.classify_status(st)
        if status in ("stopped", "finished", "dead", "unknown"):
            return False
        if status in ("running", "paused", "initializing"):
            return True
        # covers the pre-heartbeat window before any pid was recorded
        return time.time() - self.state.get("active_started_at", 0) < 600

    # ---- preprocessing (scripts/preprocess.py) ----------------------------

    def _load_preproc_state(self) -> dict:
        try:
            return json.loads((RUNS_DIR / "preprocess" / "state.json").read_text())
        except (OSError, json.JSONDecodeError):
            return {}

    @staticmethod
    def _preproc_build_state(out_dir: Path | None) -> dict | None:
        if not out_dir:
            return None
        try:
            data = json.loads((out_dir / "build.json").read_text())
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    @staticmethod
    def _fmt_preproc_bytes(value) -> str:
        try:
            n = float(value)
        except (TypeError, ValueError):
            return "?"
        for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
            if abs(n) < 1024 or unit == "TiB":
                return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
            n /= 1024

    @staticmethod
    def _fmt_preproc_duration(value) -> str:
        try:
            s = max(0, int(float(value)))
        except (TypeError, ValueError):
            return str(value)
        if s < 60:
            return f"{s}s"
        d, rem = divmod(s, 86400)
        h, rem = divmod(rem, 3600)
        m, sec = divmod(rem, 60)
        parts = []
        if d:
            parts.append(f"{d}d")
        if h:
            parts.append(f"{h}h")
        if m:
            parts.append(f"{m}m")
        if not d and not h and sec:
            parts.append(f"{sec}s")
        return " ".join(parts)

    def _preproc_out_dir(self, st: dict | None = None) -> Path | None:
        st = st or self.preproc_state or {}
        out = str((st.get("args") or {}).get("out") or "").strip()
        if out and not re.fullmatch(r"[\w][\w.-]*", out):
            return None
        if out:
            return PROJECT_ROOT / "data" / "datasets" / out
        return PROJECT_ROOT / "data" / "processed"

    def _preproc_artifacts(self, out_dir: Path | None) -> dict:
        if not out_dir:
            return {name: None for name in ("tokenizer.json", "train.bin", "val.bin", "meta.json")}
        return dataset_artifacts.artifact_status(out_dir)

    def _preproc_progress(self, st: dict) -> dict | None:
        return dataset_artifacts.progress_state(RUNS_DIR / "preprocess" / "progress.json", st.get("pid"))

    def _preproc_duration(self, st: dict, progress: dict | None,
                          artifacts: dict, running: bool) -> float | None:
        if running:
            try:
                return max(0.0, time.time() - float(st.get("started") or 0))
            except (TypeError, ValueError):
                return None
        if progress:
            for k in ("duration_s", "elapsed"):
                try:
                    if progress.get(k) is not None:
                        return max(0.0, float(progress[k]))
                except (TypeError, ValueError):
                    pass
        for k in ("duration_s", "elapsed_s", "elapsed"):
            try:
                if st.get(k) is not None:
                    return max(0.0, float(st[k]))
            except (TypeError, ValueError):
                pass
        if artifacts.get("meta.json"):
            meta = dataset_artifacts.meta_state(self._preproc_out_dir(st) or Path())
            for k in ("duration_s", "elapsed_s", "elapsed"):
                try:
                    if (meta or {}).get(k) is not None:
                        return max(0.0, float(meta[k]))
                except (TypeError, ValueError):
                    pass
        return None

    def _preproc_phase(self, st: dict, progress: dict | None,
                       artifacts: dict, running: bool,
                       duration_s: float | None = None) -> dict:
        out_dir = self._preproc_out_dir(st)
        return dataset_artifacts.preproc_phase(out_dir, running, st=st, progress=progress,
                                               duration_s=duration_s)

    def preproc_alive(self) -> bool:
        st = self.preproc_state or {}
        pid = st.get("pid")
        if not pid:
            return False
        proc = getattr(self, "_preproc_proc", None)
        if proc is not None and proc.pid == pid:
            return proc.poll() is None
        # dashboard was restarted since launch: check the pid still belongs
        # to a preprocess.py process (guards against pid reuse)
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                return b"preprocess.py" in f.read()
        except OSError:
            return False

    def preproc_status(self) -> dict:
        running = self.preproc_alive()
        st = self.preproc_state or {}
        log_tail = ""
        logf = RUNS_DIR / "preprocess" / "stdout.log"
        try:
            size = logf.stat().st_size
            with logf.open("rb") as f:
                f.seek(max(0, size - 6000))
                log_tail = f.read().decode(errors="replace")
        except OSError:
            pass
        domains = []
        raw = PROJECT_ROOT / "data" / "raw"
        try:
            domains = sorted(p.name for p in raw.iterdir() if p.is_dir())
        except OSError:
            pass
        meta = None
        try:
            meta = json.loads((PROJECT_ROOT / "data" / "processed" /
                               "meta.json").read_text())
        except (OSError, json.JSONDecodeError):
            pass
        out_dir = self._preproc_out_dir(st)
        artifacts = self._preproc_artifacts(out_dir)
        progress = self._preproc_progress(st)
        duration_s = self._preproc_duration(st, progress, artifacts, running)
        phase = self._preproc_phase(st, progress, artifacts, running, duration_s)
        return {"running": running, "started": st.get("started"),
                "pid": st.get("pid"), "args": st.get("args"),
                "log_tail": log_tail, "log_empty": not bool(log_tail),
                "progress": progress, "phase": phase,
                "elapsed_s": max(0.0, float(duration_s or 0.0)),
                "duration_s": duration_s,
                "artifacts": artifacts,
                "out_dir": str(out_dir) if out_dir else "",
                "domains": domains, "meta": meta,
                "fs_roots": [str(r) for r in self.fs_roots()],
                "training_busy": self.busy()}

    def _dataset_scan_key(self):
        parts = []
        for root in (PROJECT_ROOT / "data" / "processed",
                     PROJECT_ROOT / "data" / "datasets"):
            try:
                parts.append((str(root), root.stat().st_mtime_ns))
                children = sorted(root.iterdir(), key=lambda p: p.name)
            except OSError:
                continue
            for d in children:
                if not d.is_dir():
                    continue
                try:
                    parts.append((str(d), d.stat().st_mtime_ns))
                except OSError:
                    continue
                for name in ("meta.json", "build.json", "tokenizer.json",
                             "train.bin", "val.bin", "samples.json"):
                    path = d / name
                    try:
                        stat = path.stat()
                        parts.append((str(path), stat.st_mtime_ns, stat.st_size))
                    except OSError:
                        parts.append((str(path), -1, -1))
        return tuple(parts)

    def datasets(self) -> dict:
        """Dataset dirs under data/, keyed by path relative to data/."""
        key = self._dataset_scan_key()
        cache = getattr(self, "_datasets_cache", None)
        if cache and cache.get("key") == key:
            return cache["value"]
        out = {}

        def add(name: str, d):
            insp = dataset_artifacts.inspect_dataset(d)
            if insp is None:
                return
            meta = insp["meta"]
            out[name] = {"path": insp["path"],
                         "train_tokens": insp["train_tokens"],
                         "val_tokens": insp["val_tokens"],
                         "docs": insp["docs"],
                         "incomplete": insp["incomplete"],
                         "meta": meta}

        add("processed", PROJECT_ROOT / "data" / "processed")
        try:
            for p in sorted((PROJECT_ROOT / "data" / "datasets").iterdir()):
                if p.is_dir():
                    add("datasets/" + p.name, p)
        except OSError:
            pass
        self._datasets_cache = {"key": key, "value": out}
        return out

    def fs_roots(self) -> list[Path]:
        raw = os.environ.get("PREPROCESS_ROOTS", "")
        roots = [Path(p).expanduser().resolve()
                 for p in raw.split(os.pathsep) if p.strip()]
        return roots or [PROJECT_ROOT]

    def fs_resolve(self, value: str) -> Path:
        if not value:
            return self.fs_roots()[0]
        path = Path(value).expanduser().resolve(strict=True)
        for root in self.fs_roots():
            if path == root or root in path.parents:
                return path
        raise ValueError("path is outside the allowlisted roots")

    def fs_list(self, value: str) -> dict:
        path = self.fs_resolve(value)
        if not path.is_dir():
            raise ValueError("not a directory")
        roots = self.fs_roots()
        entries = []
        for child in sorted(path.iterdir(),
                            key=lambda p: (not p.is_dir(), p.name.lower())):
            if child.name.startswith("."):
                continue
            try:
                real = child.resolve(strict=True)
            except OSError:
                continue
            if not any(real == r or r in real.parents for r in roots):
                continue
            item = {"name": child.name, "path": str(real),
                    "is_dir": real.is_dir(), "size": 0}
            if real.is_file():
                item["size"] = real.stat().st_size
            entries.append(item)
        parent = path.parent if path.parent != path else None
        if parent is not None and not any(
                parent == r or r in parent.parents for r in roots):
            parent = None
        return {"roots": [str(r) for r in roots], "path": str(path),
                 "parent": str(parent) if parent is not None else None,
                 "entries": entries}

    def start_preprocess(self, req: dict) -> tuple[bool, str]:
        dry = bool(req.get("dry_run", req.get("action") == "dry-run"))
        resume = bool(req.get("resume", False))
        if dry and resume:
            return False, "resume cannot be combined with a dry run"
        if self.preproc_alive():
            return False, "preprocessing is already running"
        if not dry and self.busy():
            return False, ("a training run is active - stop it before "
                           "rebuilding the dataset (train.bin gets rewritten)")
        try:
            target_tokens = max(0.0, float(req.get("target_tokens", 3e9)))
            val_fraction = float(req.get("val_fraction", 0.2))
            if not 0.0 < val_fraction < 1.0:
                return False, "val fraction must be in (0, 1)"
            seed = int(req.get("seed", 1337))
            dedup = bool(req.get("dedup", True))
            include = str(req.get("include") or "").strip()
            exclude = str(req.get("exclude") or "").strip()
            domain_budget = str(req.get("domain_budget") or "").strip()
            if domain_budget:
                try:
                    parse_domain_budget(domain_budget)
                except ValueError as e:
                    return False, (f"{e}; leave Group budgets empty for "
                                   "automatic shares, and put output names in "
                                   "Output name")
            out = str(req.get("out") or "").strip()
            if out and not re.fullmatch(r"[\w][\w.-]*", out):
                return False, ("output name: use letters, digits, "
                               "'.', '_' or '-'")
            group_mode = str(req.get("group_mode") or "path")
            if group_mode not in ("path", "domain"):
                return False, f"unknown group mode {group_mode!r}"
            tokenizer = str(req.get("tokenizer") or "custom-bpe")
            if tokenizer not in ("gpt2", "qwen2", "qwen2-restricted",
                                 "custom-bpe"):
                return False, f"unknown tokenizer {tokenizer!r}"
            vocab_size = str(req.get("vocab_size") or "").strip()
            needs_vocab = tokenizer in ("custom-bpe", "qwen2-restricted")
            if tokenizer == "custom-bpe" and not vocab_size:
                vocab_size = "65536"
            if tokenizer == "qwen2-restricted" and not vocab_size:
                vocab_size = "50257"
            if vocab_size:
                vs = int(vocab_size)
                if not 256 <= vs < 2 ** 32:
                    return False, "vocab size must be between 256 and 2**32-1"
                if tokenizer == "qwen2-restricted" and vs < 50257:
                    return False, "qwen2-restricted vocab must be >= 50257"
            tok_chars = str(req.get("tokenizer_train_chars") or "").strip()
            if tokenizer == "custom-bpe" and not tok_chars:
                tok_chars = "268435456"
            if tok_chars and int(tok_chars) <= 0:
                return False, "custom sample chars must be positive"
            inputs = []
            if group_mode == "path":
                raw_inputs = req.get("inputs") or []
                if isinstance(raw_inputs, str):
                    raw_inputs = [raw_inputs]
                for item in raw_inputs:
                    path = self.fs_resolve(str(item))
                    if not (path.is_file() or path.is_dir()):
                        return False, f"unsupported input: {path}"
                    inputs.append(str(path))
                if not inputs:
                    return False, ("select at least one file or folder in the "
                                   "path browser")
        except (OSError, ValueError, TypeError):
            return False, "invalid preprocessing settings"
        args = {"dry_run": dry, "resume": resume,
                "target_tokens": target_tokens,
                "val_fraction": val_fraction, "seed": seed, "dedup": dedup,
                "include": include, "exclude": exclude,
                "domain_budget": domain_budget, "out": out,
                "group_mode": group_mode,                 "tokenizer": tokenizer,
                "vocab_size": vocab_size if needs_vocab else "",
                "tokenizer_train_chars": tok_chars if tokenizer == "custom-bpe" else "",
                "inputs": inputs}
        cmd = [sys.executable, "-u", "-B", str(SCRIPTS_DIR / "preprocess.py"),
               "--group-mode", group_mode, "--tokenizer", tokenizer,
               "--target-tokens", str(target_tokens),
               "--val-fraction", str(val_fraction), "--seed", str(seed)]
        d = RUNS_DIR / "preprocess"
        d.mkdir(parents=True, exist_ok=True)
        progressf = d / "progress.json"
        progressf.unlink(missing_ok=True)
        cmd += ["--progress-file", str(progressf)]
        if group_mode == "path":
            manifest = d / "inputs.manifest"
            manifest.write_text("\n".join(inputs) + "\n")
            cmd += ["--input-manifest", str(manifest)]
        if needs_vocab:
            cmd += ["--vocab-size", vocab_size]
        if tokenizer == "custom-bpe":
            cmd += ["--tokenizer-train-chars", tok_chars]
        if out:
            cmd += ["--out", out]
        if dry:
            cmd.append("--dry-run")
        if resume:
            cmd.append("--resume")
        if not dedup:
            cmd.append("--no-dedup")
        if include:
            cmd += ["--include", include]
        if exclude:
            cmd += ["--exclude", exclude]
        if domain_budget:
            cmd += ["--domain-budget", domain_budget]
        logf = open(d / "stdout.log", "w")
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL,
                                start_new_session=True, cwd=str(PROJECT_ROOT))
        self._preproc_proc = proc
        self.preproc_state = {"pid": proc.pid, "started": time.time(),
                              "args": args}
        pt = d / "progress.json.tmp"
        pt.write_text(json.dumps({"pid": proc.pid, "phase": "starting",
                                  "updated": time.time(), "out": out,
                                  "target_tokens": target_tokens}, indent=2))
        os.replace(pt, progressf)
        tmp = d / "state.json.tmp"
        tmp.write_text(json.dumps(self.preproc_state, indent=2))
        os.replace(tmp, d / "state.json")
        return True, ("dry run started (pid %d)" % proc.pid if dry
                      else f"preprocessing started (pid {proc.pid})")

    def _preproc_signal(self, pid, sig) -> bool:
        try:
            pgid = os.getpgid(pid)
        except OSError:
            pgid = None
        try:
            if pgid == pid:
                os.killpg(pgid, sig)
            else:
                os.kill(pid, sig)
        except OSError:
            return False
        return True

    def stop_preprocess(self) -> tuple[bool, str]:
        if not self.preproc_alive():
            self.preproc_state = {}
            (RUNS_DIR / "preprocess" / "state.json").unlink(missing_ok=True)
            return False, "preprocessing is not running"
        st = self.preproc_state or {}
        pid = st["pid"]
        if not self._preproc_signal(pid, signal.SIGTERM):
            return False, f"failed to signal pid {pid}"
        deadline = time.monotonic() + PREPROC_STOP_GRACE_S
        while self.preproc_alive() and time.monotonic() < deadline:
            time.sleep(PREPROC_STOP_POLL_S)
        forced = False
        if self.preproc_alive():
            if not self._preproc_signal(pid, signal.SIGKILL):
                return False, f"failed to force-stop pid {pid}"
            forced = True
            deadline = time.monotonic() + PREPROC_STOP_FORCE_S
            while self.preproc_alive() and time.monotonic() < deadline:
                time.sleep(PREPROC_STOP_POLL_S)
        if self.preproc_alive():
            return False, f"pid {pid} did not stop"
        stopped = dict(st)
        try:
            started = float(st.get("started") or 0)
        except (TypeError, ValueError):
            started = 0.0
        stopped.pop("pid", None)
        stopped["stopped"] = "forced" if forced else "signal"
        stopped["stopped_at"] = time.time()
        stopped["duration_s"] = max(0.0, time.time() - started)
        self.preproc_state = stopped
        self._preproc_proc = None
        d = RUNS_DIR / "preprocess"
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "state.json.tmp"
        tmp.write_text(json.dumps(stopped, indent=2))
        os.replace(tmp, d / "state.json")
        return True, ("preprocessing force-stopped" if forced
                      else "preprocessing stopped")

    def start_run(self, settings: dict) -> tuple[bool, str]:
        if self.busy():
            return False, "a run is already active"
        # a full preprocessing run rewrites train.bin/val.bin: starting
        # training against half-written token streams would be garbage
        if self.preproc_alive() and not (self.preproc_state or {}) \
                .get("args", {}).get("dry_run"):
            return False, ("dataset preprocessing is running - can't start "
                           "training until it finishes (train.bin is being "
                           "rewritten)")
        try:
            norm = normalize_settings(settings)
        except (KeyError, ValueError, TypeError, AssertionError) as e:
            return False, str(e) if str(e) else "invalid settings"
        preset = norm["preset"]

        try:
            n_layer = int(norm["arch"].get("n_layer", PRESETS[preset]["n_layer"]))
            norm["graph_plan"] = normalize_graph_plan(norm.get("graph_plan"), n_layer=n_layer)
        except (ValueError, TypeError) as e:
            return False, f"invalid graph_plan: {e}"
        resume = self.resolve_ckpt(norm.get("resume") or "")
        if norm.get("resume") and resume is None:
            return False, (f"checkpoint '{norm['resume']}' not found "
                           f"(models/checkpoints/*.pt)")
        try:
            device = resolve_device(norm["device"])
        except ValueError as e:
            return False, str(e)
        device_label = device_name(device)

        run_name = norm["run_name"]
        dataset = norm["dataset"]
        dss = self.datasets()
        if dataset not in dss:
            names = ", ".join(sorted(dss)) or "none - build one in Pre-Process"
            return False, f"unknown dataset {dataset!r} (available: {names})"
        csum = self.ckpt_run_summary(resume) if resume else None
        data_dir = Path((dss.get(dataset) or {}).get("path") or (PROJECT_ROOT / "data" / dataset))
        vocab_override = norm["arch"].get("vocab_size")
        try:
            dataset_artifacts.validate_training_request(data_dir, vocab_override=vocab_override,
                                                        resume_config=csum,
                                                        meta=(dss.get(dataset) or {}).get("meta"))
        except ValueError as e:
            return False, str(e)

        if not run_name:  # auto: <preset>-run<N>
            n = 1
            while (RUNS_DIR / f"{preset}-run{n}").exists():
                n += 1
            run_name = f"{preset}-run{n}"
        run_dir = RUNS_DIR / run_name
        if run_dir.exists() and (run_dir / "metrics.jsonl").exists():
            return False, f"run name '{run_name}' already has metrics; pick another"

        from moe_gpt import MoEConfig
        from presets import build_config, summarize_config
        try:
            if resume:
                summary = self.ckpt_run_summary(resume)
                cfg = (MoEConfig(**summary["config"]) if summary
                       and summary.get("config") else None)
                spec = (runnable_spec_from_config(cfg, summary=summary)
                        if cfg is not None else None)
            else:
                cfg = build_config(preset, block_size=norm["block_size"],
                                   overrides=norm["arch"])
                if norm["graph_plan"] is not None:
                    apply_module_plan(cfg, norm["graph_plan"])
                if norm["arch"] or norm["graph_plan"]:
                    summary = summarize_config(cfg, None)
                else:
                    summary = (self.summaries.get(preset)
                               or summarize_config(cfg, preset))
                spec = runnable_spec_from_config(cfg, summary=summary)
            summary = spec["summary"] if spec is not None else summary
            need = estimate_required_gib(summary, cfg, adam_states=norm["adam_states"],
                                         batch_size=norm["batch_size"],
                                         block_size=norm["block_size"])
        except Exception as e:
            return False, f"invalid graph_plan/model settings: {e}"
        if need is not None:
            if device == "cuda":
                avail = self._vram_gib()
                budget = "VRAM"
                where = device_label
                hint = (" - no batch size fits on this GPU; use a smaller preset "
                        "or a GPU with more VRAM"
                        if norm["batch_size"] <= 1 else
                        "; try batch 1 or close other GPU apps")
            else:
                avail = self._available_gib()
                budget = "RAM"
                where = "this machine"
                hint = (" - no batch size fits on this machine; use a smaller "
                        "preset (e.g. spec32) or a machine with more RAM"
                        if norm["batch_size"] <= 1 else "; try batch 1")
            if need > avail:
                return False, (
                    f"preset '{preset}' at batch {norm['batch_size']} needs ~{need:.1f} "
                    f"GiB {budget} but only ~{avail:.1f} GiB is available on "
                    f"{where}{hint}.")

        run_dir.mkdir(parents=True, exist_ok=True)
        bp_path = None
        bp_meta = norm.get("blueprint")
        if isinstance(bp_meta, dict) and bp_meta.get("name"):
            bp_path = run_dir / "blueprint.json"
            bp_path.write_text(json.dumps(bp_meta, indent=2))
        cmd = build_run_argv(python_exe=sys.executable, train_script=SCRIPTS_DIR / "train.py",
                             settings=norm, run_name=run_name, resume=resume)
        if bp_path is not None:
            cmd += ["--blueprint", str(bp_path)]

        log_path = run_dir / "train.log"
        logf = open(log_path, "w")
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT,
                                start_new_session=True, cwd=str(PROJECT_ROOT))
        self._active_proc = proc
        self.state["active_run"] = run_name
        self.state["active_pid"] = proc.pid
        self.state["active_started_at"] = time.time()
        self.state["last_settings"] = settings
        self.save_state()
        return True, f"started {run_name} (pid {proc.pid}, preset {preset}, device {device_label})"

    def _preproc_signal(self, pid, sig) -> bool:
        try:
            pgid = os.getpgid(pid)
        except OSError:
            pgid = None
        try:
            if pgid == pid:
                os.killpg(pgid, sig)
            else:
                os.kill(pid, sig)
        except OSError:
            return False
        return True

    def stop_preprocess(self) -> tuple[bool, str]:
        if not self.preproc_alive():
            self.preproc_state = {}
            (RUNS_DIR / "preprocess" / "state.json").unlink(missing_ok=True)
            return False, "preprocessing is not running"
        st = self.preproc_state or {}
        pid = st["pid"]
        if not self._preproc_signal(pid, signal.SIGTERM):
            return False, f"failed to signal pid {pid}"
        deadline = time.monotonic() + PREPROC_STOP_GRACE_S
        while self.preproc_alive() and time.monotonic() < deadline:
            time.sleep(PREPROC_STOP_POLL_S)
        forced = False
        if self.preproc_alive():
            if not self._preproc_signal(pid, signal.SIGKILL):
                return False, f"failed to force-stop pid {pid}"
            forced = True
            deadline = time.monotonic() + PREPROC_STOP_FORCE_S
            while self.preproc_alive() and time.monotonic() < deadline:
                time.sleep(PREPROC_STOP_POLL_S)
        if self.preproc_alive():
            return False, f"pid {pid} did not stop"
        stopped = dict(st)
        try:
            started = float(st.get("started") or 0)
        except (TypeError, ValueError):
            started = 0.0
        stopped.pop("pid", None)
        stopped["stopped"] = "forced" if forced else "signal"
        stopped["stopped_at"] = time.time()
        stopped["duration_s"] = max(0.0, time.time() - started)
        self.preproc_state = stopped
        self._preproc_proc = None
        d = RUNS_DIR / "preprocess"
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "state.json.tmp"
        tmp.write_text(json.dumps(stopped, indent=2))
        os.replace(tmp, d / "state.json")
        return True, ("preprocessing force-stopped" if forced
                      else "preprocessing stopped")

    def _preset_from_req(self, req: dict) -> tuple[bool, str, dict | None]:
        from presets import (ARCH_BOOLS, ARCH_ENUMS, ARCH_FLOATS, ARCH_KEYS,
                             ARCH_STRINGS, ARCH_ZERO_OK, PRESETS)
        base = str(req.get("base") or "").strip()
        if base not in PRESETS:
            return False, f"unknown base preset {base!r}", None
        vals = req.get("settings") or {}
        preset = dict(PRESETS[base])
        try:
            for k in (*ARCH_KEYS, *ARCH_ZERO_OK):
                v = vals.get(k)
                if v not in (None, ""):
                    preset[k] = int(v)
            for k in ARCH_FLOATS:
                v = vals.get(k)
                if v not in (None, ""):
                    preset[k] = float(v)
            for k in ARCH_BOOLS:
                v = vals.get(k)
                if v not in (None, ""):
                    preset[k] = bool(int(v))
            for k in (*ARCH_ENUMS, *ARCH_STRINGS):
                v = vals.get(k)
                if v not in (None, ""):
                    preset[k] = str(v)
        except (ValueError, TypeError) as e:
            return False, str(e), None
        return True, "", preset

    def _cache_preset_summary(self, name: str) -> None:
        from presets import summarize_preset
        try:  # make it selectable immediately (with a fresh summary)
            self.summaries[name] = summarize_preset(name)
        except Exception as e:  # noqa: BLE001 - preset is saved either way
            self.summaries[name] = {"error": str(e)}

    def save_preset(self, req: dict) -> tuple[bool, str]:
        """Dashboard 'Save as new preset': snapshot the current form values
        over a base preset and persist to presets/user/<name>.json."""
        from presets import save_user_preset
        name = str(req.get("name") or "").strip()
        ok, error, preset = self._preset_from_req(req)
        if not ok or preset is None:
            return False, error
        try:
            save_user_preset(name, preset)
        except (ValueError, OSError) as e:
            return False, str(e)
        self._cache_preset_summary(name)
        return True, f"preset '{name}' saved to presets/user/{name}.json"

    def update_preset(self, req: dict) -> tuple[bool, str]:
        """Dashboard 'Save preset': overwrite the selected user preset."""
        from presets import update_user_preset
        name = str(req.get("name") or "").strip()
        if not name:
            return False, "missing preset name"
        update_req = dict(req)
        update_req["base"] = name
        ok, error, preset = self._preset_from_req(update_req)
        if not ok or preset is None:
            return False, error
        try:
            update_user_preset(name, preset)
        except (ValueError, OSError) as e:
            return False, str(e)
        self._cache_preset_summary(name)
        return True, f"preset '{name}' updated in presets/user/{name}.json"

    def delete_preset(self, req: dict) -> tuple[bool, str]:
        """Dashboard 'Delete preset': remove a user preset from disk and memory."""
        from presets import delete_user_preset
        name = str(req.get("name") or "").strip()
        try:
            delete_user_preset(name)
        except ValueError as e:
            return False, str(e)
        self.summaries.pop(name, None)
        return True, f"preset '{name}' deleted from presets/user/{name}.json"

    def control(self, action: str) -> tuple[bool, str]:
        if action not in ("pause", "resume", "stop", "save"):
            return False, "bad action"
        run = self.state.get("active_run")
        if not run:
            return False, "no active run"
        run_dir = RUNS_DIR / run
        if not run_dir.exists():
            self.state["active_run"] = None
            return False, f"active run {run!r} no longer exists; cleared stale state"
        st = self.status_for(run)
        status = run_protocol.classify_status(st, pid_alive=self._pid_alive)
        if status not in ("initializing", "running", "paused"):
            return False, f"run is {status}"
        if action in ("pause", "resume") and status == "initializing":
            return False, "run is still initializing"
        if action == "pause" and status == "paused":
            return False, "run is already paused"
        if action == "resume" and status != "paused":
            return False, "run is not paused"
        run_protocol.write_control(run_dir, action)
        return True, f"{action} sent to {run}"


PAGE = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Mythmaker</title>
<script src="/vendor/chart.umd.min.js"></script>
<script src="/vendor/chartjs-plugin-zoom.min.js"></script>
<style>
  :root { --bg:#0f1117; --panel:#181b23; --fg:#e6e6e6; --dim:#8b93a7;
          --accent:#4f8cff; --ok:#3ecf8e; --warn:#ffb84f; --line:#262b36; }
  * { box-sizing: border-box; }
  body { background: var(--bg); color: var(--fg); font: 14px/1.5 system-ui, sans-serif;
         margin: 0; padding: 16px; }
  h1 { font-size: 19px; margin: 0 0 4px; }
  .sub { color: var(--dim); font-size: 12px; margin-bottom: 14px; }
  .layout { display: grid; grid-template-columns: 290px minmax(0,1fr) 300px;
            gap: 14px; max-width: 1650px; margin: 0 auto; align-items: start; }
  .col { display: flex; flex-direction: column; gap: 14px; min-width: 0; }
  @media (max-width: 1150px) { .layout { grid-template-columns: 1fr; } }
  .panel { background: var(--panel); border: 1px solid var(--line);
           border-radius: 10px; padding: 14px; }
  .panel h2 { font-size: 12px; color: var(--dim); text-transform: uppercase;
              letter-spacing: .06em; margin: 0 0 8px; }
  .chart-box { position: relative; height: 210px; }
  .chart-box.tall { height: 280px; }
  .chart-box canvas { display: block; width: 100%; height: 100%; }
  .chart-grid, .diag-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
                            gap: 16px; }
  .chart-grid .panel, .diag-grid .panel { min-width: 0; }
  .chart-grid .panel h2, .diag-grid .panel h2 { margin-bottom: 6px; }
  .kpi-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(92px, 1fr));
               gap: 8px; margin-bottom: 14px; }
  .kpi { background: #0f131b; border: 1px solid var(--line); border-radius: 8px;
         padding: 7px 9px; }
  .kpi .v { font-size: 15px; font-weight: 600; font-variant-numeric: tabular-nums; }
  .kpi .k { color: var(--dim); font-size: 10px; text-transform: uppercase; }
  .diag-tools { display: flex; gap: 8px; align-items: center; margin-bottom: 6px; }
  .diag-tools input { flex: 1; }
  .tip { position: relative; cursor: help; display: inline-flex;
         align-items: center; gap: 4px; outline: none; }
  .tip .mark { color: var(--accent); font-weight: 700; font-size: 11px;
               border: 1px solid var(--accent); border-radius: 50%;
               width: 14px; height: 14px; line-height: 13px; text-align: center;
               display: inline-block; flex: none; }
  .tip::after { content: attr(data-tip); position: absolute; right: 0;
                top: calc(100% + 6px); width: 280px; z-index: 30;
                background: #10131a; color: var(--fg); border: 1px solid var(--accent);
                border-radius: 8px; padding: 9px 11px; font-size: 12px;
                font-weight: 400; line-height: 1.45; text-align: left;
                white-space: normal; opacity: 0; visibility: hidden;
                pointer-events: none; transition: opacity .12s;
                box-shadow: 0 6px 18px rgba(0,0,0,.5); }
  .tip:hover::after, .tip:focus::after { opacity: 1; visibility: visible; }
  .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(110px, 1fr));
           gap: 10px; }
  .stat .v { font-size: 19px; font-weight: 600; }
  .stat .k { color: var(--dim); font-size: 11px; }
  .bar { background: var(--line); border-radius: 6px; height: 14px; overflow: hidden;
         margin-top: 10px; }
   .bar > div { background: var(--accent); height: 100%; width: 0; transition: width .5s; }
   .bar.indet > div { width: 35% !important; background: linear-gradient(90deg,
       transparent, var(--accent), transparent); animation: pp-slide 1.2s linear infinite; }
   @keyframes pp-slide { from { transform: translateX(-100%); }
                         to { transform: translateX(300%); } }

  table { width: 100%; border-collapse: collapse; font-size: 12px;
          font-variant-numeric: tabular-nums; }
  th, td { text-align: right; padding: 3px 6px; border-bottom: 1px solid var(--line); }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--dim); font-weight: 500; }
  .cfg { color: var(--dim); font-size: 12px; white-space: pre-wrap; }
  .badge { display: inline-block; padding: 2px 10px; border-radius: 10px;
           font-size: 11px; font-weight: 600; vertical-align: middle; }
  .b-running { background: #1c3a2a; color: var(--ok); }
  .b-paused  { background: #3a2f14; color: var(--warn); }
  .b-initializing { background: #14283a; color: var(--accent); }
  .b-stopped, .b-unknown, .b-dead { background: #3a1418; color: #ff7b81; }
  .b-finished { background: #14283a; color: var(--accent); }
  button { background: var(--accent); border: 0; color: #fff; padding: 8px 12px;
           border-radius: 6px; cursor: pointer; margin: 3px 6px 3px 0;
           font-size: 13px; }
  button:hover:not(:disabled) { filter: brightness(1.15); }
  button:disabled { opacity: .35; cursor: default; }
  button:focus-visible, select:focus-visible, input:focus-visible,
  .bp-node:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  button.danger { background: #e5484d; }
  button.start { background: var(--ok); color: #08281c; font-weight: 600;
                 width: 100%; margin: 2px 0 6px; }
  .ctlmsg { color: var(--dim); font-size: 12px; min-height: 18px; }
  .sr-only { position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
             overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0; }
  .form label { display: block; color: var(--dim); font-size: 11px; margin: 8px 0 2px; }
  .form input, .form select { width: 100%; max-width: 100%; box-sizing: border-box;
      background: #10131a; color: var(--fg); border: 1px solid var(--line);
      border-radius: 6px; padding: 6px 8px; font-size: 13px; }
  .form .row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .form .chk { display: flex; align-items: center; gap: 6px; margin-top: 10px;
               color: var(--fg); font-size: 13px; }
  .form .chk input { width: auto; }
  .form details.arch-section { border: 1px solid var(--line); border-radius: 8px;
       margin: 8px 0; background: #0e1117; overflow: hidden; }
  .form details.arch-section > summary { cursor: pointer; padding: 8px 10px;
       font-size: 12px; color: var(--fg); font-weight: 600; list-style: none;
       display: flex; align-items: center; gap: 8px; }
  .form details.arch-section > summary::-webkit-details-marker { display: none; }
  .form details.arch-section > summary::before { content: "\25B8"; color: var(--accent); }
  .form details.arch-section[open] > summary::before { content: "\25BE"; }
  .form .arch-body { padding: 0 10px 8px; }
  .form .arch-note { color: var(--dim); font-size: 11px; margin: 4px 0 8px;
       line-height: 1.45; }
  .form .arch-tag { color: var(--dim); border: 1px solid var(--line);
       border-radius: 999px; padding: 1px 7px; font-size: 10px; font-weight: 500; }
  .form .arch-tag.req { color: var(--accent); border-color: var(--accent); }
  .form .arch-tag.lab { color: #c792ea; border-color: #6b4b8a; }
  .form .arch-compat { border: 1px solid var(--line); border-left: 3px solid var(--dim);
       border-radius: 6px; padding: 8px 10px; white-space: pre-line;
       line-height: 1.45; }
  .form .arch-compat.warn { border-left-color: #e5a23c; color: #ffd59a; }
  .form .arch-compat.ok { border-left-color: var(--ok); color: var(--fg); }
  .form details.arch-section:hover,
  .form details.arch-section:focus-within { overflow: visible; position: relative; z-index: 5; }
  .form .arch-row[hidden], .form details.arch-section[hidden] { display: none !important; }
  .tabs { display: flex; gap: 6px; max-width: 1650px; margin: 0 auto 10px; }
  .tabbtn { background: var(--panel); color: var(--dim); border: 1px solid var(--line);
            border-radius: 8px; padding: 7px 20px; cursor: pointer; font-size: 13px;
            margin: 0; }
  .tabbtn.active { color: var(--fg); background: #10131a; border-color: var(--accent); }
  .subtabs { display: flex; gap: 6px; max-width: 1650px; margin: 0 auto 10px; }
  .subtabbtn { background: var(--panel); color: var(--dim); border: 1px solid var(--line);
               border-radius: 8px; padding: 6px 14px; cursor: pointer; font-size: 12px;
               margin: 0; }
  .subtabbtn.active { color: var(--fg); background: #10131a; border-color: var(--accent); }
  .bp-v2-toggle { display:flex; gap:8px; align-items:center; margin:0 auto 10px; max-width:1650px; color:var(--dim); font-size:12px; }
  .bp-v2-shell { display:grid; grid-template-columns: 220px minmax(0,1fr) 300px; gap:10px; align-items:stretch; }
  .bp-v2-shell.hide-palette { grid-template-columns: 0 minmax(0,1fr) 300px; }
  .bp-v2-shell.hide-inspector { grid-template-columns: 220px minmax(0,1fr) 0; }
  .bp-v2-shell.hide-palette.hide-inspector { grid-template-columns: 0 minmax(0,1fr) 0; }
  .bp-v2-panel { border:1px solid var(--line); border-radius:8px; background:#10131a; min-width:0; overflow:hidden; }
  .bp-v2-panel[hidden] { display:none !important; }
  .bp-v2-panel h3 { margin:0; padding:8px 10px; font-size:12px; color:var(--dim); border-bottom:1px solid var(--line); display:flex; justify-content:space-between; gap:8px; align-items:center; }
  .bp-v2-panel .body { padding:8px; }
  .bp-v2-palette-list { max-height:320px; overflow:auto; display:flex; flex-direction:column; gap:6px; }
  .bp-v2-group { border:1px solid #263043; border-radius:6px; }
  .bp-v2-group summary { cursor:pointer; padding:6px 8px; color:var(--fg); font-size:12px; }
  .bp-v2-group .items { padding:6px; display:flex; flex-direction:column; gap:4px; }
  .bp-v2-item { text-align:left; width:100%; margin:0; font-size:11px; padding:5px 6px; }
  .bp-v2-canvas-wrap { position:relative; min-width:0; }
  .bp-v2-toolbar { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:6px; align-items:center; }
  .bp-v2-toolbar button { margin:0; padding:4px 8px; font-size:11px; }
  .bp-v2-status { margin-top:6px; font-size:11px; color:var(--dim); display:flex; gap:10px; flex-wrap:wrap; }
  .bp-v2-canvas-viewport { position:relative;height:420px;border:1px solid #334;overflow:hidden;background:#10131a; }
  .bp-v2-world { position:absolute; left:0; top:0; transform-origin:0 0; }
  .bp-v2-node.selected { outline:2px solid #ffcc66; }
  .bp-v2-node .ports { font-size:10px; color:var(--dim); margin-top:4px; }
  .bp-v2-node-cfg { display:grid; gap:2px; margin-top:4px; font-size:10px; }
  .bp-v2-kv { display:flex; gap:4px; align-items:baseline; min-width:0; }
  .bp-v2-kv .k { flex:0 0 auto; max-width:70px; color:var(--dim); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .bp-v2-kv .v { min-width:0; color:var(--fg); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .bp-v2-port-row { display:flex; justify-content:space-between; gap:10px; margin-top:8px; align-items:flex-end; }
  .bp-v2-port-col { display:flex; flex-direction:column; gap:3px; min-width:0; }
  .bp-v2-port-col.out { align-items:flex-end; text-align:right; }
  .bp-v2-port { cursor:pointer; padding:1px 2px; border-radius:3px; display:inline-flex; align-items:center; gap:4px; max-width:100%; }
  .bp-v2-port:hover { background:#22324a; color:var(--fg); }
  .bp-v2-port-dot { width:8px; height:8px; border-radius:999px; border:1px solid #8fb3d9; background:#10131a; flex:0 0 auto; }
  .bp-v2-port-out .bp-v2-port-dot { border-color:#8fd3a8; }
  .bp-v2-port.candidate .bp-v2-port-dot { background:#57a; }
  .bp-v2-port.incompatible { opacity:0.35; }
  .bp-v2-inspector label { display:block; font-size:11px; color:var(--dim); margin-top:6px; }
  .bp-v2-inspector input, .bp-v2-inspector select, .bp-v2-inspector textarea { width:100%; }
  .bp-v2-field-meta { display:block; font-size:10px; color:var(--dim); margin-top:2px; }
  .bp-v2-readonly { background:#0c0e13; border:1px solid var(--line); border-radius:6px; padding:6px; font-size:11px; white-space:pre-wrap; }
  .bp-v2-errors { margin-top:6px; max-height:180px; overflow:auto; }
  .bp-v2-error { display:block; width:100%; text-align:left; margin:0 0 4px 0; font-size:11px; }
  .bp-v2-badge { display:inline-block; padding:1px 5px; border-radius:8px; font-size:10px; border:1px solid var(--line); }
  .bp-v2-badge.err { color:var(--bad); border-color:#5a2a2d; }
  .bp-v2-badge.ok { color:var(--ok); border-color:#1e4a2d; }
  .bp-v2-help-wrap { position:relative; }
  .bp-tip { display:none; position:absolute; left:0; top:100%; z-index:20; width:240px; max-width:70vw; margin-top:4px; padding:6px 8px; border:1px solid var(--line); border-radius:6px; background:#111827; color:var(--fg); font-size:11px; line-height:1.35; box-shadow:0 4px 14px rgba(0,0,0,.35); white-space:normal; }
  .bp-v2-help-wrap:hover .bp-tip, .bp-v2-help-wrap:focus .bp-tip, .bp-v2-help-wrap:focus-visible .bp-tip,
  .bp-v2-help-icon:hover .bp-tip, .bp-v2-help-icon:focus .bp-tip, .bp-v2-help-icon:focus-visible .bp-tip { display:block; }
  .bp-v2-item, .bp-v2-port { position:relative; }
  .bp-v2-item .bp-tip { left:100%; top:0; margin-top:0; margin-left:6px; }
  .bp-tip.bp-v2-tip-open { display:block !important; position:fixed; z-index:1000; margin:0; pointer-events:none; }
  .bp-v2-help-icon { display:inline-flex; align-items:center; justify-content:center; width:16px; height:16px; margin-left:6px; border:1px solid var(--line); border-radius:999px; color:var(--dim); font-size:10px; cursor:help; background:#0e1117; padding:0; }
  .bp-v2-field-help { margin:2px 0 0; font-size:10px; color:var(--dim); line-height:1.35; }
  .bp-v2-learn-more { margin-top:10px; border:1px solid #263043; border-radius:6px; padding:6px 8px; background:#0e1117; }
  .bp-v2-learn-more summary { cursor:pointer; color:var(--fg); font-size:12px; }
  .bp-v2-learn-more .body { padding:6px 0 0; font-size:11px; color:var(--dim); line-height:1.45; }
  .bp-v2-learn-more .body p { margin:4px 0; }
  @media (max-width: 1100px) { .bp-v2-shell { grid-template-columns: 1fr; } .bp-v2-canvas-viewport { height:340px; } }

  .layout-pp { display: grid; grid-template-columns: 360px minmax(0,1fr);
               gap: 14px; max-width: 1650px; margin: 0 auto; align-items: start; }
  @media (max-width: 900px) { .layout-pp { grid-template-columns: 1fr; } }
  pre.log { background: #0c0e13; border: 1px solid var(--line); border-radius: 8px;
            padding: 10px; font-size: 11px; line-height: 1.45; max-height: 420px;
            overflow: auto; white-space: pre-wrap; word-break: break-word;
            color: var(--dim); margin: 8px 0 0; }
  .pp-chips { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 4px; min-width: 0; }
  .pp-chip { background: #10131a; border: 1px solid var(--line); color: var(--dim);
              border-radius: 10px; padding: 2px 9px; font-size: 11px;
              max-width: 100%; overflow-wrap: anywhere; }
  .pp-fs { background: #0c0e13; border: 1px solid var(--line); border-radius: 8px;
           padding: 6px; max-height: 220px; overflow: auto; }
  .pp-fs-entry { padding: 3px 6px; border-radius: 5px; cursor: pointer;
                  font-size: 12px; white-space: nowrap; overflow: hidden;
                  text-overflow: ellipsis; }
  .pp-fs-entry:hover { background: #1f2635; }
  .pp-fs-entry:active { cursor: grabbing; }

  .pp-fs-entry.selected { background: #1b2942; outline: 1px solid var(--accent); }
  .pp-fs-entry.dir { color: var(--accent); }
  .pp-drop { min-height: 34px; border: 1px dashed var(--line); border-radius: 8px;
             padding: 7px 9px; margin: 6px 0 8px; color: var(--dim);
             display: flex; align-items: center; font-size: 12px; }
  .pp-drop.over { border-color: var(--accent); background: #141b28; }
  .pp-chip.sel { color: var(--fg); cursor: pointer; }
  .layout-pp.pp-no-inputs .pp-selection-panel { display: none; }
  .pp-dataset-table { max-height: 320px; overflow: auto;
                       overscroll-behavior: contain; }
  .pp-dataset-table thead th { position: sticky; top: 0; z-index: 1;
                               background: var(--panel);
                               box-shadow: 0 1px 0 var(--line); }
  .pp-dataset-table::-webkit-scrollbar { width: 9px; }
  .pp-dataset-table::-webkit-scrollbar-track { background: var(--panel); }
  .pp-dataset-table::-webkit-scrollbar-thumb { background: #2b3241;
                                                border: 2px solid var(--panel);
                                                border-radius: 6px; }
  .pp-selection-list { background: #0c0e13; border: 1px solid var(--line);
                       border-radius: 8px; min-height: 96px; max-height: 260px;
                       overflow-y: auto; overflow-x: hidden; overscroll-behavior: contain; }
  .pp-selection-item { display: grid; grid-template-columns: auto minmax(0,1fr) auto;
                       gap: 10px; align-items: center; padding: 7px 10px;
                       border-bottom: 1px solid var(--line); font-size: 12px; }
  .pp-selection-item:last-child { border-bottom: 0; }
  .pp-selection-item:hover { background: #141924; }
  .pp-selection-kind { color: var(--dim); border: 1px solid var(--line);
                       border-radius: 999px; padding: 1px 7px; font-size: 10px;
                       text-transform: uppercase; letter-spacing: .04em; }
  .pp-selection-kind.dir { color: var(--accent); border-color: var(--accent); }
  .pp-selection-path { min-width: 0; overflow: hidden; text-overflow: ellipsis;
                       white-space: nowrap; font-family: ui-monospace, SFMono-Regular,
                       Menlo, Consolas, monospace; }
  .pp-selection-remove { background: transparent; border: 1px solid var(--line);
                         color: var(--dim); padding: 2px 8px; margin: 0; font-size: 11px; }
  .pp-selection-remove:hover { color: #ff7b81; border-color: #e5484d; }
  .pp-selection-empty { padding: 14px; color: var(--dim); font-size: 12px; }
  .pp-selection-list::-webkit-scrollbar { width: 9px; }
  .pp-selection-list::-webkit-scrollbar-track { background: #0c0e13; }
  .pp-selection-list::-webkit-scrollbar-thumb { background: #2b3241;
                                                border: 2px solid #0c0e13;
                                                border-radius: 6px; }


</style>
</head>
<body>
<h1>Mythmaker <span id="badge" class="badge b-unknown">?</span></h1>
<div class="sub" id="subtitle">connecting...</div>

<div class="tabs">
  <button class="tabbtn" id="tabbtn_create">Create</button>
  <button class="tabbtn active" id="tabbtn_training">Training</button>
  <button class="tabbtn" id="tabbtn_preproc">Pre-Process</button>
</div>

<div id="view_training">
<div class="layout">
  <!-- LEFT: controls + model info -->
  <div class="col">
    <div class="panel"><h2>Controls</h2>
      <button id="b_start" class="start">Start training</button>
      <button id="b_pause">Pause</button>
      <button id="b_save">Save</button>
      <button id="b_stop" class="danger">Stop</button>
      <button id="b_quit" class="danger">Quit server</button>
      <div class="ctlmsg" id="ctl_msg"></div>
      <div class="cfg">Pause / Save / Stop act on the active run at the next
step boundary. Stop finishes the current step and saves a checkpoint.
Quit server shuts down the dashboard; training runs are detached and keep
running (stop them with the Stop button first).</div>
    </div>
    <div class="panel"><h2>Model</h2><div class="cfg" id="model_info">...</div></div>
    <div class="panel"><h2>Progress</h2>
      <div class="stats">
        <div class="stat"><div class="v" id="s_step">-</div><div class="k">step</div></div>
        <div class="stat"><div class="v" id="s_tokens">-</div><div class="k">tokens seen</div></div>
        <div class="stat"><div class="v" id="s_eta">-</div><div class="k">ETA</div></div>
        <div class="stat"><div class="v" id="s_elap">-</div><div class="k">elapsed</div></div>
        <div class="stat"><div class="v" id="s_lr">-</div><div class="k">lr</div></div>
        <div class="stat"><div class="v" id="s_rss">-</div><div class="k">peak rss</div></div>
      </div>
      <div class="bar"><div id="bar"></div></div>
      <div class="cfg" id="last_sample" style="margin-top:6px"></div>
    </div>
  </div>

  <div class="col">
    <div class="panel">
      <h2>At a glance</h2>
      <div class="kpi-strip">
        <div class="kpi"><div class="v" id="k_ce">-</div><div class="k">train CE</div></div>
        <div class="kpi"><div class="v" id="k_val">-</div><div class="k">val CE</div></div>
        <div class="kpi"><div class="v" id="k_gap">-</div><div class="k">train-val gap</div></div>
        <div class="kpi"><div class="v" id="k_lr">-</div><div class="k">lr</div></div>
        <div class="kpi"><div class="v" id="k_aux">-</div><div class="k">aux</div></div>
        <div class="kpi"><div class="v" id="k_z">-</div><div class="k">z loss</div></div>
        <div class="kpi"><div class="v" id="k_sw">-</div><div class="k">switch rate</div></div>
        <div class="kpi"><div class="v" id="k_ent">-</div><div class="k">router entropy</div></div>
        <div class="kpi"><div class="v" id="k_cv">-</div><div class="k">load CV</div></div>
        <div class="kpi"><div class="v" id="k_tok">-</div><div class="k">tok/s</div></div>
        <div class="kpi"><div class="v" id="k_tflops">-</div><div class="k">active TFLOP/s</div></div>
        <div class="kpi"><div class="v" id="k_ratio">-</div><div class="k">vs forced-even</div></div>
        <div class="kpi"><div class="v" id="k_rss">-</div><div class="k">peak RSS</div></div>
      </div>
    </div>
    <div class="chart-grid">
      <div class="panel"><h2>Loss and generalization gap</h2>
        <div class="chart-box"><canvas id="c_loss"></canvas></div></div>
      <div class="panel"><h2>Learning rate schedule</h2>
        <div class="chart-box"><canvas id="c_lr"></canvas></div></div>
      <div class="panel"><h2>Auxiliary losses</h2>
        <div class="chart-box"><canvas id="c_aux"></canvas></div></div>
      <div class="panel"><h2>Router stability</h2>
        <div class="chart-box"><canvas id="c_router"></canvas></div></div>
      <div class="panel"><h2>Router entropy / load CV</h2>
        <div class="chart-box"><canvas id="c_entropy"></canvas></div></div>
      <div class="panel"><h2>Gradient norm</h2>
        <div class="chart-box"><canvas id="c_grad"></canvas></div></div>
      <div class="panel"><h2>Throughput</h2>
        <div class="chart-box"><canvas id="c_tp"></canvas></div></div>
      <div class="panel"><h2>Peak RSS (GiB)</h2>
        <div class="chart-box"><canvas id="c_rss"></canvas></div></div>
      <div class="panel"><h2>Routing locality (val)</h2>
        <div class="chart-box"><canvas id="c_loc"></canvas></div></div>
    </div>
    <div class="panel">
      <h2>MoE diagnostics</h2>
      <div class="diag-tools">
        <button id="b_diag_prev">Prev</button>
        <input id="i_frame" type="range" min="0" max="0" value="0">
        <button id="b_diag_next">Next</button>
        <button id="b_iso_mode">2D</button>
        <button id="b_iso_rot">Rotate</button>
        <button id="b_iso_play">Play</button>
        <button id="b_replay">Replay</button>
        <button id="b_land_load">Load landscape</button>
        <span class="cfg" id="diag_label">no telemetry yet</span>
      </div>
      <div class="diag-grid">
        <div class="panel"><h2>Expert load (current frame)</h2>
          <div class="chart-box tall"><canvas id="c_experts"></canvas></div></div>
        <div class="panel"><h2>Layer × expert load</h2>
          <div class="chart-box tall"><canvas id="c_heat"></canvas></div></div>
        <div class="panel"><h2>Isometric layer × expert field</h2>
          <div class="chart-box tall"><canvas id="c_iso"></canvas></div></div>
        <div class="panel"><h2>Gradient spread (current frame)</h2>
          <div class="chart-box tall"><canvas id="c_gradbox"></canvas></div></div>
        <div class="panel"><h2>Loss landscape (offline sweep)</h2>
          <div class="chart-box tall"><canvas id="c_land"></canvas></div></div>
        <div class="panel"><h2>Attention sample (first head)</h2>
          <div class="chart-box tall"><canvas id="c_attn"></canvas></div></div>
      </div>
    </div>
    <div class="panel"><h2>Recent steps</h2>
      <table id="tbl"><thead><tr><th>step</th><th>ce</th><th>aux</th>
        <th>s/step</th><th>tok/s</th><th>rss GiB</th></tr></thead>
        <tbody></tbody></table>
    </div>
  </div>

  <!-- RIGHT: training settings -->
  <div class="col">
      <div class="panel"><h2>Training settings</h2>
        <div class="form" id="form">
          <label class="tip" tabindex="0" data-tip="Base preset for the next run. This mirrors the preset selector in Create > Quick Tuning; changing either one updates both and reloads that preset's architecture values. Build or save presets in the Create tab.">Model preset <span class="mark">i</span></label>
          <select id="f_train_preset"></select>
          <div class="cfg" id="f_train_preset_info" style="margin-top:2px">Architecture knobs are configured in Create &gt; Quick Tuning or via a blueprint.</div>
          <label class="tip" tabindex="0" data-tip="Token dataset to train on. 'processed (legacy)' is the flat data/processed build your existing runs trained on. Anything you build in the Pre-Process tab with an output name appears here as its own entry (data/datasets/&lt;name&gt;) and is passed to training via --data-dir; the run's config.json records the exact directory. Build a new dataset there first if the list looks empty.">Dataset <span class="mark">i</span></label>

        <select id="f_dataset"></select>
        <div class="cfg" id="f_dataset_info" style="margin-top:2px"></div>
        <label class="tip" tabindex="0" data-tip="Directory name created under runs/ for this run's logs, metrics and dashboard charts. Leave empty for an automatic name of the form <preset>-runN. Must be unique - a name that already has metrics is rejected. Use descriptive names like spec32-lr3e4 to compare runs later.">Run name <span class="mark">i</span></label>
        <input id="f_run_name" placeholder="auto: &lt;preset&gt;-runN">
        <label class="tip" tabindex="0" data-tip="Continue training from a saved checkpoint (models/checkpoints/*.pt; empty = fresh run). The checkpoint's own architecture is used - the architecture fields above are IGNORED. Steps, lr, warmup, batch stay yours to set: the step counter continues from the checkpoint (metrics show 601, 602, ...) and the LR schedule restarts over the new steps (warmup, then cosine to 10% of peak). A finished run resumes from its cosine floor - raise lr for a fresh anneal. Points to a .pt file anywhere, or just a name from the list.">Resume from checkpoint <span class="mark">i</span></label>
        <input id="f_resume" list="ckpts" placeholder="empty = fresh run">
        <datalist id="ckpts"></datalist>
        <label class="tip" tabindex="0" data-tip="Where to run training. auto uses CUDA when a usable CUDA device is present, otherwise CPU. Choosing CUDA explicitly fails fast if this machine has no CUDA build/device. The Dashboard shows the actual resolved device while the run starts.">Execution device <span class="mark">i</span></label>
        <select id="f_device">
          <option value="auto" selected>auto (CUDA if available, else CPU)</option>
          <option value="cpu">cpu</option>
          <option value="cuda">cuda</option>
        </select>
        <div class="cfg" id="f_device_info" style="margin-top:2px"></div>
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="Number of optimizer updates. One step consumes batch_size x block_size tokens, so tokens seen = steps x batch x block: e.g. 2000 steps at batch 4 x block 128 = ~1M tokens. With the current 2.34B-token corpus you would need ~4.6M such steps for one epoch. Each step also gets warmup/cosine LR per the schedule.">Steps <span class="mark">i</span></label><input id="f_steps" type="number" min="1" value="2000"></div>
          <div><label class="tip" tabindex="0" data-tip="Independent sequences sampled per step from the training bins. Larger batches give smoother gradient estimates and better CPU utilization, but raise peak RAM: activation memory grows roughly linearly with batch size. Big presets (spec/spec8) OOM at batch 2+ on this machine; spec32 is comfortable at 4-8.">Batch size <span class="mark">i</span></label><input id="f_batch" type="number" min="1" value="2"></div>
        </div>
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="Context length in tokens: each training sequence is this many tokens and attention sees all previous tokens in it (causal window into the data). Higher = more compute and activation memory per step, but the model learns longer-range dependencies. When resuming with YaRN context extension, set block-size and rope-scale together (e.g. 1024 + 4.0) - see train.py --resume.">Block size <span class="mark">i</span></label><input id="f_block" type="number" min="16" value="128"></div>
          <div><label class="tip" tabindex="0" data-tip="Peak learning rate, reached after warmup, then cosine-decayed to 10% of this value by the final step. 3e-4 is the GPT-style default for this scale. Too high (or a broken optimizer) shows up as loss spikes or divergence - e.g. ce jumping from ~10 to 25+ within a few steps. If that happens, lower lr and/or increase warmup.">Learning rate <span class="mark">i</span></label><input id="f_lr" type="number" step="any" value="0.0003"></div>
        </div>
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="Linear LR ramp from 0 to the peak lr over this many steps before the cosine decay starts. Warmup stabilizes early training when Adam moments are still cold and gradients are noisy. Typical: 200 for short runs, ~2-5% of total steps for long ones. 0 disables warmup (starts at peak lr immediately).">Warmup steps <span class="mark">i</span></label><input id="f_warmup" type="number" min="0" value="200"></div>
          <div><label class="tip" tabindex="0" data-tip="Decoupled (AdamW-style) weight decay applied directly to parameters each step, not routed through the loss. Standard for LM pretraining; 0.1 matches GPT-3-style recipes. Higher values shrink weights harder and can stall learning; 0 disables it (old v1 behavior).">Weight decay <span class="mark">i</span></label><input id="f_wd" type="number" step="any" value="0.1"></div>
        </div>
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="Precision used to store Adam's two moment tensors (m, v). fp32: 16 B/param total, exact. bf16: 12 B/param, fp32-wide exponent, proven stable. int8: 10 B/param, blockwise-quantized moments with a +-3 update-step clamp for stability - lowest RAM, lets bigger presets/batches fit. Pick the lowest precision that fits: e.g. spec (1.32B) only trains at all with int8.">Adam states <span class="mark">i</span></label>
            <select id="f_states"><option value="fp32">fp32 (16 B/param)</option>
              <option value="bf16">bf16 (12 B/param)</option>
              <option value="int8" selected>int8 (10 B/param)</option></select></div>
          <div><label class="tip" tabindex="0" data-tip="Run one validation batch every N steps and log its loss to the charts (green line on the loss chart). 0 disables periodic eval, but a final val eval still happens when training finishes. Costs one extra forward pass per eval - negligible.">Eval every N steps <span class="mark">i</span></label>
            <input id="f_eval" type="number" min="0" value="25"></div>
        </div>
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="Number of validation batches averaged per eval. One batch is a noisy point estimate; averaging 4-8 batches gives a much smoother green line for near-zero cost.">Eval batches <span class="mark">i</span></label><input id="f_evalb" type="number" min="1" value="1"></div>
          <div><label class="tip" tabindex="0" data-tip="Generate a 12-token sample from 'The meaning of life is' every N steps and log it - the latest one shows under the Progress panel, so you can watch the output go from gibberish to words while training. 0 = sample only at the end of the run.">Sample every N steps <span class="mark">i</span></label><input id="f_sample" type="number" min="0" value="0"></div>
        </div>
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="Write a rolling checkpoint to models/checkpoints/&lt;run&gt;.pt every N steps (overwrites in place). This is the safety net: it enables spike auto-rollback and gives you a fresh resume point if the machine dies mid-run. Costs a checkpoint write every N steps - a few seconds of pause for the bigger presets. 0 = only checkpoint on finish/stop.">Checkpoint every N steps <span class="mark">i</span></label><input id="f_saveevery" type="number" min="0" value="0"></div>
          <div><label class="tip" tabindex="0" data-tip="Loss-spike tripwire (frontier-style): when train CE exceeds this multiple of the rolling median of the last 20 steps, training automatically rolls back to the last periodic checkpoint, rewinds the step counter and re-anneals the LR - losing at most save-every steps of progress instead of a whole run. Needs 'Checkpoint every N steps' &gt; 0 to actually roll back; without it a spike is logged once as a warning. 0 disables detection.">Spike rollback <span class="mark">i</span></label><input id="f_spike" type="number" step="any" min="0" value="2"></div>
        </div>
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="Cosine-decay floor as a fraction of the peak lr: the final lr is min-lr-ratio x lr instead of decaying to zero. 0.1 is the standard choice (final lr = 10% of peak). Higher floors keep learning late into the run; lower floors anneal harder for a cleaner final loss.">LR floor <span class="mark">i</span></label><input id="f_minlr" type="number" step="any" min="0" value="0.1"></div>
          <div><label class="tip" tabindex="0" data-tip="YaRN context-extension factor (target context / training context). ONLY used when resuming from a checkpoint, together with a larger Block size - e.g. block 1024 + scale 4.0 adapts a model trained at 256 tokens to 1024-token context. Leave empty for normal runs (scale 1.0 = plain RoPE).">RoPE scale (resume) <span class="mark">i</span></label><input id="f_ropescale" type="number" step="any" min="1" placeholder="empty = 1.0"></div>
        </div>
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="Router z-loss weight (ST-MoE trick): penalizes large router logits to keep routing confident-but-not-spikey, which prevents expert collapse and loss spikes. Empty = preset/config value (1e-3). Set 0 to disable.">Z-loss coef <span class="mark">i</span></label><input id="f_zcoef" type="number" step="any" min="0" placeholder="preset (1e-3)"></div>
          <div><label class="tip" tabindex="0" data-tip="MoE load-balancing loss weight: gently pushes the router to spread tokens evenly across experts so all experts train. Too low = expert collapse (a few experts hog tokens); too high = hurts the actual loss. Empty = preset/config value (1e-2). Set 0 to disable.">Aux loss coef <span class="mark">i</span></label><input id="f_auxcoef" type="number" step="any" min="0" placeholder="preset (1e-2)"></div>
        </div>
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="StickyMoE soft routing-consistency loss: penalizes gate-probability changes between adjacent tokens, so the same expert stays hot for spans of tokens - which is what makes an SSD expert cache actually hit at inference. lambda 0.05 is the paper's sweet spot; 0 disables (and keeps legacy checkpoints compatible).">Sticky lambda <span class="mark">i</span></label><input id="f_sticky" type="number" step="any" min="0" placeholder="preset (0)"></div>
          <div><label class="tip" tabindex="0" data-tip="Windowed-anchor (soft-hard) sticky variant weight alpha: additionally pulls each token's gate distribution toward the window's first-token anchor, weighted linearly by position inside the window. Needs a window size below. Empty = preset value (0 = off).">Anchor alpha <span class="mark">i</span></label><input id="f_anchor" type="number" step="any" min="0" placeholder="preset (0)"></div>
        </div>
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="Window size W for the windowed-anchor sticky variant: every W tokens the anchor resets to the current gate distribution. 0 = off. Paper values: W 4 with alpha 0.05-0.1. Loss shaping only - safe to change on resume.">Sticky window <span class="mark">i</span></label><input id="f_stickywin" type="number" min="0" placeholder="preset (0)"></div>
          <div><label class="tip" tabindex="0" data-tip="Edge0-style prerouter loss weight: per-layer heads predict the NEXT layer's routing from the current hidden state plus last-step routing, giving the runtime a cheap prefetch signal for SSD expert streaming. Needs Prerouter hidden &gt; 0 in the architecture section. Empty = preset value (0 = off).">Prerouter lambda <span class="mark">i</span></label><input id="f_prer" type="number" step="any" min="0" placeholder="preset (0)"></div>
        </div>
        <div class="chk tip" tabindex="0" data-tip="Write the final model + optimizer state to models/checkpoints/<run>.pt when training finishes or is stopped from the dashboard. Checkpoints enable --resume later (more training, or YaRN context extension to 1k-128k tokens). Without this, nothing is saved on completion.">
          <input id="f_save" type="checkbox" checked>
          <span>Save checkpoint on finish <span class="mark">i</span></span></div>
        <details style="margin-top:14px">

          <summary style="cursor:pointer; color:var(--dim); font-size:12px; user-select:none">Advanced</summary>
          <div class="row">
            <div><label class="tip" tabindex="0" data-tip="RNG seed for data sampling, init and dropout. Same seed + same settings = same run (modulo float nondeterminism). Change it to get a different random stream with otherwise identical settings - useful for A/B comparisons.">Seed <span class="mark">i</span></label><input id="f_seed" type="number" value="1337"></div>
            <div><label class="tip" tabindex="0" data-tip="Mixed-precision autocast mode. auto: fp16 + loss-scaling on CUDA, plain fp32 on CPU (this machine). bf16/fp16 force autocast even on CPU - usually slower here, but bf16 matches what a GPU run would compute. off disables autocast entirely (pure fp32).">AMP mode <span class="mark">i</span></label>
              <select id="f_amp"><option value="auto" selected>auto</option>
                <option value="bf16">bf16</option>
                <option value="fp16">fp16</option>
                <option value="off">off (fp32)</option></select></div>
          </div>
          <div class="row">
            <div><label class="tip" tabindex="0" data-tip="Chunked cross-entropy computes the vocab-sized logits in chunks of this many tokens, capping the logits activation memory (vocab 50257 x block x batch is big). Lower = less peak RAM, slightly slower. Empty = 2048.">CE chunk (tokens) <span class="mark">i</span></label><input id="f_cechunk" type="number" min="1" placeholder="2048"></div>
            <div></div>
          </div>
          <div class="chk tip" tabindex="0" data-tip="Recompute transformer-block activations during backward instead of storing them. Roughly one extra forward-block of compute per step, in exchange for much lower activation RAM - this is what lets big presets fit at all. Uncheck only for a modest speedup on a small model with RAM to spare.">
            <input id="f_gradckpt" type="checkbox" checked>
            <span>Gradient checkpointing <span class="mark">i</span></span></div>
        </details>
      </div>
      <div class="ctlmsg" style="margin-top:8px">Settings apply when you press
Start; the last-used values are remembered.</div>
    </div>
  </div>
</div>
</div>

<div id="view_create" style="display:none">
  <div class="subtabs">
    <button class="subtabbtn active" id="subtab_create_quick">Quick Tuning</button>
    <button class="subtabbtn" id="subtab_create_blueprint">Blueprint Editor</button>
  </div>
  <div id="create_quick">
    <div class="layout-pp">
      <div class="col">
        <div class="panel"><h2>Base preset</h2>
          <div class="form">
            <label class="tip" tabindex="0" data-tip="Model architecture to train. spec: 24 layers, 60 experts, 1.32B params - batch 1 only on this 15 GiB machine. spec32: 24 layers, 32 experts, 795M params - the practical trainer (~30 tok/s at batch 4). spec8: 8 layers, 128 experts, 16 heads, top_k 8, 1.31B params - wide-shallow experiment, batch 1 only on this machine (~11 tok/s); batch 2 OOMs. demo: 4 layers, 264M - smoke tests.">Preset <span class="mark">i</span></label>
            <select id="f_preset"></select>
            <button id="b_savepreset" style="margin-top:6px">Save as new preset</button>
            <button id="b_updatepreset" style="margin-top:6px;margin-left:6px" title="Overwrite the selected user preset with the current architecture values" disabled>Save preset</button>
            <button id="b_delpreset" style="margin-top:6px;margin-left:6px" title="Remove this saved preset; runs and checkpoints are kept" disabled>Delete preset</button>
          </div>
        </div>
        <div class="panel"><h2>Build status</h2>
          <div class="cfg" id="create_status">Blueprint compiler not loaded yet.</div>
        </div>
      </div>
      <div class="col">
        <div class="panel"><h2>Model architecture</h2>
          <div class="form">
        <div class="cfg" style="margin-bottom:6px">Overrides for the selected
        preset; values auto-fill when you switch presets. These shape a <b>new</b>
        run - when resuming from a checkpoint the checkpoint's own architecture
        wins. Watch the Start button and Model panel: params and the memory-fit
        guard update live as you edit.</div>
        <div class="cfg arch-compat" id="arch_compat">checking compatibility...</div>
        <details class="arch-section" data-arch-group="profile" open>
          <summary>Architecture profile <span class="arch-tag req">start here</span></summary>
          <div class="arch-body">
            <div class="arch-note">Pick a runtime target, then a family. Auto-fix applies the required companions; manual edits that break a target are reported above.</div>
            <div class="row">
              <div><label class="tip" tabindex="0" data-tip="Compatibility target. Auto-fix applies the settings required by this runtime target; checkpoint leaves every knob manual. This selector is UI-only - it is not sent to training.">Compatibility target <span class="mark">i</span></label>
                <select id="f_compat_target"><option value="checkpoint">checkpoint / research</option>
                  <option value="gguf_qwen2moe">GGUF qwen2moe (SSD)</option>
                  <option value="gguf_qwen2_dense">GGUF qwen2 dense</option>
                  <option value="gguf_gpt2_dense">GGUF GPT-2 dense</option>
                  <option value="gguf_gpt2moe">GGUF GPT-2 MoE (experimental)</option>
                  <option value="hf_dense">HF safetensors dense</option></select></div>
              <div><label class="tip" tabindex="0" data-tip="Architecture profile. moe_attention is the legacy/exportable family. dense_attention uses a real dense FFN and target-selected layout (qwen2 or gpt2). moe_hybrid_mamba uses Mamba-family mixers. experimental bypasses family coupling for mixer research.">Model family <span class="mark">i</span></label>
                <select id="f_model_family"><option value="moe_attention">moe_attention</option>
                  <option value="moe_hybrid_mamba">moe_hybrid_mamba</option>
                  <option value="dense_attention">dense_attention</option>
                  <option value="experimental">experimental</option></select></div>
            </div>
            <div class="row">
              <div><label class="tip" tabindex="0" data-tip="Sequence mixer. attention is the legacy path. mamba replaces attention with an SSM mixer. hybrid alternates or follows a pattern. parallel runs attention and Mamba together. All non-attention mixers are checkpoint-only for now.">Mixer type <span class="mark">i</span></label>
                <select id="f_mixer_type"><option value="attention">attention</option>
                  <option value="mamba">mamba</option>
                  <option value="hybrid">hybrid</option>
                  <option value="parallel">parallel</option></select></div>
              <div><label class="tip" tabindex="0" data-tip="Dense FFN and GGUF layout target for dense_attention. qwen2 uses RMSNorm, RoPE and SwiGLU gate/up/down. gpt2 uses LayerNorm, learned positions and GELU up/down.">Dense target <span class="mark">i</span></label>
                <select id="f_dense_target"><option value="" selected>preset default</option>
                  <option value="qwen2">qwen2</option>
                  <option value="gpt2">gpt2</option></select></div>
            </div>
          </div>
        </details>
        <details class="arch-section" data-arch-group="core" open>
          <summary>Core shape <span class="arch-tag">all profiles</span></summary>
          <div class="arch-body">
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="Residual stream width. Wider layers are more capable per parameter but scale every component's cost (attention, experts, router, embeddings). d_model and heads x head_dim are independent in this design - attention projects to its own width. Changing d_model changes the embedding and every projection.">d_model <span class="mark">i</span></label><input id="f_d_model" type="number" min="1" value="1024"></div>
          <div><label class="tip" tabindex="0" data-tip="Transformer block count. Depth is the main quality-per-parameter lever; each block adds attention + router + experts and multiplies activation memory (checkpointed, so cheap) and step time roughly linearly. spec uses 24, spec8 bets on 8.">Layers <span class="mark">i</span></label><input id="f_layers" type="number" min="1" value="24"></div>
        </div>
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="Attention head count. Heads partition attention into independent subspaces; more heads with the same head_dim = wider attention (n_heads x head_dim). Attention width is independent of d_model here.">Heads <span class="mark">i</span></label><input id="f_heads" type="number" min="1" value="12"></div>
          <div><label class="tip" tabindex="0" data-tip="Width of each attention head. heads x head_dim is the attention width; 64 is the GPT-2/3 standard. Larger head_dim with fewer heads trades head diversity for per-head capacity.">Head dim <span class="mark">i</span></label><input id="f_head_dim" type="number" min="1" value="64"></div>
        </div>
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="Routed experts per block. More experts grow total parameters linearly while active params stay flat - capacity you don't pay for in FLOPs per token, but you DO pay RAM for all their weights. spec8's 128 experts is a wide bet; 32 (spec32) is the practical trainer.">Experts <span class="mark">i</span></label><input id="f_experts" type="number" min="1" value="32"></div>
          <div><label class="tip" tabindex="0" data-tip="Experts each token actually activates (router top-k). Higher top_k = more compute and active params per token but stronger gradient signal to each expert and better load balance. top_k 1-2 is sparse Switch-style; 8 is DeepSeek-v3-like. Must be <= experts.">Top-k <span class="mark">i</span></label><input id="f_topk" type="number" min="1" value="4"></div>
        </div>
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="Hidden width of each expert's SwiGLU MLP. This is the knob that scales expert memory fastest: expert params grow ~ (3 x d_model x d_ff) x n_experts. Halve it to double the affordable expert count, roughly.">Expert d_ff <span class="mark">i</span></label><input id="f_edff" type="number" min="1" value="256"></div>
          <div><label class="tip" tabindex="0" data-tip="Always-on FFNs run on EVERY token and are added to the routed output (DeepSeek/qwen2moe style). Not the same as Big experts: Shared experts are unconditional, not router-selected. Keep small (usually 1); the qwen2moe/SSD GGUF export shape expects 1 shared expert.">Shared experts <span class="mark">i</span></label><input id="f_shexperts" type="number" min="0" value="1"></div>
        </div>
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="SwiGLU hidden width of each Shared expert. Because Shared experts run on every token, this width directly adds to per-token compute and active memory. Big d_ff is different: it applies only when a Big expert is router-selected.">Shared d_ff <span class="mark">i</span></label><input id="f_shdff" type="number" min="1" value="853"></div>
          <div><label class="tip" tabindex="0" data-tip="Dropout probability applied inside the model during training (0 = off, the pretraining default). Regularizes small-data runs; also useful on resumes to keep a trained model from overfitting further. Applies even when resuming, unlike the other architecture fields.">Dropout <span class="mark">i</span></label><input id="f_dropout" type="number" step="any" min="0" max="1" placeholder="preset (0)"></div>
        </div>
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="Experimental routed experts, NOT Shared experts. Big experts occupy router pool indices [0, n_big) and have Big d_ff; remaining n_experts are the little routed pool (SSD-streamable in deployment). They run only when router-selected, unlike Shared experts which run on every token. GGUF/qwen2moe export does NOT support mixed expert sizes - keep 0 for SSD-native/exportable runs.">Big experts <span class="mark">i</span></label><input id="f_bigexperts" type="number" min="0" value="0"></div>
          <div><label class="tip" tabindex="0" data-tip="SwiGLU hidden width for router-selected Big experts. Required when Big experts &gt; 0. Unlike Shared d_ff, this cost applies only when a Big expert is selected, but these weights are intended as resident and mixed sizes are not GGUF/qwen2moe exportable.">Big d_ff <span class="mark">i</span></label><input id="f_bigdff" type="number" min="1" placeholder="e.g. 512"></div>
        </div>
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="Edge0-style prerouter heads (one per block except the last): predict the next layer's top-k from the current hidden state + routing one-hots. This is the prefetch signal the streaming engine uses to load experts before the router commits. 0 = no heads (prerouter loss off). Suggested: 128-256.">Prerouter hidden <span class="mark">i</span></label><input id="f_prerhidden" type="number" min="0" value="0"></div>
          <div><label class="tip" tabindex="0" data-tip="Model vocabulary size. Empty = the dataset's meta.json value. Type a size to auto-select a matching dataset; launch is blocked on mismatch. vocab <= 65535 uses uint16 bins, above that uses uint32.">Vocab size <span class="mark">i</span></label><input id="f_vocab" type="number" min="1" placeholder="from dataset meta"></div>
        </div>
          </div>
        </details>
        <details class="arch-section" data-arch-group="mixer">
          <summary>Mixer lab <span class="arch-tag lab">checkpoint-only</span></summary>
          <div class="arch-body">
            <div class="arch-note">Mamba/hybrid/parallel mixers train and checkpoint, but have no GGUF/HF adapter yet.</div>
        <div class="row arch-row" data-arch-context="hybrid">
          <div><label class="tip" tabindex="0" data-tip="Hybrid layer pattern: A = attention, M = mamba. Examples: AMAM, A M A M, A,M,A,M,A. Empty = alternating A/M. Only valid with mixer type hybrid.">Mixer pattern <span class="mark">i</span></label><input id="f_mixer_pattern" placeholder="empty = alternating A/M"></div>
          <div><label class="tip" tabindex="0" data-tip="Normalization before the Mamba SSM branch. RMSNorm is the default; layernorm keeps the legacy mean-centering; none skips input normalization.">Mamba norm <span class="mark">i</span></label>
            <select id="f_mamba_norm"><option value="rmsnorm">rmsnorm</option>
              <option value="layernorm">layernorm</option>
              <option value="none">none</option></select></div>
        </div>
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="Mamba SSM recurrent state width per channel. Larger values store more history but scale SSM state and compute linearly.">Mamba state <span class="mark">i</span></label><input id="f_mamba_state" type="number" min="1" value="16"></div>
          <div><label class="tip" tabindex="0" data-tip="Depthwise convolution width in the Mamba mixer. 0 is invalid; 4 is the usual starting point.">Mamba conv <span class="mark">i</span></label><input id="f_mamba_conv" type="number" min="1" value="4"></div>
        </div>
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="Mamba inner-width multiplier over d_model. 2 is the usual starting point.">Mamba expand <span class="mark">i</span></label><input id="f_mamba_expand" type="number" min="1" value="2"></div>
          <div><label class="tip" tabindex="0" data-tip="Mamba dt low-rank width. 0 = auto (about d_model/16). Higher gives a richer per-channel timestep projection.">Mamba dt rank <span class="mark">i</span></label><input id="f_mamba_dtrank" type="number" min="0" value="0"></div>
        </div>
        <div class="row arch-row" data-arch-context="parallel">
          <div><label class="tip" tabindex="0" data-tip="How the parallel mixer combines attention and Mamba outputs: add sums them; gate learns a sigmoid per-channel mix.">Parallel combine <span class="mark">i</span></label>
            <select id="f_mamba_combine"><option value="add">add</option>
              <option value="gate">gate</option></select></div>
          <div></div>
        </div>
          </div>
        </details>
        <details class="arch-section" data-arch-group="dense">
          <summary>Dense FFN <span class="arch-tag">dense only</span></summary>
          <div class="arch-body">
        <div class="row arch-row" data-arch-context="dense">
          <div><label class="tip" tabindex="0" data-tip="Position encoding. rope is required for qwen2 dense/legacy MoE. learned is required for gpt2 dense.">Position type <span class="mark">i</span></label>
            <select id="f_position_type"><option value="" selected>preset default</option>
              <option value="rope">rope</option>
              <option value="learned">learned</option></select></div>
          <div><label class="tip" tabindex="0" data-tip="Dense FFN hidden width. 0 uses the target default (qwen2: shared d_ff when set, gpt2: 4 x d_model).">Dense d_ff <span class="mark">i</span></label><input id="f_dense_dff" type="number" min="0" placeholder="target default"></div>
        </div>
          </div>
        </details>
        <details class="arch-section" data-arch-group="export" open>
          <summary>Export compatibility <span class="arch-tag req">export-sensitive</span></summary>
          <div class="arch-body">
            <div class="arch-note">These flags control 1:1 qwen2moe/GGUF parity. Auto-fix sets them for the selected target.</div>
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="Normalization type. LayerNorm: the GPT-2 default, keeps a mean - maximally compatible with legacy checkpoints but NOT exportable to llama.cpp-family runtimes. RMSNorm: mean-free, required for GGUF/qwen2moe export (InferSSD). New SSD-native runs should set RMS.">Norm <span class="mark">i</span></label>
            <select id="f_rms"><option value="" selected>preset default</option>
              <option value="1">RMSNorm</option>
              <option value="0">LayerNorm</option></select></div>
          <div></div>
        </div>
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="qwen2moe-style shared-expert gate: a per-layer sigmoid(w.x) scales the shared-expert output. The llama.cpp-family runtimes (InferSSD, LM Studio, Ollama) REQUIRE this tensor for the qwen2moe arch, so GGUF export needs it ON. Additive cost is tiny (one dot product per layer).">Shared gate <span class="mark">i</span></label>
            <select id="f_shexgate"><option value="" selected>preset default</option>
              <option value="1">qwen2moe gate</option>
              <option value="0">off</option></select></div>
          <div><label class="tip" tabindex="0" data-tip="Attention out-projection bias. qwen2moe (and every llama.cpp-family runtime) has none, so a model trained with this bias cannot export 1:1 - the bias would be dropped. Training cost is negligible; only turn it on for legacy-style experiments.">Attn out bias <span class="mark">i</span></label>
            <select id="f_attnbias"><option value="" selected>preset default</option>
              <option value="0">none (qwen2moe)</option>
              <option value="1">bias</option></select></div>
        </div>
        <div class="row arch-row" data-arch-context="moe">
          <div><label class="tip" tabindex="0" data-tip="Renormalize the top-k router weights so they sum to 1. llama.cpp qwen2moe does NOT renormalize (it uses the raw softmax probabilities of the selected experts), so export requires this OFF to get identical outputs.">Top-k renorm <span class="mark">i</span></label>
            <select id="f_renorm"><option value="" selected>preset default</option>
              <option value="0">off (qwen2moe)</option>
              <option value="1">renormalize</option></select></div>
          <div></div>
        </div>
          </div>
        </details>
        <details class="arch-section" data-arch-group="telemetry">
          <summary>Telemetry <span class="arch-tag">diagnostics</span></summary>
          <div class="arch-body">
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="Dashboard telemetry level. compact logs router counts/entropy/cv and gradient quantiles at eval cadence; full also samples attention matrices and is heavier. off keeps the old metrics.jsonl behavior.">Telemetry <span class="mark">i</span></label><select id="f_telemetry"><option value="compact">compact</option><option value="full">full</option><option value="off">off</option></select></div>
          <div><label class="tip" tabindex="0" data-tip="Telemetry frame interval in steps. 0 uses the eval cadence; larger values reduce metrics.jsonl size.">Telemetry every <span class="mark">i</span></label><input id="f_televery" type="number" min="0" placeholder="eval cadence"></div>
        </div>
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="Max gradient samples per parameter tensor used for the |g| quantile summaries. Lower is cheaper but noisier.">Grad samples <span class="mark">i</span></label><input id="f_telegrad" type="number" min="1" placeholder="4096"></div>
          <div><label class="tip" tabindex="0" data-tip="Token window for attention heatmaps in full telemetry mode. Kept small on purpose; attention matrices are large.">Attention tokens <span class="mark">i</span></label><input id="f_teleattn" type="number" min="1" placeholder="64"></div>
        </div>
        <div class="row arch-row" data-arch-context="moe">
          <div><label class="tip" tabindex="0" data-tip="Routing telemetry: at every eval, the trainer logs per-layer switch rate, expert utilization and a simulated LRU replay cache-hit rate over this many expert slots (default ~12.5% of the routed pool). 0 disables the cache simulation (switch rate still logged). Telemetry only - costs nothing in training.">Telemetry cache <span class="mark">i</span></label><input id="f_cache" type="number" min="0" placeholder="auto (pool/8)"></div>
          <div></div>
        </div>
          </div>
        </details>
          </div>
        </div>
      </div>
    </div>
  </div>
  <div id="create_blueprint" style="display:none">
    <label class="bp-v2-toggle"><input type="checkbox" id="bp_v2_toggle">Blueprint editor v2 (default on; uncheck for legacy editor rollback)</label>
    <div id="bp_v2_shell" class="bp-v2-shell" style="display:none">
      <div class="bp-v2-panel" id="bp_v2_palette" data-region="palette">
        <h3>Palette <button id="bp_v2_palette_toggle" type="button" title="Collapse palette">Hide</button></h3>
        <div class="body">
          <input id="bp_v2_search" placeholder="Search nodes..." aria-label="Search palette">
          <div class="sub" style="margin:6px 0">Drag to canvas or click to create.</div>
          <div id="bp_v2_palette_list" class="bp-v2-palette-list"></div>
        </div>
      </div>
      <div class="bp-v2-panel bp-v2-canvas-wrap" data-region="canvas">
        <h3>Canvas <span id="bp_v2_dirty_badge" class="bp-v2-badge">clean</span></h3>
        <div class="body">
          <div class="bp-v2-toolbar" style="margin-bottom:4px">
            <input id="bp_v2_name" value="ssd-blueprint" placeholder="name" style="width:140px">
            <select id="bp_v2_base" style="width:120px"></select>
            <select id="bp_v2_list" style="width:160px"></select>
            <button id="bp_v2_new" type="button">New</button>
            <button id="bp_v2_load" type="button">Load</button>
            <button id="bp_v2_save" type="button">Save</button>
            <button id="bp_v2_train" type="button">Train this blueprint</button>
            <button id="bp_v2_from_quick" type="button" title="Regenerate from Quick Tuning">From Quick Tuning</button>
          </div>
          <div class="bp-v2-toolbar">
            <button id="bp_v2_undo" type="button" title="Undo (Ctrl/Cmd+Z)">Undo</button>
            <button id="bp_v2_redo" type="button" title="Redo (Ctrl/Cmd+Y)">Redo</button>
            <button id="bp_v2_delete" type="button">Delete</button>
            <button id="bp_v2_duplicate" type="button">Duplicate</button>
            <button id="bp_v2_copy" type="button">Copy</button>
            <button id="bp_v2_paste" type="button">Paste</button>
            <button id="bp_v2_fit" type="button">Fit</button>
            <button id="bp_v2_autolayout" type="button">Auto-layout</button>
            <button id="bp_v2_snap" type="button">Snap: on</button>
            <button id="bp_v2_validate" type="button">Compile/Validate</button>
            <button id="bp_v2_toggle_json" type="button">Advanced JSON</button>
            <button id="bp_v2_inspector_toggle" type="button">Inspector</button>
          </div>
          <div id="bp_v2_canvas_viewport" class="bp-v2-canvas-viewport" tabindex="0" aria-label="Blueprint canvas" aria-keyshortcuts="Delete Control+Z Control+Y Control+C Control+V Control+D">
            <div id="bp_v2_world" class="bp-v2-world">
              <svg id="bp_v2_edges" style="position:absolute;left:0;top:0;width:2400px;height:1600px;pointer-events:none"></svg>
              <div id="bp_v2_nodes" style="position:absolute;left:0;top:0;width:2400px;height:1600px"></div>
            </div>
          </div>
          <div class="bp-v2-status" id="bp_v2_status">
            <span id="bp_v2_status_sel">selection: none</span>
            <span id="bp_v2_status_zoom">zoom: 100%</span>
            <span id="bp_v2_status_dirty">dirty: no</span>
            <span id="bp_v2_status_mode">mode: canvas</span>
          </div>
          <div id="bp_v2_json_panel" style="display:none;margin-top:8px">
            <div class="sub" style="margin-bottom:4px">Advanced JSON edits the same canonical document.</div>
            <textarea id="bp_v2_json" style="width:100%;height:220px;font-family:monospace" spellcheck="false"></textarea>
            <div class="row" style="margin-top:6px"><button id="bp_v2_apply_json" type="button">Apply JSON to document</button><button id="bp_v2_refresh_json" type="button">Refresh JSON from document</button></div>
          </div>
          <div id="bp_v2_fallback" class="sub" style="display:none;margin-top:8px;color:var(--warn)"></div>
        </div>
      </div>
      <div class="bp-v2-panel bp-v2-inspector" id="bp_v2_inspector" data-region="inspector">
        <h3>Inspector</h3>
        <div class="body">
          <div id="bp_v2_inspector_body" class="bp-v2-inspector">No selection.</div>
          <h3 style="margin-top:10px;padding-left:0">Errors</h3>
          <div id="bp_v2_errors" class="bp-v2-errors" aria-label="Validation errors"></div>
        </div>
      </div>
    </div>

    <div id="bp_legacy_editor">
    <div class="layout-pp">
      <div class="col">
        <div class="panel"><h2>Graph canvas</h2>
          <div class="row" style="margin-bottom:6px">
            <select id="bp_graph_op" aria-label="Graph node type">
              <option value="Core">Core</option>
              <option value="Attention">Attention</option>
              <option value="Dense FFN">Dense FFN</option>
              <option value="Sequence Mixer">Sequence Mixer</option>
              <option value="Model Family">Model Family</option>
              <option value="Routed MoE">Routed MoE</option>
              <option value="Attention Mixer">Attention Mixer</option>
              <option value="Mamba Mixer">Mamba Mixer</option>
              <option value="Parallel Mixer">Parallel Mixer</option>
              <option value="Transformer Block">Transformer Block</option>
              <option value="Block Stack">Block Stack</option>
            </select>
            <button id="bp_graph_add">Add node</button>
            <button id="bp_graph_clear" title="Removes nodes created in this editor and their edges">Clear added nodes</button>
          </div>
          <div class="sub" style="margin:2px 0 6px">Clear added nodes removes editor-created nodes and their edges; template nodes stay.</div>
          <div id="bp_graph_canvas" style="position:relative;height:300px;border:1px solid #334;overflow:auto;background:#10131a">
            <svg id="bp_graph_edges" style="position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none"></svg>
            <div id="bp_graph_nodes" style="position:absolute;left:0;top:0;width:100%;height:100%"></div>
          </div>
          <div class="row" style="margin-top:6px">
            <label class="sr-only" for="bp_edge_from">Edge source node</label>
            <select id="bp_edge_from" aria-label="Edge source node"></select>
            <label class="sr-only" for="bp_edge_from_port">Edge source port</label>
            <select id="bp_edge_from_port" aria-label="Edge source port"></select>
            <label class="sr-only" for="bp_edge_to">Edge target node</label>
            <select id="bp_edge_to" aria-label="Edge target node"></select>
            <label class="sr-only" for="bp_edge_to_port">Edge target port</label>
            <select id="bp_edge_to_port" aria-label="Edge target port"></select>
            <button id="bp_edge_add">Connect</button>
          </div>
          <div id="bp_edge_list" class="log" aria-label="Graph edges" style="margin-top:6px"></div>
        </div>
        <div class="panel"><h2>Blueprint JSON</h2>
          <div class="form">
            <label>Name</label><input id="bp_name" value="ssd-blueprint" placeholder="lowercase name">
            <label>Base preset</label><select id="bp_base"></select>
            <label>Saved blueprints</label><select id="bp_list"></select>
            <button id="b_bp_new">New</button>
            <button id="b_bp_from_quick" title="Synthesize a new starter Blueprint from the Quick Tuning knob subset">From Quick Tuning (regenerate)</button>
            <button id="b_bp_load">Load</button>
            <button id="b_bp_delete">Delete</button>
          </div>
          <textarea id="bp_json" style="width:100%;height:360px;font-family:monospace" spellcheck="false"></textarea>
          <div class="row" style="margin-top:6px">
            <button id="b_bp_compile">Compile</button>
            <button id="b_bp_save">Save</button>
            <button id="b_bp_train">Train this blueprint</button>
          </div>
        </div>
      </div>
      <div class="col">
        <div class="panel"><h2>Compile / capability report</h2>
          <pre class="log" id="bp_status">No blueprint compiled yet.</pre>
        </div>
      </div>
    </div>
    </div>
  </div>
</div>

<div id="view_preproc" style="display:none">
<div class="layout-pp" id="pp_layout">
  <!-- LEFT: build form + domain list -->
  <div class="col">
    <div class="panel"><h2>Build a dataset</h2>
      <div class="form" id="pp_form">
        <label class="tip" tabindex="0" data-tip="Approximate total token budget across all groups. Sampling rates are computed from token density so each group contributes its budget share deterministically. Set 0 to process everything.">Target tokens <span class="mark">i</span></label>
        <input id="f_pp_target" type="number" min="0" value="3000000000">
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="Fraction of documents (per stream, hash-based) routed to val.bin instead of train.bin. 0.2 = 80/20 train/val split, matching the meta.json the training loop reads.">Val fraction <span class="mark">i</span></label><input id="f_pp_valfrac" type="number" step="any" min="0.001" max="0.999" value="0.2"></div>
          <div><label class="tip" tabindex="0" data-tip="RNG seed for the sampling and split decisions. Same seed + same inputs = identical dataset bytes.">Seed <span class="mark">i</span></label><input id="f_pp_seed" type="number" value="1337"></div>
        </div>
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="Path mode selects files/folders with the browser below; each relative directory becomes a group. Legacy domain mode uses the top-level folders in data/raw.">Input mode <span class="mark">i</span></label>
            <select id="f_pp_mode">
              <option value="path" selected>Path selection</option>
              <option value="domain">Legacy domains</option>
            </select></div>
          <div><label class="tip" tabindex="0" data-tip="Tokenizer used to tokenize this dataset. custom-bpe trains a fresh byte-level BPE on a stratified sample of the selected corpus; EOT is the last id. qwen2-restricted keeps Qwen byte-level semantics but truncates the effective vocab, retaining all 22 added tokens with EOT at vocab-1.">Tokenizer <span class="mark">i</span></label>
            <select id="f_pp_tokenizer">
              <option value="custom-bpe" selected>custom BPE</option>
              <option value="gpt2">gpt2</option>
              <option value="qwen2">qwen2</option>
              <option value="qwen2-restricted">qwen2-restricted</option>
            </select></div>
        </div>
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="Tokenizer vocabulary size. Auto-set for gpt2/qwen2; editable for custom BPE and qwen2-restricted. Bins use uint16 up to 65535 and uint32 above that. qwen2-restricted requires at least 50257.">Vocab size <span class="mark">i</span></label><input id="f_pp_vocab" type="number" min="256" placeholder="65536"></div>
          <div><label class="tip" for="f_pp_tokchars" tabindex="0" data-tip="Maximum characters read for custom BPE training, sampled evenly across groups. Lower = faster tokenizer training, higher = better coverage. Only used when Tokenizer is custom BPE. Default 268,435,456.">Custom sample chars <span class="mark">i</span></label><input id="f_pp_tokchars" type="number" min="1000" value="268435456"></div>
        </div>
        <div id="pp_path_tools">
          <label class="tip" tabindex="0" data-tip="Browse only allowlisted roots. Highlight a folder row, then click 'Add this folder' to add that folder with all its subfolders as one input (with no row highlighted, the open folder is added). Double-click a file to add just that file, or double-click a folder to enter it. Added inputs are listed in the panel below; drag them there or use the browser controls. No paths are typed and no data is copied.">Browse inputs <span class="mark">i</span></label>
          <div class="pp-fs">
            <div style="margin-bottom:4px"><button id="pp_fs_up">up</button><button id="pp_fs_add" title="Add the open folder and all its subfolders as one input">Add this folder</button><span id="pp_fs_path" class="cfg"></span></div>
            <div class="pp-chips" id="pp_fs_roots"></div>
            <div id="pp_fs_list"></div>
          </div>
        </div>
        <div class="cfg" id="pp_legacy_hint" style="display:none">Legacy domain mode uses data/raw top-level folders.</div>
        <div class="row">
          <div><label class="tip" tabindex="0" data-tip="Comma-separated groups to process (default: all). In path mode these are relative directory labels; in legacy mode they are data/raw domains.">Include <span class="mark">i</span></label><input id="f_pp_include" list="pp_domains" placeholder="all groups"></div>
          <div><label class="tip" tabindex="0" data-tip="Comma-separated groups to skip. Takes precedence over include. In path mode these are relative directory labels.">Exclude <span class="mark">i</span></label><input id="f_pp_exclude" list="pp_domains" placeholder="none"></div>
        </div>
        <datalist id="pp_domains"></datalist>
        <label class="tip" tabindex="0" data-tip="Explicit group shares, e.g. 'Info=0.4,Chat=0.1'. Leave empty for automatic shares; do not put an output name here. Fractions must be in [0, 1] and sum to at most 1.">Group budgets <span class="mark">i</span></label>
        <input id="f_pp_budget" placeholder="e.g. Info=0.4,Chat=0.1">
        <div class="chk tip" tabindex="0" data-tip="Exact-normalized duplicate removal across all documents (content hash). Keeps the dataset honest - repeated boilerplate would otherwise dominate. Uncheck only if you intentionally want duplicates (rare).">
          <input id="f_pp_dedup" type="checkbox" checked>
          <span>Deduplicate documents <span class="mark">i</span></span></div>
        <div class="chk tip" tabindex="0" data-tip="Continue an interrupted build from build.json using the same tokenizer, inputs and settings. A fingerprint mismatch is rejected instead of producing mixed dataset bytes.">
          <input id="f_pp_resume" type="checkbox">
          <span>Resume interrupted build <span class="mark">i</span></span></div>
        <label class="tip" tabindex="0" data-tip="Name for the new dataset: written to data/datasets/&lt;name&gt; and selectable in the Training tab. Leave empty to rebuild legacy data/processed. Use letters, digits, '.', '_' or '-'.">Output name <span class="mark">i</span></label>
        <input id="f_pp_out" placeholder="empty = rebuild data/processed in place">
      </div>
      <button id="b_pp_run" class="start" style="margin-top:10px">Build dataset</button>
      <button id="b_pp_dry">Dry run (coverage check)</button>
      <button id="b_pp_stop" class="danger">Stop</button>
      <div class="ctlmsg" id="pp_msg"></div>
      <div class="cfg">Without an output name a full build overwrites
data/processed (train.bin, val.bin, meta.json, samples.json); with a name it
writes data/datasets/&lt;name&gt; and appears in the Training tab's Dataset
selector. Full builds are blocked while a training run is active, and starting
training is likewise blocked while a build runs (a dry run is read-only and
safe anytime).</div>
      <div class="ctlmsg" id="pp_guard"></div>
    </div>
    <div class="panel"><h2>Available domains (data/raw)</h2>
      <div class="pp-chips" id="pp_domain_chips"></div>
      <div class="cfg" style="margin-top:6px">Top-level folders in data/raw - each
becomes one domain with its own file count and sampling budget. Use these
exact names in Include / Exclude / Domain budgets.</div>
    </div>
  </div>
  <!-- RIGHT: status log + current dataset -->
  <div class="col">
    <div class="panel"><h2>Pre-process status</h2>
      <span class="badge b-unknown" id="pp_badge">idle</span>
      <span class="cfg" id="pp_run_line"></span>
      <div class="cfg" id="pp_phase_line"></div>
      <div class="bar indet" id="pp_bar" style="display:none"><div id="pp_bar_fill"></div></div>
      <pre class="log" id="pp_log">(no log yet)</pre>
    </div>
    <div class="panel"><h2>Current dataset</h2>
      <div class="row" style="margin-bottom:6px">
        <select id="pp_ds_sel" style="width:100%"></select>
      </div>
      <div class="cfg" id="pp_dataset">no meta.json found - run a build first</div>
      <div class="pp-dataset-table" style="margin-top:8px">
        <table><thead>
          <tr><th>domain</th><th>files</th><th>docs</th><th>tokens</th><th>sampled</th></tr>
        </thead><tbody id="pp_domain_rows"></tbody></table>
      </div>
    </div>
    <div class="panel pp-selection-panel"><h2>Selected inputs</h2>
      <div class="form">
        <div class="cfg" style="margin-bottom:4px">Files and folders added from the browser or dropped here are included in this build. Click a row or its Remove button to drop it from the selection.</div>
        <div class="pp-drop" id="pp_drop">Drop files/folders here</div>
        <div class="pp-selection-list" id="pp_selected" role="list" aria-label="No inputs selected"></div>
        <button id="pp_clear_sel" type="button" style="margin-top:8px">Clear selection</button>
      </div>
    </div>
  </div>
</div>
</div>

<script>
const BP_UI_NODE_LIMIT = __BP_UI_NODE_LIMIT__;
const BP_UI_EDGE_LIMIT = __BP_UI_EDGE_LIMIT__;
const BP_MAX_N_LAYER = __BP_MAX_N_LAYER__;
const charts = {};
let TELEMETRY = [];
let LANDSCAPE = null;
let DIAG_INDEX = 0;
let ISO_ROT = 0;
let ISO_MODE = "iso";
let ISO_PLAY = null;
let REPLAY_TIMER = null;
let REPLAY_END = 0;
let REPLAY_LAST = 0;
let VIEW = null;          // run currently being charted
let lastActiveRun = null; // last active_run seen, to follow newly launched runs
let HUB = null;           // last /hub payload (for summaries)
let SUMMARY = null;       // live /summary result for the current form state
let sumReq = 0, sumTimer = null;
let summaryAttempted = false, summaryInflight = false, summaryQueued = false;
let summaryFailed = false, summaryError = "";
async function fetchSummary(fromPreset = false) {
  if (summaryInflight) {
    summaryQueued = true;
    return;
  }
  summaryInflight = true;
  summaryAttempted = true;
  summaryFailed = false;
  summaryError = "";
  const req = ++sumReq;
  const qs = new URLSearchParams({preset: currentPreset()});
  const rv = fromPreset ? "" : el("f_resume").value.trim();
  if (!fromPreset) {
    for (const [id, k] of ARCH_IDS.map((id, i) => [id, ARCH_KEYS[i]])) {
      const v = el(id).value.trim();
      if (v !== "" && !isNaN(+v)) qs.set(k, v);
    }
    for (const [id, k] of ARCH_STRING_IDS.map((id, i) => [id, ARCH_STRING_KEYS[i]])) {
      const v = el(id).value.trim();
      if (v !== "") qs.set(k, v);
    }
    if (rv) qs.set("resume", rv);
    for (const [k, id] of [["rms_norm","f_rms"],
                           ["shared_expert_gate","f_shexgate"],
                           ["attn_out_bias","f_attnbias"],
                           ["expert_renorm","f_renorm"]]) {
      const v = el(id).value;
      if (v !== "") qs.set(k, v);
    }
  }
  try {
    const compiled = BP && BP.compiled;
    if (compiled && !(compiled.errors || []).length && compiled.graph_plan)
      qs.set("graph_plan", JSON.stringify(compiled.graph_plan));
  } catch (e) { SUMMARY = null; }
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 20000);
  try {
    const r = await fetch("/summary?" + qs, {
      cache: "no-store", signal: controller.signal});
    if (!r.ok) throw new Error("HTTP " + r.status);
    const out = await r.json();
    if (req === sumReq) {
      SUMMARY = out.summary || null;
      if (fromPreset && SUMMARY) fillArchFromSummary(SUMMARY);
      if (rv && SUMMARY && SUMMARY.vocab != null) {
        el("f_vocab").value = SUMMARY.vocab;
        syncDatasetFromVocab();
      }
      refreshArchUI();
      refreshCreateStatus();
      refresh();
    }
  } catch (e) {
    if (req === sumReq) {
      SUMMARY = null;
      summaryFailed = true;
      summaryError = e && e.name === "AbortError" ? "timed out" : "unavailable";
      refreshArchUI();
      refreshCreateStatus();
      refresh();
    }
  } finally {
    clearTimeout(timer);
    summaryInflight = false;
    if (summaryQueued) {
      summaryQueued = false;
      fetchSummary();
    }
  }
}
function scheduleSummary() {
  clearTimeout(sumTimer);
  summaryAttempted = true;
  sumTimer = setTimeout(fetchSummary, 300);
}
const FIELDS = ["f_preset","f_train_preset","f_run_name","f_steps","f_batch","f_block",
                "f_lr","f_warmup","f_wd","f_states","f_eval","f_save",
                "f_minlr","f_ropescale","f_zcoef","f_auxcoef","f_dropout",
                "f_seed","f_amp","f_cechunk","f_gradckpt","f_device",
                "f_evalb","f_sample","f_saveevery","f_spike"];
const ARCH_IDS = ["f_d_model","f_layers","f_heads","f_head_dim","f_experts",
                  "f_topk","f_edff","f_shexperts","f_shdff","f_vocab",
                   "f_bigexperts","f_bigdff","f_prerhidden",
                   "f_mamba_state","f_mamba_conv","f_mamba_expand","f_mamba_dtrank",
                   "f_dense_dff"];

const ARCH_KEYS = ["d_model","n_layer","n_heads","head_dim","n_experts",
                   "top_k","expert_d_ff","n_shared_experts","shared_d_ff",
                   "vocab_size","n_big_experts","big_d_ff","prerouter_hidden",
                    "mamba_d_state","mamba_d_conv","mamba_expand","mamba_dt_rank",
                    "dense_d_ff"];
const ARCH_STRING_IDS = ["f_model_family","f_mixer_type","f_mixer_pattern",
                         "f_mamba_norm","f_mamba_combine","f_dense_target",
                         "f_position_type"];
const ARCH_STRING_KEYS = ["model_family","mixer_type","mixer_pattern",
                          "mamba_norm","mamba_parallel_combine","dense_target",
                          "position_type"];
const COMPAT_LABELS = {
  checkpoint: "checkpoint / research",
  gguf_qwen2moe: "GGUF qwen2moe (SSD)",
  gguf_qwen2_dense: "GGUF qwen2 dense",
  gguf_gpt2_dense: "GGUF GPT-2 dense",
  gguf_gpt2moe: "GGUF GPT-2 MoE (experimental)",
  hf_dense: "HF safetensors dense",
};
const COMPAT_CAP_KEYS = {
  gguf_qwen2moe: "gguf_qwen2moe",
  gguf_qwen2_dense: "gguf_qwen2_dense",
  gguf_gpt2_dense: "gguf_gpt",
  gguf_gpt2moe: "gguf_gpt2moe",
  hf_dense: "hf_safetensors",
};

function compatTarget() {
  const node = el("f_compat_target");
  return node && node.value ? node.value : "checkpoint";
}
function setArchValue(id, value) {
  const node = el(id);
  if (node && String(node.value) !== String(value)) node.value = String(value);
}
function alignHeadDims() {
  const d = +el("f_d_model").value;
  const hd = +el("f_head_dim").value;
  if (d > 0 && hd > 0 && d % hd === 0) setArchValue("f_heads", d / hd);
}
function applyCompatTarget() {
  const target = compatTarget();
  if (target === "checkpoint") return;
  if (target === "gguf_qwen2moe") {
    setArchValue("f_model_family", "moe_attention");
    setArchValue("f_mixer_type", "attention");
    setArchValue("f_mixer_pattern", "");
    setArchValue("f_rms", "1");
    setArchValue("f_shexgate", "1");
    setArchValue("f_attnbias", "0");
    setArchValue("f_renorm", "0");
    setArchValue("f_dense_target", "");
    setArchValue("f_position_type", "");
    setArchValue("f_dense_dff", "");
    if (+el("f_bigexperts").value > 0) {
      setArchValue("f_bigexperts", "0");
      setArchValue("f_bigdff", "");
    }
    const experts = +el("f_experts").value || 0;
    if (+el("f_topk").value > experts) setArchValue("f_topk", experts);
    alignHeadDims();
  } else if (target === "gguf_gpt2moe") {
    setArchValue("f_model_family", "moe_attention");
    setArchValue("f_mixer_type", "attention");
    setArchValue("f_mixer_pattern", "");
    setArchValue("f_position_type", "learned");
    setArchValue("f_rms", "0");
    setArchValue("f_shexgate", "1");
    setArchValue("f_attnbias", "1");
    setArchValue("f_renorm", "0");
    setArchValue("f_dense_target", "");
    setArchValue("f_dense_dff", "");
    setArchValue("f_shexperts", "1");
    setArchValue("f_bigexperts", "0");
    setArchValue("f_bigdff", "");
    setArchValue("f_prerhidden", "0");
    const experts = +el("f_experts").value || 0;
    if (+el("f_topk").value > experts) setArchValue("f_topk", experts);
    alignHeadDims();
  } else {
    setArchValue("f_model_family", "dense_attention");
    setArchValue("f_mixer_type", "attention");
    setArchValue("f_mixer_pattern", "");
    if (target === "gguf_gpt2_dense") {
      setArchValue("f_dense_target", "gpt2");
      setArchValue("f_position_type", "learned");
      setArchValue("f_rms", "0");
      setArchValue("f_attnbias", "1");
    } else {
      setArchValue("f_dense_target", "qwen2");
      setArchValue("f_position_type", "rope");
      setArchValue("f_rms", "1");
      setArchValue("f_attnbias", "0");
    }
    setArchValue("f_renorm", "0");
    setArchValue("f_bigexperts", "0");
    setArchValue("f_bigdff", "");
    setArchValue("f_prerhidden", "0");
    alignHeadDims();
  }
}
function applyFamilyMixerCoupling() {
  const family = el("f_model_family").value;
  const mixer = el("f_mixer_type").value;
  if (family === "moe_attention" && mixer !== "attention")
    setArchValue("f_model_family", "moe_hybrid_mamba");
  if (family === "moe_hybrid_mamba" && mixer === "attention")
    setArchValue("f_model_family", "moe_attention");
  if (family === "dense_attention" && mixer !== "attention")
    setArchValue("f_mixer_type", "attention");
  if (mixer !== "hybrid") setArchValue("f_mixer_pattern", "");
  if (mixer !== "parallel") setArchValue("f_mamba_combine", "add");
}
function archContext() {
  const family = el("f_model_family") ? el("f_model_family").value : "";
  const mixer = el("f_mixer_type") ? el("f_mixer_type").value : "";
  return {
    family, mixer,
    isDense: family === "dense_attention",
    isMoe: family === "moe_attention" || family === "moe_hybrid_mamba",
  };
}
function applyArchContext() {
  const c = archContext();
  const rows = document.querySelectorAll(".arch-row") || [];
  for (const row of rows) {
    const ctx = row.dataset.archContext || "";
    let show = true;
    if (ctx === "moe") show = c.isMoe;
    else if (ctx === "dense") show = c.isDense;
    else if (ctx === "hybrid") show = c.mixer === "hybrid";
    else if (ctx === "parallel") show = c.mixer === "parallel";
    row.hidden = !show;
  }
  const sections = document.querySelectorAll(".arch-section") || [];
  for (const section of sections) {
    const group = section.dataset.archGroup || "";
    let show = true;
    if (group === "moe") show = c.isMoe;
    else if (group === "dense") show = c.isDense;
    else if (group === "mixer") show = c.mixer !== "attention";
    section.hidden = !show;
  }
}
function localArchProblems() {
  const c = archContext();
  const problems = [];
  const experts = +el("f_experts").value || 0;
  const topk = +el("f_topk").value || 0;
  const big = +el("f_bigexperts").value || 0;
  if (c.isMoe && topk > experts + big)
    problems.push(`top_k ${topk} > experts + big experts`);
  if (c.isMoe && big > 0 && !el("f_bigdff").value.trim())
    problems.push("big experts need big d_ff");
  return problems;
}
function exportBlockers() {
  const target = compatTarget();
  if (target === "checkpoint")
    return {label: COMPAT_LABELS[target], key: null, blockers: []};
  const key = COMPAT_CAP_KEYS[target] || target;
  const val = id => el(id) ? el(id).value.trim() : "";
  const c = archContext();
  const bad = [];
  const pattern = val("f_mixer_pattern");
  const d = +val("f_d_model") || 0;
  const hd = +val("f_head_dim") || 0;
  const heads = +val("f_heads") || 0;
  const rope = parseFloat(val("f_ropescale"));
  const ropeScale = isNaN(rope) ? 1 : rope;
  const headBad = d && hd && heads && hd * heads !== d;
  if (target === "gguf_qwen2moe") {
    if (c.family !== "moe_attention")
      bad.push(`model_family='${c.family}' has no GGUF layout`);
    if (c.mixer !== "attention")
      bad.push(`mixer_type='${c.mixer}' has no qwen2moe tensor layout`);
    if (pattern) bad.push(`mixer_pattern='${pattern}' is checkpoint-only`);
    if (val("f_rms") !== "1") bad.push("qwen2moe requires rms_norm=True");
    if (val("f_shexgate") !== "1") bad.push("qwen2moe requires shared_expert_gate=True");
    if (val("f_attnbias") !== "0") bad.push("qwen2moe requires attn_out_bias=False");
    if (val("f_renorm") !== "0") bad.push("qwen2moe requires expert_renorm=False");
    if (+val("f_bigexperts") !== 0) bad.push("mixed expert sizes are not representable");
    if (+val("f_shexperts") !== 1) bad.push("qwen2moe requires exactly 1 shared expert");
    if (headBad) bad.push(`head_dim*n_heads (${hd}*${heads}) must equal d_model (${d})`);
    if (ropeScale !== 1) bad.push(`rope_scale=${ropeScale} is not exported yet`);
  } else if (target === "gguf_gpt2moe") {
    if (c.family !== "moe_attention")
      bad.push(`model_family='${c.family}' has no GGUF layout`);
    if (c.mixer !== "attention")
      bad.push(`mixer_type='${c.mixer}' has no gpt2moe tensor layout`);
    if (pattern) bad.push(`mixer_pattern='${pattern}' is checkpoint-only`);
    if (val("f_position_type") !== "learned")
      bad.push("gpt2moe requires position_type='learned'");
    if (val("f_rms") !== "0") bad.push("gpt2moe requires rms_norm=False");
    if (val("f_attnbias") !== "1") bad.push("gpt2moe requires attn_out_bias=True");
    if (val("f_shexgate") !== "1") bad.push("gpt2moe requires shared_expert_gate=True");
    if (val("f_renorm") !== "0") bad.push("gpt2moe requires expert_renorm=False");
    if (+val("f_shexperts") !== 1) bad.push("gpt2moe requires exactly 1 shared expert");
    if (+val("f_bigexperts") !== 0) bad.push("mixed expert sizes are not representable");
    if (+val("f_prerhidden") !== 0) bad.push("gpt2moe requires prerouter_hidden=0");
    if (headBad) bad.push(`head_dim*n_heads (${hd}*${heads}) must equal d_model (${d})`);
  } else {
    let wantTarget = target === "gguf_gpt2_dense" ? "gpt2" : "qwen2";
    if (target === "hf_dense") wantTarget = val("f_dense_target") || "qwen2";
    const wantPos = wantTarget === "gpt2" ? "learned" : "rope";
    const wantRms = wantTarget === "gpt2" ? "0" : "1";
    const wantBias = wantTarget === "gpt2" ? "1" : "0";
    if (c.family !== "dense_attention")
      bad.push(`model_family='${c.family}' has no dense export layout`);
    if (val("f_dense_target") !== wantTarget)
      bad.push(`dense_target must be '${wantTarget}'`);
    if (c.mixer !== "attention") bad.push(`mixer_type='${c.mixer}' is checkpoint-only`);
    if (pattern) bad.push(`mixer_pattern='${pattern}' is checkpoint-only`);
    if (val("f_position_type") !== wantPos)
      bad.push(`position_type must be '${wantPos}'`);
    if (val("f_rms") !== wantRms) bad.push(`rms_norm must be ${wantRms === "1"}`);
    if (val("f_attnbias") !== wantBias) bad.push(`attn_out_bias must be ${wantBias === "1"}`);
    if (headBad) bad.push(`head_dim*n_heads (${hd}*${heads}) must equal d_model (${d})`);
    if (val("f_dense_dff") === "0") bad.push("dense_d_ff must be >= 1");
    if (wantTarget === "qwen2" && ropeScale !== 1)
      bad.push(`rope_scale=${ropeScale} is not exported yet`);
  }
  return {label: COMPAT_LABELS[target] || target, key, blockers: bad};
}
function updateArchCompat() {
  const node = el("arch_compat");
  if (!node) return;
  const c = archContext();
  const info = exportBlockers();
  const local = localArchProblems();
  const lines = [`target: ${info.label}`, `family: ${c.family || "-"} / mixer: ${c.mixer || "-"}`];
  if (c.mixer && c.mixer !== "attention")
    lines.push("mixer research: checkpoint-only (no GGUF/HF adapter)");
  if (local.length) lines.push("fix locally: " + local.slice(0, 3).join("; "));
  if (info.key) {
    if (info.blockers.length)
      lines.push(`${info.key}: ${info.blockers.length} blocker(s) - ` +
                 info.blockers.slice(0, 3).join("; "));
    else lines.push(`${info.key}: ready`);
  } else lines.push("checkpoint: no export constraints");
  node.textContent = lines.join("\n");
  const bad = local.length || info.blockers.length ||
              (c.mixer && c.mixer !== "attention");
  node.className = "cfg arch-compat" + (bad ? " warn" : " ok");
}
function refreshArchUI() {
  applyArchContext();
  updateArchCompat();
}

function currentPreset() {
  return el("f_train_preset").value || el("f_preset").value || "spec32";
}
function setPreset(name) {
  if (!name) return;
  for (const id of ["f_preset", "f_train_preset"]) {
    const node = el(id);
    if (node && node.value !== name) node.value = name;
  }
  VIEW = null;
  SUMMARY = null;
  return fetchSummary(true);
}
function getArch() {
  const a = {};
  ARCH_IDS.forEach((id, i) => {
    const v = el(id).value.trim();
    if (v !== "" && !isNaN(+v)) a[ARCH_KEYS[i]] = +v;
  });
  for (const [id, k] of ARCH_STRING_IDS.map((id, i) => [id, ARCH_STRING_KEYS[i]])) {
    const v = el(id).value.trim();
    if (v !== "") a[k] = v;
  }
  return a;
}
function fillArchFromSummary(s) {
  if (!s) return;
  ARCH_IDS.forEach((id, i) => {
    if (s[ARCH_KEYS[i]] != null) setArchValue(id, s[ARCH_KEYS[i]]);
  });
  for (const [id, k] of ARCH_STRING_IDS.map((id, i) => [id, ARCH_STRING_KEYS[i]])) {
    if (s[k] != null) setArchValue(id, s[k]);
  }
  const presetCfg = s.config || s;
  for (const [k, id] of [["rms_norm","f_rms"],
                         ["shared_expert_gate","f_shexgate"],
                         ["attn_out_bias","f_attnbias"],
                         ["expert_renorm","f_renorm"]]) {
    if (presetCfg[k] != null) setArchValue(id, presetCfg[k] ? "1" : "0");
  }
}
function archIsCustom() {
  const a = getArch();
  const base = (HUB && HUB.summaries || {})[currentPreset()];
  return base ? [...ARCH_KEYS, ...ARCH_STRING_KEYS].some(
    k => a[k] != null && a[k] !== base[k]) : false;
}

function el(id) { return document.getElementById(id); }
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c =>
    ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
}
function fmtBytes(n) {
  if (!n) return "0 B";
  const u = ["B", "KB", "MB", "GB"];
  const i = Math.min(u.length - 1, Math.floor(Math.log(n) / Math.log(1024)));
  return (n / 1024 ** i).toFixed(i ? 1 : 0) + " " + u[i];
}

function fmtAxisValue(v) {
  const a = Math.abs(v);
  if (a >= 1000) return (v / 1000).toFixed(a >= 10000 ? 0 : 1) + "k";
  if (a !== 0 && a < 0.001) return v.toExponential(0);
  if (a >= 10) return String(Math.round(v));
  if (a >= 1) return String(Number(v.toFixed(1)));
  return String(Number(v.toPrecision(2)));
}
function fmtSci(v) {
  return v == null || !isFinite(v) ? "n/a" : Number(v).toExponential(2);
}
function axisTitle(text) {
  return {display: !!text, text: text, color: "#8b93a7", font: {size: 10}};
}
function axisDefaults(horizontal = false) {
  return {
    ticks: {color: "#aab2c4", font: {size: 10}, padding: 4,
            maxTicksLimit: 5, autoSkip: true, callback: fmtAxisValue},
    grid: {color: "#222734", drawTicks: false},
    border: {display: false},
    afterFit: s => { if (horizontal) s.height = 30; else s.width = 46; }
  };
}
function mkChart(id, datasets, yLabel, extra = {}, type = "line") {
  if (typeof Chart === "undefined") return null;
  const cv = el(id);
  if (!cv || !cv.getContext) return null;
  const scales = {x: {...axisDefaults(true), type: "linear", min: 0,
                      bounds: "data", title: axisTitle("step")},
                  y: {...axisDefaults(), title: axisTitle(yLabel)}};
  for (const [key, cfg] of Object.entries(extra)) {
    const base = axisDefaults();
    scales[key] = {...base, ...cfg, grid: {...base.grid, ...(cfg.grid || {})}};
  }
  charts[id] = new Chart(cv.getContext("2d"), {
    type,
    data: {datasets},
    options: {
      animation: false, responsive: true, maintainAspectRatio: false,
      layout: {padding: {top: 2, right: 6}},
      scales,
      plugins: {legend: {labels: {color: "#e6e6e6", boxWidth: 10,
                                   boxHeight: 10, font: {size: 10}, padding: 10}},
                  zoom: {zoom: {wheel: {enabled: true}, pinch: {enabled: true},
                                mode: "xy"},
                         pan: {enabled: true, mode: "xy"}}},
      elements: {point: {radius: 0}, line: {borderWidth: 1.5}}
    }
  });

  if (cv.addEventListener) cv.addEventListener("dblclick", () => {
    if (charts[id] && charts[id].resetZoom) charts[id].resetZoom();
  });
}

function canvasFor(id) {
  const cv = el(id);
  if (!cv || !cv.getContext) return null;
  const w = cv.clientWidth || cv.width || 480;
  const h = cv.clientHeight || cv.height || 230;
  if (cv.width !== w) cv.width = w;
  if (cv.height !== h) cv.height = h;
  const ctx = cv.getContext("2d");
  return ctx && ctx.clearRect ? {ctx, w, h} : null;
}
function emptyCanvas(surface, text) {
  const {ctx, w, h} = surface;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#8b93a7";
  ctx.font = "12px system-ui";
  ctx.fillText(text, 12, 24);
}
function heatColor(v) {
  const x = Math.max(0, Math.min(1, v));
  return `hsl(${210 - 165 * x} 78% ${18 + 48 * x}%)`;
}
function drawHeat(frame, id) {
  const s = canvasFor(id);
  if (!s) return;
  const rows = frame.layers || [];
  if (!rows.length || !rows[0].counts || !rows[0].counts.length) {
    emptyCanvas(s, "no telemetry in this run"); return;
  }
  const {ctx, w, h} = s;
  const E = rows[0].counts.length, L = rows.length;
  const max = Math.max(1, ...rows.flatMap(r => r.counts));
  const x0 = 34, y0 = 12, cw = (w - x0 - 8) / E, ch = (h - y0 - 22) / L;
  ctx.clearRect(0, 0, w, h);
  ctx.font = "10px system-ui";
  for (let li = 0; li < L; li++) {
    for (let e = 0; e < E; e++) {
      ctx.fillStyle = heatColor(rows[li].counts[e] / max);
      ctx.fillRect(x0 + e * cw, y0 + li * ch, Math.max(1, cw - 1), Math.max(1, ch - 1));
    }
    if (li % Math.max(1, Math.ceil(L / 12)) === 0) {
      ctx.fillStyle = "#8b93a7";
      ctx.fillText(String(li), 6, y0 + (li + 0.7) * ch);
    }
  }
  ctx.fillStyle = "#8b93a7";
  ctx.fillText(`step ${frame.step}  ·  layers ${L}  ·  experts ${E}`, x0, h - 6);
}
function drawIso(frame, id) {
  const s = canvasFor(id);
  if (!s) return;
  const rows = frame.layers || [];
  if (!rows.length || !rows[0].counts || !rows[0].counts.length) {
    emptyCanvas(s, "no telemetry in this run"); return;
  }
  if (ISO_MODE === "heat") { drawHeat(frame, id); return; }
  const {ctx, w, h} = s;
  const E = rows[0].counts.length, L = rows.length;
  const stepE = Math.max(1, Math.ceil(E / 28));
  const stepL = Math.max(1, Math.ceil(L / 18));
  const max = Math.max(1, ...rows.flatMap(r => r.counts));
  const a = (ISO_ROT % 360) * Math.PI / 180;
  const ux = Math.cos(a) * (w / (E + stepE * 2));
  const uy = Math.sin(a) * (h / (L + stepL * 4));
  const vx = Math.cos(a + 2.094) * (w / (L + stepL * 2));
  const vy = Math.sin(a + 2.094) * (h / (L + stepL * 4));
  const hh = h * 0.42;
  ctx.clearRect(0, 0, w, h);
  for (let li = 0; li < L; li += stepL) {
    for (let e = 0; e < E; e += stepE) {
      const v = rows[li].counts[e] / max;
      const bx = w / 2 + (e - E / 2) * ux + (li - L / 2) * vx;
      const by = h * 0.66 + (e - E / 2) * uy + (li - L / 2) * vy;
      const top = by - v * hh;
      const r = Math.max(1.5, Math.min(4, w / 180));
      ctx.fillStyle = heatColor(v);
      ctx.beginPath();
      ctx.moveTo(bx, by - r);
      ctx.lineTo(bx + r, by);
      ctx.lineTo(bx, by + r);
      ctx.lineTo(bx - r, by);
      ctx.closePath();
      ctx.fill();
      ctx.fillRect(bx - r * 0.5, top, r, by - top);
      ctx.fillStyle = heatColor(Math.min(1, v + 0.18));
      ctx.beginPath();
      ctx.moveTo(bx, top - r);
      ctx.lineTo(bx + r, top);
      ctx.lineTo(bx, top + r);
      ctx.lineTo(bx - r, top);
      ctx.closePath();
      ctx.fill();
    }
  }
  ctx.fillStyle = "#8b93a7";
  ctx.font = "11px system-ui";
  ctx.fillText(`step ${frame.step} · ${ISO_MODE} · rotate ${ISO_ROT}°`, 8, 18);
}
function drawExperts(frame, id) {
  const s = canvasFor(id);
  if (!s) return;
  const rows = frame.layers || [];
  if (!rows.length || !rows[0].counts) { emptyCanvas(s, "no telemetry in this run"); return; }
  const E = frame.expert_count || rows[0].counts.length;
  const sums = Array(E).fill(0);
  for (const row of rows) {
    const indices = frame.expert_indices;
    row.counts.forEach((v, i) => {
      const e = indices ? indices[i] : i;
      if (e < E) sums[e] += v;
    });
  }
  const pairs = sums.map((v, e) => [e, v]).sort((a, b) => b[1] - a[1]).slice(0, 24);
  const max = Math.max(1, pairs[0][1]);
  const {ctx, w, h} = s;
  ctx.clearRect(0, 0, w, h);
  ctx.font = "10px system-ui";
  const bh = (h - 20) / Math.max(1, pairs.length);
  pairs.forEach(([e, v], i) => {
    const y = 10 + i * bh;
    ctx.fillStyle = "#8b93a7";
    ctx.fillText(String(e), 4, y + Math.min(9, bh));
    ctx.fillStyle = heatColor(v / max);
    ctx.fillRect(28, y, (w - 40) * v / max, Math.max(2, bh - 2));
  });
}
function drawAttention(frame, id) {
  const s = canvasFor(id);
  if (!s) return;
  const m = frame.attention;
  if (!m || !m.length) { emptyCanvas(s, "full telemetry + eval needed"); return; }
  const {ctx, w, h} = s;
  const n = m.length, cw = (w - 16) / n, ch = (h - 16) / n;
  ctx.clearRect(0, 0, w, h);
  for (let r = 0; r < n; r++) {
    for (let c = 0; c <= r; c++) {
      ctx.fillStyle = heatColor(m[r][c]);
      ctx.fillRect(8 + c * cw, 8 + r * ch, Math.max(1, cw - 0.5), Math.max(1, ch - 0.5));
    }
  }
}
function drawGradBox(frame, id) {
  const s = canvasFor(id);
  if (!s) return;
  const rows = frame.grads || [];
  if (!rows.length) { emptyCanvas(s, "no gradient telemetry"); return; }
  const {ctx, w, h} = s;
  const vals = rows.flatMap(r => [r.q10, r.q25, r.q50, r.q75, r.q90])
    .filter(v => v != null && isFinite(v));
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const bh = (h - 24) / rows.length;
  ctx.clearRect(0, 0, w, h);
  ctx.font = "10px system-ui";
  rows.forEach((r, i) => {
    const y = 12 + i * bh + bh / 2;
    const x = v => 34 + (w - 46) * (v - lo) / (hi - lo || 1);
    ctx.fillStyle = "#8b93a7";
    ctx.fillText(String(r.layer), 4, y + 3);
    ctx.strokeStyle = "#4f8cff";
    ctx.beginPath(); ctx.moveTo(x(r.q10), y); ctx.lineTo(x(r.q90), y); ctx.stroke();
    ctx.fillStyle = "#3ecf8e";
    ctx.fillRect(x(r.q25), y - Math.min(6, bh / 2),
                 Math.max(1, x(r.q75) - x(r.q25)), Math.min(12, bh));
    ctx.fillStyle = "#ffb84f";
    ctx.fillRect(x(r.q50) - 1, y - Math.min(7, bh / 2), 2, Math.min(14, bh));
  });
  ctx.fillStyle = "#8b93a7";
  const gn = frame.grad_norm;
  ctx.fillText(`|g| ${fmtSci(lo)} → ${fmtSci(hi)}` +
               (gn == null ? "" : ` | norm ${Number(gn).toFixed(3)}`), 34, h - 6);
}
function drawLandscape(data, id) {
  const s = canvasFor(id);
  if (!s) return;
  const grid = data.loss || [];
  if (!grid.length || !grid[0].length) { emptyCanvas(s, "no landscape artifact"); return; }
  const {ctx, w, h} = s;
  const n = grid.length;
  const flat = grid.flat().filter(v => isFinite(v));
  const lo = Math.min(...flat), hi = Math.max(...flat);
  const x0 = 34, y0 = 10, cw = (w - x0 - 10) / n, ch = (h - y0 - 22) / n;
  ctx.clearRect(0, 0, w, h);
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const t = hi > lo ? (grid[r][c] - lo) / (hi - lo) : 0;
      ctx.fillStyle = heatColor(1 - t);
      ctx.fillRect(x0 + c * cw, y0 + r * ch, Math.max(1, cw - 1), Math.max(1, ch - 1));
    }
  }
  ctx.font = "10px system-ui";
  ctx.fillStyle = "#8b93a7";
  ctx.fillText(`CE ${lo.toFixed(3)} → ${hi.toFixed(3)}`, x0, h - 6);
  ctx.fillText(`dir2`, 4, y0 + 10);
  ctx.fillText(`dir1 →`, x0, h - 18);
}
async function loadLandscape() {
  try {
    const q = VIEW ? `?run=${encodeURIComponent(VIEW)}` : "";
    const r = await fetch("/landscape" + q, {cache: "no-store"});
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    LANDSCAPE = await r.json();
    drawLandscape(LANDSCAPE, "c_land");
  } catch (e) {
    const s = canvasFor("c_land");
    if (s) emptyCanvas(s, "no landscape artifact for this run");
  }
}
function drawDiagnostics(skipLandscape = false) {
  const frame = TELEMETRY[DIAG_INDEX];
  const slider = el("i_frame");
  if (!slider) return;
  slider.max = String(Math.max(0, TELEMETRY.length - 1));
  slider.value = String(DIAG_INDEX);
  if (el("diag_label")) el("diag_label").textContent = frame
    ? `frame ${DIAG_INDEX + 1}/${TELEMETRY.length} · step ${frame.step}` +
      (ISO_PLAY ? " · live" : (REPLAY_TIMER ? " · replay" : ""))
    : "no telemetry yet";
  if (frame) {
    drawExperts(frame, "c_experts");
    drawHeat(frame, "c_heat");
    drawIso(frame, "c_iso");
    drawAttention(frame, "c_attn");
    drawGradBox(frame, "c_gradbox");
  } else {
    ["c_experts", "c_heat", "c_iso", "c_attn", "c_gradbox"].forEach(id => {
      const s = canvasFor(id);
      if (s) emptyCanvas(s, "no telemetry in this run");
    });
  }
  if (!skipLandscape) {
    if (LANDSCAPE) drawLandscape(LANDSCAPE, "c_land");
    else {
      const s = canvasFor("c_land");
      if (s) emptyCanvas(s, "no landscape artifact");
    }
  }
}
function stopDiagLive(redraw = false) {
  if (ISO_PLAY) { clearInterval(ISO_PLAY); ISO_PLAY = null; }
  const b = el("b_iso_play"); if (b) b.textContent = "Play";
  if (redraw) drawDiagnostics();
}
function startDiagLive() {
  if (!TELEMETRY.length) return;
  stopReplay();
  const b = el("b_iso_play");
  DIAG_INDEX = TELEMETRY.length - 1;
  let shown = TELEMETRY[DIAG_INDEX];
  ISO_PLAY = setInterval(() => {
    const frame = TELEMETRY.length ? TELEMETRY[TELEMETRY.length - 1] : null;
    if (frame && frame !== shown) {
      shown = frame;
      DIAG_INDEX = TELEMETRY.length - 1;
      drawDiagnostics();
    }
  }, 200);
  if (b) b.textContent = "Pause";
  drawDiagnostics();
}
function stopReplay(redraw = false) {
  if (REPLAY_TIMER !== null) {
    if (typeof cancelAnimationFrame === "function") cancelAnimationFrame(REPLAY_TIMER);
    REPLAY_TIMER = null;
  }
  REPLAY_LAST = 0;
  REPLAY_END = 0;
  if (redraw) drawDiagnostics();
}
function replayTick(now) {
  if (REPLAY_TIMER === null) return;
  if (!TELEMETRY.length || REPLAY_END >= TELEMETRY.length
      || DIAG_INDEX >= REPLAY_END) {
    stopReplay(true);
    return;
  }
  const t = typeof now === "number" ? now : performance.now();
  if (!REPLAY_LAST) REPLAY_LAST = t;
  const elapsed = t - REPLAY_LAST;
  if (elapsed >= 100) {
    const steps = Math.max(1, Math.floor(elapsed / 100));
    REPLAY_LAST += steps * 100;
    DIAG_INDEX = Math.min(DIAG_INDEX + steps, REPLAY_END);
    if (DIAG_INDEX >= REPLAY_END) { stopReplay(true); return; }
    drawDiagnostics(true);
  }
  REPLAY_TIMER = requestAnimationFrame(replayTick);
}
function startReplay() {
  if (!TELEMETRY.length) return;
  stopDiagLive();
  stopReplay();
  DIAG_INDEX = Math.min(Math.max(0, DIAG_INDEX), TELEMETRY.length - 1);
  REPLAY_END = TELEMETRY.length - 1;
  if (DIAG_INDEX >= REPLAY_END) { drawDiagnostics(); return; }
  REPLAY_LAST = 0;
  REPLAY_TIMER = requestAnimationFrame(replayTick);
  drawDiagnostics();
}
function bindDiag() {
  const bind = (id, ev, fn) => { const node = el(id); if (node) node[ev] = fn; };
  bind("i_frame", "oninput", () => {
    stopDiagLive(); stopReplay();
    DIAG_INDEX = +el("i_frame").value || 0; drawDiagnostics();
  });
  bind("b_diag_prev", "onclick", () => {
    stopDiagLive(); stopReplay();
    DIAG_INDEX = Math.max(0, DIAG_INDEX - 1); drawDiagnostics();
  });
  bind("b_diag_next", "onclick", () => {
    stopDiagLive(); stopReplay();
    DIAG_INDEX = Math.min(Math.max(0, TELEMETRY.length - 1), DIAG_INDEX + 1);
    drawDiagnostics();
  });
  bind("b_iso_mode", "onclick", () => {
    ISO_MODE = ISO_MODE === "iso" ? "heat" : "iso";
    const b = el("b_iso_mode"); if (b) b.textContent = ISO_MODE === "iso" ? "2D" : "3D";
    drawDiagnostics();
  });
  bind("b_iso_rot", "onclick", () => {
    ISO_ROT = (ISO_ROT + 30) % 360; drawDiagnostics();
  });
  bind("b_iso_play", "onclick", () => {
    if (ISO_PLAY) stopDiagLive(true); else startDiagLive();
  });
  bind("b_replay", "onclick", startReplay);
  bind("b_land_load", "onclick", loadLandscape);
}


function fmtDur(s) {
  if (!isFinite(s)) return "-";
  s = Math.max(0, Math.round(s));
  if (s < 60) return s + "s";
  const d = Math.floor(s/86400), h = Math.floor(s%86400/3600), m = Math.floor(s%3600/60);
  return (d ? d + "d " : "") + (h ? h + "h " : "") + m + "m";
}
function fmtProgressDur(s) {
  if (!isFinite(s)) return "-";
  s = Math.max(0, Math.round(s));
  if (s < 60) return s + "s";
  if (s < 3600) return Math.floor(s/60) + "m" +
    String(s%60).padStart(2, "0") + "s";
  return fmtDur(s);
}
function fmtTokens(n) {
  if (n >= 1e9) return (n/1e9).toFixed(2)+"B";
  if (n >= 1e6) return (n/1e6).toFixed(1)+"M";
  if (n >= 1e3) return (n/1e3).toFixed(1)+"K";
  return String(n || 0);
}

function datasetVocab(d) {
  const v = d && d.meta && d.meta.vocab_size;
  if (v == null || v === "") return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}
function vocabMismatch() {
  const dv = datasetVocab((HUB.datasets || {})[el("f_dataset").value]);
  const vv = numOrNull("f_vocab");
  return dv != null && vv != null && dv !== vv ? {dv, vv} : null;
}
function updateDatasetInfo() {
  const box = el("f_dataset_info");
  const d = (HUB.datasets || {})[el("f_dataset").value];
  if (!d) { box.textContent = ""; box.style.color = ""; return; }
  const inc = d.incomplete ? ` | INCOMPLETE: ${d.meta?.incomplete_reason || "meta.json missing"}` : "";
  const docs = d.docs == null ? "?" : fmtTokens(d.docs);
  const dv = datasetVocab(d);
  const vv = numOrNull("f_vocab");
  let vocab = "";
  if (dv != null) {
    vocab = ` | vocab ${dv}`;
    if (vv != null) vocab += dv === vv ? " ✓" : ` != run ${vv}`;
  }
  const m = d.meta || {};
  let tokInfo = "";
  if (m.tokenizer) tokInfo += ` | tokenizer ${m.tokenizer}`;
  if (m.eot_token_id != null) tokInfo += ` | eot ${m.eot_token_id}`;
  if (m.native_vocab_size && m.native_vocab_size !== dv)
    tokInfo += ` | native ${m.native_vocab_size}`;
  if (m.restricted_vocab) tokInfo += " | restricted";
  box.textContent =
    `train ${fmtTokens(d.train_tokens || 0)} | val ${fmtTokens(d.val_tokens || 0)}` +
    ` | ${docs} docs${vocab}${tokInfo}${inc}`;
  box.style.color = vocabMismatch() ? "#ef8f8f" : "";
}
function syncVocabFromDataset() {
  const d = (HUB.datasets || {})[el("f_dataset").value];
  const vs = datasetVocab(d);
  el("f_vocab").value = vs == null ? "" : String(vs);
  updateDatasetInfo();
}
function datasetForVocab(v) {
  const rows = Object.entries(HUB.datasets || {})
    .filter(([, d]) => !d.incomplete && datasetVocab(d) === v)
    .sort((a, b) => (b[1].train_tokens || 0) - (a[1].train_tokens || 0));
  return rows.length ? rows[0][0] : null;
}
function syncDatasetFromVocab() {
  const v = numOrNull("f_vocab");
  if (v == null) { updateDatasetInfo(); return; }
  const sel = el("f_dataset");
  const cur = (HUB.datasets || {})[sel.value];
  if (datasetVocab(cur) === v) { updateDatasetInfo(); return; }
  const match = datasetForVocab(v);
  if (match) sel.value = match;
  updateDatasetInfo();
}
function fmtParams(n) { return n >= 1e9 ? (n/1e9).toFixed(3)+"B" : (n/1e6).toFixed(1)+"M"; }

function fillModelInfo(hub, metrics) {
  let preset = currentPreset();
  let label = `preset: ${preset}`;
  let info = SUMMARY || (hub.summaries || {})[preset];
  if (hub.busy && VIEW && metrics && metrics.config) {
    preset = metrics.config.preset;
    label = `active run: ${VIEW}\nbase preset: ${preset}`;
    info = hub.active_summary || (hub.summaries || {})[preset] || info;
  } else if (archIsCustom()) {
    label += " (custom arch)";
  }
  const rv = el("f_resume").value.trim();
  if (rv) {
    label += `\nresume: ${rv}` +
      (SUMMARY && SUMMARY.resumed_from ? " (checkpoint arch wins)" : "");
  }
  const runCfg = hub.busy && metrics && metrics.config ? metrics.config : null;
  const requestedDev = (runCfg && (runCfg.device_requested || runCfg.device)) ||
    (hub.last_settings || {}).device || "auto";
  const statusDev = (hub.status || {}).device;
  const resolvedDev = (runCfg && runCfg.device) || statusDev ||
    (requestedDev === "auto" ? ((hub.devices || {}).cuda ? "cuda" : "cpu")
                              : requestedDev);
  const resolvedName = (runCfg && runCfg.device_name) ||
    (hub.status || {}).device_name ||
    (resolvedDev === "cuda" ? ((hub.devices || {}).name || "CUDA device") : "CPU");
  label += `\ndevice ${requestedDev}` +
    (requestedDev !== resolvedDev ? ` -> ${resolvedDev}` : "") +
    ` (${resolvedName})`;
  if (!info) {
    el("model_info").textContent = summaryFailed
      ? `${label}\n(summary unavailable - change a setting to retry` +
        (summaryError && summaryError !== "unavailable" ? `: ${summaryError}` : "") + `)`
      : label + "\n(computing...)";
    return;
  }
  const effFamily = info.effective_model_family || info.model_family;
  const effMixer = info.effective_mixer_type || info.mixer_type;
  el("model_info").textContent =
    `${label}\n` +
    `total ${fmtParams(info.total_params)} | active/token ${fmtParams(info.active_per_token)}\n` +
    `layers ${info.layers} | d_model ${info.d_model} | heads ${info.heads}x${info.head_dim}\n` +
  (effFamily === "dense_attention"
    ? `dense ${info.dense_target || "-"} FFN d_ff ${info.dense_d_ff} ` +
      `(${info.position_type || "-"})\n`
    : `experts ${info.n_experts} (top_k ${info.top_k}, SwiGLU d_ff ${info.expert_d_ff}) ` +
      `+ ${info.n_shared_experts ?? info.shared_experts ?? 0} shared (d_ff ${info.shared_d_ff})` +
      (info.n_big_experts ? ` + ${info.n_big_experts} big (d_ff ${info.big_d_ff})` : "") + `\n`) +
  (effFamily || effMixer
    ? `family ${effFamily || "-"} | mixer ${effMixer || "-"}` +
      (info.dense_target ? ` target ${info.dense_target}` : "") +
      (effFamily !== info.model_family || effMixer !== info.mixer_type
        ? ` [raw family=${info.model_family || "-"} mixer=${info.mixer_type || "-"}` +
          (info.mixer_pattern ? ` pattern=${info.mixer_pattern}` : "") + `]`
        : "") +
      (info.attention_layers != null
        ? ` (A${info.attention_layers}/M${info.mamba_layers}/P${info.parallel_layers})`
        : "") +
      (info.effective_mixer_plan
        ? ` plan ${info.effective_mixer_plan.map(k => k[0].toUpperCase()).join("")}`
        : "") + `\n`
    : "") +
  (info.streamable_params
    ? `resident ${fmtParams(info.resident_params)} | streamable ${fmtParams(info.streamable_params)}\n`
    : "") +
  (info.activation_estimate_gib != null
    ? `activation ~${info.activation_estimate_gib.toFixed(3)} GiB/batch\n`
    : "") +
  `norm ${info.rms_norm ? "RMS" : "Layer"}` +
  (info.prerouter_hidden ? ` | prerouter ${info.prerouter_hidden}` : "") + `\n` +
  (info.position_type === "learned"
    ? `learned positions (block ${info.block_size})\n`
    : `RoPE base ${info.rope_base} scale ${info.rope_scale} (max ctx ${info.rope_max_context})\n`) +
  `fp32+Adam ${info.mem_fp32_adam.toFixed(2)} GiB | +bf16 states ` +
  `${info.mem_fp32_adam_bf16_states.toFixed(2)} GiB | +int8 states ` +
  `${info.mem_fp32_adam_int8_states.toFixed(2)} GiB`;
}

function fillSettingsOnce(hub) {
  const ls = hub.last_settings || {};
  const setSelect = (id, value) => {
    const node = el(id);
    if (!node || value == null || value === "") return;
    const options = Array.from(node.options || []).map(o => String(o.value));
    if (options.includes(String(value))) node.value = String(value);
    else if (options.length) node.value = options[0];
  };
  setSelect("f_preset", ls.preset);
  setSelect("f_train_preset", ls.preset);
  setSelect("f_dataset", ls.dataset);
  if (ls.run_name != null) el("f_run_name").value = ls.run_name;
  if (ls.steps) el("f_steps").value = ls.steps;
  if (ls.batch_size) el("f_batch").value = ls.batch_size;
  if (ls.block_size) el("f_block").value = ls.block_size;
  if (ls.lr) el("f_lr").value = ls.lr;
  if (ls.warmup_steps != null) el("f_warmup").value = ls.warmup_steps;
  if (ls.weight_decay != null) el("f_wd").value = ls.weight_decay;
  if (ls.adam_states) el("f_states").value = ls.adam_states;
  else if (ls.adam_states_dtype) el("f_states").value = ls.adam_states_dtype;
  if (ls.eval_every != null) el("f_eval").value = ls.eval_every;
  if (ls.save != null) el("f_save").checked = !!ls.save;
  if (ls.resume != null) el("f_resume").value = ls.resume;
  setSelect("f_device", ls.device || "auto");
  if (ls.min_lr_ratio != null) el("f_minlr").value = ls.min_lr_ratio;
  if (ls.rope_scale != null) el("f_ropescale").value = ls.rope_scale;
  if (ls.z_loss_coef != null) el("f_zcoef").value = ls.z_loss_coef;
  if (ls.aux_loss_coef != null) el("f_auxcoef").value = ls.aux_loss_coef;
  if (ls.dropout != null) el("f_dropout").value = ls.dropout;
  if (ls.seed != null) el("f_seed").value = ls.seed;
  if (ls.amp) el("f_amp").value = ls.amp;
  if (ls.ce_chunk != null) el("f_cechunk").value = ls.ce_chunk;
  if (ls.grad_ckpt != null) el("f_gradckpt").checked = !!ls.grad_ckpt;
  if (ls.eval_batches != null) el("f_evalb").value = ls.eval_batches;
  if (ls.sample_every != null) el("f_sample").value = ls.sample_every;
  if (ls.save_every != null) el("f_saveevery").value = ls.save_every;
  if (ls.spike_factor != null) el("f_spike").value = ls.spike_factor;
  if (ls.sticky_loss_coef != null) el("f_sticky").value = ls.sticky_loss_coef;
  if (ls.sticky_anchor_coef != null) el("f_anchor").value = ls.sticky_anchor_coef;
  if (ls.sticky_window != null) el("f_stickywin").value = ls.sticky_window;
  if (ls.prerouter_loss_coef != null) el("f_prer").value = ls.prerouter_loss_coef;
  if (ls.cache_experts != null) el("f_cache").value = ls.cache_experts;
  if (ls.telemetry_detail != null) el("f_telemetry").value = ls.telemetry_detail;
  if (ls.telemetry_every != null) el("f_televery").value = ls.telemetry_every;
  if (ls.telemetry_grad_samples != null) el("f_telegrad").value = ls.telemetry_grad_samples;
  if (ls.telemetry_attn_tokens != null) el("f_teleattn").value = ls.telemetry_attn_tokens;
  if (ls.rms_norm != null && ls.rms_norm !== "") el("f_rms").value = ls.rms_norm ? "1" : "0";
  for (const [k, id] of [["shared_expert_gate","f_shexgate"],
                         ["attn_out_bias","f_attnbias"],
                         ["expert_renorm","f_renorm"]]) {
    if (ls[k] != null && ls[k] !== "") el(id).value = ls[k] ? "1" : "0";
  }
  ARCH_IDS.forEach((id, i) => {
    if (ls[ARCH_KEYS[i]] != null) el(id).value = ls[ARCH_KEYS[i]];
  });
  for (const [id, k] of ARCH_STRING_IDS.map((id, i) => [id, ARCH_STRING_KEYS[i]])) {
    if (ls[k] == null || ls[k] === "" || !el(id)) continue;
    if (el(id).tagName === "SELECT") setSelect(id, ls[k]);
    else el(id).value = String(ls[k]);
  }
  refreshArchUI();
}

function renderDeviceInfo(hub) {
  const sel = el("f_device");
  if (!sel) return;
  const info = (hub && hub.devices) || {};
  const cudaOpt = Array.from(sel.options || []).find(o => o.value === "cuda");
  if (cudaOpt) {
    cudaOpt.disabled = !info.cuda;
    cudaOpt.textContent = info.cuda
      ? `cuda (${info.name || "available"})` : "cuda (unavailable)";
  }
  if (!info.cuda && sel.value === "cuda") sel.value = "auto";
  const resolved = sel.value === "auto" ? (info.cuda ? "cuda" : "cpu") : sel.value;
  const detail = el("f_device_info");
  if (!detail) return;
  if (info.cuda) {
    const count = +info.count || 0;
    detail.textContent = `CUDA available: ${info.name || "device"}` +
      (count > 1 ? ` (+${count - 1} more)` : "") +
      `; selected mode uses ${resolved}.`;
  } else {
    detail.textContent = "CUDA unavailable on this host; auto and cpu run on CPU.";
  }
}

function updateControls(hub, metrics) {
  renderDeviceInfo(hub);
  const busy = !!hub.busy;
  const st = metrics ? metrics.status : null;
  const stale = !st || (metrics.now - st.t) > 60;
  const s = st ? st.status : "unknown";
  const badge = el("badge");
  badge.textContent = stale ? s + "?" : s;
  badge.className = "badge b-" + s + (stale ? " b-unknown" : "");
  // memory-fit guard: static params+states plus activations, which scale
  // with batch x block (~4 MiB/token, measured). Block only when the
  // estimate exceeds what the machine can give; warn when it is tight.
  const preset = currentPreset();
  const info = SUMMARY || (hub.summaries || {})[preset];
  const states = el("f_states").value;
  const batch = +el("f_batch").value || 1;
  const block = +el("f_block").value || 128;
  const staticNeed = info && !info.error
    ? (states === "int8" ? info.mem_fp32_adam_int8_states
       : states === "bf16" ? info.mem_fp32_adam_bf16_states
       : info.mem_fp32_adam) : null;
  const baselinePerToken = info && info.activation_baseline_per_token_gib != null
    ? info.activation_baseline_per_token_gib : 4 / 1024**3;
  const parallelFactor = info && info.activation_parallel_factor != null
    ? info.activation_parallel_factor : 1;
  const stateNeed = info && info.activation_state_gib_per_batch != null
    ? batch * info.activation_state_gib_per_batch : 0;
  const need = staticNeed == null ? null
    : staticNeed + batch * block * baselinePerToken * parallelFactor + stateNeed;
  const devInfo = hub.devices || {};
  const requestedDevice = el("f_device").value || "auto";
  const resolvedDevice = requestedDevice === "auto"
    ? (devInfo.cuda ? "cuda" : "cpu") : requestedDevice;
  const onCuda = resolvedDevice === "cuda";
  const avail = onCuda ? (+hub.vram_gib || 0) : (hub.available_gib || 8);
  const budget = onCuda ? "GiB VRAM" : "GiB RAM";
  const where = onCuda ? (devInfo.name || "this GPU") : "this machine";
  const fits = need == null || need <= avail;
  let msg = "";
  if (!fits) {
    msg = batch <= 1
      ? `${preset} needs ~${need.toFixed(1)} ${budget} but only ~${avail.toFixed(1)} ${budget} is available on ${where} - no batch size fits. Use spec32 (or a device with more ${onCuda ? "VRAM" : "RAM"}).`
      : `${preset} at batch ${batch} needs ~${need.toFixed(1)} ${budget} but only ~${avail.toFixed(1)} ${budget} is available on ${where}; try batch 1${onCuda ? " or close other GPU apps" : ""}.`;
  } else if (need > avail * 0.92) {
    msg = `tight fit: ~${need.toFixed(1)} ${budget} vs ~${avail.toFixed(1)} ${budget} available on ${where} - close other ${onCuda ? "GPU apps" : "apps"} to avoid an OOM kill`;
  }
  el("b_start").disabled = busy || !fits;
  el("b_start").title = msg;
  el("b_pause").disabled = !busy;
  el("b_save").disabled = !busy;
  el("b_stop").disabled = !busy;
  el("b_pause").textContent = (st && st.status === "paused") ? "Resume" : "Pause";
  el("subtitle").textContent =
    `active run: ${hub.active_run || "none"} | watching: ${VIEW || "?"} | ` +
    `${metrics ? (metrics.history_events || []).length + metrics.events.length : 0} events | ` +
    `updated ${new Date().toLocaleTimeString()}` + (msg ? " | " + msg : "");
  if (msg) el("ctl_msg").textContent = msg;
}

function updateCharts(metrics) {
  const ev = (metrics.history_events || []).concat(metrics.events || []);
  const tr = ev.filter(e => e.split === "train");
  const va = ev.filter(e => e.split === "val");
  const tm = ev.filter(e => e.split === "telemetry");
  const nonNull = a => a.filter(p => p.y != null);
  const meanAt = (rows, key) => {
    const vals = rows.map(r => r[key]).filter(v => v != null);
    return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
  };
  const avgGrad = (frame, key) => {
    const g = (frame.grads || []).map(r => r[key]).filter(v => v != null);
    return g.length ? g.reduce((a, b) => a + b, 0) / g.length : null;
  };
  const ema = (rows, key, alpha = 0.1) => {
    let v = null;
    return rows.map(e => {
      if (e[key] == null || !isFinite(e[key])) return {x: e.step, y: null};
      v = v == null ? e[key] : alpha * e[key] + (1 - alpha) * v;
      return {x: e.step, y: v};
    });
  };
  const trainAt = step => {
    let best = null;
    for (const e of tr) { if (e.step <= step) best = e; else break; }
    return best ? best.ce : null;
  };
  const routerSrc = tm.length ? tm : va;
  const normRows = tr.filter(e => e.grad_norm != null);
  const gradPoints = normRows.length
    ? normRows.map(e => ({x: e.step, y: e.grad_norm}))
    : tm.map(e => ({x: e.step, y: avgGrad(e, "q90")}));
  const clipPoints = normRows.length
    ? tr.map(e => ({x: e.step, y: 1})) : [];
  if (!charts["c_loss"] && typeof Chart !== "undefined") {
    mkChart("c_loss", [
      {label: "train CE", data: [], borderColor: "#4f8cff"},
      {label: "val CE", data: [], borderColor: "#3ecf8e", stepped: true,
       pointRadius: 3},
      {label: "val-train gap", data: [], borderColor: "#ffb84f",
       backgroundColor: "rgba(255,184,79,.14)", fill: "origin"},
      {label: "train EMA", data: [], borderColor: "#4f8cff", borderDash: [4, 4]},
      {label: "val EMA", data: [], borderColor: "#3ecf8e", borderDash: [4, 4]}], "cross-entropy");
    mkChart("c_lr", [
      {label: "lr", data: [], borderColor: "#c792ea", stepped: true}], "learning rate");
    mkChart("c_aux", [
      {label: "aux", data: [], borderColor: "#ffb84f", yAxisID: "y"},
      {label: "z", data: [], borderColor: "#c792ea", yAxisID: "y1"}], "aux",
      {y1: {position: "right", grid: {drawOnChartArea: false},
            title: axisTitle("z")}});
    mkChart("c_router", [
      {label: "switch rate", data: [], borderColor: "#ff7b72"},
      {label: "cache hit", data: [], borderColor: "#3ecf8e"},
      {label: "max share", data: [], borderColor: "#ffb84f"}], "rate");
    mkChart("c_entropy", [
      {label: "router entropy", data: [], borderColor: "#4f8cff"},
      {label: "load CV", data: [], borderColor: "#ff7b72"}], "value");
    mkChart("c_grad", [
      {label: "global |g| norm", data: [], borderColor: "#4f8cff"},
      {label: "clip cap (1.0)", data: [], borderColor: "#ff7b72",
       borderDash: [4, 4], pointRadius: 0}], "grad norm");
    mkChart("c_tp", [
      {label: "tok/s", data: [], borderColor: "#4f8cff", yAxisID: "y"},
      {label: "s/step", data: [], borderColor: "#ffb84f", yAxisID: "y1"}], "tok/s",
      {y1: {position: "right", grid: {drawOnChartArea: false},
            title: axisTitle("s/step")}});
    mkChart("c_rss", [{label: "peak RSS GiB", data: [], borderColor: "#3ecf8e"}], "GiB");
    mkChart("c_loc", [
      {label: "switch rate", data: [], borderColor: "#ff7b72", yAxisID: "y"},
      {label: "cache hit rate", data: [], borderColor: "#3ecf8e", yAxisID: "y1"}],
      "switch rate",
      {y1: {position: "right", grid: {drawOnChartArea: false},
            title: axisTitle("cache hit rate")}});
  }
  const upd = (id, pairs) => {
    const ch = charts[id]; if (!ch) return;
    for (const [i, d] of pairs) ch.data.datasets[i].data = nonNull(d);
    ch.update("none");
  };
  const series = (rows, key) => rows.map(e => ({x: e.step, y: e[key]}));
  upd("c_loss", [
    [0, series(tr, "ce")],
    [1, va.map(e => ({x: e.step, y: e.ce}))],
    [2, va.map(e => ({x: e.step, y: e.ce - trainAt(e.step)}))],
    [3, ema(tr, "ce")],
    [4, ema(va, "ce")]
  ]);
  upd("c_lr", [[0, series(tr, "lr")]]);
  upd("c_aux", [[0, series(tr, "aux")], [1, series(tr, "z")]]);
  upd("c_router", [
    [0, series(routerSrc, "switch_rate")],
    [1, series(routerSrc, "cache_hit_rate")],
    [2, tm.map(e => ({x: e.step, y: meanAt(e.layers || [], "util_max_share")}))]
  ]);
  upd("c_entropy", [
    [0, tm.map(e => ({x: e.step, y: meanAt(e.layers || [], "entropy")}))],
    [1, tm.map(e => ({x: e.step, y: meanAt(e.layers || [], "cv")}))]
  ]);
  if (charts["c_grad"]) {
    charts["c_grad"].data.datasets[0].label = normRows.length
      ? "global |g| norm" : "|g| p90 (old telemetry)";
    charts["c_grad"].data.datasets[1].hidden = !normRows.length;
  }
  upd("c_grad", [[0, gradPoints], [1, clipPoints]]);
  upd("c_tp", [[0, series(tr, "tok_s")], [1, series(tr, "s_per_step")]]);
  upd("c_rss", [[0, series(tr, "rss_gib")]]);
  upd("c_loc", [[0, series(va, "switch_rate")], [1, series(va, "cache_hit_rate")]]);

  TELEMETRY = tm;
  DIAG_INDEX = ISO_PLAY ? Math.max(0, tm.length - 1)
                        : Math.min(DIAG_INDEX, Math.max(0, tm.length - 1));
  drawDiagnostics();

  const last = tr[tr.length - 1];
  const lastVal = va[va.length - 1];
  const lastTm = tm[tm.length - 1];
  const put = (id, text) => { const n = el(id); if (n) n.textContent = text; };
  const f4 = v => v == null || !isFinite(v) ? "-" : v.toFixed(4);
  const gap = lastVal && trainAt(lastVal.step) != null
    ? lastVal.ce - trainAt(lastVal.step) : null;
  put("k_ce", f4(last && last.ce));
  put("k_val", f4(lastVal && lastVal.ce));
  put("k_gap", f4(gap));
  put("k_lr", last ? last.lr.toExponential(1) : "-");
  put("k_aux", f4(last && last.aux));
  put("k_z", f4(last && last.z));
  put("k_sw", f4(lastTm ? meanAt(lastTm.layers || [], "switch_rate")
                        : lastVal && lastVal.switch_rate));
  put("k_ent", f4(lastTm && meanAt(lastTm.layers || [], "entropy")));
  put("k_cv", f4(lastTm && meanAt(lastTm.layers || [], "cv")));
  put("k_tok", last ? Math.round(last.tok_s).toLocaleString() : "-");
  const preset = currentPreset();
  const modelInfo = SUMMARY || (HUB && HUB.summaries
    ? HUB.summaries[preset] : null) || null;
  const activeParams = modelInfo && modelInfo.active_per_token;
  const denseParams = modelInfo && modelInfo.total_params;
  const tps = last && last.tok_s || 0;
  put("k_tflops", activeParams ? (tps * activeParams * 2 / 1e12).toFixed(3) : "-");
  put("k_ratio", activeParams && denseParams
    ? (100 * activeParams / denseParams).toFixed(1) + "%" : "-");
  put("k_rss", last
    ? tr.reduce((a, e) => Math.max(a, e.rss_gib || 0), 0).toFixed(2) + " GiB" : "-");

  if (!last) {
    const info = metrics.status || {};
    const st = info.status;
    el("subtitle").textContent += st === "dead"
      ? ` | training process died: ${info.error || "unknown error"} - see runs/${metrics.run}/stdout.log`
      : st === "initializing"
        ? " | initializing model..."
        : " | waiting for first training step...";
    return;
  }
  const st = (metrics.status || {}).status;
  const live = st === "running" || st === "initializing";
  const terminal = st === "stopped" || st === "finished" || st === "dead";
  const cfg = metrics.config || {};
  const total = Number(cfg.steps) || 0;
  const configuredResume = Number(cfg.resume_step);
  const resumeStep = Number.isFinite(configuredResume)
    ? configuredResume : (tr.length ? tr[0].step - 1 : 0);
  const totalAbs = total ? resumeStep + total : 0;
  const done = Math.max(0, last.step - resumeStep);
  el("bar").style.width = (total ? Math.min(100, 100 * done / total) : 0) + "%";
  el("s_step").textContent =
    `${last.step}${totalAbs ? "/" + totalAbs : ""}`;
  el("s_tokens").textContent = fmtTokens(last.tokens || 0);
  const rates = tr.slice(-10).map(e => e.s_per_step)
    .filter(v => typeof v === "number" && isFinite(v) && v > 0);
  const stepAvg = rates.length
    ? rates.reduce((a, b) => a + b, 0) / rates.length : null;
  const remaining = total ? Math.max(0, total - done) : 0;
  const estimate = stepAvg != null && remaining ? stepAvg * remaining : null;
  const eta = terminal || (total && remaining === 0) ? 0
    : (live || st === "paused") ? estimate : null;
  el("s_eta").textContent = eta == null ? "-" : fmtProgressDur(eta);
  const firstDt = tr[0].s_per_step;
  const start = tr[0].t -
    (typeof firstDt === "number" && isFinite(firstDt) && firstDt > 0 ? firstDt : 0);
  const skew = isFinite(metrics.now) ? metrics.now - Date.now()/1000 : 0;
  const nowApprox = Date.now()/1000 + skew;
  const elapsedEnd = live ? Math.max(last.t, nowApprox) : last.t;
  const elapsed = elapsedEnd - start;
  el("s_elap").textContent = isFinite(elapsed) ? fmtProgressDur(elapsed) : "-";
  el("s_lr").textContent = last.lr.toExponential(1);
  el("s_rss").textContent =
    tr.reduce((a, e) => Math.max(a, e.rss_gib || 0), 0).toFixed(2) + " GiB";
  let samp = null;
  for (let i = ev.length - 1; i >= 0 && !samp; i--)
    if (ev[i].split === "sample") samp = ev[i];
  el("last_sample").textContent =
    samp ? `sample @${samp.step}: ${samp.sample}` : "";
  el("tbl").tBodies[0].innerHTML = tr.slice(-15).reverse().map(e =>
    `<tr><td>${e.step}</td><td>${e.ce.toFixed(3)}</td><td>${e.aux.toFixed(3)}</td>` +
    `<td>${e.s_per_step.toFixed(2)}</td><td>${Math.round(e.tok_s)}</td>` +
    `<td>${(e.rss_gib || 0).toFixed(2)}</td></tr>`).join("");
}


let settingsFilled = false;
let quitting = false;
let refreshInflight = false;
async function refresh() {
  if (quitting || refreshInflight || REPLAY_TIMER !== null) return;
  refreshInflight = true;
  try {
    let hub, metrics;
    try {
      [hub, metrics] = await Promise.all([
        fetch("/hub", {cache: "no-store"}).then(r => r.json()),
        fetch(VIEW ? `/metrics?run=${encodeURIComponent(VIEW)}` : "/metrics",
              {cache: "no-store"}).then(r => r.json())
      ]);
    } catch (e) {
      el("subtitle").textContent = "server unreachable";
      return;
    }
    if (REPLAY_TIMER !== null) return;
    HUB = hub;
    if (!VIEW) {
      VIEW = hub.active_run || metrics.run ||
             (metrics.config ? metrics.config.run_name : null) || null;
    }
    // preset select options: rebuild when the inventory changes (new user
    // presets saved from the dashboard appear without a server restart)
    const pkeys = (hub.presets || ["spec", "spec32", "demo"]).join(",");
    const pkeyList = pkeys.split(",");
    for (const id of ["f_preset", "f_train_preset"]) {
      const sel = el(id);
      if (!sel || sel.dataset.pkeys === pkeys) continue;
      const cur = sel.value || currentPreset() || pkeyList[0];
      sel.innerHTML = pkeyList.map(p =>
        `<option value="${p}">${p}</option>`).join("");
      if (pkeyList.includes(cur)) sel.value = cur;
      sel.dataset.pkeys = pkeys;
    }
    const chosen = currentPreset();
    for (const id of ["f_preset", "f_train_preset"]) {
      const sel = el(id);
      if (sel && pkeyList.includes(chosen) && sel.value !== chosen) sel.value = chosen;
    }
    const editablePreset = (hub.user_presets || []).includes(chosen);
    const saveBtn = el("b_updatepreset");
    if (saveBtn) saveBtn.disabled = !editablePreset;
    const delBtn = el("b_delpreset");
    if (delBtn) delBtn.disabled = !editablePreset;
    const dl = el("ckpts");
    if (dl && String(dl.children.length) !== String((hub.checkpoints || []).length)) {
      dl.innerHTML = "";
      for (const c of hub.checkpoints || []) {
        const o = document.createElement("option"); o.value = c;
        dl.appendChild(o);
      }
    }
    // dataset select options: rebuild when the inventory changes, preserving
    // the current selection
    const datasets = hub.datasets || {};
    const dsel = el("f_dataset");
    const dkeys = Object.keys(datasets);
    const dsig = dkeys.map(n => `${n}:${datasets[n]?.incomplete ? 1 : 0}`).join(",");
    if (dsel.dataset.keys !== dsig) {
      const cur = dsel.value;
      dsel.innerHTML = dkeys.map(n => {
        const inc = datasets[n]?.incomplete ? " [incomplete]" : "";
        const label = (n === "processed" ? "processed (legacy)" : n.replace("datasets/", "")) + inc;
        return `<option value="${n}">${label}</option>`;
      }).join("");
      if (cur && dkeys.includes(cur)) dsel.value = cur;
      dsel.dataset.keys = dsig;
    }
    updateDatasetInfo();
    refreshArchUI();
    if (!settingsFilled && hub.last_settings && Object.keys(hub.last_settings).length) {
      fillSettingsOnce(hub); settingsFilled = true; fetchSummary();
    } else if (SUMMARY === null && !summaryAttempted) {
      fetchSummary();
    }
    if (hub.active_run && hub.active_run !== lastActiveRun) {
      // a new run just launched: follow it even if it already exited, so an
      // early failure is visible instead of a stale previously-watched run
      stopReplay();
      VIEW = hub.active_run;
    } else if (hub.active_run && hub.busy && VIEW !== hub.active_run) {
      stopReplay();
      VIEW = hub.active_run;
    }
    lastActiveRun = hub.active_run;
    try {
      updateControls(hub, metrics);
      fillModelInfo(hub, metrics);
      if (activeTab === "create") refreshCreateStatus();
      updateCharts(metrics);
    } catch (e) {
      el("subtitle").textContent = "render error: " + e;
      console.error(e);
    }
    if (ppTab) fetchPreproc();  // keep status/log live while the tab is open
  } finally {
    refreshInflight = false;
  }
}

function flashMsg(text) {
  const msg = el("ctl_msg");
  msg.textContent = text;
  setTimeout(() => { const m = el("ctl_msg"); if (m) m.textContent = ""; }, 5000);
}
async function post(path, body) {
  let result = null;
  try {
    const r = await fetch(path, {method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body || {})});
    const out = await r.json();
    result = out;
    flashMsg(out.ok ? (out.action ? `'${out.action}' sent`
                    : out.message || "ok")
                    : (out.error || out.message || `HTTP ${r.status}`));
  } catch (e) { flashMsg("failed: " + e); }
  refresh();
  return result;
}

function numOrNull(id) {
  const v = el(id).value.trim();
  return v === "" || isNaN(+v) ? null : +v;
}
function ssdSettings() {
  return { sticky_loss_coef: numOrNull("f_sticky"),
           sticky_anchor_coef: numOrNull("f_anchor"),
           sticky_window: numOrNull("f_stickywin"),
           prerouter_loss_coef: numOrNull("f_prer"),
            cache_experts: numOrNull("f_cache"),
            telemetry_detail: el("f_telemetry").value,
            telemetry_every: numOrNull("f_televery"),
            telemetry_grad_samples: numOrNull("f_telegrad"),
            telemetry_attn_tokens: numOrNull("f_teleattn"),
            rms_norm: el("f_rms").value === "" ? null : +el("f_rms").value,

           shared_expert_gate: el("f_shexgate").value === "" ? null : +el("f_shexgate").value,
           attn_out_bias: el("f_attnbias").value === "" ? null : +el("f_attnbias").value,
           expert_renorm: el("f_renorm").value === "" ? null : +el("f_renorm").value };
}
function presetFormSettings() {
  const a = getArch();
  return {...ssdSettings(),
          ...Object.fromEntries(ARCH_KEYS.map(k => [k, a[k] ?? null])),
          ...Object.fromEntries(ARCH_STRING_KEYS.map(k => [k, a[k] ?? null]))};
}
el("b_start").onclick = () => {
  const mismatch = vocabMismatch();
  if (mismatch) {
    flashMsg(`vocab mismatch: run ${mismatch.vv}, dataset ${mismatch.dv}`);
    return;
  }
  const a = getArch();
  post("/start", {
    preset: currentPreset(),
    dataset: el("f_dataset").value,
    run_name: el("f_run_name").value,
    steps: +el("f_steps").value,
    batch_size: +el("f_batch").value,
    block_size: +el("f_block").value,
    lr: +el("f_lr").value,
    warmup_steps: +el("f_warmup").value,
    weight_decay: +el("f_wd").value,
    adam_states: el("f_states").value,
    device: el("f_device").value,
    eval_every: +el("f_eval").value,
    save: el("f_save").checked,
    resume: el("f_resume").value.trim() || null,
    min_lr_ratio: +el("f_minlr").value,
    rope_scale: numOrNull("f_ropescale"),
    z_loss_coef: numOrNull("f_zcoef"),
    aux_loss_coef: numOrNull("f_auxcoef"),
    dropout: numOrNull("f_dropout"),
    ce_chunk: numOrNull("f_cechunk"),
    seed: numOrNull("f_seed"),
    amp: el("f_amp").value,
    grad_ckpt: el("f_gradckpt").checked,
    eval_batches: +el("f_evalb").value,
    sample_every: +el("f_sample").value,
    save_every: +el("f_saveevery").value,
    spike_factor: +el("f_spike").value,
    ...ssdSettings(),
    ...Object.fromEntries(ARCH_KEYS.map(k => [k, a[k] ?? null])),
    ...Object.fromEntries(ARCH_STRING_KEYS.map(k => [k, a[k] ?? null])),
  });
};
el("b_savepreset").onclick = () => {
  const name = prompt("New preset name (lowercase letters, digits, '-' or '_'):");
  if (!name || !name.trim()) return;
  post("/preset", {name: name.trim(), base: currentPreset(),
                   settings: presetFormSettings()});
};
el("b_updatepreset").onclick = async () => {
  const name = currentPreset();
  if (!name || !confirm(`Overwrite preset '${name}' with the current architecture values?`)) return;
  const out = await post("/preset", {action: "update", name, base: name,
                                     settings: presetFormSettings()});
  if (out && out.ok) await fetchSummary(true);
};
el("b_delpreset").onclick = async () => {

  const name = currentPreset();
  if (!name || !confirm(`Delete preset '${name}'? Runs and checkpoints are kept.`)) return;
  const out = await post("/preset", {action: "delete", name});
  if (out && out.ok) {
    const fallback = ((HUB && HUB.presets) || []).find(p => p !== name) || "spec32";
    setPreset(fallback);
  }
};
el("b_pause").onclick = () =>
  post("/control", {action: el("b_pause").textContent === "Resume" ? "resume" : "pause"});
el("b_save").onclick = () => post("/control", {action: "save"});
el("b_stop").onclick = () => {
  if (confirm("Stop training? The current step finishes and a checkpoint is saved."))
    post("/control", {action: "stop"});
};
el("b_quit").onclick = () => {
  if (!confirm("Quit the dashboard server? Training runs are detached and keep running unwatched."))
    return;
  quitting = true;
  post("/control", {action: "quit"}).then(() => {
    const m = el("ctl_msg");
    if (m) m.textContent = "dashboard server quit - you can close this tab";
    setTimeout(() => document.body.innerHTML =
      '<div class="sub" style="padding:2em">dashboard server quit - close this tab</div>', 1500);
  });
};
el("f_preset").onchange = () => setPreset(el("f_preset").value);
el("f_train_preset").onchange = () => setPreset(el("f_train_preset").value);
const LIVE_ARCH_IDS = ARCH_IDS.concat(ARCH_STRING_IDS,
  ["f_rms","f_shexgate","f_attnbias","f_renorm"]);
for (const id of LIVE_ARCH_IDS) {
  el(id).addEventListener("input", refreshArchUI);
  el(id).addEventListener("change", refreshArchUI);
}
for (const id of ARCH_IDS) el(id).addEventListener("input", scheduleSummary);
for (const id of ARCH_STRING_IDS) el(id).addEventListener("change", scheduleSummary);
for (const id of ["f_rms","f_shexgate","f_attnbias","f_renorm"])
  el(id).addEventListener("change", scheduleSummary);
for (const id of LIVE_ARCH_IDS.concat(["f_block"])) {
  el(id).addEventListener("input", () => scheduleQuickTuningSync(false));
  el(id).addEventListener("change", () => scheduleQuickTuningSync(false));
}
for (const id of ["f_preset","f_train_preset"])
  el(id).addEventListener("change", () => scheduleQuickTuningSync(true));
for (const id of ["f_model_family","f_mixer_type","f_dense_target"]) {
  el(id).addEventListener("change", () => {
    applyFamilyMixerCoupling();
    applyCompatTarget();
    refreshArchUI();
    scheduleSummary();
  });
}
el("f_compat_target").addEventListener("change", () => {
  applyCompatTarget();
  refreshArchUI();
  scheduleSummary();
});
refreshArchUI();
el("f_resume").addEventListener("input", scheduleSummary);
el("f_device").addEventListener("change", () => { if (HUB) renderDeviceInfo(HUB); });
el("f_dataset").onchange = syncVocabFromDataset;
el("f_vocab").addEventListener("input", syncDatasetFromVocab);
bindDiag();
document.addEventListener('DOMContentLoaded', () => { try { bpV2BindOnce(); } catch(e) { console.error(e); } });

// ---- Top-level tabs -------------------------------------------------------
let activeTab = "training";
let ppTab = false;
let BP = null;
let BP_QT = null;
let bpDirty = false;
let bpPositions = {};
let bpCards = {};
let bpDrag = null;
let bpRedrawQueued = false;
let bpQtSyncTimer = null;
const BP_OP_PORTS = __BP_PORT_REGISTRY__;
const BP_CONFIG_SCHEMA = __BP_CONFIG_SCHEMA__;
function bpPortNames(ports) {
  return (ports || []).map(p => typeof p === "string" ? p : p.name);
}
function bpPortSpec(ports, name) {
  return (ports || []).find(p => (typeof p === "string" ? p : p.name) === name) || null;
}
function bpNodePorts(node) {
  return BP_OP_PORTS[node && node.type] || {inputs: [], outputs: []};
}
function bpEdgeEndpoints(edge) {
  return {from: edge.from_node ?? edge.source,
          fromPort: edge.from_port ?? edge.source_port,
          to: edge.to_node ?? edge.target,
          toPort: edge.to_port ?? edge.target_port};
}
function bpEdgeIsValid(edge) {
  const ends = bpEdgeEndpoints(edge);
  const from = (BP && BP.nodes || []).find(n => n.id === ends.from);
  const to = (BP && BP.nodes || []).find(n => n.id === ends.to);
  if (!from || !to) return false;
  const source = bpPortSpec(bpNodePorts(from).outputs, ends.fromPort);
  const target = bpPortSpec(bpNodePorts(to).inputs, ends.toPort);
  if (!source || !target) return false;
  return source.valueType === target.valueType ||
    source.valueType === "any" || target.valueType === "any";
}
function bpGraphLoad() {
  try {
    const bp = JSON.parse(el("bp_json").value);
    if (!bp || typeof bp !== "object" || Array.isArray(bp))
      throw new Error("blueprint must be an object");
    BP = bp;
    bpDirty = false;
    return bp;
  } catch (e) {
    BP = null;
    bpDirty = false;
    bpGraphSetDisabled(true);
    bpGraphWarn("invalid or missing blueprint JSON; edit the textarea");
    bpShow({ok: false, error: "invalid blueprint JSON: " + e.message});
    return null;
  }
}
function bpGraphApply(bp) {
  BP = bp;
  BP.nodes = BP.nodes || [];
  BP.edges = BP.edges || [];
  bpDirty = false;
  el("bp_json").value = JSON.stringify(BP, null, 2);
  bpGraphRender();
  return BP;
}
function bpGraphSelect(sel, values, current) {
  if (!sel) return;
  sel.innerHTML = values.map(v => `<option value="${esc(v)}">${esc(v)}</option>`).join("");
  sel.value = values.includes(current) ? current : (values[0] ?? "");
}
function bpGraphSetDisabled(disabled) {
  ["bp_graph_op", "bp_graph_add", "bp_graph_clear", "bp_edge_from",
   "bp_edge_from_port", "bp_edge_to", "bp_edge_to_port", "bp_edge_add"
  ].forEach(id => {
    const control = el(id);
    if (control) control.disabled = !!disabled;
  });
}
function bpGraphWarn(message) {
  const nodesEl = el("bp_graph_nodes");
  if (nodesEl) nodesEl.textContent = message;
  const edgeList = el("bp_edge_list");
  if (edgeList) edgeList.textContent = message;
  const svg = el("bp_graph_edges");
  if (svg) svg.innerHTML = "";
}
function bpEffectiveNLayers(bp) {
  const candidates = [];
  const overrides = (bp.compiled || {}).arch_overrides || {};
  candidates.push(overrides.n_layer);
  const core = (bp.nodes || []).find(n => n.type === "Core" || n.id === "core");
  if (core && core.config) candidates.push(core.config.n_layer);
  const fLayers = el("f_layers");
  if (fLayers && String(fLayers.value).trim() !== "") candidates.push(+fLayers.value);
  const base = bp.base_preset;
  if (HUB && HUB.summaries && base && HUB.summaries[base])
    candidates.push(HUB.summaries[base].n_layer);
  for (const raw of candidates) {
    const n = Number(raw);
    if (Number.isInteger(n) && n > 0) return n;
  }
  return BP_MAX_N_LAYER;
}
function bpGraphMoveNode(id, x, y) {
  const bp = bpGraphLoad();
  if (!bp) return null;
  const node = (bp.nodes || []).find(n => n.id === id);
  if (!node) return null;
  node.position = {x: Math.round(x), y: Math.round(y)};
  return bpGraphApply(bp);
}
function bpGraphDeleteNode(id) {
  const bp = bpGraphLoad();
  if (!bp) return null;
  bp.nodes = (bp.nodes || []).filter(n => n.id !== id);
  bp.edges = (bp.edges || []).filter(e => {
    const ends = bpEdgeEndpoints(e);
    return ends.from !== id && ends.to !== id;
  });
  return bpGraphApply(bp);
}
function bpGraphAddNode() {
  const bp = bpGraphLoad();
  if (!bp) return null;
  const sel = el("bp_graph_op");
  const type = sel ? sel.value : "Core";
  if (!BP_OP_PORTS[type]) {
    bpShow({ok: false, error: "unknown graph op: " + type});
    return null;
  }
  bp.nodes = bp.nodes || [];
  let n = bp.nodes.length + 1;
  let id = `bp-graph-${n}`;
  while (bp.nodes.some(node => node.id === id)) id = `bp-graph-${++n}`;
  const config = {};
  if (type === "Transformer Block") {
    const used = new Set();
    (bp.nodes || []).forEach(node => {
      if (node.type !== "Transformer Block" || !node.config) return;
      const index = Number(node.config.index);
      if (Number.isInteger(index)) used.add(index);
    });
    const nLayer = bpEffectiveNLayers(bp);
    let index = -1;
    for (let i = 0; i < nLayer; i++) {
      if (!used.has(i)) { index = i; break; }
    }
    if (index < 0) {
      bpShow({ok: false, error: "no free Transformer Block index; n_layer=" + nLayer});
      return null;
    }
    config.index = index;
  }
  if (type === "Parallel Mixer") config.combine = "add";
  bp.nodes.push({id: id, type: type, config: config,
                 position: {x: 40 + (bp.nodes.length % 4) * 220,
                            y: 40 + Math.floor(bp.nodes.length / 4) * 150}});
  return bpGraphApply(bp);
}
function bpRefreshEdgeSelectors() {
  if (!BP) return;
  const nodes = BP.nodes || [];
  const fromNodes = nodes.filter(n => bpPortNames(bpNodePorts(n).outputs).length);
  const toNodes = nodes.filter(n => bpPortNames(bpNodePorts(n).inputs).length);
  bpGraphSelect(el("bp_edge_from"), fromNodes.map(n => n.id), el("bp_edge_from").value);
  const fromNode = fromNodes.find(n => n.id === el("bp_edge_from").value) || fromNodes[0];
  bpGraphSelect(el("bp_edge_from_port"),
    fromNode ? bpPortNames(bpNodePorts(fromNode).outputs) : [],
    el("bp_edge_from_port").value);
  bpGraphSelect(el("bp_edge_to"), toNodes.map(n => n.id), el("bp_edge_to").value);
  const toNode = toNodes.find(n => n.id === el("bp_edge_to").value) || toNodes[0];
  bpGraphSelect(el("bp_edge_to_port"),
    toNode ? bpPortNames(bpNodePorts(toNode).inputs) : [],
    el("bp_edge_to_port").value);
}
function bpGraphAddEdge() {
  const bp = bpGraphLoad();
  if (!bp) return null;
  bpRefreshEdgeSelectors();
  const from = el("bp_edge_from").value;
  const fromPort = el("bp_edge_from_port").value;
  const to = el("bp_edge_to").value;
  const toPort = el("bp_edge_to_port").value;
  if (!from || !to || !fromPort || !toPort) return null;
  const fromNode = (bp.nodes || []).find(n => n.id === from);
  const toNode = (bp.nodes || []).find(n => n.id === to);
  if (!fromNode || !toNode ||
      !bpPortSpec(bpNodePorts(fromNode).outputs, fromPort) ||
      !bpPortSpec(bpNodePorts(toNode).inputs, toPort)) {
    bpShow({ok: false, error: "invalid edge endpoints or ports"});
    return null;
  }
  bp.edges = bp.edges || [];
  const duplicate = bp.edges.some(e => {
    const ends = bpEdgeEndpoints(e);
    return ends.from === from && ends.fromPort === fromPort &&
           ends.to === to && ends.toPort === toPort;
  });
  if (duplicate) {
    bpShow({ok: false, error: "edge already exists"});
    return null;
  }
  const targetPort = bpPortSpec(bpNodePorts(toNode).inputs, toPort);
  if (!targetPort.repeatable && bp.edges.some(e => {
    const ends = bpEdgeEndpoints(e);
    return ends.to === to && ends.toPort === toPort;
  })) {
    bpShow({ok: false, error: `input port ${to}.${toPort} is already connected`});
    return null;
  }
  bp.edges.push({from_node: from, from_port: fromPort,
                  to_node: to, to_port: toPort});
  return bpGraphApply(bp);
}
function bpGraphDeleteEdge(index) {
  const bp = bpGraphLoad();
  if (!bp) return null;
  bp.edges = (bp.edges || []).filter((_, i) => i !== index);
  return bpGraphApply(bp);
}
function bpGraphClear() {
  const bp = bpGraphLoad();
  if (!bp) return null;
  const ids = new Set((bp.nodes || []).filter(n =>
    String(n.id).startsWith("bp-graph-")).map(n => n.id));
  bp.nodes = (bp.nodes || []).filter(n => !ids.has(n.id));
  bp.edges = (bp.edges || []).filter(e => {
    const ends = bpEdgeEndpoints(e);
    return !ids.has(ends.from) && !ids.has(ends.to);
  });
  return bpGraphApply(bp);
}
function bpGraphRedrawEdges() {
  const svg = el("bp_graph_edges");
  if (!svg || !BP) return;
  svg.innerHTML = "";
  const nodes = BP.nodes || [];
  const point = (nodeId, port, output) => {
    const node = nodes.find(n => n.id === nodeId);
    const pos = bpPositions[nodeId] || {x: 20, y: 20};
    const ports = bpNodePorts(node);
    const list = bpPortNames(output ? ports.outputs : ports.inputs);
    const offset = Math.max(0, list.indexOf(port)) * 14 + 24;
    return {x: pos.x + (output ? 180 : 0), y: pos.y + offset};
  };
  (BP.edges || []).forEach(edge => {
    const ends = bpEdgeEndpoints(edge);
    if (!bpPositions[ends.from] || !bpPositions[ends.to]) return;
    const a = point(ends.from, ends.fromPort, true);
    const b = point(ends.to, ends.toPort, false);
    const valid = bpEdgeIsValid(edge);
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", `M ${a.x} ${a.y} L ${b.x} ${b.y}`);
    path.setAttribute("stroke", valid ? "#6ce" : "#f66");
    path.setAttribute("stroke-dasharray", valid ? "" : "6 4");
    path.setAttribute("stroke-width", "2");
    path.setAttribute("fill", "none");
    path.setAttribute("aria-label", valid ? "valid edge" : "invalid edge");
    svg.appendChild(path);
  });
}
function bpScheduleRedraw() {
  if (bpRedrawQueued) return;
  bpRedrawQueued = true;
  const run = () => { bpRedrawQueued = false; bpGraphRedrawEdges(); };
  if (typeof requestAnimationFrame === "function") requestAnimationFrame(run);
  else run();
}
function bpIsButtonTarget(ev) {
  return !!(ev && ev.target && String(ev.target.tagName).toUpperCase() === "BUTTON");
}
function bpStartDrag(nodeId, ev) {
  if (bpIsButtonTarget(ev) || bpDrag) return;
  if (ev && ev.button !== undefined && ev.button !== 0) return;
  const pos = bpPositions[nodeId] || {x: 0, y: 0};
  const card = bpCards[nodeId];
  bpDrag = {id: nodeId, pointerId: ev && ev.pointerId,
            startX: ev && ev.clientX, startY: ev && ev.clientY,
            startPos: {x: pos.x, y: pos.y}, currentPos: {x: pos.x, y: pos.y},
            card: card};
  if (card && card.setPointerCapture && ev && ev.pointerId !== undefined) {
    try { card.setPointerCapture(ev.pointerId); } catch (e) {}
  }
  if (ev && ev.preventDefault) ev.preventDefault();
}
function bpMoveDrag(ev) {
  if (!bpDrag || !ev) return;
  if (bpDrag.pointerId !== undefined && ev.pointerId !== undefined &&
      bpDrag.pointerId !== ev.pointerId) return;
  const x = Math.round(bpDrag.startPos.x + ev.clientX - bpDrag.startX);
  const y = Math.round(bpDrag.startPos.y + ev.clientY - bpDrag.startY);
  bpDrag.currentPos = {x: x, y: y};
  bpPositions[bpDrag.id] = {x: x, y: y};
  if (bpDrag.card) {
    bpDrag.card.style.left = `${x}px`;
    bpDrag.card.style.top = `${y}px`;
  }
  bpScheduleRedraw();
}
function bpEndDrag(ev, commit) {
  if (!bpDrag) return;
  if (ev && bpDrag.pointerId !== undefined && ev.pointerId !== undefined &&
      bpDrag.pointerId !== ev.pointerId) return;
  const drag = bpDrag;
  bpDrag = null;
  if (drag.card && drag.card.releasePointerCapture && drag.pointerId !== undefined) {
    try { drag.card.releasePointerCapture(drag.pointerId); } catch (e) {}
  }
  if (commit) {
    bpGraphMoveNode(drag.id, drag.currentPos.x, drag.currentPos.y);
    return;
  }
  bpPositions[drag.id] = {x: drag.startPos.x, y: drag.startPos.y};
  if (drag.card) {
    drag.card.style.left = `${drag.startPos.x}px`;
    drag.card.style.top = `${drag.startPos.y}px`;
  }
  bpScheduleRedraw();
}
function bpCancelDrag() { bpEndDrag(null, false); }
function bpRenderEdgeList() {
  const edgeList = el("bp_edge_list");
  if (!edgeList) return;
  edgeList.innerHTML = "";
  const edges = (BP && BP.edges) || [];
  if (!edges.length) {
    edgeList.textContent = "No edges";
    return;
  }
  edges.forEach((edge, index) => {
    const ends = bpEdgeEndpoints(edge);
    const row = document.createElement("div");
    const label = document.createElement("span");
    label.textContent = `${index}: ${ends.from}.${ends.fromPort} -> ${ends.to}.${ends.toPort}` +
      (bpEdgeIsValid(edge) ? "" : " (invalid)");
    const remove = document.createElement("button");
    remove.textContent = "Remove";
    remove.dataset.edgeIndex = String(index);
    remove.setAttribute("aria-label", `Remove edge ${index}`);
    row.appendChild(label);
    row.appendChild(remove);
    edgeList.appendChild(row);
  });
}
function bpGraphRender() {
  if (bpDirty) bpGraphLoad();
  const nodesEl = el("bp_graph_nodes");
  if (!nodesEl) return;
  nodesEl.innerHTML = "";
  bpPositions = {};
  bpCards = {};
  bpDrag = null;
  const svg = el("bp_graph_edges");
  if (svg) svg.innerHTML = "";
  if (!BP) {
    bpGraphSetDisabled(true);
    bpGraphWarn("invalid or missing blueprint JSON; edit the textarea");
    return;
  }
  const nodes = BP.nodes || [];
  const edgeCount = (BP.edges || []).length;
  if (nodes.length > BP_UI_NODE_LIMIT || edgeCount > BP_UI_EDGE_LIMIT) {
    bpGraphSetDisabled(true);
    const message = `graph too large for visual editor; edit JSON only`
      + ` (${nodes.length} nodes, ${edgeCount} edges; limits `
      + `${BP_UI_NODE_LIMIT}/${BP_UI_EDGE_LIMIT})`;
    bpGraphWarn(message);
    return;
  }
  bpGraphSetDisabled(false);
  nodes.forEach((node, i) => {
    const pos = node.position || {x: 40 + (i % 4) * 220,
                                  y: 40 + Math.floor(i / 4) * 150};
    bpPositions[node.id] = {x: pos.x, y: pos.y};
    const card = document.createElement("div");
    card.className = "bp-node";
    card.dataset.node = node.id;
    card.tabIndex = 0;
    card.setAttribute("tabindex", "0");
    card.setAttribute("aria-label", `Node ${node.id}: ${node.type}`);
    card.style.position = "absolute";
    card.style.left = `${pos.x}px`;
    card.style.top = `${pos.y}px`;
    card.style.width = "180px";
    card.style.padding = "6px";
    card.style.border = "1px solid #57a";
    card.style.background = "#182031";
    card.style.borderRadius = "4px";
    card.style.color = "#dfe";
    const ports = bpNodePorts(node);
    const indexText = node.type === "Transformer Block" && node.config &&
      node.config.index !== undefined ? `<br>index: ${esc(node.config.index)}` : "";
    card.innerHTML = `<strong>${esc(node.id)}</strong><br>${esc(node.type)}` +
      indexText +
      `<br>in: ${esc(bpPortNames(ports.inputs).join(", ") || "-")}` +
      `<br>out: ${esc(bpPortNames(ports.outputs).join(", ") || "-")}`;
    const del = document.createElement("button");
    del.textContent = "x";
    del.setAttribute("aria-label", `Delete node ${node.id}`);
    del.onclick = () => bpGraphDeleteNode(node.id);
    card.appendChild(del);
    card.addEventListener("pointerdown", ev => bpStartDrag(node.id, ev));
    card.addEventListener("pointermove", ev => bpMoveDrag(ev));
    card.addEventListener("pointerup", ev => bpEndDrag(ev, true));
    card.addEventListener("pointercancel", ev => bpEndDrag(ev, false));
    card.addEventListener("keydown", ev => {
      if (bpIsButtonTarget(ev)) return;
      const step = ev.shiftKey ? 20 : 5;
      const moves = {ArrowLeft: [-step, 0], ArrowRight: [step, 0],
                     ArrowUp: [0, -step], ArrowDown: [0, step]};
      const delta = moves[ev.key];
      if (!delta) return;
      if (ev.preventDefault) ev.preventDefault();
      const current = bpPositions[node.id] || {x: pos.x, y: pos.y};
      bpGraphMoveNode(node.id, current.x + delta[0], current.y + delta[1]);
      const movedCard = bpCards[node.id];
      if (movedCard && movedCard.focus) movedCard.focus();
    });
    bpCards[node.id] = card;
    nodesEl.appendChild(card);
  });
  bpGraphRedrawEdges();
  bpRefreshEdgeSelectors();
  bpRenderEdgeList();
}
el("bp_graph_add").onclick = () => bpGraphAddNode();
el("bp_graph_clear").onclick = () => bpGraphClear();
el("bp_edge_add").onclick = () => bpGraphAddEdge();
el("bp_edge_from").addEventListener("change", () => bpRefreshEdgeSelectors());
el("bp_edge_to").addEventListener("change", () => bpRefreshEdgeSelectors());
el("bp_edge_list").addEventListener("click", ev => {
  const target = ev && ev.target;
  if (!target || String(target.tagName).toUpperCase() !== "BUTTON") return;
  const index = target.dataset && target.dataset.edgeIndex;
  if (index === undefined) return;
  bpGraphDeleteEdge(Number(index));
});
el("bp_json").addEventListener("input", () => { bpDirty = true; });
document.addEventListener("keydown", ev => {
  if (ev && ev.key === "Escape" && bpDrag) bpCancelDrag();
});

const BP_V2_KEY = "blueprint_editor_v2";
const BP_V2_SNAP = 20;
let bpV2Enabled = false;
let bpV2Zoom = 1;
let bpV2Pan = {x: 0, y: 0};
let bpV2Selection = [];
let bpV2Clipboard = null;
let bpV2Connect = null;
let bpV2History = [];
let bpV2HistoryIndex = -1;
let bpV2Snap = true;
let bpV2ShowJson = false;
let bpV2Errors = [];
let bpV2Dirty = false;
const BP_V2_GROUPS = [
  {name: "Base", ops: ["Preset/Base", "Core", "Validation", "Validation Node", "Export Target"]},
  {name: "Attention/Mixer", ops: ["Attention", "Attention Mixer", "Mamba Mixer", "Parallel Mixer", "Sequence Mixer"]},
  {name: "FFN/MoE", ops: ["Dense FFN", "Routed MoE", "Shared Expert", "Big Experts"]},
  {name: "Model/Layout", ops: ["Model Family", "Norm/RoPE/Export Semantics", "SSD Locality"]},
  {name: "Graph", ops: ["Transformer Block", "Block Stack", "Input"]},
];
const BP_HELP = __BP_HELP_REGISTRY__;
function bpV2AllOps() {
  const listed = new Set(BP_V2_GROUPS.flatMap(g => g.ops));
  const rest = Object.keys(BP_OP_PORTS || {}).filter(op => !listed.has(op)).sort();
  return rest.length ? BP_V2_GROUPS.concat([{name:"Other", ops: rest}]) : BP_V2_GROUPS;
}
function bpV2ReadEnabled() {
  try { return localStorage.getItem(BP_V2_KEY) !== "0"; } catch (e) { return true; }
}
function bpV2WriteEnabled(v) {
  try { localStorage.setItem(BP_V2_KEY, v ? "1" : "0"); } catch (e) {}
}
function bpV2SetEnabled(v) {
  bpV2Enabled = !!v;
  bpV2WriteEnabled(bpV2Enabled);
  const shell = el("bp_v2_shell");
  const legacy = el("bp_legacy_editor");
  if (shell) shell.style.display = bpV2Enabled ? "" : "none";
  if (legacy) legacy.style.display = bpV2Enabled ? "none" : "";
  const toggle = el("bp_v2_toggle");
  if (toggle) toggle.checked = bpV2Enabled;
  if (bpV2Enabled) { bpV2EnsureDoc(); bpV2Render(); }
}
function bpV2EnsureDoc() {
  if (!BP) {
    const parsed = bpGraphLoad();
    if (!parsed) bpSend({action:"new", name: el("bp_name").value.trim() || "ssd-blueprint", preset: el("bp_base").value || currentPreset()});
  }
}
function bpV2Clone(x) { return JSON.parse(JSON.stringify(x)); }
function bpV2EnsureHistoryBaseline() {
  if (!BP || bpV2History.length) return;
  bpV2History.push(bpV2Clone({bp: BP, selection: bpV2Selection}));
  bpV2HistoryIndex = 0;
}
function bpV2PushHistory(label) {
  if (!BP) return;
  const snap = bpV2Clone({bp: BP, selection: bpV2Selection});
  bpV2History = bpV2History.slice(0, bpV2HistoryIndex + 1);
  bpV2History.push(snap);
  if (bpV2History.length > 100) bpV2History.shift();
  bpV2HistoryIndex = bpV2History.length - 1;
}
function bpV2RestoreHistory(index) {
  const snap = bpV2History[index];
  if (!snap) return;
  BP = bpV2Clone(snap.bp);
  bpV2Selection = (snap.selection || []).slice();
  bpV2HistoryIndex = index;
  bpDirty = true; bpV2Dirty = true;
  bpV2SyncJsonFromDoc();
  bpV2Render();
}
function bpV2Undo() { if (bpV2HistoryIndex > 0) bpV2RestoreHistory(bpV2HistoryIndex - 1); }
function bpV2Redo() { if (bpV2HistoryIndex < bpV2History.length - 1) bpV2RestoreHistory(bpV2HistoryIndex + 1); }
function bpV2MarkDirty() { bpDirty = true; bpV2Dirty = true; const b = el("bp_v2_dirty_badge"); if (b) { b.textContent = "dirty"; b.className = "bp-v2-badge err"; } const s = el("bp_v2_status_dirty"); if (s) s.textContent = "dirty: yes"; }
function bpV2ClearDirty() { bpV2Dirty = false; const b = el("bp_v2_dirty_badge"); if (b) { b.textContent = "clean"; b.className = "bp-v2-badge ok"; } const s = el("bp_v2_status_dirty"); if (s) s.textContent = "dirty: no"; }
function bpV2NodeById(id) { return (BP && BP.nodes || []).find(n => n.id === id); }
function bpV2SelectedNodes() { return (BP && BP.nodes || []).filter(n => bpV2Selection.includes(n.id)); }
function bpV2SetSelection(ids, additive) {
  if (additive) {
    const set = new Set(bpV2Selection);
    ids.forEach(id => { if (set.has(id)) set.delete(id); else set.add(id); });
    bpV2Selection = [...set];
  } else {
    bpV2Selection = ids.slice();
  }
  bpV2Render();
}
function bpV2IsCompatible(fromNode, fromPort, toNode, toPort) {
  const src = bpPortSpec(bpNodePorts(fromNode).outputs, fromPort);
  const dst = bpPortSpec(bpNodePorts(toNode).inputs, toPort);
  if (!src || !dst) return false;
  return src.valueType === dst.valueType || src.valueType === "any" || dst.valueType === "any";
}
function bpV2SnapPos(v) { return bpV2Snap ? Math.round(v / BP_V2_SNAP) * BP_V2_SNAP : Math.round(v); }
function bpV2CanvasPoint(clientX, clientY) {
  const vp = el("bp_v2_canvas_viewport");
  const r = vp.getBoundingClientRect();
  return {x: (clientX - r.left - bpV2Pan.x) / bpV2Zoom, y: (clientY - r.top - bpV2Pan.y) / bpV2Zoom};
}
function bpV2ApplyWorldTransform() {
  const world = el("bp_v2_world");
  if (world) world.style.transform = `translate(${bpV2Pan.x}px,${bpV2Pan.y}px) scale(${bpV2Zoom})`;
  const z = el("bp_v2_status_zoom"); if (z) z.textContent = `zoom: ${Math.round(bpV2Zoom*100)}%`;
}
function bpV2CreateNode(type, pos) {
  if (!BP) bpGraphLoad();
  if (!BP) return null;
  if (!BP_OP_PORTS[type]) return null;
  bpV2PushHistory("create");
  BP.nodes = BP.nodes || [];
  let n = BP.nodes.length + 1; let id = `bp-graph-${n}`;
  while (BP.nodes.some(node => node.id === id)) id = `bp-graph-${++n}`;
  const config = {};
  if (type === "Transformer Block") {
    const used = new Set((BP.nodes || []).filter(node => node.type === "Transformer Block" && node.config && Number.isInteger(Number(node.config.index))).map(node => Number(node.config.index)));
    const nLayer = bpEffectiveNLayers(BP); let index = -1;
    for (let i = 0; i < nLayer; i++) { if (!used.has(i)) { index = i; break; } }
    if (index >= 0) config.index = index;
  }
  if (type === "Parallel Mixer") config.combine = "add";
  const p = pos || {x: 60 + (BP.nodes.length % 4) * 220, y: 60 + Math.floor(BP.nodes.length / 4) * 140};
  BP.nodes.push({id, type, config, position: {x: bpV2SnapPos(p.x), y: bpV2SnapPos(p.y)}});
  bpV2Selection = [id];
  bpV2MarkDirty(); bpV2SyncJsonFromDoc(); bpV2Render(); return id;
}
function bpV2DeleteSelection() {
  if (!BP || !bpV2Selection.length) return;
  bpV2PushHistory("delete");
  const ids = new Set(bpV2Selection);
  BP.nodes = (BP.nodes || []).filter(n => !ids.has(n.id));
  BP.edges = (BP.edges || []).filter(e => { const en = bpEdgeEndpoints(e); return !ids.has(en.from) && !ids.has(en.to); });
  bpV2Selection = [];
  bpV2MarkDirty(); bpV2SyncJsonFromDoc(); bpV2Render();
}
function bpV2DuplicateSelection() {
  if (!BP) return;
  const selected = bpV2SelectedNodes(); if (!selected.length) return;
  bpV2PushHistory("duplicate");
  const idMap = {};
  const created = [];
  for (const node of selected) {
    let n = (BP.nodes || []).length + 1; let id = `${node.id}-copy`;
    while ((BP.nodes || []).some(x => x.id === id)) id = `${node.id}-copy-${n++}`;
    idMap[node.id] = id;
    const copy = bpV2Clone(node);
    copy.id = id;
    copy.position = {x: ((node.position||{}).x || 40) + 30, y: ((node.position||{}).y || 40) + 30};
    BP.nodes.push(copy); created.push(id);
  }
  const selectedSet = new Set(selected.map(n => n.id));
  for (const edge of (BP.edges || [])) {
    const en = bpEdgeEndpoints(edge);
    if (selectedSet.has(en.from) && selectedSet.has(en.to)) {
      BP.edges.push({from_node: idMap[en.from], from_port: en.fromPort, to_node: idMap[en.to], to_port: en.toPort});
    }
  }
  bpV2Selection = created;
  bpV2MarkDirty(); bpV2SyncJsonFromDoc(); bpV2Render();
}
function bpV2CopySelection() {
  const selected = bpV2SelectedNodes(); if (!selected.length) return;
  const ids = new Set(selected.map(n => n.id));
  bpV2Clipboard = {nodes: bpV2Clone(selected), edges: bpV2Clone((BP.edges || []).filter(e => { const en = bpEdgeEndpoints(e); return ids.has(en.from) && ids.has(en.to); }))};
}
function bpV2PasteSelection() {
  if (!BP || !bpV2Clipboard) return;
  bpV2PushHistory("paste");
  const idMap = {}; const created = [];
  for (const node of bpV2Clipboard.nodes || []) {
    let n = (BP.nodes || []).length + 1; let id = `${node.id}-paste`;
    while ((BP.nodes || []).some(x => x.id === id)) id = `${node.id}-paste-${n++}`;
    idMap[node.id] = id;
    const copy = bpV2Clone(node); copy.id = id;
    copy.position = {x: ((node.position||{}).x || 40) + 40, y: ((node.position||{}).y || 40) + 40};
    BP.nodes.push(copy); created.push(id);
  }
  for (const edge of bpV2Clipboard.edges || []) {
    const en = bpEdgeEndpoints(edge);
    if (idMap[en.from] && idMap[en.to]) BP.edges.push({from_node:idMap[en.from], from_port:en.fromPort, to_node:idMap[en.to], to_port:en.toPort});
  }
  bpV2Selection = created; bpV2MarkDirty(); bpV2SyncJsonFromDoc(); bpV2Render();
}
function bpV2AutoLayout() {
  if (!BP) return; bpV2PushHistory("autolayout");
  (BP.nodes || []).forEach((node, i) => { node.position = {x: 40 + (i % 4) * 240, y: 40 + Math.floor(i / 4) * 160}; });
  bpV2MarkDirty(); bpV2SyncJsonFromDoc(); bpV2Render();
}
function bpV2FitView() {
  if (!BP || !(BP.nodes || []).length) { bpV2Zoom = 1; bpV2Pan = {x:0,y:0}; bpV2ApplyWorldTransform(); return; }
  let minX=Infinity,minY=Infinity,maxX=-Infinity,maxY=-Infinity;
  (BP.nodes||[]).forEach((n,i)=>{ const p=n.position||{x:40+(i%4)*220,y:40+Math.floor(i/4)*150}; minX=Math.min(minX,p.x); minY=Math.min(minY,p.y); maxX=Math.max(maxX,p.x+190); maxY=Math.max(maxY,p.y+120); });
  const vp = el("bp_v2_canvas_viewport"); const w = vp.clientWidth || 800; const h = vp.clientHeight || 420;
  const pad = 40; const sx = (w-pad*2)/Math.max(1,maxX-minX); const sy = (h-pad*2)/Math.max(1,maxY-minY);
  bpV2Zoom = Math.max(0.3, Math.min(1.5, Math.min(sx,sy)));
  bpV2Pan = {x: pad - minX*bpV2Zoom, y: pad - minY*bpV2Zoom};
  bpV2ApplyWorldTransform();
}
function bpV2ToggleSnap() { bpV2Snap = !bpV2Snap; const b = el("bp_v2_snap"); if (b) b.textContent = `Snap: ${bpV2Snap ? "on" : "off"}`; }

function bpV2SyncJsonFromDoc() {
  if (!BP) return;
  const ta = el("bp_v2_json"); if (ta) ta.value = JSON.stringify(BP, null, 2);
  el("bp_json").value = JSON.stringify(BP, null, 2);
}
function bpV2LoadJsonToDoc() {
  const ta = el("bp_v2_json"); if (!ta) return;
  try {
    const parsed = JSON.parse(ta.value);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("blueprint must be object");
    bpV2PushHistory("json");
    BP = parsed; bpDirty = true; bpV2MarkDirty(); el("bp_json").value = JSON.stringify(BP, null, 2); bpV2Render();
  } catch (e) { bpShow({ok:false,error:"invalid blueprint JSON: " + e.message}); }
}
function bpV2SetStatusMode(text) { const s = el("bp_v2_status_mode"); if (s) s.textContent = "mode: " + text; }
function bpV2HelpText(v, fallback) {
  if (v === undefined || v === null || v === "") return fallback;
  return String(v);
}
function bpV2NodeHelp(type) {
  const nodes = (BP_HELP && BP_HELP.nodes) || {};
  return nodes[type] || null;
}
function bpV2FieldHelp(type, key) {
  const help = (BP_HELP && BP_HELP.fields) || {};
  const byKey = help[key] || null;
  const node = bpV2NodeHelp(type) || {};
  const override = (node.fields || {})[key] || null;
  return override || byKey;
}
function bpV2PortHelp(portName) {
  const ports = (BP_HELP && BP_HELP.ports) || {};
  return ports[portName] || null;
}
let bpV2TipAnchor = null;
let bpV2TipNode = null;
function bpV2HideTip() {
  const tip = bpV2TipNode; const anchor = bpV2TipAnchor;
  bpV2TipAnchor = null; bpV2TipNode = null;
  if (!tip) return;
  tip.classList.remove("bp-v2-tip-open");
  tip.style.left = ""; tip.style.top = "";
  if (anchor && anchor.isConnected && anchor.appendChild) anchor.appendChild(tip);
  else if (tip.parentNode) tip.parentNode.removeChild(tip);
}
function bpV2ShowTip(anchor) {
  const tip = anchor && anchor.querySelector ? anchor.querySelector(".bp-tip") : null;
  if (!tip) return;
  if (bpV2TipNode && bpV2TipNode !== tip) bpV2HideTip();
  bpV2TipAnchor = anchor; bpV2TipNode = tip;
  if (tip.parentNode !== document.body) document.body.appendChild(tip);
  tip.classList.add("bp-v2-tip-open");
  tip.style.left = "0px"; tip.style.top = "0px";
  const ar = anchor.getBoundingClientRect();
  const tr = tip.getBoundingClientRect();
  const pad = 8; const gap = 6;
  let left = ar.right + gap;
  if (left + tr.width > window.innerWidth - pad) left = ar.left - tr.width - gap;
  if (left < pad) left = pad;
  let top = ar.top;
  if (top + tr.height > window.innerHeight - pad) top = window.innerHeight - pad - tr.height;
  if (top < pad) top = pad;
  tip.style.left = left + "px"; tip.style.top = top + "px";
}
function bpV2HideTipIfIdle() {
  const anchor = bpV2TipAnchor;
  if (!anchor) return;
  const hovered = anchor.matches && anchor.matches(":hover");
  if (hovered || document.activeElement === anchor) return;
  bpV2HideTip();
}
function bpV2NodeConfigSpec(node) {
  return (BP_CONFIG_SCHEMA && BP_CONFIG_SCHEMA[node.type]) || {};
}
function bpV2ConfigDisplayValue(v) {
  if (v === undefined || v === null) return "";
  if (Array.isArray(v)) return JSON.stringify(v);
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}
function bpV2FieldMeta(meta) {
  const bits = [];
  if (meta.default !== undefined && meta.default !== null) bits.push("default: " + bpV2ConfigDisplayValue(meta.default));
  if (meta.min !== undefined && meta.min !== null) bits.push("min: " + bpV2ConfigDisplayValue(meta.min));
  if (meta.max !== undefined && meta.max !== null) bits.push("max: " + bpV2ConfigDisplayValue(meta.max));
  if (meta.type === "list[str]" && meta.choices && meta.choices.length) bits.push("choices: " + meta.choices.map(bpV2ConfigDisplayValue).join(" | "));
  return bits.length ? `<span class="bp-v2-field-meta sub">${esc(bits.join(" · "))}</span>` : "";
}
function bpV2RenderInspector() {
  if (typeof bpV2HideTip === "function") bpV2HideTip();
  const body = el("bp_v2_inspector_body"); if (!body) return;
  const nodes = bpV2SelectedNodes();
  if (nodes.length !== 1) { body.innerHTML = nodes.length ? `${nodes.length} nodes selected.` : "No selection."; return; }
  const node = nodes[0];
  const cfg = node.config || {};
  const spec = bpV2NodeConfigSpec(node);
  const specKeys = Object.keys(spec);
  const unknownKeys = Object.keys(cfg).filter(k => !Object.prototype.hasOwnProperty.call(spec, k));
  const nodeHelp = bpV2NodeHelp(node.type);
  const nodeSummary = bpV2HelpText(nodeHelp && nodeHelp.summary, "No help available for this node type yet.");
  let html = `<div class="sub"><b>${esc(node.id)}</b> (${esc(node.type)})</div>`;
  html += `<div class="sub" style="margin-top:4px">${esc(nodeSummary)}</div>`;
  html += `<label>id</label><input id="bp_v2_ins_id" value="${esc(node.id)}">`;
  html += `<label>type</label><input value="${esc(node.type)}" disabled>`;
  if (!specKeys.length && !unknownKeys.length) html += `<div class="sub" style="margin-top:6px">No config fields.</div>`;
  for (const k of specKeys) {
    const meta = spec[k] || {type:"str"};
    const t = meta.type || "str";
    const has = Object.prototype.hasOwnProperty.call(cfg, k);
    const v = has ? cfg[k] : undefined;
    const shown = has ? bpV2ConfigDisplayValue(v) : "";
    const fh = bpV2FieldHelp(node.type, k);
    const fShort = bpV2HelpText(fh && (fh.short || fh.long), "No help available for this field yet.");
    const fieldId = `bp_v2_cfg_${k}`;
    const idAttr = `id="${esc(fieldId)}"`;
    html += `<label for="${esc(fieldId)}">${esc(k)} <span class="sub">(${esc(t)}${has ? "" : ", unset"})</span><button type="button" class="bp-v2-help-icon" aria-label="Help for ${esc(k)}: ${esc(fShort)}">?<span class="bp-tip" role="tooltip">${esc(fShort)}</span></button></label>`;
    html += `<div class="bp-v2-field-help">${esc(fShort)}</div>`;
    html += bpV2FieldMeta(meta);
    const aria = `aria-label="${esc(k)}: ${esc(fShort)}"`;
    if (t === "bool") {
      const cur = has ? String(!!v) : "";
      let opts = `<option value="" ${cur===""?"selected":""}>unset</option>` +
        `<option value="true" ${cur==="true"?"selected":""}>true</option>` +
        `<option value="false" ${cur==="false"?"selected":""}>false</option>`;
      if (has && cur !== "" && cur !== "true" && cur !== "false") {
        opts += `<option value="${esc(cur)}" selected>${esc(cur)} (legacy)</option>`;
      }
      html += `<select ${idAttr} ${aria} data-k="${esc(k)}" data-t="${esc(t)}" class="bp-v2-cfg">` + opts + `</select>`;
    } else if (meta.choices && t !== "list[str]") {
      const cur = has ? String(v) : "";
      const choices = meta.choices.map(opt => String(opt));
      if (cur !== "" && !choices.includes(cur)) choices.push(cur);
      html += `<select ${idAttr} ${aria} data-k="${esc(k)}" data-t="${esc(t)}" class="bp-v2-cfg"><option value="" ${cur===""?"selected":""}>unset</option>`;
      for (const ov of choices) {
        const label = ov === cur && !meta.choices.map(opt => String(opt)).includes(ov) ? `${ov} (legacy)` : ov;
        html += `<option value="${esc(ov)}" ${ov===cur?"selected":""}>${esc(label)}</option>`;
      }
      html += `</select>`;
    } else if (t === "int" || t === "float") {
      const step = t === "int" ? "1" : "any";
      const min = (meta.min !== undefined && meta.min !== null) ? ` min="${esc(String(meta.min))}"` : "";
      const max = (meta.max !== undefined && meta.max !== null) ? ` max="${esc(String(meta.max))}"` : "";
      html += `<input ${idAttr} ${aria} data-k="${esc(k)}" data-t="${esc(t)}" class="bp-v2-cfg" type="number" step="${step}"${min}${max} value="${esc(shown)}" placeholder="unset">`;
    } else if (t === "list[str]" && meta.choices && meta.choices.length) {
      const selected = Array.isArray(v) ? v.map(String) : (has && v !== null && v !== undefined && v !== "" ? [String(v)] : []);
      const choices = meta.choices.map(opt => String(opt));
      for (const item of selected) if (!choices.includes(item)) choices.push(item);
      html += `<select ${idAttr} ${aria} data-k="${esc(k)}" data-t="${esc(t)}" class="bp-v2-cfg" multiple>`;
      for (const ov of choices) {
        const isLegacy = selected.includes(ov) && !meta.choices.map(opt => String(opt)).includes(ov);
        html += `<option value="${esc(ov)}" ${selected.includes(ov)?"selected":""}>${esc(isLegacy ? `${ov} (legacy)` : ov)}</option>`;
      }
      html += `</select>`;
    } else if (t === "list[str]") {
      html += `<textarea ${idAttr} ${aria} data-k="${esc(k)}" data-t="${esc(t)}" class="bp-v2-cfg" rows="2" placeholder='["value"]'>${esc(shown)}</textarea>`;
    } else {
      html += `<input ${idAttr} ${aria} data-k="${esc(k)}" data-t="${esc(t)}" class="bp-v2-cfg" type="text" value="${esc(shown)}" placeholder="unset">`;
    }
  }
  const details = bpV2HelpText(nodeHelp && (nodeHelp.details || nodeHelp.summary), "No help available for this node type yet.");
  const technical = bpV2HelpText(nodeHelp && nodeHelp.technical, "");
  const linkHtml = (links) => {
    const items = (Array.isArray(links) ? links : []).filter(l => l && /^https?:\/\//i.test(String(l.url || "")));
    return items.map(l => `<a href="${esc(l.url)}" target="_blank" rel="noopener noreferrer">${esc(l.label || l.url)}</a>`).join(" · ");
  };
  const fieldEntries = specKeys.map(k => {
    const fh = bpV2FieldHelp(node.type, k);
    const txt = bpV2HelpText(fh && (fh.long || fh.short), "No help available for this field yet.");
    const links = linkHtml(fh && fh.links);
    return `<li data-field="${esc(k)}"><b>${esc(k)}</b>: ${esc(txt)}${links ? ` <span class="bp-v2-help-links">${links}</span>` : ""}</li>`;
  }).join("");
  html += `<details class="bp-v2-learn-more"><summary>Learn more</summary><div class="body">`;
  html += `<p>${esc(details)}</p>`;
  if (technical) html += `<p><b>Technical:</b> ${esc(technical)}</p>`;
  const nodeLinks = linkHtml(nodeHelp && nodeHelp.links);
  if (nodeLinks) html += `<p><b>External links:</b> ${nodeLinks}</p>`;
  if (fieldEntries) html += `<p><b>Field help</b></p><ul>${fieldEntries}</ul>`;
  if (!nodeHelp) html += `<p>No help available for this node type yet.</p>`;
  html += `</div></details>`;
  if (unknownKeys.length) {
    html += `<div style="margin-top:8px" class="sub">Unknown fields (read-only)</div>`;
    for (const k of unknownKeys) {
      html += `<label>${esc(k)}</label><textarea class="bp-v2-readonly" readonly>${esc(typeof cfg[k]==="string"?cfg[k]:JSON.stringify(cfg[k], null, 2))}</textarea>`;
    }
  }
  body.innerHTML = html;
  const idInput = el("bp_v2_ins_id");
  if (idInput) idInput.onchange = () => {
    const next = idInput.value.trim(); if (!next || next === node.id) return;
    if ((BP.nodes||[]).some(n => n.id === next)) { bpShow({ok:false,error:"duplicate node id"}); idInput.value=node.id; return; }
    bpV2PushHistory("rename");
    (BP.edges||[]).forEach(e => { const en=bpEdgeEndpoints(e); if (en.from===node.id) e.from_node=next; if (en.to===node.id) e.to_node=next; });
    node.id = next; bpV2Selection = [next]; bpV2MarkDirty(); bpV2SyncJsonFromDoc(); bpV2Render();
  };
  body.querySelectorAll(".bp-v2-cfg").forEach(inp => {
    inp.onchange = () => {
      const k = inp.dataset.k; const t = inp.dataset.t || "str";
      const meta = (bpV2NodeConfigSpec(node) || {})[k] || {};
      const raw = inp.value;
      try {
        let next;
        let clear = false;
        if (t === "list[str]") {
          let values;
          if (inp.multiple || inp.selectedOptions !== undefined || Array.isArray(raw)) {
            if (inp.selectedOptions !== undefined) values = Array.from(inp.selectedOptions).map(o => o.value);
            else if (Array.isArray(raw)) values = raw.slice();
            else if (raw === "") values = [];
            else if (typeof raw === "string" && raw.trim().startsWith("[")) values = JSON.parse(raw);
            else values = raw ? [raw] : [];
          } else {
            if (raw === "") { values = []; }
            else { values = JSON.parse(raw); }
          }
          if (!Array.isArray(values)) throw new Error("list");
          if (!values.every(v => typeof v === "string")) throw new Error("list items");
          if (meta.choices && meta.choices.length) {
            const allowed = meta.choices.map(c => String(c));
            if (!values.every(v => allowed.includes(v))) throw new Error("choice");
          }
          if (!values.length) { clear = true; }
          else { next = values; }
        } else if (raw === "") { clear = true; }
        else if (t === "int") {
          next = Number(raw);
          if (!Number.isFinite(next) || !Number.isInteger(next)) throw new Error("int");
          if (meta.min !== undefined && meta.min !== null && next < meta.min) throw new Error("min");
          if (meta.max !== undefined && meta.max !== null && next > meta.max) throw new Error("max");
        } else if (t === "float") {
          next = Number(raw);
          if (!Number.isFinite(next)) throw new Error("float");
          if (meta.min !== undefined && meta.min !== null && next < meta.min) throw new Error("min");
          if (meta.max !== undefined && meta.max !== null && next > meta.max) throw new Error("max");
        } else if (t === "bool") {
          if (raw !== "true" && raw !== "false") throw new Error("bool");
          next = raw === "true";
        } else {
          if (meta.choices && meta.choices.length && !meta.choices.map(c => String(c)).includes(raw)) throw new Error("choice");
          next = raw;
        }
        bpV2EnsureHistoryBaseline();
        node.config = node.config || {};
        if (clear) delete node.config[k]; else node.config[k] = next;
        bpV2PushHistory("config");
        bpV2MarkDirty(); bpV2SyncJsonFromDoc(); bpV2Render();
      } catch (e) { bpShow({ok:false,error:`invalid value for ${k}`}); bpV2RenderInspector(); }
    };
  });
}
function bpV2RenderPalette() {
  if (typeof bpV2HideTip === "function") bpV2HideTip();
  const root = el("bp_v2_palette_list"); if (!root) return;
  const q = (el("bp_v2_search").value || "").toLowerCase().trim();
  root.innerHTML = "";
  for (const group of bpV2AllOps()) {
    const ops = group.ops.filter(op => !q || op.toLowerCase().includes(q) || group.name.toLowerCase().includes(q));
    if (!ops.length) continue;
    const details = document.createElement("details"); details.className = "bp-v2-group"; details.open = true;
    const sum = document.createElement("summary"); sum.textContent = group.name; details.appendChild(sum);
    const items = document.createElement("div"); items.className = "items";
    for (const op of ops) {
      const help = bpV2NodeHelp(op);
      const tip = bpV2HelpText(help && help.summary, "No help available yet.");
      const btn = document.createElement("button"); btn.type="button"; btn.className="bp-v2-item bp-v2-help-wrap"; btn.draggable=true;
      btn.setAttribute("aria-label", `${op}. ${tip}`);
      btn.innerHTML = `<span>${esc(op)}</span><span class="bp-tip" role="tooltip">${esc(tip)}</span>`;
      btn.onclick = () => bpV2CreateNode(op);
      btn.ondragstart = (ev) => { ev.dataTransfer.setData("text/plain", op); ev.dataTransfer.effectAllowed = "copy"; };
      items.appendChild(btn);
    }
    details.appendChild(items); root.appendChild(details);
  }
}
function bpV2RenderErrors() {
  const root = el("bp_v2_errors"); if (!root) return;
  root.innerHTML = "";
  if (!bpV2Errors.length) { root.textContent = "No validation errors."; return; }
  bpV2Errors.forEach((err, i) => {
    const b = document.createElement("button");
    b.type="button"; b.className="bp-v2-error"; b.tabIndex=0;
    b.textContent = `${err.message || err}` + (err.node ? ` [${err.node}]` : "");
    b.onclick = () => { if (err.node) { bpV2SetSelection([err.node], false); const n = bpV2NodeById(err.node); if (n && n.position) { bpV2Pan = {x: 80 - (n.position.x||0)*bpV2Zoom, y: 80 - (n.position.y||0)*bpV2Zoom}; bpV2ApplyWorldTransform(); } } };
    root.appendChild(b);
  });
}
function bpV2ErrorsFromResult(out) {
  const errs = [];
  for (const msg of (out.errors || [])) {
    const m = String(msg);
    const nm = m.match(/node ([^: ]+)|node '([^']+)'/);
    errs.push({message:m, node: nm ? (nm[1] || nm[2]) : null});
  }
  return errs;
}

function bpV2RenderCanvas() {
  if (typeof bpV2HideTip === "function") bpV2HideTip();
  const nodesEl = el("bp_v2_nodes"); const edgesEl = el("bp_v2_edges"); if (!nodesEl || !edgesEl) return;
  nodesEl.innerHTML = ""; edgesEl.innerHTML = "";
  if (!BP) return;
  const nodes = BP.nodes || []; const edges = BP.edges || [];
  const capExceeded = nodes.length > BP_UI_NODE_LIMIT || edges.length > BP_UI_EDGE_LIMIT;
  const fallback = el("bp_v2_fallback");
  if (capExceeded) {
    if (fallback) { fallback.style.display = ""; fallback.textContent = `JSON-only mode: graph too large for visual editor (${nodes.length} nodes, ${edges.length} edges; limits ${BP_UI_NODE_LIMIT}/${BP_UI_EDGE_LIMIT}). Document remains editable in Advanced JSON.`; }
    nodesEl.innerHTML = '<div class="sub" style="padding:12px">Visual canvas disabled by cap; use Advanced JSON.</div>';
    bpV2SetStatusMode("json-only (cap)");
    return;
  } else {
    if (fallback) { fallback.style.display = "none"; fallback.textContent = ""; }
    bpV2SetStatusMode(bpV2ShowJson ? "canvas+json" : "canvas");
  }
  // nodes
  nodes.forEach((node, i) => {
    const pos = node.position || {x:40+(i%4)*220, y:40+Math.floor(i/4)*150};
    node.position = {x: pos.x, y: pos.y};
    const card = document.createElement("div");
    card.className = "bp-node bp-v2-node" + (bpV2Selection.includes(node.id) ? " selected" : "");
    card.style.position="absolute"; card.style.left=pos.x+"px"; card.style.top=pos.y+"px"; card.style.width="190px";
    card.style.padding="6px"; card.style.border="1px solid #57a"; card.style.background="#182031"; card.style.borderRadius="4px"; card.style.color="#dfe";
    card.tabIndex = 0; card.dataset.nodeId = node.id;
    card.setAttribute("aria-label", `Node ${node.id}: ${node.type}`);
    const ports = bpNodePorts(node);
    const ins = bpPortNames(ports.inputs); const outs = bpPortNames(ports.outputs);
    const err = bpV2Errors.find(e => e.node === node.id);
    const badge = err ? `<span class="bp-v2-badge err">error</span>` : "";
    const cfg = node.config || {};
    const spec = bpV2NodeConfigSpec(node);
    const knownKeys = Object.keys(spec).filter(k => Object.prototype.hasOwnProperty.call(cfg,k));
    const extraKeys = Object.keys(cfg).filter(k => !Object.prototype.hasOwnProperty.call(spec,k));
    const keys = knownKeys.concat(extraKeys);
    const shownKeys = keys.slice(0, 4);
    const nodeHelpCard = bpV2NodeHelp(node.type);
    const nodeTip = bpV2HelpText(nodeHelpCard && nodeHelpCard.summary, "No help available for this node type yet.");
    let html = `<div style="display:flex;justify-content:space-between;gap:6px"><strong>${esc(node.id)}</strong>${badge}</div><div class="sub bp-v2-help-wrap" tabindex="0" aria-label="${esc(node.type)}. ${esc(nodeTip)}">${esc(node.type)}<span class="bp-tip" role="tooltip">${esc(nodeTip)}</span></div>`;
    if (shownKeys.length) {
      html += `<div class="bp-v2-node-cfg">` + shownKeys.map(k => {
        const v = cfg[k];
        const txt = Array.isArray(v) ? JSON.stringify(v) : (typeof v === "object" && v !== null ? JSON.stringify(v) : String(v));
        return `<div class="bp-v2-kv"><span class="k">${esc(k)}</span><span class="v" title="${esc(txt)}">${esc(txt)}</span></div>`;
      }).join("") + (keys.length > shownKeys.length ? `<div class="sub">+${keys.length-shownKeys.length} more</div>` : "") + `</div>`;
    } else {
      html += `<div class="sub bp-v2-node-cfg-empty">no config set</div>`;
    }
    const portHtml = (p, dir) => {
      const ph = bpV2PortHelp(p);
      const tip = bpV2HelpText(ph && (ph.short || ph.long), dir === "in" ? "Input port. Connect a compatible output here." : "Output port. Connect to a compatible input.");
      const cls = dir === "in" ? "bp-v2-port bp-v2-port-in" : "bp-v2-port bp-v2-port-out";
      const dot = `<span class="bp-v2-port-dot" aria-hidden="true"></span>`;
      const label = `<span class="bp-v2-port-label">${esc(p)}</span>`;
      const body = dir === "in" ? (dot + label) : (label + dot);
      return `<span class="${cls} bp-v2-help-wrap" data-port="${esc(p)}" data-dir="${dir}" data-help="${esc(tip)}" tabindex="0" role="button">${body}<span class="bp-tip" role="tooltip">${esc(tip)}</span></span>`;
    };
    html += `<div class="bp-v2-port-row">` +
      `<div class="bp-v2-port-col in">${ins.length ? ins.map(p=>portHtml(p,"in")).join("") : '<span class="sub">no in</span>'}</div>` +
      `<div class="bp-v2-port-col out">${outs.length ? outs.map(p=>portHtml(p,"out")).join("") : '<span class="sub">no out</span>'}</div>` +
      `</div>`;
    card.innerHTML = html;
    // port click wiring
    card.querySelectorAll(".bp-v2-port").forEach(pel => {
      const port = pel.dataset.port; const dir = pel.dataset.dir;
      pel.tabIndex = 0;
      pel.setAttribute("role","button");
      const tip = pel.dataset.help || (dir === "in" ? "Input port" : "Output port");
      pel.setAttribute("aria-label", `${dir} port ${port} on ${node.id}. ${tip}`);
      pel.onclick = (ev) => { ev.stopPropagation(); bpV2HandlePortClick(node, port, dir); };
      pel.onkeydown = (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); ev.stopPropagation(); bpV2HandlePortClick(node, port, dir); } };
    });
    // dim incompatible when connecting
    if (bpV2Connect && bpV2Connect.nodeId !== node.id) {
      card.querySelectorAll(".bp-v2-port-in").forEach(pel => {
        const port = pel.dataset.port;
        const fromNode = bpV2NodeById(bpV2Connect.nodeId);
        const ok = fromNode && bpV2IsCompatible(fromNode, bpV2Connect.port, node, port);
        pel.classList.add(ok ? "candidate" : "incompatible");
      });
    }
    card.onclick = (ev) => { if (ev.target.closest(".bp-v2-port")) return; bpV2SetSelection([node.id], ev.shiftKey || ev.ctrlKey || ev.metaKey); };
    card.onkeydown = (ev) => {
      if (ev.target.closest(".bp-v2-port")) return;
      if (ev.key === "Delete" || ev.key === "Backspace") { ev.preventDefault(); if (!bpV2Selection.includes(node.id)) bpV2SetSelection([node.id], false); bpV2DeleteSelection(); return; }
      if (ev.key === "c" && !ev.ctrlKey && !ev.metaKey && !ev.altKey) { const outsP = bpPortNames(bpNodePorts(node).outputs); if (outsP.length) { bpV2ConnectStart(node.id, outsP[0]); ev.preventDefault(); } return; }
      const step = ev.shiftKey ? 20 : 5; const moves = {ArrowLeft:[-step,0],ArrowRight:[step,0],ArrowUp:[0,-step],ArrowDown:[0,step]};
      if (moves[ev.key]) { ev.preventDefault(); bpV2PushHistory("move"); node.position = {x: bpV2SnapPos((node.position.x||0)+moves[ev.key][0]), y: bpV2SnapPos((node.position.y||0)+moves[ev.key][1])}; bpV2MarkDirty(); bpV2SyncJsonFromDoc(); bpV2Render(); bpV2FocusNode(node.id); }
    };
    // drag
    card.onpointerdown = (ev) => {
      if (ev.target.closest(".bp-v2-port") || ev.button !== 0) return;
      ev.preventDefault(); card.setPointerCapture(ev.pointerId);
      const start = bpV2CanvasPoint(ev.clientX, ev.clientY);
      const orig = {x: node.position.x || 0, y: node.position.y || 0};
      let moved = false;
      const onMove = (e2) => { const p = bpV2CanvasPoint(e2.clientX,e2.clientY); const dx=p.x-start.x, dy=p.y-start.y; if (!moved && (Math.abs(dx)>2||Math.abs(dy)>2)) { bpV2PushHistory("drag"); moved=true; }
        if (moved) { node.position = {x: bpV2SnapPos(orig.x+dx), y: bpV2SnapPos(orig.y+dy)}; card.style.left=node.position.x+"px"; card.style.top=node.position.y+"px"; bpV2RenderEdgesOnly(); } };
      const onUp = (e2) => { card.releasePointerCapture(e2.pointerId); card.removeEventListener("pointermove", onMove); card.removeEventListener("pointerup", onUp); if (moved) { bpV2MarkDirty(); bpV2SyncJsonFromDoc(); bpV2Render(); } };
      card.addEventListener("pointermove", onMove); card.addEventListener("pointerup", onUp);
    };
    nodesEl.appendChild(card);
  });

  const portAnchor = (nodeId, port, dir) => {
    const card = nodesEl.querySelector(`[data-node-id="${CSS.escape(nodeId)}"]`);
    const pel = card ? card.querySelector(`.bp-v2-port-${dir === "out" ? "out" : "in"}[data-port="${CSS.escape(port)}"] .bp-v2-port-dot`) : null;
    if (card && pel) {
      const cr = card.getBoundingClientRect();
      const pr = pel.getBoundingClientRect();
      const x = (pr.left - cr.left + pr.width / 2) + (parseFloat(card.style.left) || 0);
      const y = (pr.top - cr.top + pr.height / 2) + (parseFloat(card.style.top) || 0);
      return {x, y};
    }
    const node = nodes.find(n=>n.id===nodeId); const idx = Math.max(0, nodes.indexOf(node));
    const p = (node && node.position) || {x:40+(idx%4)*220,y:40+Math.floor(idx/4)*150};
    const ports = bpNodePorts(node); const list = bpPortNames(dir === "out" ? ports.outputs : ports.inputs);
    const off = Math.max(0, list.indexOf(port));
    return {x:p.x + (dir === "out" ? 190 : 0), y:p.y + 82 + (off * 20)};
  };
  edges.forEach((edge) => {
    const en = bpEdgeEndpoints(edge);
    const a = portAnchor(en.from, en.fromPort, "out");
    const b = portAnchor(en.to, en.toPort, "in");
    const valid = bpEdgeIsValid(edge);
    const dx = Math.max(36, Math.abs(b.x - a.x) * 0.45);
    const path = document.createElementNS("http://www.w3.org/2000/svg","path");
    path.setAttribute("d", `M ${a.x} ${a.y} C ${a.x + dx} ${a.y}, ${b.x - dx} ${b.y}, ${b.x} ${b.y}`);
    path.setAttribute("stroke", valid ? "#6ce" : "#f66");
    path.setAttribute("stroke-width", "2");
    path.setAttribute("fill","none");
    if (!valid) path.setAttribute("stroke-dasharray","6 4");
    edgesEl.appendChild(path);
  });

  bpV2ApplyWorldTransform();
}
function bpV2RenderEdgesOnly() {
  // cheap redraw by rerendering whole canvas for simplicity/minimal code
  // (full redraw model is acceptable per ADR)
  bpV2RenderCanvas();
}
function bpV2FocusNode(id) {
  const eln = (el("bp_v2_nodes") || {}).querySelector ? el("bp_v2_nodes").querySelector(`[data-node-id="${CSS.escape(id)}"]`) : null;
  if (eln && eln.focus) eln.focus();
}
function bpV2HandlePortClick(node, port, dir) {
  if (dir === "out") { bpV2ConnectStart(node.id, port); return; }
  if (!bpV2Connect) return;
  bpV2ConnectComplete(node.id, port);
}
function bpV2ConnectStart(nodeId, port) {
  bpV2Connect = {nodeId, port};
  const s = el("bp_v2_status_sel"); if (s) s.textContent = `selection: ${bpV2Selection.join(", ") || "none"} | connecting from ${nodeId}.${port}`;
  bpV2RenderCanvas();
}
function bpV2ConnectComplete(targetNodeId, targetPort) {
  if (!BP || !bpV2Connect) return;
  const fromNode = bpV2NodeById(bpV2Connect.nodeId); const toNode = bpV2NodeById(targetNodeId);
  if (!fromNode || !toNode) { bpV2Connect = null; bpV2Render(); return; }
  if (!bpV2IsCompatible(fromNode, bpV2Connect.port, toNode, targetPort)) { bpShow({ok:false,error:"incompatible port types"}); return; }
  bpV2PushHistory("connect");
  BP.edges = BP.edges || [];
  const duplicate = BP.edges.some(e => { const en=bpEdgeEndpoints(e); return en.from===bpV2Connect.nodeId && en.fromPort===bpV2Connect.port && en.to===targetNodeId && en.toPort===targetPort; });
  if (duplicate) { bpV2Connect=null; bpV2Render(); return; }
  const targetSpec = bpPortSpec(bpNodePorts(toNode).inputs, targetPort);
  if (targetSpec && !targetSpec.repeatable) {
    BP.edges = BP.edges.filter(e => { const en=bpEdgeEndpoints(e); return !(en.to===targetNodeId && en.toPort===targetPort); });
  }
  BP.edges.push({from_node: bpV2Connect.nodeId, from_port: bpV2Connect.port, to_node: targetNodeId, to_port: targetPort});
  bpV2Connect = null;
  bpV2MarkDirty(); bpV2SyncJsonFromDoc(); bpV2Render();
}

function bpV2Render() {
  if (typeof bpV2HideTip === "function") bpV2HideTip();
  if (!bpV2Enabled) return;
  if (!BP) { bpGraphLoad(); }
  if (!BP) return;
  const n = el("bp_v2_name"); if (n && BP.name) n.value = BP.name;
  const b = el("bp_v2_base"); if (b && BP.base_preset) b.value = BP.base_preset;
  bpV2SyncJsonFromDoc();
  bpV2RenderPalette();
  bpV2RenderCanvas();
  bpV2RenderInspector();
  bpV2RenderErrors();
  bpV2ApplyWorldTransform();
  const sel = el("bp_v2_status_sel"); if (sel) sel.textContent = `selection: ${bpV2Selection.join(", ") || "none"}` + (bpV2Connect ? ` | connecting from ${bpV2Connect.nodeId}.${bpV2Connect.port}` : "");
  const dirty = el("bp_v2_status_dirty"); if (dirty) dirty.textContent = `dirty: ${bpV2Dirty || bpDirty ? "yes" : "no"}`;
}
async function bpV2Save() {
  if (!BP) return;
  await bpSend({action:"save", blueprint: BP});
  bpV2ClearDirty(); bpDirty = false; bpV2Render();
}
async function bpV2Load(name) {
  if ((bpDirty || bpV2Dirty) && !confirm("Unsaved Blueprint changes will be lost. Load anyway?")) return;
  await bpSend({action:"load", name: name || el("bp_list").value});
  bpV2History = []; bpV2HistoryIndex = -1; bpV2PushHistory("load"); bpV2ClearDirty(); bpDirty = false; bpV2Render();
}
async function bpV2New() {
  if ((bpDirty || bpV2Dirty) && !confirm("Unsaved Blueprint changes will be lost. Create new anyway?")) return;
  await bpSend({action:"new", name: (el("bp_v2_name")||el("bp_name")).value.trim() || "ssd-blueprint", preset: (el("bp_v2_base")||el("bp_base")).value || currentPreset()});
  bpV2History = []; bpV2HistoryIndex = -1; bpV2PushHistory("new"); bpV2ClearDirty(); bpV2Render();
}
async function bpV2Validate() {
  if (!BP) return;
  const out = await bpSend({action:"compile", blueprint: BP});
  if (out) { bpV2Errors = bpV2ErrorsFromResult(out); bpV2Render(); }
}
function bpV2ShowValidation(out) {
  bpV2Errors = bpV2ErrorsFromResult(out || {});
  bpV2RenderErrors(); bpV2RenderCanvas();
}
function bpV2ToggleJsonPanel() {
  bpV2ShowJson = !bpV2ShowJson;
  const p = el("bp_v2_json_panel"); if (p) p.style.display = bpV2ShowJson ? "" : "none";
  const b = el("bp_v2_toggle_json"); if (b) b.textContent = bpV2ShowJson ? "Hide JSON" : "Advanced JSON";
  if (bpV2ShowJson) bpV2SyncJsonFromDoc();
  bpV2SetStatusMode(bpV2ShowJson ? "canvas+json" : "canvas");
}
function bpV2BindOnce() {
  if (window.__bpV2Bound) return; window.__bpV2Bound = true;
  const tog = el("bp_v2_toggle");
  if (tog) { tog.checked = bpV2ReadEnabled(); tog.addEventListener("change", () => bpV2SetEnabled(tog.checked)); }
  const search = el("bp_v2_search"); if (search) search.addEventListener("input", bpV2RenderPalette);
  const vp = el("bp_v2_canvas_viewport");
  if (vp) {
    vp.addEventListener("dragover", e => { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; });
    vp.addEventListener("drop", e => { e.preventDefault(); const op = e.dataTransfer.getData("text/plain"); if (op) { const p = bpV2CanvasPoint(e.clientX, e.clientY); bpV2CreateNode(op, p); } });
    vp.addEventListener("wheel", e => { if (!e.ctrlKey && !e.metaKey) return; e.preventDefault(); const factor = e.deltaY < 0 ? 1.1 : 0.9; const before = bpV2CanvasPoint(e.clientX, e.clientY); bpV2Zoom = Math.max(0.2, Math.min(2.5, bpV2Zoom * factor)); const after = bpV2CanvasPoint(e.clientX, e.clientY); bpV2Pan.x += (after.x-before.x)*bpV2Zoom; bpV2Pan.y += (after.y-before.y)*bpV2Zoom; bpV2ApplyWorldTransform(); }, {passive:false});
    vp.addEventListener("pointerdown", e => {
      if (e.target.closest(".bp-v2-node")) return;
      if (e.button !== 0) return;
      const start = {x:e.clientX,y:e.clientY}; const pan0 = {...bpV2Pan};
      const onMove = (e2) => { bpV2Pan = {x: pan0.x + (e2.clientX-start.x), y: pan0.y + (e2.clientY-start.y)}; bpV2ApplyWorldTransform(); };
      const onUp = () => { window.removeEventListener("pointermove", onMove); window.removeEventListener("pointerup", onUp); };
      window.addEventListener("pointermove", onMove); window.addEventListener("pointerup", onUp);
    });
    vp.addEventListener("keydown", e => {
      const mod = e.ctrlKey || e.metaKey;
      if (mod && e.key.toLowerCase() === "z") { e.preventDefault(); bpV2Undo(); }
      else if (mod && (e.key.toLowerCase() === "y" || (e.shiftKey && e.key.toLowerCase()==="z"))) { e.preventDefault(); bpV2Redo(); }
      else if (mod && e.key.toLowerCase() === "c") { e.preventDefault(); bpV2CopySelection(); }
      else if (mod && e.key.toLowerCase() === "v") { e.preventDefault(); bpV2PasteSelection(); }
      else if (mod && e.key.toLowerCase() === "d") { e.preventDefault(); bpV2DuplicateSelection(); }
      else if (e.key === "Delete" || e.key === "Backspace") { if (e.target.tagName !== "INPUT" && e.target.tagName !== "TEXTAREA" && e.target.tagName !== "SELECT") { e.preventDefault(); bpV2DeleteSelection(); } }
      else if (e.key === "Escape") { bpV2Connect = null; bpV2Render(); }
    });
  }
  const tipAnchor = (target) => {
    if (!target || !target.closest) return null;
    return target.closest(".bp-v2-help-wrap,.bp-v2-help-icon");
  };
  document.addEventListener("pointerover", e => {
    const a = tipAnchor(e.target);
    if (a) bpV2ShowTip(a);
  });
  document.addEventListener("pointerout", e => {
    const a = bpV2TipAnchor;
    if (a && !a.contains(e.relatedTarget)) bpV2HideTipIfIdle();
  });
  document.addEventListener("focusin", e => {
    const a = tipAnchor(e.target);
    if (a) bpV2ShowTip(a);
  });
  document.addEventListener("focusout", e => {
    const a = bpV2TipAnchor;
    if (a && !a.contains(e.relatedTarget)) bpV2HideTipIfIdle();
  });
  if (typeof window.addEventListener === "function") window.addEventListener("resize", () => { if (bpV2TipAnchor) bpV2ShowTip(bpV2TipAnchor); });
  document.addEventListener("scroll", () => { if (bpV2TipAnchor) bpV2HideTip(); }, true);
  const bind = (id, fn) => { const n = el(id); if (n) n.onclick = fn; };
  bind("bp_v2_undo", bpV2Undo); bind("bp_v2_redo", bpV2Redo); bind("bp_v2_delete", bpV2DeleteSelection);
  bind("bp_v2_duplicate", bpV2DuplicateSelection); bind("bp_v2_copy", bpV2CopySelection); bind("bp_v2_paste", bpV2PasteSelection);
  bind("bp_v2_fit", bpV2FitView); bind("bp_v2_autolayout", bpV2AutoLayout); bind("bp_v2_snap", bpV2ToggleSnap);
  bind("bp_v2_validate", bpV2Validate); bind("bp_v2_toggle_json", bpV2ToggleJsonPanel);
  bind("bp_v2_apply_json", bpV2LoadJsonToDoc); bind("bp_v2_refresh_json", bpV2SyncJsonFromDoc);
  bind("bp_v2_new", bpV2New); bind("bp_v2_load", () => bpV2Load((el("bp_v2_list")||{}).value || el("bp_list").value)); bind("bp_v2_save", bpV2Save);
  bind("bp_v2_train", () => { const btn = el("b_bp_train"); if (btn) btn.click(); });
  bind("bp_v2_from_quick", () => { const btn = el("b_bp_from_quick"); if (btn) btn.click(); });
  const v2name = el("bp_v2_name"); if (v2name) v2name.addEventListener("change", () => { el("bp_name").value = v2name.value; if (BP) { BP.name = v2name.value.trim() || BP.name; bpV2MarkDirty(); bpV2SyncJsonFromDoc(); } });
  const v2base = el("bp_v2_base"); if (v2base) v2base.addEventListener("change", () => { el("bp_base").value = v2base.value; });
  const v2list = el("bp_v2_list"); if (v2list) v2list.addEventListener("change", () => { el("bp_list").value = v2list.value; });
  bind("bp_v2_palette_toggle", () => { const shell = el("bp_v2_shell"); shell.classList.toggle("hide-palette"); const p = el("bp_v2_palette"); const hidden = shell.classList.contains("hide-palette"); p.hidden = hidden; el("bp_v2_palette_toggle").textContent = hidden ? "Show" : "Hide"; });
  bind("bp_v2_inspector_toggle", () => { const shell = el("bp_v2_shell"); shell.classList.toggle("hide-inspector"); const p = el("bp_v2_inspector"); const hidden = shell.classList.contains("hide-inspector"); p.hidden = hidden; });
  // hook existing buttons to v2 when enabled
  const oldSave = el("b_bp_save").onclick;
  el("b_bp_save").onclick = () => { if (bpV2Enabled) return bpV2Save(); const bp = bpRead(); if (bp) bpSend({action:"save", blueprint: bp}); };
  const oldLoad = el("b_bp_load").onclick;
  el("b_bp_load").onclick = () => { if (bpV2Enabled) return bpV2Load(el("bp_list").value); return bpSend({action:"load", name: el("bp_list").value}); };
  const oldNew = el("b_bp_new").onclick;
  el("b_bp_new").onclick = () => { if (bpV2Enabled) return bpV2New(); return bpSend({action:"new", name: el("bp_name").value.trim() || "ssd-blueprint", preset: el("bp_base").value}); };
  const oldCompile = el("b_bp_compile").onclick;
  el("b_bp_compile").onclick = () => { if (bpV2Enabled) return bpV2Validate(); const bp = bpRead(); if (bp) bpSend({action:"compile", blueprint: bp}); };
  // keep legacy graph render synced when not enabled
  bpV2SetEnabled(bpV2ReadEnabled());
}
function bpFillBase() {
  const sel = el("bp_base");
  if (!sel) return;
  const keys = HUB && HUB.summaries ? Object.keys(HUB.summaries) : ["spec", "spec32", "demo"];
  const sig = keys.join(",");
  if (sel.dataset.keys !== sig) {
    const cur = sel.value || currentPreset() || keys[0];
    sel.innerHTML = keys.map(p => `<option value="${p}">${p}</option>`).join("");
    if (keys.includes(cur)) sel.value = cur;
    sel.dataset.keys = sig;
  }
  const v2 = el("bp_v2_base");
  if (v2 && v2.dataset.keys !== sig) {
    const cur = v2.value || sel.value || currentPreset() || keys[0];
    v2.innerHTML = keys.map(p => `<option value="${p}">${p}</option>`).join("");
    if (keys.includes(cur)) v2.value = cur;
    v2.dataset.keys = sig;
  }
}
function bpShow(out) {
  const status = el("bp_status");
  if (!status) return;
  if (bpV2Enabled && out) bpV2ShowValidation(out);
  if (!out.compiled) {
    status.textContent = JSON.stringify(out, null, 2);
    return;
  }
  const c = out.compiled;
  const caps = c.export_capabilities || {};
  const targets = Object.keys(caps).filter(
    k => !["trainable", "resume_compatible", "reasons"].includes(k));
  const lines = [
    `ok: ${out.ok}`,
    `fingerprint: ${c.fingerprint || "-"}`,
    `trainable: ${!!caps.trainable} | resume_compatible: ${!!caps.resume_compatible}`,
    targets.map(k => `${k}: ${!!caps[k]}`).join(" | "),
    `params: ${c.summary && c.summary.total_params ? fmtParams(c.summary.total_params) : "-"}`,
    `graph: ${c.graph_plan && c.graph_plan.layers
      ? c.graph_plan.layers.length + " layers" : "flat config"}`,
  ];
  if ((out.errors || []).length) lines.push("errors: " + out.errors.join(" | "));
  if ((out.warnings || []).length) lines.push("warnings: " + out.warnings.join(" | "));
  if ((out.notices || []).length)
    lines.push("quick tuning: " + out.notices.join(" | "));
  for (const k of targets) {
    const bad = (caps.reasons || {})[k] || [];
    if (bad.length) lines.push(`${k}: ${bad.join(" | ")}`);
  }
  status.textContent = lines.join("\n");
}
async function bpSend(body) {
  try {
    const r = await fetch("/blueprint", {method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body || {})});
    const out = await r.json();
    if (out.blueprint) {
      BP = out.blueprint;
      bpDirty = false;
      bpV2Dirty = false;
      el("bp_json").value = JSON.stringify(BP, null, 2);
      el("bp_name").value = BP.name || el("bp_name").value;
      el("bp_base").value = BP.base_preset || el("bp_base").value;
      BP_QT = out.quick_tuning || BP_QT;
      bpGraphRender();
      if (bpV2Enabled) { bpV2ClearDirty(); bpV2SyncJsonFromDoc(); if (!bpV2History.length) bpV2PushHistory("load"); bpV2Render(); }
      if (out.quick_tuning && (body || {}).action !== "apply-form")
        bpApplyQuickTuning(out.quick_tuning);
    }
    if (bpV2Enabled && out && (out.errors || out.ok !== undefined)) bpV2ShowValidation(out);
    bpShow(out);
    bpRefreshList();
    refresh();
    return out;
  } catch (e) {
    bpShow({ok: false, error: String(e)});
    return null;
  }
}
async function bpRefreshList() {
  const sel = el("bp_list");
  if (!sel) return;
  try {
    const out = await fetch("/blueprints", {cache: "no-store"}).then(r => r.json());
    const items = out.blueprints || [];
    const cur = sel.value;
    sel.innerHTML = items.map(b =>
      `<option value="${esc(b.name)}">${esc(b.name)} (${esc(b.base_preset)})</option>`).join("");
    if (items.some(b => b.name === cur)) sel.value = cur;
    const v2 = el("bp_v2_list");
    if (v2) {
      const cur2 = v2.value || cur;
      v2.innerHTML = sel.innerHTML;
      if (items.some(b => b.name === cur2)) v2.value = cur2;
    }
  } catch (e) { /* keep existing list */ }
}
function bpRead() {
  const bp = bpGraphLoad();
  if (bp) bpGraphRender();
  return bp;
}
function bpQuickForm() {
  const a = getArch();
  const settings = {
    name: el("bp_name").value.trim() || "ssd-blueprint",
    preset: currentPreset(),
    block_size: +el("f_block").value,
    ...a,
    ...ssdSettings(),
  };
  for (const k of Object.keys(settings)) {
    if (settings[k] === null || settings[k] === "") delete settings[k];
  }
  return settings;
}
function bpQuickSubset() {
  const form = bpQuickForm();
  const base = BP_QT || {};
  const out = {preset: form.preset};
  const keys = [...ARCH_KEYS, ...ARCH_STRING_KEYS,
                "rms_norm", "shared_expert_gate", "attn_out_bias",
                "expert_renorm"];
  for (const k of keys) {
    if (form[k] == null) continue;
    if (base[k] === undefined || String(base[k]) !== String(form[k]))
      out[k] = form[k];
  }
  if (form.block_size != null &&
      (base.block_size === undefined ||
       String(base.block_size) !== String(form.block_size)))
    out.block_size = form.block_size;
  return out;
}
function bpApplyQuickTuning(projection) {
  BP_QT = projection || null;
  if (!projection) return;
  for (const id of ["f_preset", "f_train_preset"]) {
    const node = el(id);
    if (node && projection.base_preset) node.value = projection.base_preset;
  }
  if (projection.block_size != null && el("f_block"))
    el("f_block").value = projection.block_size;
  const applyOverrides = () => {
    ARCH_IDS.forEach((id, i) => {
      const k = ARCH_KEYS[i];
      if (projection[k] != null) setArchValue(id, projection[k]);
    });
    ARCH_STRING_IDS.forEach((id, i) => {
      const k = ARCH_STRING_KEYS[i];
      if (projection[k] != null) setArchValue(id, projection[k]);
    });
    for (const [k, id] of [["rms_norm", "f_rms"],
                           ["shared_expert_gate", "f_shexgate"],
                           ["attn_out_bias", "f_attnbias"],
                           ["expert_renorm", "f_renorm"]]) {
      if (projection[k] != null) setArchValue(id, projection[k] ? "1" : "0");
    }
    refreshArchUI();
  };
  applyOverrides();
  if (projection.base_preset)
    fetchSummary(true).then(applyOverrides);
}
function scheduleQuickTuningSync() {
  if (!BP) return;
  clearTimeout(bpQtSyncTimer);
  bpQtSyncTimer = setTimeout(bpPushQuickTuning, 400);
}
async function bpPushQuickTuning() {
  bpQtSyncTimer = null;
  if (!BP) return null;
  const settings = bpQuickSubset();
  const presetChanged = settings.preset && settings.preset !== BP.base_preset;
  return bpSend({action: "apply-form", blueprint: BP, settings,
                 rebase: presetChanged ? "collapse" : "keep"});
}
el("b_bp_new").onclick = () => bpSend({action: "new",
  name: el("bp_name").value.trim() || "ssd-blueprint",
  preset: el("bp_base").value});
el("b_bp_from_quick").onclick = () => bpSend({action: "from-form",
  settings: bpQuickForm()});
el("b_bp_compile").onclick = () => {
  const bp = bpRead();
  if (bp) bpSend({action: "compile", blueprint: bp});
};
el("b_bp_save").onclick = () => {
  const bp = bpRead();
  if (bp) bpSend({action: "save", blueprint: bp});
};
el("b_bp_load").onclick = () => bpSend({action: "load", name: el("bp_list").value});
el("b_bp_delete").onclick = () => bpSend({action: "delete", name: el("bp_list").value});
el("b_bp_train").onclick = () => {
  const bp = bpRead();
  if (!bp) return;
  bpSend({action: "compile", blueprint: bp}).then(out => {
    if (!out || !out.ok) return;
    const c = out.compiled;
    const arch = c.arch_overrides || {};
    post("/start", {
      preset: bp.base_preset,
      dataset: el("f_dataset").value,
      run_name: el("f_run_name").value.trim() || `${bp.name}-run`,
      steps: +el("f_steps").value,
      batch_size: +el("f_batch").value,
      block_size: c.train_settings && c.train_settings.block_size
        ? c.train_settings.block_size : +el("f_block").value,
      graph_plan: c.graph_plan || null,
      lr: +el("f_lr").value,
      warmup_steps: +el("f_warmup").value,
      weight_decay: +el("f_wd").value,
      adam_states: el("f_states").value,
      device: el("f_device").value,
      eval_every: +el("f_eval").value,
      save: el("f_save").checked,
      resume: null,
      min_lr_ratio: +el("f_minlr").value,
      rope_scale: numOrNull("f_ropescale"),
      z_loss_coef: numOrNull("f_zcoef"),
      aux_loss_coef: numOrNull("f_auxcoef"),
      dropout: numOrNull("f_dropout"),
      ce_chunk: numOrNull("f_cechunk"),
      seed: numOrNull("f_seed"),
      amp: el("f_amp").value,
      grad_ckpt: el("f_gradckpt").checked,
      eval_batches: +el("f_evalb").value,
      sample_every: +el("f_sample").value,
      save_every: +el("f_saveevery").value,
      spike_factor: +el("f_spike").value,
      ...ssdSettings(),
      ...Object.fromEntries(ARCH_KEYS.map(k => [k, arch[k] ?? null])),
      ...arch,
      blueprint: {
        ...bp,
        compiled: c,
        provenance: {
          name: bp.name, id: bp.id, base_preset: bp.base_preset,
          fingerprint: c.fingerprint,
          export_capabilities: c.export_capabilities,
        },
      },
    });
  });
};
function refreshCreateStatus() {
  const status = el("create_status");
  if (!status) return;
  bpFillBase();
  const base = currentPreset();
  const info = SUMMARY || (HUB && HUB.summaries ? HUB.summaries[base] : null);
  const custom = archIsCustom() ? "custom overrides" : "preset defaults";
  const params = info && info.total_params ? fmtParams(info.total_params) : "-";
  const caps = (info && info.export_capabilities) || {};
  const targets = Object.keys(caps).filter(
    k => !["trainable", "resume_compatible", "checkpoint_pt", "reasons"].includes(k));
  const ok = targets.filter(k => !!caps[k]);
  const blockers = targets.reduce(
    (n, k) => n + (((caps.reasons || {})[k] || []).length), 0);
  const exportLine = ok.length
    ? `export: checkpoint_pt + ${ok.join(" + ")}` +
      (blockers ? ` (${blockers} blockers)` : "")
    : blockers ? `export: checkpoint only (${blockers} blockers)`
    : `export: checkpoint only`;
  const state = summaryFailed ? "summary unavailable"
    : !SUMMARY ? (info ? "preset estimate" : "computing")
    : blockers ? `${blockers} export blocker${blockers === 1 ? "" : "s"}`
    : "ready";
  status.textContent =
    `base: ${base} (${custom})\n` +
    `params: ${params}\n` +
    exportLine + `\n` +
    `status: ${state}`;
}
function switchTab(name) {
  activeTab = name;
  for (const [tab, view] of [["training", "view_training"],
                             ["create", "view_create"],
                             ["preproc", "view_preproc"]]) {
    el(view).style.display = name === tab ? "" : "none";
    el(`tabbtn_${tab}`).classList.toggle("active", name === tab);
  }
  ppTab = name === "preproc";
  if (ppTab) fetchPreproc();
  if (name === "create") {
    refreshCreateStatus();
    bpFillBase();
    bpRefreshList();
  }
}
el("tabbtn_training").onclick = () => switchTab("training");
el("tabbtn_create").onclick = () => switchTab("create");
el("tabbtn_preproc").onclick = () => switchTab("preproc");

let createSubtab = "quick";
function switchCreateSubtab(name) {
  createSubtab = name;
  el("create_quick").style.display = name === "quick" ? "" : "none";
  el("create_blueprint").style.display = name === "blueprint" ? "" : "none";
  el("subtab_create_quick").classList.toggle("active", name === "quick");
  el("subtab_create_blueprint").classList.toggle("active", name === "blueprint");
  if (name === "quick") refreshCreateStatus();
  if (name === "blueprint") {
    bpFillBase();
    bpRefreshList();
    if (bpDirty || !BP) bpGraphLoad();
    bpGraphRender();
    bpV2BindOnce();
    if (bpV2Enabled) { bpV2EnsureDoc(); if (!bpV2History.length && BP) bpV2PushHistory("init"); bpV2Render(); }
  }
}
el("subtab_create_quick").onclick = () => switchCreateSubtab("quick");
el("subtab_create_blueprint").onclick = () => switchCreateSubtab("blueprint");

// ---- Pre-Process tab ------------------------------------------------------
let PP = {};
let PP_FS = {roots: [], path: "", entries: []};
let PP_FS_MARK = null;
let PP_SELECTED = [];

async function fetchPreproc() {
  try {
    const r = await fetch("/preprocess", {cache: "no-store"});
    PP = await r.json();
    fillPreproc(PP);
  } catch (e) { /* server unreachable; refresh handles the message */ }
}

function ppArgsLine(args) {
  if (!args) return "";
  const parts = [`target ${fmtTokens(args.target_tokens || 0)}`,
                  `val frac ${args.val_fraction}`, `seed ${args.seed}`,
                  `mode ${args.group_mode || "domain"}`,
                  `tok ${args.tokenizer || "gpt2"}`,
                  `dedup ${args.dedup ? "on" : "off"}`];
  if (args.vocab_size) parts.push(`vocab ${args.vocab_size}`);
  if (args.inputs && args.inputs.length) parts.push(`inputs ${args.inputs.length}`);

  if (args.dry_run) parts.unshift("DRY RUN (no files written)");
  if (args.out) parts.push(`out: ${args.out}`);
  if (args.include) parts.push(`include: ${args.include}`);
  if (args.exclude) parts.push(`exclude: ${args.exclude}`);
  if (args.domain_budget) parts.push(`budgets: ${args.domain_budget}`);
  return parts.join(" | ");
}

function fillPreproc(p) {
  const b = el("pp_badge");
  b.textContent = p.running ? "running" : "idle";
  b.className = "badge " + (p.running ? "b-running" : "b-unknown");
  const started = p.running && p.started
    ? " | started " + new Date(p.started * 1000).toLocaleTimeString() : "";
  el("pp_run_line").textContent =
    (p.running && p.pid ? "pid " + p.pid : "") + started;
  const phase = p.phase || {};
  const detail = phase.detail ? " | " + phase.detail : "";
  const dur = (p.duration_s != null ? p.duration_s : p.elapsed_s);
  const durText = dur ? (" | " + (p.running ? "elapsed " : "took ") + fmtDur(dur)) : "";
  el("pp_phase_line").textContent =
    (phase.label || (p.running ? "working" : "idle")) + detail + durText;
  const bar = el("pp_bar"), fill = el("pp_bar_fill");
  if (p.running) {
    bar.style.display = "";
    const pct = phase.percent == null ? null
      : Math.max(0, Math.min(1, Number(phase.percent)));
    if (pct == null || !isFinite(pct)) {
      bar.classList.add("indet");
      fill.style.width = "";
    } else {
      bar.classList.remove("indet");
      fill.style.width = (pct * 100).toFixed(1) + "%";
    }
  } else {
    bar.style.display = "none";
  }
  el("pp_log").textContent = p.log_tail
    ? p.log_tail.replace(/\r/g, "\n")
    : (p.running ? "(no log output yet - progress is shown above)"
                 : "(no log yet)");
  el("b_pp_run").disabled = p.running || p.training_busy;
  el("b_pp_dry").disabled = p.running;
  el("b_pp_stop").disabled = !p.running;
  el("pp_guard").textContent = p.training_busy && !p.running
    ? "training is active - full builds unlock after it stops" : "";
  PP_FS.roots = p.fs_roots || PP_FS.roots;
  updatePreprocMode();
  // dataset selector: rebuild when the inventory changes, keep selection
  const dss = p.datasets || {};
  const dsel = el("pp_ds_sel");
  const dkeys = Object.keys(dss);
  if (dsel.dataset.keys !== dkeys.join(",")) {
    dsel.innerHTML = dkeys.map(n => {
      const m = (dss[n] || {}).meta || {};
      const tag = m.incomplete ? " [incomplete]" : "";
      const label = (n === "processed" ? "processed (legacy)" : n.replace("datasets/", "")) + tag;
      return `<option value="${n}">${label}</option>`;
    }).join("");
    dsel.dataset.keys = dkeys.join(",");
  }
  const cur = dss[dsel.value];
  renderDataset(cur ? cur.meta : p.meta);
}
el("pp_ds_sel").onchange = () => {
  const d = (PP.datasets || {})[el("pp_ds_sel").value];
  if (d) renderDataset(d.meta);
};

function renderDataset(m) {
  const box = el("pp_dataset");
  if (!m) {
    box.textContent = "no meta.json found - run a build first";
    el("pp_domain_rows").innerHTML = "";
    return;
  }
  const rec = m.recovered ? `\nRECOVERED: ${m.recovered_reason || "inferred from dataset files"}` : "";
  const inc = m.incomplete ? `\nINCOMPLETE: ${m.incomplete_reason || "meta.json missing"}` : "";
  const dur = m.duration_s != null ? m.duration_s : m.elapsed_s;
  const durText = dur == null ? "" : ` | took ${fmtDur(dur)}`;
  box.textContent =
    `train ${fmtTokens(m.train_tokens || 0)} | val ${fmtTokens(m.val_tokens || 0)} tokens\n` +
    `${m.total_documents ?? "?"} docs | dedup ${m.dedup == null ? "?" : (m.dedup ? "on" : "off")} | ` +
    `val fraction ${m.val_fraction ?? "?"}\n` +
    `target ${m.target_tokens == null ? "?" : fmtTokens(m.target_tokens)} | tokenizer ${m.tokenizer || "?"} | vocab ${m.vocab_size ?? "?"} | eot ${m.eot_token_id ?? "?"}\n` +
    `split ${(100 * (m.train_fraction || 0)).toFixed(1)}% train${durText}${rec}${inc}`;
  el("pp_domain_rows").innerHTML = Object.entries(m.domains || {})
    .sort((a, b) => (b[1].tokens || 0) - (a[1].tokens || 0))
    .map(([d, v]) =>
      `<tr><td>${d}</td><td>${v.files}</td><td>${v.docs_kept}</td>` +
      `<td>${fmtTokens(v.tokens || 0)}</td>` +
      `<td>${v.sample_rate == null ? "-" : (100 * v.sample_rate).toFixed(0) + "%"}</td></tr>`)
    .join("");
}

async function ppPost(body) {
  const msg = el("pp_msg");
  try {
    const r = await fetch("/preprocess", {method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body)});
    const out = await r.json();
    msg.textContent = out.ok ? out.message
                             : (out.error || out.message || `HTTP ${r.status}`);
  } catch (e) { msg.textContent = "failed: " + e; }
  setTimeout(() => { const m = el("pp_msg"); if (m) m.textContent = ""; }, 8000);
  fetchPreproc();
}

const PP_VOCAB_BAKED = {gpt2: "50257", qwen2: "151665"};
const PP_CUSTOM_VOCAB_DEFAULT = "65536";
const PP_RESTRICTED_VOCAB_DEFAULT = "50257";
let PP_LAST_CUSTOM_VOCAB = PP_CUSTOM_VOCAB_DEFAULT;
let PP_LAST_RESTRICTED_VOCAB = PP_RESTRICTED_VOCAB_DEFAULT;

function syncPpTokenizerUI(save) {
  const tok = el("f_pp_tokenizer").value;
  const prev = el("f_pp_tokenizer").dataset.prev;
  const vocab = el("f_pp_vocab");
  el("f_pp_tokchars").disabled = false;
  if (prev === "custom-bpe" && tok !== "custom-bpe" && vocab.value.trim())
    PP_LAST_CUSTOM_VOCAB = vocab.value.trim();
  if (prev === "qwen2-restricted" && tok !== "qwen2-restricted" && vocab.value.trim())
    PP_LAST_RESTRICTED_VOCAB = vocab.value.trim();
  const custom = tok === "custom-bpe";
  const restricted = tok === "qwen2-restricted";
  if (custom || restricted) {
    vocab.disabled = false;
    vocab.placeholder = custom ? PP_CUSTOM_VOCAB_DEFAULT : PP_RESTRICTED_VOCAB_DEFAULT;
    if (!vocab.value.trim())
      vocab.value = custom ? (PP_LAST_CUSTOM_VOCAB || PP_CUSTOM_VOCAB_DEFAULT)
                           : (PP_LAST_RESTRICTED_VOCAB || PP_RESTRICTED_VOCAB_DEFAULT);
    if (custom) PP_LAST_CUSTOM_VOCAB = vocab.value.trim() || PP_LAST_CUSTOM_VOCAB;
    else PP_LAST_RESTRICTED_VOCAB = vocab.value.trim() || PP_LAST_RESTRICTED_VOCAB;
  } else {
    vocab.value = PP_VOCAB_BAKED[tok] || vocab.value;
    vocab.disabled = true;
    vocab.placeholder = PP_VOCAB_BAKED[tok] || "";
  }
  el("f_pp_tokenizer").dataset.prev = tok;
  if (save) savePreprocSettings();
}

function ppPayload(action) {
  const tokenizer = el("f_pp_tokenizer").value;
  const vocab = tokenizer === "custom-bpe" || tokenizer === "qwen2-restricted"
    ? el("f_pp_vocab").value.trim() : "";
  return {action,
    target_tokens: +el("f_pp_target").value,
    val_fraction: +el("f_pp_valfrac").value,
    seed: +el("f_pp_seed").value,
    dedup: el("f_pp_dedup").checked,
    resume: el("f_pp_resume").checked,
    include: el("f_pp_include").value.trim(),
    exclude: el("f_pp_exclude").value.trim(),
    domain_budget: el("f_pp_budget").value.trim(),
    out: el("f_pp_out").value.trim(),
    group_mode: el("f_pp_mode").value,
    tokenizer,
    vocab_size: vocab,
    tokenizer_train_chars: el("f_pp_tokchars").value.trim(),
    inputs: PP_SELECTED.map(x => x.path)};
}
el("b_pp_run").onclick = () => ppPost(ppPayload("run"));
el("b_pp_dry").onclick = () => ppPost(ppPayload("dry-run"));
el("b_pp_stop").onclick = () => ppPost({action: "stop"});

function shortPath(p) {
  for (const r of PP_FS.roots) {
    if (p === r) return p;
    if (p.startsWith(r.endsWith("/") ? r : r + "/"))
      return p.slice((r.endsWith("/") ? r : r + "/").length) || ".";
  }
  return p;
}
function savePreprocSettings() {
  const keys = {
    mode: "f_pp_mode", tokenizer: "f_pp_tokenizer", vocab: "f_pp_vocab",
    tokchars: "f_pp_tokchars", target: "f_pp_target", valfrac: "f_pp_valfrac",
    seed: "f_pp_seed", include: "f_pp_include", exclude: "f_pp_exclude",
    budget: "f_pp_budget", dedup: "f_pp_dedup", resume: "f_pp_resume",
    out: "f_pp_out"
  };
  const s = {selected: PP_SELECTED, custom_vocab: PP_LAST_CUSTOM_VOCAB,
             restricted_vocab: PP_LAST_RESTRICTED_VOCAB};
  for (const [k, id] of Object.entries(keys))
    s[k] = el(id).type === "checkbox" ? el(id).checked : el(id).value;
  if (el("f_pp_tokenizer").value === "custom-bpe")
    s.custom_vocab = el("f_pp_vocab").value.trim() || PP_LAST_CUSTOM_VOCAB;
  if (el("f_pp_tokenizer").value === "qwen2-restricted")
    s.restricted_vocab = el("f_pp_vocab").value.trim() || PP_LAST_RESTRICTED_VOCAB;
  try { localStorage.setItem("pp_settings", JSON.stringify(s)); } catch (e) {}
}
function restorePreprocSettings() {
  const keys = {
    mode: "f_pp_mode", tokenizer: "f_pp_tokenizer", vocab: "f_pp_vocab",
    tokchars: "f_pp_tokchars", target: "f_pp_target", valfrac: "f_pp_valfrac",
    seed: "f_pp_seed", include: "f_pp_include", exclude: "f_pp_exclude",
    budget: "f_pp_budget", dedup: "f_pp_dedup", resume: "f_pp_resume",
    out: "f_pp_out"
  };
  let s = {};
  try { s = JSON.parse(localStorage.getItem("pp_settings") || "{}"); } catch (e) {}
  for (const [k, id] of Object.entries(keys)) {
    if (s[k] === undefined) continue;
    if (el(id).type === "checkbox") el(id).checked = !!s[k];
    else el(id).value = s[k];
  }
  if (s.custom_vocab) PP_LAST_CUSTOM_VOCAB = String(s.custom_vocab);
  else if (el("f_pp_tokenizer").value === "custom-bpe" && el("f_pp_vocab").value.trim())
    PP_LAST_CUSTOM_VOCAB = el("f_pp_vocab").value.trim();
  if (s.restricted_vocab) PP_LAST_RESTRICTED_VOCAB = String(s.restricted_vocab);
  else if (el("f_pp_tokenizer").value === "qwen2-restricted" && el("f_pp_vocab").value.trim())
    PP_LAST_RESTRICTED_VOCAB = el("f_pp_vocab").value.trim();
  PP_SELECTED = Array.isArray(s.selected) ? s.selected : [];
  updatePreprocMode();
  renderSelection();
  syncPpTokenizerUI(false);
}
function updatePreprocMode() {
  const pathMode = el("f_pp_mode").value === "path";
  el("pp_path_tools").style.display = pathMode ? "" : "none";
  el("pp_layout").classList.toggle("pp-no-inputs", !pathMode);
  el("pp_legacy_hint").style.display = pathMode ? "none" : "";
  const selectedGroups = selectedGroupLabels();
  const chips = pathMode
    ? (selectedGroups.length
        ? selectedGroups
        : Object.keys((PP.meta || {}).domains || {}))
    : (PP.domains || []);
  el("pp_domain_chips").innerHTML =
    chips.map(d => `<span class="pp-chip">${esc(d)}</span>`).join("")
    || (pathMode ? "(add inputs in the browser)" : "(no data/raw directories)");
  el("pp_domains").innerHTML = chips.map(d => `<option value="${esc(d)}">`).join("");
}
function selectedGroupLabels() {
  const labels = new Set();
  for (const item of PP_SELECTED) {
    let found = false;
    for (const r of PP_FS.roots) {
      const prefix = r.endsWith("/") ? r : r + "/";
      if (item.path === r) {
        labels.add("<root>"); found = true; break;
      }
      if (item.path.startsWith(prefix)) {
        const rel = item.path.slice(prefix.length);
        const group = item.is_dir ? rel : rel.split("/").slice(0, -1).join("/");
        labels.add(group || "<root>"); found = true; break;
      }
    }
    if (!found) labels.add(shortPath(item.path || ""));
  }
  return [...labels].sort();
}
function renderSelection() {
  const list = el("pp_selected");
  const n = PP_SELECTED.length;
  list.setAttribute("aria-label", n === 0 ? "No inputs selected"
    : `${n} selected input${n === 1 ? "" : "s"}`);
  list.innerHTML = n
    ? PP_SELECTED.map((item, i) => {
        const label = esc(shortPath(item.path));
        return `<div class="pp-selection-item" data-i="${i}" role="listitem">` +
          `<span class="pp-selection-kind ${item.is_dir ? "dir" : "file"}">` +
          `${item.is_dir ? "folder" : "file"}</span>` +
          `<span class="pp-selection-path" title="${esc(item.path)}">${label}</span>` +
          `<button type="button" class="pp-selection-remove" data-i="${i}" ` +
          `aria-label="Remove ${label}">Remove</button>` +
          `</div>`;
      }).join("")
    : '<div class="pp-selection-empty">No inputs selected. Browse files/folders ' +
      'at left or drop them here.</div>';
}
function addSelection(item) {
  if (!PP_SELECTED.some(x => x.path === item.path))
    PP_SELECTED.push(item);
  renderSelection();
  updatePreprocMode();
  savePreprocSettings();
}
async function fsList(path) {
  try {
    if (!path && PP.fs_roots && PP.fs_roots.length) path = PP.fs_roots[0];
    const qs = path ? "?path=" + encodeURIComponent(path) : "";
    const r = await fetch("/fs" + qs, {cache: "no-store"});
    const out = await r.json();
    if (!r.ok) throw new Error(out.error || out.message || `HTTP ${r.status}`);
    PP_FS = out;
    PP_FS_MARK = null;
    el("pp_fs_path").textContent = out.path;
    el("pp_fs_up").disabled = !out.parent;
    el("pp_fs_roots").innerHTML = out.roots.map(r =>
      `<span class="pp-chip sel" data-root="${esc(r)}" title="${esc(r)}">` +
      `${esc(r === "/" ? "/" : r.split("/").pop())}</span>`).join("");
    el("pp_fs_list").innerHTML = out.entries.map(e =>
      `<div class="pp-fs-entry ${e.is_dir ? "dir" : ""}" draggable="true" ` +
      `data-path="${esc(e.path)}" data-dir="${e.is_dir ? 1 : 0}" ` +
      `title="${esc(e.path)}">` +
      `${e.is_dir ? "[dir] " : "[file] "}` +
      `${esc(e.name)}${e.is_dir ? "" : " <span class=cfg>" + fmtBytes(e.size) + "</span>"}</div>`).join("")
      || '<div class="cfg">(empty)</div>';
    renderSelection();
  } catch (e) {
    el("pp_fs_path").textContent = "browse error: " + e.message;
  }
}
el("pp_fs_up").onclick = () => fsList(PP_FS.parent || "");
el("pp_fs_add").onclick = () => {
  const item = PP_FS_MARK && PP_FS_MARK.is_dir
    ? PP_FS_MARK : {path: PP_FS.path, is_dir: true};
  addSelection(item);
  el("pp_msg").textContent = "added " + shortPath(item.path) +
    " (folders include all subfolders)";
  setTimeout(() => { const m = el("pp_msg"); if (m) m.textContent = ""; }, 4000);
};
el("pp_fs_roots").onclick = e => {
  const n = e.target.closest("[data-root]");
  if (n) fsList(n.dataset.root);
};
let PP_FS_POINTER = null;
el("pp_fs_list").onpointerdown = e => {
  const n = e.target.closest("[data-path]");
  PP_FS_POINTER = n ? {path: n.dataset.path, x: e.clientX, y: e.clientY} : null;
};
el("pp_fs_list").onclick = e => {
  const n = e.target.closest("[data-path]");
  if (!n) return;
  for (const row of el("pp_fs_list").querySelectorAll(".pp-fs-entry"))
    row.classList.toggle("selected", row === n);
  const item = {path: n.dataset.path, is_dir: n.dataset.dir === "1"};
  PP_FS_MARK = item;
  if (e.detail >= 2) {
    if (item.is_dir) fsList(item.path);
    else addSelection(item);
  }
};
el("pp_fs_list").ondragstart = e => {
  const n = e.target.closest("[data-path]");
  if (!n) return;
  if (PP_FS_POINTER && PP_FS_POINTER.path === n.dataset.path) {
    const x = e.clientX == null ? PP_FS_POINTER.x : e.clientX;
    const y = e.clientY == null ? PP_FS_POINTER.y : e.clientY;
    if (Math.hypot(x - PP_FS_POINTER.x, y - PP_FS_POINTER.y) < 4) {
      e.preventDefault();
      PP_FS_POINTER = null;
      return;
    }
  }
  e.dataTransfer.setData("text/plain", JSON.stringify(
    {path: n.dataset.path, is_dir: n.dataset.dir === "1"}));
  e.dataTransfer.effectAllowed = "copy";
};
el("pp_fs_list").ondragend = () => { PP_FS_POINTER = null; };
el("pp_drop").ondragover = e => {
  e.preventDefault(); e.dataTransfer.dropEffect = "copy";
  e.currentTarget.classList.add("over");
};
el("pp_drop").ondragleave = e => e.currentTarget.classList.remove("over");
el("pp_drop").ondrop = e => {
  e.preventDefault(); e.currentTarget.classList.remove("over");
  try {
    const item = JSON.parse(e.dataTransfer.getData("text/plain"));
    if (item && item.path) addSelection(item);
  } catch (err) {}
};
el("pp_selected").onclick = e => {
  const n = e.target.closest("[data-i]");
  if (!n) return;
  PP_SELECTED.splice(+n.dataset.i, 1);
  renderSelection(); updatePreprocMode(); savePreprocSettings();
};
el("pp_clear_sel").onclick = () => {
  PP_SELECTED = [];
  renderSelection(); updatePreprocMode(); savePreprocSettings();
};
el("f_pp_mode").onchange = () => { updatePreprocMode(); savePreprocSettings(); };
el("f_pp_tokenizer").addEventListener("change", () => syncPpTokenizerUI(true));
for (const id of ["f_pp_vocab", "f_pp_tokchars",
                  "f_pp_target", "f_pp_valfrac", "f_pp_seed", "f_pp_include",
                  "f_pp_exclude", "f_pp_budget", "f_pp_out"])
  el(id).addEventListener("input", () => {
    if (id === "f_pp_vocab" && el("f_pp_tokenizer").value === "custom-bpe")
      PP_LAST_CUSTOM_VOCAB = el("f_pp_vocab").value.trim() || PP_LAST_CUSTOM_VOCAB;
    if (id === "f_pp_vocab" && el("f_pp_tokenizer").value === "qwen2-restricted")
      PP_LAST_RESTRICTED_VOCAB = el("f_pp_vocab").value.trim() || PP_LAST_RESTRICTED_VOCAB;
    savePreprocSettings();
  });
el("f_pp_dedup").addEventListener("change", savePreprocSettings);
el("f_pp_resume").addEventListener("change", savePreprocSettings);
restorePreprocSettings();
fsList("");

refresh();
setInterval(refresh, 2000);
</script>
</body>
</html>
"""
def _bp_config_schema():
    schema = {}
    defaults = {f.name: f.default for f in fields(MoEConfig)
                if f.default is not MISSING}
    base_cfg = MoEConfig()
    bounds = {key: {"min": 1} for key in ARCH_KEYS}
    bounds.update({key: {"min": 0} for key in ARCH_ZERO_OK})
    bounds.update({key: {"min": 0} for key in ARCH_FLOATS})
    bounds["n_layer"]["max"] = MAX_N_LAYER
    for op, spec in OP_REGISTRY.items():
        op_defaults = _forward_default_config(op, base_cfg)
        entries = {}
        for key, typ in spec.config_types.items():
            info = {"type": typ}
            if key in ARCH_ENUMS:
                info["choices"] = list(ARCH_ENUMS[key])
            elif key == "preset":
                info["choices"] = sorted(PRESETS)
            elif key == "targets":
                info["choices"] = list(CAPABILITY_TARGET_IDS)
                info["item_type"] = "str"
            elif key == "combine":
                info["choices"] = list(GRAPH_COMBINES)
            elif typ == "bool":
                info["choices"] = [False, True]
            if key in bounds:
                info.update(bounds[key])
            elif op == "Block Repeat" and key == "count":
                info["min"] = 1
            if key in op_defaults:
                info["default"] = op_defaults[key]
            elif key in defaults:
                info["default"] = defaults[key]
            elif key == "combine":
                info["default"] = GRAPH_COMBINES[0]
            entries[key] = info
        schema[op] = entries
    return schema


def _bp_help_registry():
    node_help = {
        "Preset/Base": ("Choose a starting preset.", "Sets the base configuration that other config nodes can override."),
        "Core": ("Main architecture settings.", "Config node carrying the shared architecture keys (width, layers, heads, experts, and related model options)."),
        "Validation": ("Marks checked configuration.", "Pass-through config node you can use as an explicit checkpoint while assembling a graph."),
        "Validation Node": ("Marks checked configuration.", "Alias of Validation for compatibility with existing blueprints."),
        "Export Target": ("Lists intended export targets.", "Records target format IDs; eligibility is still verified by compilation and export checks."),
        "Input": ("Graph input entry point.", "Starting config node for a blueprint document."),
        "Attention Mixer": ("Attention-based mixer.", "Outputs a mixer choice that uses token attention for sequence mixing."),
        "Mamba Mixer": ("State-space (Mamba) mixer.", "Outputs a mixer choice that uses a state-space scan for sequence mixing."),
        "Parallel Mixer": ("Combines attention and state-space mixers.", "Takes attention and mamba mixer streams and combines them with the configured mode."),
        "Transformer Block": ("One transformer layer slot.", "Represents a single block in the layer stack; use index to place it."),
        "Block Stack": ("Groups repeated blocks.", "Runs a block pattern across multiple layers without adding each one by hand."),
        "Attention": ("Attention-focused architecture config.", "Config node for tuning attention-capable model dimensions and behavior."),
        "Dense FFN": ("Dense feed-forward architecture config.", "Config node for tuning dense (non-expert) feed-forward options."),
        "Sequence Mixer": ("Sequence mixer configuration.", "Config node for choosing how tokens are mixed across the sequence."),
        "Model Family": ("Model family configuration.", "Config node for selecting the model family and its coupled defaults."),
        "Routed MoE": ("Mixture-of-Experts architecture config.", "Config node for routed experts, top-k routing, and load-balancing options."),
        "Shared Expert": ("Shared expert configuration.", "Config node for always-on expert capacity that runs for every token."),
        "Big Experts": ("Large-expert configuration.", "Config node for extra-wide expert settings in supported model families."),
        "Norm/RoPE/Export Semantics": ("Normalization and position settings.", "Config node for norm choices, positional scheme, and export-sensitive behavior."),
        "SSD Locality": ("Locality-related configuration.", "Config node for locality-sensitive settings; check export support before relying on them."),
        "Boundary Input": ("Named model inputs.", "Exposes token IDs, mask, and position tensors to the graph."),
        "Boundary Output": ("Named model outputs.", "Collects logits and auxiliary terms into predictions."),
        "Embedding": ("Token embedding lookup.", "Maps token and position inputs to hidden vectors."),
        "Norm": ("Normalizes activations.", "Applies the selected normalization to its hidden input."),
        "Attention Core": ("Multi-head attention.", "Runs attention over hidden activations with an optional mask."),
        "SSM Mixer": ("State-space sequence mixer.", "Applies a state-space scan to hidden activations."),
        "Parallel Mixer Core": ("Parallel mixer combination.", "Combines separate attention and mamba streams into one hidden stream."),
        "Dense FeedForward": ("Dense feed-forward network.", "Applies a per-token MLP with the configured activation and hidden width."),
        "Routed MoE FFN": ("Routed mixture-of-experts FFN.", "Routes each token to top-k experts and can emit an auxiliary load term."),
        "Residual Add": ("Scales and adds activations.", "Combines residual streams with an optional scale factor."),
        "Gate": ("Elementwise gating.", "Applies a gate signal to hidden activations."),
        "LM Head": ("Projects to logits.", "Maps hidden states to vocabulary logits; tie_weights shares embedding parameters."),
        "Transformer Block Template": ("Layer template.", "Packages normalization and mixing for one transformer layer."),
        "Block Repeat": ("Repeats a subgraph.", "Instantiates a body block count times."),
        "Op Linear": ("Linear projection.", "Dense matrix multiplication with optional bias."),
        "Op MatMul": ("Matrix multiply.", "Multiplies two compatible tensors."),
        "Op Add": ("Elementwise add.", "Adds tensors in the activations input."),
        "Op Mul": ("Elementwise multiply.", "Multiplies two tensors."),
        "Op Gate": ("Operator-level gate.", "Gates one tensor by another."),
        "Op LayerNorm": ("LayerNorm operator.", "Applies LayerNorm to x with the configured epsilon."),
        "Op RMSNorm": ("RMSNorm operator.", "Applies RMSNorm to x with the configured epsilon."),
        "Op RoPE": ("Rotary position embedding.", "Applies rotary position encoding to x using the configured base."),
        "Op Softmax": ("Softmax operator.", "Normalizes x along the chosen axis."),
        "Op Causal Mask": ("Builds a causal mask.", "Produces a mask that hides future positions in scores."),
        "Op Embedding Lookup": ("Lookup table.", "Maps integer ids to embedding vectors."),
        "Op Conv1D": ("1D convolution.", "Applies a local convolution over x."),
        "Op SSM Scan": ("State-space scan operator.", "Runs the state-space recurrence over x."),
        "Op Router": ("Expert router.", "Computes routing weights for n_experts."),
        "Op TopK": ("Selects top-k entries.", "Picks the k largest routing values and their indices."),
        "Op Dispatch": ("Dispatches tokens.", "Sends values to experts according to indices."),
        "Op Combine": ("Combines expert outputs.", "Merges dispatched expert results."),
        "Op Cast": ("Explicit dtype conversion.", "Casts x to the requested dtype; the only supported implicit-conversion escape hatch."),
    }
    field_help = {
        "preset": ("Starting preset name.", "Choose a built-in preset closest to your target, then override individual keys."),
        "targets": ("Export target IDs.", "Records the formats you care about; compile/export checks actual eligibility."),
        "combine": ("Mixer combine mode.", "Determines how parallel mixer branches are merged."),
        "index": ("Layer index.", "Position of this block in the layer stack."),
        "d_model": ("Model width.", "Hidden size of the transformer; larger values increase capacity and memory use."),
        "n_layer": ("Layer count.", "Number of stacked transformer blocks."),
        "n_heads": ("Query head count.", "Number of attention heads; must be compatible with d_model and head_dim."),
        "head_dim": ("Head dimension.", "Size of each attention head."),
        "vocab_size": ("Vocabulary size.", "Must match the tokenizer/dataset used for training."),
        "n_experts": ("Routed expert count.", "Total experts available to the router."),
        "top_k": ("Experts per token.", "Number of experts activated for each token."),
        "mamba_d_state": ("State-space state size.", "Hidden state width of the SSM mixer."),
        "mamba_d_conv": ("State-space convolution width.", "Local receptive field of the SSM mixer."),
        "rms_norm": ("Use RMSNorm.", "Selects RMSNorm instead of LayerNorm where supported."),
        "model_family": ("Model family.", "Selects family-specific defaults and compatibility rules."),
        "mixer_type": ("Mixer type.", "Chooses attention, SSM, or parallel sequence mixing."),
        "sticky_loss_coef": ("Sticky loss coefficient.", "Weight of the sticky-routing auxiliary term."),
        "tie_weights": ("Tie embedding and LM head.", "Shares parameters between input embeddings and output logits."),
        "d_state": ("SSM state size.", "Hidden state width for this operator."),
        "d_conv": ("Convolution width.", "Local window size for the SSM operator."),
        "d_ff": ("Feed-forward hidden width.", "Inner width of the MLP/expert."),
        "norm": ("Normalization type.", "Selects the normalization applied to activations."),
        "causal": ("Causal masking.", "Restricts attention to past and current tokens."),
        "rope": ("Rotary position embedding.", "Enables RoPE for attention."),
        "renorm": ("Router renormalization.", "Renormalizes expert routing weights after top-k selection."),
        "scale": ("Residual scale.", "Multiplier applied before adding the residual stream."),
        "count": ("Repeat count.", "Number of times the body is instantiated."),
        "in_features": ("Input features.", "Size of the input dimension for this linear layer."),
        "out_features": ("Output features.", "Size of the output dimension for this linear layer."),
        "bias": ("Bias term.", "Whether the linear layer includes a learnable bias."),
        "eps": ("Normalization epsilon.", "Small constant for numerical stability."),
        "base": ("RoPE base.", "Base frequency used by rotary position embeddings."),
        "axis": ("Softmax axis.", "Dimension along which softmax is applied."),
        "kernel_size": ("Kernel size.", "Width of the 1D convolution kernel."),
        "k": ("Top-k count.", "Number of largest entries to keep."),
        "dtype": ("Target dtype.", "Concrete dtype for the explicit cast."),
        "activation": ("FFN activation.", "Activation function used inside dense and expert feed-forward blocks."),
        "attn_out_bias": ("Attention output bias.", "Adds a learnable bias to the attention output projection; some export targets require this off."),
        "big_d_ff": ("Big-expert width.", "Feed-forward width for the extra-large experts in a heterogeneous expert pool."),
        "dense_d_ff": ("Dense FFN width.", "Feed-forward width for dense layers mixed with routed expert layers."),
        "dense_target": ("Dense layer target.", "Selects where dense feed-forward layers are placed in a hybrid architecture."),
        "expand": ("Expansion ratio.", "Multiplies a base width when sizing a state-space or feed-forward block."),
        "expert_d_ff": ("Expert FFN width.", "SwiGLU hidden width for each routed expert."),
        "expert_renorm": ("Renormalize expert weights.", "Renormalizes selected top-k router weights so they sum to one."),
        "mamba_dt_rank": ("Mamba delta rank.", "Rank used for the state-space time-step projection; zero selects the automatic default."),
        "mamba_expand": ("Mamba expansion.", "Expansion factor from model width to the state-space mixer width."),
        "mamba_norm": ("Mamba normalization.", "Normalization layer used inside the state-space mixer."),
        "mamba_parallel_combine": ("Parallel mixer combine.", "How parallel Mamba and attention branches are combined: add or gate."),
        "mixer_pattern": ("Mixer layer pattern.", "Sequence of attention and Mamba mixer choices per layer; empty uses the default alternation."),
        "n_big_experts": ("Big-expert count.", "Number of routed experts that use the larger feed-forward width in a heterogeneous pool."),
        "n_shared_experts": ("Shared-expert count.", "Number of experts applied to every token alongside the routed experts."),
        "position_type": ("Position encoding.", "Positional encoding scheme used by attention layers, such as RoPE."),
        "prerouter_hidden": ("Pre-router hidden width.", "Hidden width of per-layer routing-prediction heads; zero disables the pre-router."),
        "prerouter_loss_coef": ("Pre-router loss weight.", "Weight of the auxiliary routing-prediction cross-entropy loss."),
        "shared_d_ff": ("Shared-expert width.", "SwiGLU hidden width for each shared expert."),
        "shared_expert_gate": ("Gate shared experts.", "Scales shared-expert outputs with a learned sigmoid gate; required by some export targets."),
        "sticky_anchor_coef": ("Sticky anchor weight.", "Weight of the windowed-anchor routing consistency loss."),
        "sticky_window": ("Sticky window size.", "Token window used by the sticky-routing anchor variant; zero disables the windowed form."),
    }
    port_help = {
        "config": ("Configuration connection.", "Passes architecture/config values between nodes."),
        "preset": ("Preset output.", "Provides the selected base preset."),
        "mixer": ("Mixer output.", "Provides a sequence-mixer choice to downstream blocks."),
        "attention": ("Attention branch.", "Attention mixer stream for a parallel mixer."),
        "mamba": ("State-space branch.", "Mamba mixer stream for a parallel mixer."),
        "block": ("Block output.", "Transformed hidden stream from one transformer block."),
        "blocks": ("Block input.", "Block pattern fed into a stack/repeat node."),
        "tokens": ("Token IDs.", "Integer token stream entering the model."),
        "mask": ("Attention mask.", "Mask tensor indicating valid positions."),
        "position": ("Positions.", "Position inputs for embeddings."),
        "hidden": ("Hidden activations.", "Main tensor flow between model blocks."),
        "logits": ("Output logits.", "Unnormalized token predictions."),
        "aux": ("Auxiliary term.", "Optional scalar auxiliary loss/term."),
        "predictions": ("Predictions.", "Model outputs consumed by training/loss."),
        "gate": ("Gate signal.", "Controls how the hidden stream is modulated."),
        "activations": ("Residual activations.", "Streams combined by residual add."),
        "a": ("First operand.", "Left-hand input applied to a binary tensor operation."),
        "b": ("Second operand.", "Right-hand input applied to a binary tensor operation."),
        "x": ("Input tensor.", "Input activations consumed by an operation."),
        "y": ("Output tensor.", "Result produced by an operation."),
        "ids": ("Token IDs.", "Integer token indices fed into an embedding lookup."),
        "indices": ("Selected indices.", "Indices chosen by a top-k operation."),
        "values": ("Selected values.", "Values chosen by a top-k operation."),
        "scores": ("Attention scores.", "Raw attention scores before masking."),
        "routing": ("Routing logits.", "Router assignments passed to top-k selection."),
        "dispatched": ("Dispatched tokens.", "Per-expert token slices passed to expert computation."),
        "combined": ("Combined expert output.", "Expert outputs merged back into a hidden stream."),
        "masked": ("Masked scores.", "Attention scores after applying the causal mask."),
        "body": ("Repeated body.", "Block stream executed once per repeat iteration."),
        "embedding": ("Embedding output.", "Dense token vectors produced by an embedding lookup."),
    }
    nodes = {}
    for op in OP_REGISTRY:
        summary, details = node_help.get(op, (op + " node.", "See the node's ports and config fields for details."))
        nodes[op] = {"summary": summary, "details": details}
    technical = {
        "Core": "Arch config keys are lowered into the compiler's model config.",
        "Transformer Block": "Lowers to ordered transformer blocks in the graph plan.",
        "Preset/Base": "Sets base_preset; later config nodes can override its values.",
        "LM Head": "tie_weights is a model-level config knob, not an edge.",
        "Op Cast": "Explicit cast is the only supported port dtype conversion.",
    }
    for op, txt in technical.items():
        if op in nodes:
            nodes[op]["technical"] = txt
    return {
        "nodes": nodes,
        "fields": {k: {"short": short, "long": long} for k, (short, long) in field_help.items()},
        "ports": {k: {"short": short, "long": long} for k, (short, long) in port_help.items()},
    }

PAGE = PAGE.replace("__BP_UI_NODE_LIMIT__", str(UI_GRAPH_NODE_LIMIT))
PAGE = PAGE.replace("__BP_UI_EDGE_LIMIT__", str(UI_GRAPH_EDGE_LIMIT))
PAGE = PAGE.replace("__BP_MAX_N_LAYER__", str(MAX_N_LAYER))
PAGE = PAGE.replace("__BP_PORT_REGISTRY__", json.dumps({
    op: {"inputs": [{"name": p.name, "repeatable": p.repeatable,
                     "valueType": p.value_type}
                     for p in spec.inputs],
          "outputs": [{"name": p.name, "repeatable": p.repeatable,
                       "valueType": p.value_type}
                      for p in spec.outputs]}
    for op, spec in OP_REGISTRY.items()}, separators=(",", ":")))
PAGE = PAGE.replace("__BP_CONFIG_SCHEMA__", json.dumps(_bp_config_schema(), separators=(",", ":")))
PAGE = PAGE.replace("__BP_HELP_REGISTRY__", json.dumps(_bp_help_registry(), separators=(",", ":")))


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        # never let the browser cache the page/API: stale HTML+JS would
        # render against a newer server with no way to recover but a
        # manual hard refresh
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        hub: Hub = self.server.hub
        if self.path.startswith("/hub"):
            from presets import PRESETS, _load_user_presets
            presets = list(PRESETS)
            presets += [p for p in self.server.hub.summaries if p not in presets]
            devices = getattr(hub, "devices", None) or device_details()
            vram_gib = None
            if devices.get("cuda"):
                probe = getattr(hub, "_vram_gib", None)
                vram_gib = probe() if probe else free_vram_gib()
            body = json.dumps({
                "now": time.time(),
                "active_run": hub.state.get("active_run"),
                "busy": hub.busy(),
                "status": hub.active_status(),
                "active_summary": hub.active_run_summary(),
                "last_settings": hub.state.get("last_settings", {}),
                "available_gib": hub._available_gib(),
                "devices": devices,
                "vram_gib": vram_gib,
                "summaries": hub.summaries,
                "presets": presets,
                "user_presets": list(_load_user_presets()),
                "datasets": hub.datasets(),
                "checkpoints": hub.checkpoints(),
            }).encode()
            self._send(200, body, "application/json")
        elif self.path.startswith("/fs"):
            try:
                out = hub.fs_list(self._query_param("path") or "")
            except (OSError, ValueError) as e:
                self._send(400, json.dumps({"error": str(e)}).encode(),
                           "application/json")
            else:
                self._send(200, json.dumps(out).encode(), "application/json")
        elif self.path.startswith("/preprocess"):
            body = json.dumps({**hub.preproc_status(),
                               "datasets": hub.datasets()}).encode()
            self._send(200, body, "application/json")
        elif self.path.startswith("/metrics"):
            run = self._query_param("run") \
                or self.server.hub.state.get("_forced_view") \
                or hub.state.get("active_run") or hub.latest_run()
            if not run:
                body = json.dumps({"now": time.time(), "config": None,
                                   "status": None, "events": [],
                                   "history_events": []}).encode()
                self._send(200, body, "application/json")
            else:
                tail = hub.tail_for(run)
                events = tail.poll()
                status = hub.status_for(run)
                if status is None and hub.state.get("active_run") == run \
                        and hub.state.get("active_pid"):
                    if not hub._pid_alive(hub.state["active_pid"]):
                        status = {"status": "dead", "step": 0, "t": time.time()}
                try:
                    mstat = tail.path.stat()
                    metrics_sig = f"{mstat.st_mtime_ns}:{mstat.st_size}"
                except OSError:
                    metrics_sig = "-"
                try:
                    status_sig = str((tail.run_dir / "status.json").stat().st_mtime_ns)
                except OSError:
                    status_sig = "-"
                config_sig = json.dumps(tail.config, sort_keys=True)
                sig = (metrics_sig, status_sig, tail.offset, config_sig,
                       tail.history_sig)
                with METRICS_LOCK:
                    cached = METRICS_CACHE.get(run)
                    if cached and cached[0] == sig:
                        body = cached[1]
                    else:
                        payload = {"now": time.time(), "run": run,
                                   "config": tail.config, "status": status,
                                   "events": events,
                                   "history_events": tail.history_events}
                        body = json.dumps(payload, separators=(",", ":")).encode()
                        mstat = None
                        try:
                            mstat = tail.path.stat()
                            new_sig = (f"{mstat.st_mtime_ns}:{mstat.st_size}",
                                       status_sig, tail.offset, config_sig,
                                       tail.history_sig)
                        except OSError:
                            new_sig = ("-", status_sig, tail.offset, config_sig,
                                       tail.history_sig)
                        METRICS_CACHE[run] = (new_sig, body)
                        if len(METRICS_CACHE) > 16:
                            METRICS_CACHE.pop(next(iter(METRICS_CACHE)))
                self._send(200, body, "application/json")
        elif self.path.startswith("/summary"):
            force = self._query_param("force") == "1"
            key = summary_cache_key(self.path)
            if force:
                key = f"{key}|force:{time.monotonic_ns()}"
            now = time.monotonic()
            with SUMMARY_LOCK:
                cached = SUMMARY_CACHE.get(key)
                if not force and cached and now - cached["at"] < SUMMARY_TTL:
                    self._send(200, cached["body"], "application/json")
                    return
                event = SUMMARY_INFLIGHT.get(key)
                leader = event is None
                if leader:
                    event = threading.Event()
                    SUMMARY_INFLIGHT[key] = event
            if not leader and not force:
                event.wait(timeout=SUMMARY_TTL + 5)
                with SUMMARY_LOCK:
                    cached = SUMMARY_CACHE.get(key)
                if cached:
                    self._send(200, cached["body"], "application/json")
                    return
            from presets import (ARCH_BOOLS, ARCH_ENUMS, ARCH_KEYS,
                                 ARCH_STRINGS, ARCH_ZERO_OK, PRESETS)
            q = self._query_param
            preset = q("preset") or "spec32"
            resume = q("resume")
            overrides = {}
            code = 200
            body = None
            ok = False
            try:
                try:
                    for k in (*ARCH_KEYS, *ARCH_ZERO_OK):
                        if q(k):
                            overrides[k] = int(q(k))
                    for k in ARCH_BOOLS:
                        if q(k) not in (None, ""):
                            overrides[k] = bool(int(q(k)))
                    for k in (*ARCH_ENUMS, *ARCH_STRINGS):
                        if q(k) not in (None, ""):
                            overrides[k] = q(k)
                    graph_plan_raw = q("graph_plan")
                    graph_plan = (json.loads(graph_plan_raw)
                                  if graph_plan_raw not in (None, "") else None)
                    preset_label = preset if not overrides else None
                    spec = None
                    s = None
                    if resume:
                        ck = hub.resolve_ckpt(resume)
                        if ck:
                            s = hub.ckpt_run_summary(ck)
                        if s is not None:
                            spec = runnable_spec_from_config(
                                s["config"], summary=s)
                        else:
                            spec = runnable_spec_from_preset(
                                preset, overrides=overrides or None,
                                module_plan=graph_plan,
                                preset_label=preset_label)
                            s = spec["summary"]
                            s["resume_unverified"] = True
                    else:
                        spec = runnable_spec_from_preset(
                            preset, overrides=overrides or None,
                            module_plan=graph_plan,
                            preset_label=preset_label)
                        s = spec["summary"]
                except (ValueError, KeyError, TypeError) as e:
                    code = 400
                    body = json.dumps({"error": str(e)}).encode()
                except Exception as e:
                    code = 400
                    body = json.dumps({"error": f"summary failed: {e}"}).encode()
                else:
                    caps = spec["capabilities"]
                    s = s or {}
                    s["export_capabilities"] = caps
                    s["export_problems"] = caps["reasons"]["gguf_qwen2moe"]
                    body = json.dumps({"summary": s}).encode()
                    if (not overrides and graph_plan is None and not resume
                            and preset in PRESETS):
                        hub.summaries[preset] = s
                    ok = True
            finally:
                with SUMMARY_LOCK:
                    if ok and body is not None:
                        SUMMARY_CACHE[key] = {"at": time.monotonic(),
                                              "body": body}
                        if len(SUMMARY_CACHE) > 64:
                            SUMMARY_CACHE.pop(next(iter(SUMMARY_CACHE)))
                    SUMMARY_INFLIGHT.pop(key, None)
                    event.set()
            self._send(code, body, "application/json")
        elif self.path.startswith("/landscape"):
            run = self._query_param("run") \
                or self.server.hub.state.get("_forced_view") \
                or hub.state.get("active_run") or hub.latest_run()
            path = (RUNS_DIR / run / "loss_landscape.json" if run
                    and re.fullmatch(r"[\w.-]+", run) else None)
            if path is None or not path.exists():
                self._send(404, b"no landscape artifact", "text/plain")
            else:
                try:
                    data = path.read_bytes()
                except OSError:
                    self._send(404, b"no landscape artifact", "text/plain")
                else:
                    self._send(200, data, "application/json")
        elif self.path.startswith("/blueprints"):
            from blueprint import list_blueprints
            self._send(200, json.dumps(
                {"blueprints": list_blueprints()}).encode(), "application/json")
        elif self.path.startswith("/blueprint"):
            from blueprint import load_blueprint
            name = unquote(self._query_param("name") or "")
            try:
                data = load_blueprint(name)
            except (OSError, ValueError, json.JSONDecodeError) as e:
                self._send(400, json.dumps({"error": str(e)}).encode(),
                           "application/json")
            else:
                self._send(200, json.dumps(data).encode(), "application/json")
        elif self.path.startswith("/vendor/"):
            name = unquote(self.path.split("?", 1)[0].rsplit("/", 1)[-1])
            if name not in ("chart.umd.min.js", "chartjs-plugin-zoom.min.js"):
                self._send(404, b"not found", "text/plain")
                return
            vendored = SCRIPTS_DIR / "vendor" / name
            try:
                body = vendored.read_bytes()
            except OSError:
                self._send(404, b"not found", "text/plain")
            else:
                self._send(200, body, "application/javascript")
        elif self.path == "/" or self.path.startswith("/index"):
            self._send(200, PAGE.encode(), "text/html")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        hub: Hub = self.server.hub
        if self.path.startswith("/preprocess"):
            try:
                length = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                req = {}
            action = req.get("action", "run")
            if action == "stop":
                ok, msg = hub.stop_preprocess()
            else:
                req["action"] = action
                ok, msg = hub.start_preprocess(req)
            self._send(200 if ok else 409,
                       json.dumps({"ok": ok, "message": msg}).encode(),
                       "application/json")
        elif self.path.startswith("/preset"):
            try:
                length = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                req = {}
            action = req.get("action", "save")
            if action == "delete":
                ok, msg = hub.delete_preset(req)
            elif action == "update":
                ok, msg = hub.update_preset(req)
            elif action == "save":
                ok, msg = hub.save_preset(req)
            else:
                ok, msg = False, f"unknown preset action: {action}"
            self._send(200 if ok else 400,
                       json.dumps({"ok": ok, "message": msg}).encode(),
                       "application/json")
        elif self.path.startswith("/start"):
            try:
                length = int(self.headers.get("Content-Length", 0))
                settings = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                settings = {}
            ok, msg = hub.start_run(settings)
            self._send(200 if ok else 409,
                       json.dumps({"ok": ok, "message": msg}).encode(),
                       "application/json")
        elif self.path.startswith("/control"):
            try:
                length = int(self.headers.get("Content-Length", 0))
                action = json.loads(self.rfile.read(length) or b"{}").get("action")
            except json.JSONDecodeError:
                action = None
            if action == "quit":
                self._send(200, json.dumps(
                    {"ok": True, "action": "quit",
                     "message": "dashboard server quitting"}).encode(),
                    "application/json")
                # serve_forever runs in the main thread; stop it from here
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            ok, msg = hub.control(action)
            self._send(200 if ok else 400,
                       json.dumps({"ok": ok, "action": action, "message": msg}).encode(),
                       "application/json")
        elif self.path.startswith("/blueprint"):
            from blueprint import (apply_quick_tuning, blueprint_from_form,
                                   compile_blueprint, delete_blueprint,
                                   load_blueprint, new_blueprint,
                                   project_quick_tuning, save_blueprint)

            def with_quick_tuning(out, bp):
                try:
                    out["quick_tuning"] = project_quick_tuning(bp)
                except (ValueError, TypeError, KeyError):
                    pass
                return out

            try:
                length = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(length) or b"{}")
            except (ValueError, json.JSONDecodeError):
                req = {}
            action = req.get("action", "compile")
            try:
                if action in ("compile", "validate"):
                    out = compile_blueprint(req.get("blueprint") or {})
                    if req.get("blueprint"):
                        with_quick_tuning(out, req.get("blueprint"))
                elif action == "project":
                    bp = req.get("blueprint") or {}
                    out = {"ok": True, "quick_tuning": project_quick_tuning(bp)}
                elif action in ("from-form", "synthesize"):
                    bp = blueprint_from_form(req.get("settings") or {})
                    out = compile_blueprint(bp)
                    out["blueprint"] = bp
                    with_quick_tuning(out, bp)
                elif action == "apply-form":
                    applied = apply_quick_tuning(
                        req.get("blueprint") or {},
                        req.get("settings") or {},
                        rebase=req.get("rebase") or "keep",
                    )
                    bp = applied["blueprint"]
                    out = compile_blueprint(bp)
                    out["blueprint"] = bp
                    out["notices"] = applied["notices"]
                    out["preset_changed"] = applied["preset_changed"]
                    with_quick_tuning(out, bp)
                elif action == "new":
                    bp = new_blueprint(req.get("name") or "ssd-blueprint",
                                       req.get("preset") or "spec32")
                    out = compile_blueprint(bp)
                    out["blueprint"] = bp
                    with_quick_tuning(out, bp)
                elif action == "save":
                    path = save_blueprint(req.get("blueprint") or {})
                    out = {"ok": True, "path": str(path),
                           "message": f"saved {path.name}"}
                elif action == "load":
                    bp = load_blueprint(req.get("name") or "")
                    out = {"ok": True, "blueprint": bp,
                           "message": f"loaded {bp['name']}"}
                    with_quick_tuning(out, bp)
                elif action == "delete":
                    ok = delete_blueprint(req.get("name") or "")
                    out = {"ok": ok,
                           "message": "deleted" if ok else "blueprint not found"}
                else:
                    raise ValueError(f"unknown blueprint action: {action}")
            except (ValueError, OSError, TypeError, KeyError) as e:
                out = {"ok": False, "error": str(e)}
            self._send(200 if out.get("ok") else 400,
                       json.dumps(out).encode(), "application/json")
        else:
            self._send(404, b"not found", "text/plain")

    def _query_param(self, key: str) -> str | None:
        if "?" not in self.path:
            return None
        for part in self.path.split("?", 1)[1].split("&"):
            k, _, v = part.partition("=")
            if k == key:
                return unquote_plus(v)
        return None

    def log_message(self, *args):  # silence request logging
        pass


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=False)
    g.add_argument("--run", help="Force-watch this run instead of the active one.")
    g.add_argument("--latest", action="store_true",
                   help="Force-watch the newest run.")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--wait", type=int, default=120)
    args = ap.parse_args()

    hub = Hub()
    forced = args.run or (hub.latest_run() if args.latest else None)

    class Server(ThreadingHTTPServer):
        pass
    srv = Server((args.host, args.port), Handler)
    srv.hub = hub
    hub.state["_forced_view"] = forced  # informational
    url = f"http://{args.host}:{args.port}"
    print(f"[hub] dashboard at {url} (Ctrl+C to stop)")
    print(f"[hub] active run: {hub.state.get('active_run') or 'none'}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        print("[hub] server stopped")


if __name__ == "__main__":
    main()
