"""Dataset artifact contract for preprocessed dataset directories.

Owns reading/writing/interpreting the files that make up a dataset build:
train/val bins, meta.json, tokenizer.json, build/progress state, and
compatibility checks used by dashboard/train/export/data loading.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

BUILD_VERSION = 1
PROGRESS_NAME = "progress.json"
BUILD_NAME = "build.json"
META_NAME = "meta.json"
TOKENIZER_NAME = "tokenizer.json"
SAMPLES_NAME = "samples.json"
TRAIN_BIN = "train.bin"
VAL_BIN = "val.bin"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def read_json(path: Path) -> Any | None:
    try:
        return _read_json(path)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None


def read_dict(path: Path) -> dict | None:
    data = read_json(path)
    return data if isinstance(data, dict) else None


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def file_info(path: Path) -> dict | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return {"size": stat.st_size, "mtime": stat.st_mtime}


def bin_dtype(vocab: int) -> str:
    return "uint16" if int(vocab) <= 65_535 else "uint32"


def meta_dtype(meta: dict | None, default: str = "uint16") -> np.dtype:
    dtype = (meta or {}).get("dtype")
    return np.dtype(dtype) if dtype in ("uint16", "uint32") else np.dtype(default)


def read_tokenizer(data_dir: Path) -> dict:
    return read_dict(data_dir / TOKENIZER_NAME) or {}


def tokenizer_info(data_dir: Path, meta: dict | None = None) -> dict:
    meta = meta or {}
    vocab = meta.get("vocab_size")
    dtype = meta.get("dtype")
    eot = meta.get("eot_token_id")
    tok = None
    if vocab in (None, "") or dtype in (None, "") or eot in (None, ""):
        tok = read_tokenizer(data_dir)
    if vocab in (None, ""):
        added = (tok or {}).get("added_tokens") or []
        mv = ((tok or {}).get("model") or {}).get("vocab") or {}
        top = max([t.get("id", -1) for t in added] + list(mv.values()) + [-1])
        vocab = int(top) + 1 if top >= 0 else None
    if dtype in (None, ""):
        dtype = bin_dtype(vocab) if vocab not in (None, "") else "uint16"
    if eot in (None, ""):
        for t in ((tok or {}).get("added_tokens") or []):
            if t.get("content") in ("<|endoftext|>", "<|eot|>"):
                eot = t.get("id")
                break
        if eot in (None, "") and ((tok or {}).get("model") or {}).get("type") == "BPE" and vocab not in (None, ""):
            eot = int(vocab) - 1
    tokenizer = meta.get("tokenizer") or "unknown"
    return {
        "vocab_size": int(vocab) if vocab not in (None, "") else None,
        "dtype": dtype,
        "eot_token_id": int(eot) if eot not in (None, "") else None,
        "tokenizer": str(tokenizer),
        "tokenizer_sha256": meta.get("tokenizer_sha256"),
        "restricted_vocab": bool(meta.get("restricted_vocab")),
    }


def infer_meta(data_dir: Path, meta: dict | None = None, *,
               allow_incomplete: bool = False) -> dict | None:
    data_dir = Path(data_dir)
    train = data_dir / TRAIN_BIN
    val = data_dir / VAL_BIN
    if meta is None and not train.exists() and not allow_incomplete:
        return None
    out = dict(meta or {})
    info = tokenizer_info(data_dir, out)
    out.setdefault("vocab_size", info["vocab_size"])
    out.setdefault("dtype", info["dtype"] or "uint16")
    out.setdefault("tokenizer", info["tokenizer"])
    if info["eot_token_id"] is not None:
        out.setdefault("eot_token_id", info["eot_token_id"])
    itemsize = 2 if out.get("dtype") == "uint16" else 4
    try:
        out.setdefault("train_tokens", train.stat().st_size // itemsize)
    except OSError:
        pass
    try:
        if val.exists():
            out.setdefault("val_tokens", val.stat().st_size // itemsize)
    except OSError:
        pass
    files = out.get("files") if isinstance(out.get("files"), dict) else {}
    files.setdefault("train", str(train))
    if val.exists():
        files.setdefault("val", str(val))
    out["files"] = files
    out.setdefault("total_documents", None)
    return out


def build_state(data_dir: Path) -> dict | None:
    return read_dict(Path(data_dir) / BUILD_NAME)


def meta_state(data_dir: Path) -> dict | None:
    return read_dict(Path(data_dir) / META_NAME)


def progress_state(progress_file: Path, pid: int | None) -> dict | None:
    data = read_dict(progress_file)
    if not data or not pid or data.get("pid") != pid:
        return None
    return data


def pid_alive(pid: Any) -> bool:
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def artifact_status(data_dir: Path) -> dict:
    data_dir = Path(data_dir)
    names = (TOKENIZER_NAME, TRAIN_BIN, VAL_BIN, META_NAME, SAMPLES_NAME, BUILD_NAME)
    return {name: file_info(data_dir / name) for name in names}


def incomplete_reason(data_dir: Path, meta: dict | None = None,
                      build: dict | None = None,
                      artifacts: dict | None = None) -> str | None:
    data_dir = Path(data_dir)
    artifacts = artifacts or artifact_status(data_dir)
    build = build if build is not None else build_state(data_dir)
    if build:
        status = str(build.get("status") or "")
        if status in ("building", "interrupted", "error"):
            return f"build {status}: resume with --resume or rebuild"
    if meta is None:
        return "meta.json missing (build interrupted/incomplete)"
    status = str(meta.get("status") or "")
    if status and status != "ok":
        return str(meta.get("incomplete_reason") or f"meta status {status}")
    if meta.get("recovered"):
        return str(meta.get("recovered_reason") or "recovered metadata")
    if meta.get("incomplete"):
        return str(meta.get("incomplete_reason") or "dataset marked incomplete")
    if not meta.get("finished_at"):
        return "meta.json has no finished_at (unfinished build)"
    if not artifacts.get(SAMPLES_NAME):
        return "samples.json missing (unfinished build)"
    meta_mtime = (artifacts.get(META_NAME) or {}).get("mtime")
    if meta_mtime:
        for name in (TRAIN_BIN, VAL_BIN):
            mtime = (artifacts.get(name) or {}).get("mtime")
            if mtime and mtime > meta_mtime:
                return f"{name} is newer than meta.json (stale build)"
    return None


def inspect_dataset(data_dir: Path, progress_file: Path | None = None) -> dict | None:
    data_dir = Path(data_dir)
    build = build_state(data_dir)
    train = data_dir / TRAIN_BIN
    if not train.exists() and not build:
        return None
    artifacts = artifact_status(data_dir)
    meta_raw = meta_state(data_dir)
    meta = infer_meta(data_dir, meta_raw, allow_incomplete=bool(build))
    if meta is None:
        return None
    reason = incomplete_reason(data_dir, meta=meta_raw, build=build, artifacts=artifacts)
    if reason:
        meta["incomplete"] = True
        meta["incomplete_reason"] = reason
    info = tokenizer_info(data_dir, meta)
    progress = progress_state(progress_file, (build or {}).get("pid")) if progress_file else None
    return {
        "path": str(data_dir),
        "train_tokens": meta.get("train_tokens"),
        "val_tokens": meta.get("val_tokens"),
        "docs": meta.get("total_documents"),
        "incomplete": bool(meta.get("incomplete")),
        "incomplete_reason": meta.get("incomplete_reason"),
        "meta": meta,
        "build": build,
        "progress": progress,
        "artifacts": artifacts,
        "tokenizer": info,
    }


def fmt_bytes(value: Any) -> str:
    try:
        n = float(value)
    except (TypeError, ValueError):
        return "?"
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return "?"


def fmt_duration(value: Any) -> str:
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


def preproc_phase(out_dir: Path | None, running: bool, st: dict | None = None,
                  progress: dict | None = None,
                  duration_s: float | None = None) -> dict:
    st = st or {}
    out_dir = Path(out_dir) if out_dir else None
    artifacts = artifact_status(out_dir) if out_dir else {k: None for k in (TOKENIZER_NAME, TRAIN_BIN, VAL_BIN, META_NAME)}
    build = build_state(out_dir) if out_dir else None
    meta = meta_state(out_dir) if out_dir else None
    if not running:
        reason = incomplete_reason(out_dir, meta=meta, build=build, artifacts=artifacts) if out_dir else None
        if reason:
            detail = reason
            if duration_s:
                detail += f" | ran {fmt_duration(duration_s)}"
            return {"code": "interrupted", "label": "interrupted",
                    "detail": detail, "percent": None, "indeterminate": False}
        if (artifacts.get(META_NAME) or {}).get("size"):
            detail = "dataset artifacts are present"
            if duration_s:
                detail += f" | took {fmt_duration(duration_s)}"
            return {"code": "finished", "label": "finished",
                    "detail": detail, "percent": 1.0, "indeterminate": False}
        if build:
            return {"code": "idle", "label": "idle",
                    "detail": "build state present but process is not running",
                    "percent": None, "indeterminate": False}
        return {"code": "idle", "label": "idle",
                "detail": "no preprocessing run active",
                "percent": None, "indeterminate": False}

    if progress:
        code = str(progress.get("phase") or "working")
        pct = progress.get("percent")
        if pct is None and progress.get("total_tokens") is not None and progress.get("target_tokens"):
            try:
                pct = min(1.0, float(progress["total_tokens"]) / float(progress["target_tokens"]))
            except (TypeError, ValueError, ZeroDivisionError):
                pct = None
        if pct is None and progress.get("chars") is not None and progress.get("target_chars"):
            try:
                pct = min(1.0, float(progress["chars"]) / float(progress["target_chars"]))
            except (TypeError, ValueError, ZeroDivisionError):
                pct = None
        bits = []
        if progress.get("group"):
            bits.append(str(progress["group"]))
        if progress.get("docs") is not None:
            try:
                bits.append(f"{int(progress['docs']):,} docs")
            except (TypeError, ValueError):
                pass
        if progress.get("total_tokens") is not None:
            try:
                tok = f"{int(progress['total_tokens']):,} tok"
                if pct is not None:
                    tok += f" ({pct * 100:.0f}%)"
                bits.append(tok)
            except (TypeError, ValueError):
                pass
        if progress.get("rate"):
            try:
                bits.append(f"{float(progress['rate']):,.0f} docs/s")
            except (TypeError, ValueError):
                pass
        if progress.get("chars") is not None:
            chars = fmt_bytes(progress["chars"])
            if progress.get("target_chars"):
                chars += " / " + fmt_bytes(progress["target_chars"])
            bits.append(chars)
        if progress.get("groups_done") and progress.get("groups_total"):
            bits.append(f"group {progress['groups_done']}/{progress['groups_total']}")
        if progress.get("out"):
            bits.append(str(progress["out"]))
        if progress.get("dry_run") and code != "done":
            bits.append("dry run")
        if code in ("done", "error") and duration_s:
            bits.append(f"took {fmt_duration(duration_s)}")
        return {"code": code, "label": code.replace("_", " "),
                "detail": " | ".join(bits) or "working",
                "percent": pct, "indeterminate": pct is None}

    args = st.get("args") or {}
    tokenizer_file = artifacts.get(TOKENIZER_NAME)
    train = artifacts.get(TRAIN_BIN)
    val = artifacts.get(VAL_BIN)
    meta_f = artifacts.get(META_NAME)
    if meta_f and (train or val):
        return {"code": "finalizing", "label": "writing final metadata",
                "detail": "meta.json written; finishing up",
                "percent": 1.0, "indeterminate": False}
    if train or val:
        pct = None
        try:
            target = float(args.get("target_tokens") or 0)
            vocab = int(args.get("vocab_size") or 50257)
            width = 4 if vocab > 65535 else 2
            if target > 0:
                total_bytes = (train or {}).get("size", 0) + (val or {}).get("size", 0)
                pct = min(1.0, total_bytes / width / target)
        except (TypeError, ValueError, ZeroDivisionError):
            pct = None
        bits = []
        if train:
            bits.append("train.bin " + fmt_bytes(train["size"]))
        if val:
            bits.append("val.bin " + fmt_bytes(val["size"]))
        return {"code": "tokenizing", "label": "tokenizing",
                "detail": " | ".join(bits), "percent": pct,
                "indeterminate": pct is None}
    if args.get("tokenizer") in ("custom-bpe", "qwen2-restricted") and not tokenizer_file:
        return {"code": "tokenizer", "label": "sampling / training tokenizer",
                "detail": "silent stage in this run; no log output expected yet",
                "percent": None, "indeterminate": True}
    if tokenizer_file:
        return {"code": "planning", "label": "measuring density / planning",
                "detail": "tokenizer.json ready; preparing tokenization",
                "percent": None, "indeterminate": True}
    return {"code": "starting", "label": "starting",
            "detail": "waiting for preprocess.py status",
            "percent": None, "indeterminate": True}


def check_bin_ids(path: Path, vocab_size: int) -> None:
    """Validate token IDs in a binary shard are within vocab range."""
    dtype = np.uint16 if int(vocab_size) <= 65_535 else np.uint32
    width = np.dtype(dtype).itemsize
    size = Path(path).stat().st_size
    sample = min(size, 1 << 20)
    sample -= sample % width
    if not sample:
        return
    chunks = []
    with Path(path).open("rb") as f:
        head = np.frombuffer(f.read(sample), dtype=dtype)
        chunks.append(head)
        if size > sample:
            f.seek(size - sample)
            chunks.append(np.frombuffer(f.read(sample), dtype=dtype))
    for ids in chunks:
        if ids.size and int(ids.max()) >= int(vocab_size):
            raise ValueError(f"{Path(path).name} has token id {int(ids.max())} >= vocab {int(vocab_size)}; reprocess the dataset")


def load_restriction(data_dir: Path) -> dict | None:
    path = Path(data_dir) / "tokenizer.restriction.json"
    return read_dict(path)


def validate_dataset_for_training(data_dir: Path, cfg_vocab_size: int,
                                  cfg_tokenizer: str | None = None,
                                  *, check_bins: bool = True,
                                  require_complete: bool = True) -> dict:
    data_dir = Path(data_dir)
    insp = inspect_dataset(data_dir)
    meta = (insp or {}).get("meta") if insp else read_dict(data_dir / META_NAME)
    if meta is None:
        raise ValueError(f"dataset not found: {data_dir}")
    if require_complete and insp and insp.get("incomplete"):
        raise ValueError(f"dataset {data_dir.name!r} is incomplete: {insp.get('incomplete_reason', 'meta.json missing')}")
    meta_vocab = meta.get("vocab_size")
    if meta_vocab not in (None, "") and int(meta_vocab) != int(cfg_vocab_size):
        raise ValueError(f"model vocab {cfg_vocab_size} does not match dataset meta vocab {meta_vocab}")
    tokenizer = str(meta.get("tokenizer") or "")
    if tokenizer == "qwen2-restricted":
        if not meta.get("restricted_vocab"):
            raise ValueError(f"dataset {data_dir} is not marked restricted-vocab")
        restriction = load_restriction(data_dir)
        if not restriction:
            raise ValueError("unreadable tokenizer.restriction.json")
        if int(restriction.get("effective_vocab_size", -1)) != int(cfg_vocab_size):
            raise ValueError("restricted tokenizer vocab does not match model vocab")
        want_hash = restriction.get("tokenizer_sha256")
        meta_hash = meta.get("tokenizer_sha256")
        if want_hash and meta_hash and want_hash != meta_hash:
            raise ValueError("restricted tokenizer hash does not match dataset meta")
    if check_bins:
        for split in (TRAIN_BIN, VAL_BIN):
            path = data_dir / split
            if path.exists():
                check_bin_ids(path, cfg_vocab_size)
    return {"meta": meta, "tokenizer": tokenizer, "inspection": insp}


def validate_resume_compatibility(run_cfg: dict | None, meta: dict | None) -> None:
    run_cfg = run_cfg or {}
    meta = meta or {}
    run_tok = run_cfg.get("tokenizer")
    ds_tok = meta.get("tokenizer")
    if run_tok and ds_tok and str(run_tok) != str(ds_tok):
        raise ValueError(f"checkpoint tokenizer {run_tok!r} does not match dataset tokenizer {ds_tok!r}")


def export_data_defaults(data_dir: Path) -> dict:
    meta = meta_state(data_dir) or {}
    info = tokenizer_info(data_dir, meta)
    return {
        "meta": meta,
        "tokenizer": str(info.get("tokenizer") or meta.get("tokenizer") or "gpt2"),
        "eot_id": info.get("eot_token_id", meta.get("eot_token_id")),
    }

def validate_training_request(data_dir: Path, *, vocab_override: int | None = None,
                              resume_config: dict | None = None,
                              meta: dict | None = None) -> dict:
    insp = inspect_dataset(data_dir)
    if insp is None:
        if meta is None:
            raise ValueError(f"dataset not found: {data_dir}")
        insp = {"meta": dict(meta), "incomplete": bool(meta.get("incomplete")),
                "incomplete_reason": meta.get("incomplete_reason")}
    meta = insp.get("meta") or {}
    if insp.get("incomplete"):
        raise ValueError(f"dataset {Path(data_dir).name!r} is incomplete: "
                         f"{insp.get('incomplete_reason', 'meta.json missing')}")
    ds_vocab = meta.get("vocab_size")
    try:
        ds_vocab = int(ds_vocab) if ds_vocab not in (None, "") else None
    except (TypeError, ValueError):
        ds_vocab = None
    if vocab_override is not None:
        if vocab_override < 1:
            raise ValueError("vocab size must be >= 1")
        if ds_vocab and vocab_override != ds_vocab:
            raise ValueError(f"vocab size {vocab_override} does not match dataset "
                             f"{Path(data_dir).name!r} ({ds_vocab}); pick a dataset built "
                             f"with vocab {vocab_override} or clear the override")
    model_vocab = int(vocab_override or ds_vocab or 0)
    ds_eot = meta.get("eot_token_id")
    try:
        ds_eot = int(ds_eot) if ds_eot not in (None, "") else None
    except (TypeError, ValueError):
        ds_eot = None
    if ds_eot is not None and ds_vocab and ds_eot >= ds_vocab:
        raise ValueError(f"dataset {Path(data_dir).name!r} EOT {ds_eot} is outside vocab {ds_vocab}")
    if meta.get("restricted_vocab") and not meta.get("tokenizer_sha256"):
        raise ValueError(f"restricted dataset {Path(data_dir).name!r} has no tokenizer hash in meta.json")
    if resume_config:
        ckpt_vocab = (resume_config.get("config") or {}).get("vocab_size", resume_config.get("vocab_size"))
        try:
            ckpt_vocab = int(ckpt_vocab) if ckpt_vocab not in (None, "") else None
        except (TypeError, ValueError):
            ckpt_vocab = None
        if ckpt_vocab and ds_vocab and ckpt_vocab != ds_vocab:
            # keep message compatible with dashboard completeness smoke test
            raise ValueError(f"checkpoint vocab {ckpt_vocab} does not match dataset "
                             f"{Path(data_dir).name!r} ({ds_vocab}); pick the matching dataset")
        ckpt_tok = str((resume_config.get("config") or {}).get("tokenizer") or "")
        ds_tok = str(meta.get("tokenizer") or "")
        if ckpt_tok and ds_tok and ckpt_tok != ds_tok:
            # keep message compatible with dashboard completeness smoke test
            raise ValueError(f"checkpoint tokenizer {ckpt_tok!r} does not match dataset "
                             f"{Path(data_dir).name!r} ({ds_tok!r})")
    if model_vocab > 0:
        # full check including restriction sidecar / bin ids
        validate_dataset_for_training(data_dir, model_vocab)
    return {"meta": meta, "inspection": insp, "model_vocab": model_vocab or None}
