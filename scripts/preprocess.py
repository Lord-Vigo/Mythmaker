"""Data preprocessing pipeline for LM training.

Collects files either from the legacy data/raw/<domain>/... layout or from
explicit file/directory inputs. In path mode the relative directory path is the
group label; in domain mode the first path component under data/raw remains
the domain label. Both modes share parsing, sampling, dedup and tokenization.

Supported file handlers: parquet, jsonl, json, csv, txt and source-code files
(detected by extension/content in path mode, or by the Source+Code domain in
legacy mode). Parsed documents are sampled against per-group budgets, deduplicated
by normalized content, tokenized with gpt2/qwen2/qwen2-restricted or a trained
custom GPT-2 BPE, and split into train.bin/val.bin. meta.json records tokenizer,
vocab, EOT, dtype,
group statistics and input provenance; tokenizer.json is snapshotted for
offline training and GGUF export.

CLI:
    python scripts/preprocess.py --dry-run
    python scripts/preprocess.py --target-tokens 3e9 --out mydata
    python scripts/preprocess.py --group-mode path --input /path/to/file.parquet
    python scripts/preprocess.py --tokenizer custom-bpe --vocab-size 65536
    python scripts/preprocess.py --tokenizer qwen2-restricted --vocab-size 50257
"""

import argparse
import ast
import csv
import hashlib
import io
import json
import os
import random
import re
import shutil
import signal
import statistics
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tqdm as tqdm_module
from transformers import GPT2TokenizerFast

from tokenizer_utils import (MIN_RESTRICTED_QWEN_VOCAB, RESTRICTED_QWEN_VERSION,
                             build_restricted_qwen_tokenizer,
                             describe_tokenizer_json)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
BASE_DIR = PROJECT_ROOT / "data" / "baseData"
OUT_DIR = PROJECT_ROOT / "data" / "processed"

EOT_ID = 50256
EOT_TOKEN = "<|endoftext|>"
TOKENIZER_TRAIN_CHARS = 256_000_000
GROUP_MODE = "domain"
SOURCE_LABELS: dict[Path, str] = {}
SOURCE_ROOTS: dict[Path, Path] = {}
RUNS_DIR = PROJECT_ROOT / "runs"
PROGRESS_FILE = RUNS_DIR / "preprocess" / "progress.json"
PROGRESS_INTERVAL = 1.0
_progress_start = time.monotonic()
_progress_lock = threading.Lock()
_progress_state = {"last": 0.0, "phase": ""}


def _atomic_write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def emit_progress(phase, force=False, **fields):
    now = time.monotonic()
    with _progress_lock:
        if (not force and phase == _progress_state["phase"]
                and now - _progress_state["last"] < PROGRESS_INTERVAL):
            return
        data = {"pid": os.getpid(), "phase": phase,
                "updated": time.time(), "elapsed": now - _progress_start,
                **fields}
        try:
            _atomic_write_json(PROGRESS_FILE, data)
        except OSError:
            return
        _progress_state["last"] = now
        _progress_state["phase"] = phase


def bin_dtype(vocab: int) -> str:
    return "uint16" if vocab <= 65_535 else "uint32"


def load_tokenizer(name: str, tokenizer_file: Path | None = None,
                   vocab_size: int | None = None) -> dict:
    global EOT_ID
    extra = {}
    if name == "gpt2":
        tok = GPT2TokenizerFast.from_pretrained("gpt2")
        vocab, eot, family = max(len(tok), 50257), 50256, "gpt2"
    elif name == "qwen2":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
        eot = tok.eos_token_id
        vocab, family = max(len(tok), eot + 1), "qwen2"
    elif name == "qwen2-restricted":
        if tokenizer_file is None or not Path(tokenizer_file).exists():
            raise ValueError("restricted tokenizer file not found: "
                             f"{tokenizer_file}")
        if vocab_size is None:
            raise ValueError("--vocab-size is required with qwen2-restricted")
        vocab = int(vocab_size)
        if vocab < MIN_RESTRICTED_QWEN_VOCAB:
            raise ValueError("restricted Qwen vocab must be >= "
                             f"{MIN_RESTRICTED_QWEN_VOCAB}")
        from tokenizers import Tokenizer
        from transformers import PreTrainedTokenizerFast
        backend = Tokenizer.from_file(str(tokenizer_file))
        desc = describe_tokenizer_json(tokenizer_file, vocab)
        top_id = max(max(backend.get_vocab(with_added_tokens=True).values()),
                     max(desc["added_token_ids"], default=-1))
        if top_id >= vocab:
            raise ValueError(
                f"restricted tokenizer has id {top_id} but vocab is {vocab}")
        if desc["eot_token_id"] != vocab - 1:
            raise ValueError(
                f"restricted tokenizer EOT {desc['eot_token_id']} != vocab-1 "
                f"({vocab - 1})")
        side = Path(tokenizer_file).with_name("tokenizer.restriction.json")
        if side.exists():
            try:
                info = json.loads(side.read_text())
            except (OSError, json.JSONDecodeError, TypeError, ValueError) as e:
                raise ValueError(f"unreadable {side}: {e}") from e
            if int(info.get("effective_vocab_size", -1)) != vocab:
                raise ValueError(
                    f"restriction vocab {info.get('effective_vocab_size')} "
                    f"does not match {vocab}")
        else:
            info = dict(desc)
            info["restriction_version"] = RESTRICTED_QWEN_VERSION
            info["retained_added_tokens"] = []
            info["merges_kept"] = desc["base_vocab_size"]
        tok = PreTrainedTokenizerFast(tokenizer_object=backend,
                                      eos_token=EOT_TOKEN)
        eot, family = vocab - 1, "qwen2"
        extra = {
            "restricted_vocab": True,
            "native_vocab_size": int(info.get("native_vocab_size", vocab)),
            "restriction_version": int(info.get("restriction_version",
                                                RESTRICTED_QWEN_VERSION)),
            "tokenizer_sha256": info.get("tokenizer_sha256")
                                or desc["tokenizer_sha256"],
            "retained_added_token_count": int(
                info.get("retained_added_token_count",
                         desc["retained_added_token_count"])),
            "merges_kept": int(info.get("merges_kept", desc["base_vocab_size"])),
        }
    elif name == "custom-bpe":
        if tokenizer_file is None or not Path(tokenizer_file).exists():
            raise ValueError(f"custom tokenizer file not found: {tokenizer_file}")
        from transformers import PreTrainedTokenizerFast
        tok = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_file),
                                      eos_token=EOT_TOKEN)
        eot = tok.eos_token_id
        if eot is None:
            raise ValueError("custom tokenizer has no EOS/EOT token")
        vocab = max(len(tok), int(eot) + 1)
        family = "gpt2"
    else:
        raise ValueError("unknown tokenizer "
                         f"{name!r} (gpt2|qwen2|qwen2-restricted|custom-bpe)")
    EOT_ID = int(eot)
    return {
        "tokenizer": tok,
        "vocab_size": int(vocab),
        "eot_id": int(eot),
        "dtype": bin_dtype(int(vocab)),
        "family": family,
        **extra,
    }


def prepare_qwen_restricted(vocab_size: int, out_path: Path) -> dict:
    vocab = int(vocab_size)
    if vocab < MIN_RESTRICTED_QWEN_VOCAB:
        raise ValueError("restricted Qwen vocab must be >= "
                         f"{MIN_RESTRICTED_QWEN_VOCAB}")
    from transformers import AutoTokenizer
    src = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    src_json = src.backend_tokenizer.to_str()
    out_path = Path(out_path)
    info = build_restricted_qwen_tokenizer(src_json, out_path, vocab)
    _atomic_write_json(out_path.with_name("tokenizer.restriction.json"), info)
    return info

MIN_CHARS = 20            # drop trivially short documents
MAX_DOC_CHARS = 250_000   # truncate pathological single documents
MAX_PARQUET_DOC_CHARS = 250_000

CHARS_PER_TOKEN = 3.8     # rough GPT-2 estimate for English text/code
TXT_SMALL_LIMIT = 1_000_000   # below this, treat txt as chat transcripts
TXT_CHUNK_TARGET = 6000       # paragraph-chunk target for long txt files
TXT_CHUNK_HARD = 9000

BATCH_DOCS = 1024          # docs per tokenization batch (soft cap)
BATCH_CHARS = 512_000      # hard cap on chars per batch (bounds token memory)
MAX_INFLIGHT = 32          # batches submitted to the thread pool at once
STREAM_FLUSH_TOKENS = 8_388_608  # flush .bin buffer at 8M tokens (16 MB)
CHECKPOINT_FLUSH_TOKENS = 1_048_576
CHECKPOINT_INTERVAL_S = 30.0
BUILD_VERSION = 1
OVERSAMPLE = 1.35      # sampling oversample absorbed by dedup + budget cutoff

# Default share of --target-tokens given to each domain. Domains not listed
# here get DOMAIN_BUDGET_DEFAULT. Unknown/extra capacity is simply unused.
DOMAIN_BUDGET_FRACTIONS = {
    "Info": 0.32,
    "Science": 0.14,
    "Reasoning": 0.10,
    "LargeReasoning": 0.08,
    "Source+Code": 0.08,
    "CySec": 0.06,
    "ProgrammingLangs": 0.06,
    "Sentiment": 0.06,
    "Chat": 0.05,
    "Knowledge": 0.03,
    "Language": 0.02,
}
DOMAIN_BUDGET_DEFAULT = 0.05

# ---- Source+Code ingestion rules -------------------------------------------

CODE_TEXT_EXTS = {
    # languages
    "ts", "tsx", "mts", "cts", "mjs", "cjs", "js", "jsx", "svelte", "astro",
    "go", "py", "pyi", "rb", "rs", "java", "kt", "kts", "swift", "cs", "csproj",
    "c", "h", "cpp", "hpp", "cc", "cxx", "cu", "cuh", "cl", "comp", "metal",
    "m", "mm", "asm", "s", "inc",     "sol", "wat", "smali", "bas",
    "pas", "p", "for", "f90", "vhd", "vhdl", "v", "sv", "sql", "pl", "lua",
    "r", "jl", "dart", "groovy", "scala", "zig", "nim", "ex", "exs", "erl",
    "hrl", "hs", "elm", "fs", "fsi", "vb", "pro", "tcl",
    # shaders / gpu
    "glsl", "vert", "frag", "wgsl", "hlsl", "metal-shader",
    # shell / build / config
    "sh", "bash", "zsh", "bat", "cmd", "ps1", "mk", "mak", "make", "cmake",
    "gradle", "kts", "toml", "yaml", "yml", "ini", "cfg", "conf", "properties",
    "env", "rc", "inf", "iss", "nix", "dockerfile", "containerfile",
    # templates / grammars
    "gotmpl", "tmpl", "jinja", "jinja2", "j2", "hbs", "ejs", "gbnf", "peg",
    "lark", "bnf", "mermaid", "po", "pot", "proto", "thrift", "idl", "fbs",
    # docs / data / misc text
    "md", "mdx", "txt", "rst", "tex", "html", "htm", "css", "scss", "less",
    "xml", "svg", "json", "jsonc", "json5", "csv", "tsv", "patch", "diff",
    "schema", "spec", "example", "vim", "el", "gitignore", "gitattributes",
    "gitmodules", "dockerignore", "editorconfig", "npmrc", "nvmrc", "npmignore",
    "prettierignore", "prettierrc", "eslintrc", "flake8", "clang-format",
    "clang-tidy", "ecrc", "mod", "sum", "lock-text", "plist", "xib",
    "storyboard", "pbxproj", "xcworkspacedata", "xcconfig", "entitlements",
    "applescript", "scpt", "matlab", "sci", "sml", "stp", "ld", "lds",
    "xhtml", "webmanifest", "graphql", "gql",
}
# Files with these exact names (no extension) are treated as text
CODE_EXTLESS_OK = {
    "makefile", "makefile.ntl", "readme", "read_me", "license", "lic",
    "authors", "codeowners", "notice", "contributing", "changelog", "cleanup",
    "locscr", "comlink", "doslink", "gradlew", "cname", "install", "dockerfile",
    "gemfile", "rakefile", "vagrantfile", "brewfile",
}
# Never ingest, regardless of extension sniffing results
CODE_SKIP_NAMES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "composer.lock",
    "cargo.lock", "poetry.lock", "gemfile.lock", "pipfile.lock",
}
CODE_MAX_FILE_BYTES = 512_000  # skip bundles/minified/vendored blobs

# Junk extensions that should never be ingested even if text-looking
CODE_SKIP_EXTS = {
    "tsbuildinfo", "log", "key", "pem", "node", "class", "jar", "war",
    "so", "dylib", "dll", "exe", "com", "obj", "lib", "o", "a", "out",
    "png", "jpg", "jpeg", "gif", "bmp", "webp", "ico", "icns", "mp3", "mp4",
    "wav", "ogg", "pdf", "zip", "gz", "tgz", "tar", "bz2", "xz", "7z",
    "gguf", "safetensors", "bin", "dat", "img", "iso", "trd", "imd", "ovr",
}


# ============================================================================
# Small helpers
# ============================================================================

def _clean(text: str) -> str:
    return text.replace("\x00", "").strip()


def _norm_key(text: str) -> str:
    """Whitespace-collapsed form used for exact-normalized dedup."""
    return " ".join(text.split())


def _from_str(value):
    """Recover Python containers from string-encoded reprs (ast.literal_eval)."""
    if isinstance(value, str):
        s = value.strip()
        if s[:1] in ("[", "{"):
            try:
                return ast.literal_eval(s)
            except (ValueError, SyntaxError, MemoryError, RecursionError):
                return value
    return value


def _format_messages(msgs) -> str | None:
    """Format a list of {role/from, content/value} dicts as a chat transcript."""
    if not isinstance(msgs, list) or not msgs:
        return None
    lines = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role") or m.get("from") or "unknown"
        content = m.get("content") or m.get("value") or ""
        lines.append(f"{str(role).capitalize()}: {content}")
    doc = "\n\n".join(lines)
    return _clean(doc) or None


def _decode_container(value):
    if isinstance(value, str):
        s = value.strip()
        if s[:1] in ("[", "{"):
            try:
                return json.loads(s)
            except (ValueError, TypeError):
                return _from_str(value)
    return value


def _tool_call_text(calls) -> str:
    if not isinstance(calls, list):
        return ""
    parts = []
    for call in calls:
        if not isinstance(call, dict):
            continue
        fn = call.get("function")
        if isinstance(fn, dict):
            name = fn.get("name") or call.get("name") or "tool"
            args = _decode_container(fn.get("arguments"))
        else:
            name = call.get("name") or "tool"
            args = _decode_container(call.get("arguments", call.get("args")))
        if args is None:
            args = {}
        if isinstance(args, str):
            args_text = args.strip()
        else:
            try:
                args_text = json.dumps(args, ensure_ascii=False,
                                       separators=(",", ":"))
            except (TypeError, ValueError):
                args_text = str(args)
        parts.append(f"{name}({args_text})")
    return "; ".join(parts)


def _format_tool_conversation(msgs) -> str | None:
    msgs = _decode_container(msgs)
    if not isinstance(msgs, list) or not msgs:
        return None
    lines = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or m.get("from") or "unknown").capitalize()
        content = m.get("content") or m.get("value") or ""
        if isinstance(content, (dict, list)):
            content = json.dumps(content, ensure_ascii=False,
                                 separators=(",", ":"))
        text = str(content).strip()
        if text:
            lines.append(f"{role}: {text}")
        call_text = _tool_call_text(m.get("tool_calls"))
        if call_text:
            lines.append(f"{role} tool calls: {call_text}")
    return _clean("\n\n".join(lines)) or None


def _s(obj, *keys):
    for k in keys:
        v = obj.get(k)
        if v is None:
            continue
        v = v.strip() if isinstance(v, str) else str(v).strip()
        if v:
            return v
    return ""


def _alpaca_doc(obj: dict) -> str | None:
    inst = _s(obj, "instruction")
    inp = _s(obj, "input")
    out = _s(obj, "output", "response")
    if not (inst or inp) or not out:
        return None
    q = f"{inst}\n\n{inp}".strip()
    return _clean(f"Human: {q}\n\nAssistant: {out}")


class _Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.by_domain: dict[str, dict] = {}

    def domain(self, name: str) -> dict:
        with self.lock:
            return self.by_domain.setdefault(name, {
                "files": 0, "docs_seen": 0, "docs_kept": 0, "dups": 0,
                "short": 0, "truncated": 0, "tokens": 0, "skipped_files": 0,
                "warnings": [],
            })

    def warn(self, domain: str, msg: str):
        d = self.domain(domain)
        with self.lock:
            if len(d["warnings"]) < 20 and msg not in d["warnings"]:
                d["warnings"].append(msg)


# ============================================================================
# Sampling (per-domain budget) + dedup
# ============================================================================

class Sampler:
    """Deterministic per-domain content-hash sampling with a budget cutoff.

    A document is accepted when blake2b(seed + key) / 2^64 < rate AND the
    domain's remaining character budget has not been exhausted. Keys are cheap
    per-row text (raw message strings, primary text fields), so heavy parsing
    (literal_eval) only happens for accepted rows. The budget cutoff absorbs
    dup-rate estimation error: rates are computed with an oversample factor and
    spending stops once the domain delivers its budget.
    """

    def __init__(self, rates: dict[str, float], seed: int,
                 budgets_chars: dict[str, float] | None = None):
        self.rates = rates
        self.seed_prefix = str(seed).encode() + b":"
        # shared mutable state; all access happens on the main thread
        self.remaining = {d: b for d, b in (budgets_chars or {}).items()}

    def spend(self, domain: str, n_chars: int):
        rem = self.remaining.get(domain)
        if rem is not None:
            self.remaining[domain] = rem - n_chars

    def acceptor(self, domain: str):
        rate = min(self.rates.get(domain, 1.0), 1.0)
        remaining = self.remaining
        if rate >= 1.0 and remaining.get(domain) is None:
            return lambda _key: True
        limit = int(rate * (1 << 64))
        prefix = self.seed_prefix

        def accept(key: str) -> bool:
            if remaining.get(domain, float("inf")) <= 0:
                return False
            if not key:
                return False
            h = hashlib.blake2b(prefix + key.encode("utf-8", "ignore"),
                                digest_size=8).digest()
            return int.from_bytes(h, "big") < limit

        return accept


class Deduper:
    """Exact-normalized document dedup (whitespace-collapsed, hashed)."""

    def __init__(self, journal_path: Path | None = None):
        self.seen: set[bytes] = set()
        self.journal = None
        if journal_path is None:
            return
        journal_path.parent.mkdir(parents=True, exist_ok=True)
        data = journal_path.read_bytes() if journal_path.exists() else b""
        usable = len(data) // 16 * 16
        if usable != len(data):
            journal_path.write_bytes(data[:usable])
        self.seen = {data[i:i + 16] for i in range(0, usable, 16)}
        self.journal = journal_path.open("ab")

    def is_dup(self, text: str) -> bool:
        d = hashlib.blake2b(_norm_key(text).encode("utf-8", "ignore"),
                            digest_size=16).digest()
        if d in self.seen:
            return True
        self.seen.add(d)
        if self.journal is not None:
            self.journal.write(d)
        return False

    def checkpoint(self):
        if self.journal is not None:
            self.journal.flush()
            os.fsync(self.journal.fileno())

    def close(self):
        if self.journal is not None:
            self.checkpoint()
            self.journal.close()
            self.journal = None


# ============================================================================
# File collection + size estimation
# ============================================================================

def collect_domains() -> dict[str, list[Path]]:
    SOURCE_LABELS.clear()
    SOURCE_ROOTS.clear()
    domains: dict[str, list[Path]] = {}
    raw = RAW_DIR.resolve()
    for path in sorted(RAW_DIR.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(RAW_DIR)
        if any(part.startswith(".") for part in rel.parts):
            continue
        domain = rel.parts[0]
        domains.setdefault(domain, []).append(path)
        SOURCE_LABELS[path] = rel.as_posix()
        SOURCE_ROOTS[path] = raw
    return domains


def _group_for_rel(rel: Path, root: Path, raw: Path) -> str:
    parent = rel.parent.as_posix()
    if parent in ("", "."):
        return "<root>" if root == raw else root.name
    return parent if root == raw else f"{root.name}/{parent}"


def _register_input_file(path: Path, root: Path, groups: dict[str, list[Path]],
                         seen: set[Path], raw: Path):
    rel = path.relative_to(root)
    if any(part.startswith(".") for part in rel.parts):
        return
    if path in seen:
        return
    seen.add(path)
    group = _group_for_rel(rel, root, raw)
    source = rel.as_posix() if root == raw else f"{root.name}/{rel.as_posix()}"
    groups.setdefault(group, []).append(path)
    SOURCE_LABELS[path] = source
    SOURCE_ROOTS[path] = root


def collect_inputs(paths: list[Path]) -> dict[str, list[Path]]:
    SOURCE_LABELS.clear()
    SOURCE_ROOTS.clear()
    groups: dict[str, list[Path]] = {}
    seen: set[Path] = set()
    raw = RAW_DIR.resolve()
    for given in paths:
        path = Path(given).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        try:
            path = path.resolve(strict=True)
        except OSError as e:
            print(f"[warn] input not found: {given} ({e})", file=sys.stderr)
            continue
        if path.is_file():
            root = path.parent
            _register_input_file(path, root, groups, seen, raw)
        elif path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file():
                    _register_input_file(child, path, groups, seen, raw)
        else:
            print(f"[warn] unsupported input: {path}", file=sys.stderr)
    return groups


def source_label(path: Path, fallback_group: str) -> str:
    return SOURCE_LABELS.get(path, f"{fallback_group}/{path.name}")


def matches_group(group: str, values: set[str], prefix: bool) -> bool:
    if not values:
        return False
    if not prefix:
        return group in values
    return any(group == v or group.startswith(v.rstrip("/") + "/") for v in values)


def parquet_plan(names: list[str]):
    """Classify a parquet schema -> (text_columns, key_fn, fmt_fn) or None."""
    have = set(names)
    names_l = list(names)

    def first_text_col():
        for n in names_l:
            if n in ("id", "url", "source", "split", "sha", "language"):
                continue
            return n
        return names_l[0] if names_l else None

    if "text" in have:
        cols = ["text"] + (["title"] if "title" in have else [])

        def fmt(r):
            text = r.get("text") or ""
            title = r.get("title")
            return _clean(f"{title}\n\n{text}" if title else text)
        return cols, lambda r: r.get("text") or "", fmt

    if {"system_prompt", "question", "response"} <= have:
        cols = ["system_prompt", "question", "response"]

        def fmt(r):
            sys_p = _s(r, "system_prompt")
            q = _s(r, "question")
            a = _s(r, "response")
            head = f"System: {sys_p}" if sys_p else ""
            doc = "\n\n".join(x for x in (head, f"Human: {q}", f"Assistant: {a}") if x)
            return _clean(doc)
        return cols, lambda r: (r.get("question") or "") + (r.get("response") or ""), fmt

    if "messages" in have:
        cols = ["messages"]

        def key(r):
            v = r.get("messages")
            return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)

        def fmt(r):
            msgs = _from_str(r.get("messages"))
            return _format_messages(msgs)
        return cols, key, fmt

    if "paragraph_text" in have:
        cols = ["paragraph_text"]
        return cols, lambda r: r.get("paragraph_text") or "", \
            lambda r: _clean(r.get("paragraph_text") or "")

    if {"code", "docstring"} <= have or {"original_string", "docstring"} <= have:
        code_col = "code" if "code" in have else "original_string"
        cols = [code_col, "docstring"] + (["language"] if "language" in have else [])

        def fmt(r):
            code = _s(r, code_col)
            doc_s = _s(r, "docstring")
            if not code:
                return None
            lang = _s(r, "language")
            head = f"```{lang}\n" if lang else "```\n"
            return _clean(f"{head}{code}\n```\n\nSummary: {doc_s}")
        return cols, lambda r: (r.get(code_col) or "") + (r.get("docstring") or ""), fmt

    if {"instruction", "output"} <= have:
        cols = ["instruction", "input", "output"]
        return cols, lambda r: (r.get("instruction") or "") + (r.get("output") or ""), \
            lambda r: _alpaca_doc(r)

    col = first_text_col()
    if col:
        return [col], lambda r: r.get(col) or "", lambda r: _clean(r.get(col) or "")
    return None


def _parquet_est_chars(path: Path) -> float:
    """Estimate total text characters from one sample batch + row count."""
    try:
        pf = pq.ParquetFile(path)
        plan = parquet_plan(pf.schema_arrow.names)
        if plan is None:
            return 0.0
        cols = plan[0]
        n = pf.metadata.num_rows
        batch = next(pf.iter_batches(batch_size=256, columns=cols), None)
        if batch is None or n == 0:
            return 0.0
        rows = batch.to_pylist()
        per_row = sum(len(str(v)) for r in rows for v in r.values()) / len(rows)
        return per_row * n
    except Exception as e:
        print(f"[warn] parquet estimate failed for {path.name}: {e}", file=sys.stderr)
        return 0.0


def _jsonl_payload_ratio(path: Path, window_bytes: int = 1_000_000) -> float | None:
    """Measure len(formatted doc) / line bytes over 3 windows of the file.

    Multiple windows guard against ordered files (e.g. topic-sorted records)
    whose first lines are not representative.
    """
    try:
        size = path.stat().st_size
        if size == 0:
            return None
        offsets = sorted({0, int(size * 0.4), int(size * 0.8)})
        payload = 0
        raw = 0
        used = 0
        with path.open("rb") as f:
            for off in offsets:
                off = min(off, max(size - 1024, 0))
                f.seek(off)
                buf = f.read(window_bytes)
                if not buf:
                    continue
                text = buf.decode("utf-8", "ignore")
                # skip the (likely truncated) first line at each window
                first_nl = text.find("\n")
                if off > 0 and first_nl >= 0:
                    text = text[first_nl + 1:]
                for line in text.split("\n"):
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    key, build = record_doc(obj)
                    doc = build() if build else None
                    payload += len(doc or "")
                    raw += len(line.encode("utf-8", "ignore")) + 1
                    used += 1
                    if used >= 150:
                        break
                if used >= 150:
                    break
        if used < 3 or raw == 0:
            return None
        return payload / raw
    except Exception:
        return None


def _json_payload_ratio(path: Path, sample_bytes: int = 4_000_000) -> float | None:
    """Measure len(formatted doc) / record bytes for a JSON array file."""
    try:
        with path.open("rb") as f:
            buf = f.read(sample_bytes)
        text = buf.decode("utf-8", "ignore")
        start = text.find("[")
        if start < 0:
            return None
        i = start + 1
        while i < len(text) and text[i].isspace():
            i += 1
        dec = json.JSONDecoder()
        payload = 0
        count = 0
        while count < 8:
            try:
                obj, end = dec.raw_decode(text, i)
            except json.JSONDecodeError:
                break
            key, build = record_doc(obj)
            doc = build() if build else None
            payload += len(doc or "")
            count += 1
            i = end
            while i < len(text) and text[i] in " \n\r\t,":
                i += 1
        if count < 3 or i <= start:
            return None
        return payload / i
    except Exception:
        return None


def _csv_payload_ratio(path: Path, sample_bytes: int = 512_000) -> float | None:
    """Measure total cell bytes / file bytes over the first rows."""
    try:
        with path.open("rb") as f:
            buf = f.read(sample_bytes)
        text = buf.decode("utf-8", "ignore")
        # drop a possibly-truncated trailing line
        if text.rfind("\n") > 0:
            text = text[: text.rfind("\n") + 1]
        cells = 0
        rows = 0
        for row in csv.reader(io.StringIO(text)):
            cells += sum(len(c) for c in row)
            rows += 1
        if rows < 3:
            return None
        return cells / len(text.encode("utf-8", "ignore"))
    except Exception:
        return None


def is_source_file(path: Path, group: str) -> bool:
    if GROUP_MODE == "domain":
        return group == "Source+Code"
    ext = path.suffix.lower()
    if ext in (".parquet", ".jsonl", ".json", ".csv", ".txt"):
        return False
    status, _ = classify_source_file(path)
    return status == "ok"


def estimate_file_chars(path: Path, domain: str) -> float:
    """Per-file estimate of total document characters."""
    ext = path.suffix.lower()
    if ext == ".parquet":
        return _parquet_est_chars(path)
    if is_source_file(path, domain):
        status, _ = classify_source_file(path)
        return path.stat().st_size if status == "ok" else 0.0
    try:
        size = path.stat().st_size
    except OSError:
        return 0.0
    if ext == ".jsonl":
        ratio = _jsonl_payload_ratio(path)
        return size * ratio if ratio is not None else size
    if ext == ".json":
        ratio = _json_payload_ratio(path)
        return size * ratio if ratio is not None else size
    if ext == ".csv":
        ratio = _csv_payload_ratio(path)
        return size * ratio if ratio is not None else size
    return size  # txt and anything else: bytes ~= chars


def estimate_domain_chars(domain: str, files: list[Path]) -> float:
    return sum(estimate_file_chars(p, domain) for p in files)


# ============================================================================
# Handlers: each yields formatted docs; `accept(key)` is the domain sampler and
# is called on cheap per-row keys BEFORE expensive parsing/formatting.
# ============================================================================

def docs_from_parquet(path: Path, accept, stats: _Stats, domain: str):
    try:
        pf = pq.ParquetFile(path)
    except Exception as e:
        stats.warn(domain, f"{path.name}: unreadable parquet ({e})")
        return
    plan = parquet_plan(pf.schema_arrow.names)
    if plan is None:
        stats.warn(domain, f"{path.name}: unrecognized parquet schema")
        return
    cols, key_fn, fmt_fn = plan
    for table in pf.iter_batches(batch_size=2048, columns=cols):
        for row in table.to_pylist():
            if not accept(key_fn(row)):
                continue
            try:
                doc = fmt_fn(row)
            except Exception as e:
                stats.warn(domain, f"{path.name}: row format failed ({e})")
                continue
            if doc:
                yield doc[:MAX_PARQUET_DOC_CHARS]


def record_doc(obj) -> tuple[str | None, object]:
    """Classify one JSON record -> (sampling_key, lazy_doc_builder)."""
    if not isinstance(obj, dict):
        return None, None

    raw_msgs = obj.get("messages")
    if isinstance(raw_msgs, str) and raw_msgs.strip()[:1] in ("[", "{"):
        def build():
            return _format_messages(_from_str(raw_msgs))
        return raw_msgs, build
    if isinstance(raw_msgs, list) and raw_msgs:
        doc = _format_messages(raw_msgs)
        return json.dumps(raw_msgs, ensure_ascii=False), (lambda: doc)

    raw_conv = obj.get("conversation")
    if isinstance(raw_conv, list) and raw_conv:
        doc = _format_messages(raw_conv)
        return json.dumps(raw_conv, ensure_ascii=False), (lambda: doc)

    raw_tool_conv = obj.get("conversations")
    if (isinstance(raw_tool_conv, str) and raw_tool_conv.strip()[:1] in ("[", "{")):
        def build_tool_conv():
            return _format_tool_conversation(_decode_container(raw_tool_conv))
        return raw_tool_conv, build_tool_conv
    if isinstance(raw_tool_conv, list) and raw_tool_conv:
        doc = _format_tool_conversation(raw_tool_conv)
        return json.dumps(raw_tool_conv, ensure_ascii=False), (lambda: doc)

    if "ground_truth" in obj:
        doc = _clean("{}\n\nQ: {}\n\nA: {}".format(
            obj.get("topic", ""), obj.get("question", ""), obj.get("ground_truth", "")))
        return doc, (lambda: doc)

    if "prompt" in obj and ("chosen" in obj or "response" in obj):
        p = obj.get("prompt")
        c = obj.get("chosen") if "chosen" in obj else obj.get("response")
        p = p.strip() if isinstance(p, str) else (str(p).strip() if p is not None else "")
        c = c.strip() if isinstance(c, str) else (str(c).strip() if c is not None else "")
        if p and c:
            doc = _clean(f"Human: {p}\n\nAssistant: {c}")
            return doc, (lambda: doc)

    if {"instruction", "output"} <= obj.keys():
        doc = _alpaca_doc(obj)
        return doc, (lambda: doc)

    if {"Question", "Complex_CoT", "Response"} <= obj.keys():
        q = _s(obj, "Question")
        cot = _s(obj, "Complex_CoT")
        resp = _s(obj, "Response")
        if q and resp:
            doc = _clean(f"Q: {q}\n\nReasoning: {cot}\n\nA: {resp}")
            return doc, (lambda: doc)

    if {"question", "gt_answer"} <= obj.keys():
        q = _s(obj, "question")
        a = _s(obj, "gt_answer")
        if q and a:
            doc = _clean(f"Q: {q}\n\nA: {a}")
            return doc, (lambda: doc)

    return None, None


def docs_from_jsonl(path: Path, accept, stats: _Stats, domain: str):
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                if line_no <= 5:
                    stats.warn(domain, f"{path.name}: bad JSON on line {line_no}")
                continue
            key, build = record_doc(obj)
            if key is None or build is None:
                continue
            if not accept(key):
                continue
            try:
                doc = build()
            except Exception as e:
                stats.warn(domain, f"{path.name}: record format failed ({e})")
                continue
            if doc:
                yield doc[:MAX_DOC_CHARS]


def docs_from_json(path: Path, accept, stats: _Stats, domain: str):
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            obj = json.load(f)
    except Exception as e:
        stats.warn(domain, f"{path.name}: unreadable json ({e})")
        return
    if isinstance(obj, dict):
        obj = [obj]
    if not isinstance(obj, list):
        stats.warn(domain, f"{path.name}: unexpected top-level json type")
        return
    for rec in obj:
        key, build = record_doc(rec)
        if key is None or build is None:
            continue
        if not accept(key):
            continue
        try:
            doc = build()
        except Exception as e:
            stats.warn(domain, f"{path.name}: record format failed ({e})")
            continue
        if doc:
            yield doc[:MAX_DOC_CHARS]


def docs_from_csv(path: Path, accept, stats: _Stats, domain: str):
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            stats.warn(domain, f"{path.name}: csv without header")
            return
        cols = [c.strip().lower() for c in reader.fieldnames if c]
        reader.fieldnames = [c.strip() for c in reader.fieldnames]

        have = set(cols)

        def pick(row, *names):
            for n in names:
                v = row.get(n)
                if v:
                    return v
            return ""

        kind = None
        if {"user", "assistant"} <= have:
            kind = "user_assistant"
        elif "problem_statement" in have:
            kind = "problem_statement"
        elif {"premise", "hypothesis"} <= have:
            kind = "premise_hypothesis"
        elif {"input", "output"} <= have:
            kind = "input_output"
        elif {"word", "definition"} <= have:
            kind = "word_definition"
        elif "text" in have:
            kind = "text"
        else:
            stats.warn(domain, f"{path.name}: unrecognized csv columns {reader.fieldnames}")
            return

        for row in reader:
            row = {k: (v or "") for k, v in row.items() if k}
            if kind == "user_assistant":
                u, a = row.get("user", "").strip(), row.get("assistant", "").strip()
                if u and a:
                    key = f"{u}{a}"
                    if accept(key):
                        yield _clean(f"Human: {u}\n\nAssistant: {a}")[:MAX_DOC_CHARS]
            elif kind == "problem_statement":
                parts = [pick(row, "problem_statement"), pick(row, "chain_of_thought_full"),
                         pick(row, "code_solution")]
                doc = _clean("\n\n".join(p.strip() for p in parts if p.strip()))
                if doc and accept(doc):
                    yield doc[:MAX_DOC_CHARS]
            elif kind == "premise_hypothesis":
                p, h = row.get("premise", "").strip(), row.get("hypothesis", "").strip()
                if p and h:
                    doc = _clean(f"{p} {h}")
                    if accept(doc):
                        yield doc[:MAX_DOC_CHARS]
            elif kind == "input_output":
                i, o = row.get("input", "").strip(), row.get("output", "").strip()
                if i and o:
                    key = f"{i}{o}"
                    if accept(key):
                        yield _clean(f"Human: {i}\n\nAssistant: {o}")[:MAX_DOC_CHARS]
            elif kind == "word_definition":
                w, d = row.get("word", "").strip(), row.get("definition", "").strip()
                if w and d:
                    doc = _clean(f"{w}: {d}")
                    if accept(doc):
                        yield doc[:MAX_DOC_CHARS]
            elif kind == "text":
                t = row.get("text", "").strip()
                if t and accept(t):
                    yield _clean(t)[:MAX_DOC_CHARS]


def _chunk_paragraphs(text: str, target: int = TXT_CHUNK_TARGET,
                      hard: int = TXT_CHUNK_HARD):
    paras = text.split("\n\n")
    cur: list[str] = []
    cur_len = 0
    for p in paras:
        if cur and cur_len + len(p) > hard:
            yield "\n\n".join(cur)
            cur, cur_len = [], 0
        cur.append(p)
        cur_len += len(p) + 2
        if cur_len >= target:
            yield "\n\n".join(cur)
            cur, cur_len = [], 0
    if cur_len >= MIN_CHARS:
        yield "\n\n".join(cur)


def _looks_like_quoted_csv(text: str) -> bool:
    lines = [ln for ln in text.splitlines()[:20] if ln.strip()]
    if len(lines) < 3:
        return False
    hits = sum(1 for ln in lines if ln.lstrip().startswith('"') and '", ' in ln)
    return hits / len(lines) >= 0.8


def docs_from_txt(path: Path, accept, stats: _Stats, domain: str):
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        stats.warn(domain, f"{path.name}: unreadable txt ({e})")
        return

    if _looks_like_quoted_csv(text):
        reader = csv.reader(io.StringIO(text))
        for row in reader:
            cells = [c.strip() for c in row if c.strip()]
            if len(cells) >= 2 and accept(cells[0] + cells[1]):
                yield _clean(f"User: {cells[0]}\nTool: {cells[1]}")[:MAX_DOC_CHARS]
        return

    if len(text) < TXT_SMALL_LIMIT:
        # chat-transcript style: blocks separated by blank-line runs
        for block in text.split("\n\n\n"):
            doc = _clean(block)
            if doc and accept(doc):
                yield doc[:MAX_DOC_CHARS]
        return

    # book-length document: chunk at paragraph boundaries
    for chunk in _chunk_paragraphs(text):
        doc = _clean(chunk)
        if doc and accept(doc):
            yield doc[:MAX_DOC_CHARS]


def _sniff_binary(head: bytes) -> bool:
    if not head:
        return True
    nul_ratio = head.count(0) / len(head)
    printable = sum(1 for b in head if b in (9, 10, 13) or 32 <= b) / len(head)
    return nul_ratio > 0.05 or printable < 0.95


def _looks_minified(text_head: str) -> bool:
    return any(len(line) > 2000 for line in text_head.splitlines())


def classify_source_file(path: Path) -> tuple[str, str]:
    """Returns (status, reason): ok / skipped <reason> / binary."""
    name = path.name
    ext = path.suffix.lower().lstrip(".")
    if name in CODE_SKIP_NAMES or ext in CODE_SKIP_EXTS:
        return "skipped", f"skip-list ({name})"
    if ext not in CODE_TEXT_EXTS and name.lower() not in CODE_EXTLESS_OK:
        return "skipped", f"extension not whitelisted (.{ext or '<none>'})"
    if path.stat().st_size > CODE_MAX_FILE_BYTES:
        return "skipped", f"file too large ({path.stat().st_size} bytes)"
    try:
        with path.open("rb") as f:
            head = f.read(8192)
    except OSError as e:
        return "skipped", f"unreadable ({e})"
    if _sniff_binary(head):
        return "binary", "binary content"
    try:
        if _looks_minified(head.decode("utf-8", "ignore")):
            return "skipped", "minified/bundled (very long lines)"
    except Exception:
        return "binary", "binary content"
    return "ok", ""


def docs_from_source(path: Path, accept, stats: _Stats, domain: str, root: Path):
    status, reason = classify_source_file(path)
    if status != "ok":
        d = stats.domain(domain)
        with stats.lock:
            d["skipped_files"] += 1
        stats.warn(domain, f"{path.name}: {reason}")
        return
    rel = path.relative_to(root)
    try:
        content = path.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        stats.warn(domain, f"{path.name}: unreadable ({e})")
        return
    doc = _clean(f"[source: {rel}]\n{content}")
    if doc and accept(doc):
        yield doc[:MAX_DOC_CHARS]


def make_doc_iter(path: Path, domain: str, accept, stats: _Stats):
    """Dispatch a file to its handler; returns a doc generator (possibly empty)."""
    if is_source_file(path, domain):
        root = SOURCE_ROOTS.get(path, RAW_DIR.resolve())
        return docs_from_source(path, accept, stats, domain, root)
    ext = path.suffix.lower()
    if ext == ".parquet":
        return docs_from_parquet(path, accept, stats, domain)
    if ext == ".jsonl":
        return docs_from_jsonl(path, accept, stats, domain)
    if ext == ".json":
        return docs_from_json(path, accept, stats, domain)
    if ext == ".csv":
        return docs_from_csv(path, accept, stats, domain)
    if ext == ".txt":
        return docs_from_txt(path, accept, stats, domain)
    stats.warn(domain, f"{path.name}: no handler for extension '{ext}'")
    stats.domain(domain)["skipped_files"] += 1
    return (x for x in ())


# ============================================================================
# Token stream output
# ============================================================================

class TokenStream:
    """Accumulates token ids per split and flushes them to .bin files.

    Bin dtype comes from the tokenizer: uint16 fits gpt2 (50257), vocab
    sizes above 65535 (e.g. Qwen2) need uint32.
    """

    def __init__(self, out_dir: Path, dtype: np.dtype = np.uint16,
                 max_vocab: int | None = None):
        out_dir.mkdir(parents=True, exist_ok=True)
        self.train_path = out_dir / "train.bin"
        self.val_path = out_dir / "val.bin"
        self._dtype = np.dtype(dtype)
        self._max_vocab = max_vocab
        self._buf = {"train": [], "val": []}
        self._tok = {"train": 0, "val": 0}
        self.counts = {"train": 0, "val": 0}
        self.docs = {"train": 0, "val": 0}

    def add(self, ids: np.ndarray, split: str):
        if self._max_vocab is not None and ids.size:
            top = int(ids.max())
            low = int(ids.min())
            if low < 0 or top >= self._max_vocab:
                raise ValueError(f"token id out of range [{low}, {top}] "
                                 f"for vocab {self._max_vocab}")
        self._buf[split].append(ids.astype(self._dtype))
        self.counts[split] += len(ids)
        self.docs[split] += 1
        self._tok[split] += len(ids)
        if self.docs[split] >= 4096 or self._tok[split] >= STREAM_FLUSH_TOKENS:
            self._flush(split)

    def _flush(self, split: str, durable: bool = False):
        path = self.train_path if split == "train" else self.val_path
        with path.open("ab") as f:
            for arr in self._buf[split]:
                arr.tofile(f)
            if durable:
                f.flush()
                os.fsync(f.fileno())
        self._buf[split] = []
        self._tok[split] = 0

    def checkpoint(self):
        for split in ("train", "val"):
            self._flush(split, durable=True)

    def close(self):
        self.checkpoint()


# ============================================================================
# Planning
# ============================================================================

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


def resolve_budget_fraction(group: str, overrides: dict[str, float],
                            prefix: bool) -> float | None:
    if not overrides:
        return None
    if group in overrides:
        return overrides[group]
    if not prefix:
        return None
    matches = [(len(name), name) for name in overrides
               if group.startswith(name.rstrip("/") + "/")]
    return overrides[max(matches)[1]] if matches else None


def group_fractions(groups: list[str], overrides: dict[str, float],
                    prefix: bool) -> dict[str, float]:
    if GROUP_MODE == "domain":
        fractions = dict(DOMAIN_BUDGET_FRACTIONS)
        fractions.update(overrides)
        return fractions
    if not groups:
        return {}
    if not overrides:
        share = 1.0 / len(groups)
        return {g: share for g in groups}
    unknown = [name for name in overrides
               if not any(matches_group(g, {name}, prefix) for g in groups)]
    for name in unknown:
        print(f"[warn] budget {name!r} matches no input group", file=sys.stderr)
    known = {name: value for name, value in overrides.items() if name not in unknown}
    direct = {g: resolve_budget_fraction(g, known, prefix) for g in groups}
    specified = sum(v for v in direct.values() if v is not None)
    unspecified = [g for g, v in direct.items() if v is None]
    remaining = max(0.0, 1.0 - specified)
    fallback = remaining / len(unspecified) if unspecified else 0.0
    raw = {g: (direct[g] if direct[g] is not None else fallback) for g in groups}
    total = sum(raw.values())
    if total <= 0:
        share = 1.0 / len(groups)
        return {g: share for g in groups}
    return {g: value / total for g, value in raw.items()}


def measure_domain_density(domains: dict[str, list[Path]], tokenizer,
                           stats: _Stats) -> dict[str, float]:
    """Measure chars-per-token per domain on sampled docs spread across files.

    Budgets are enforced in character space, so each domain needs its own
    density to convert a token budget into a character budget (prose ~5,
    code/JSON ~2.5-3).
    """
    dens = {}
    groups = sorted(domains.items())
    for idx, (domain, files) in enumerate(groups, 1):
        ratios = []
        step = max(1, len(files) // 15)
        for path in files[::step]:
            for doc in peek_docs(path, domain, stats, n=4):
                ids = tokenizer(doc[:20000], add_special_tokens=False)["input_ids"]
                if len(ids) >= 32:
                    ratios.append(len(doc) / len(ids))
            if len(ratios) >= 30:
                break
        dens[domain] = round(min(6.0, max(2.0, statistics.mean(ratios))), 2) \
            if len(ratios) >= 4 else CHARS_PER_TOKEN
        print(f"[plan] {domain}: density {dens[domain]} chars/token "
              f"({len(ratios)} samples)")
        emit_progress("density", group=domain, groups_done=idx,
                      groups_total=len(groups), density=dens[domain])
    return dens


def build_sampling_plan(domains: dict[str, list[Path]], args,
                        densities: dict[str, float]) -> tuple[
        dict[str, dict], dict[str, float], dict[str, float]]:
    """Returns (per-domain plan, per-domain accept rates, per-domain budgets)."""
    overrides = parse_domain_budget(args.domain_budget)
    fractions = group_fractions(list(domains.keys()), overrides,
                                GROUP_MODE == "path")
    if GROUP_MODE == "domain":
        unknown = [name for name in overrides if name not in DOMAIN_BUDGET_FRACTIONS
                   and name not in domains]
        for name in unknown:
            print(f"[warn] budget {name!r} matches no domain", file=sys.stderr)

    plan = {}
    rates = {}
    budgets_chars = {}
    target = args.target_tokens
    for domain, files in sorted(domains.items()):
        est_chars = estimate_domain_chars(domain, files)
        density = densities.get(domain, CHARS_PER_TOKEN)
        est_tokens = est_chars / density
        frac = fractions.get(domain)
        if frac is None:
            frac = (1.0 / len(domains)) if GROUP_MODE == "path" and domains \
                else DOMAIN_BUDGET_DEFAULT
        budget_tokens = target * frac if target > 0 else float("inf")
        budget_chars = budget_tokens * density
        # rates include an oversample factor: dedup + budget cutoff trim back
        # to the true budget, absorbing dup-heavy sources
        rate = min(1.0, OVERSAMPLE * budget_chars / est_chars) if est_chars > 0 else 1.0
        plan[domain] = {
            "files": len(files),
            "est_chars": est_chars,
            "est_tokens": est_tokens,
            "budget_fraction": frac,
            "budget_tokens": budget_tokens,
            "sample_rate": rate,
        }
        rates[domain] = rate
        budgets_chars[domain] = budget_chars if target > 0 else None
    return plan, rates, budgets_chars


def iter_tokenizer_sample(domains: dict[str, list[Path]], args, stats: _Stats,
                          max_chars: int):
    rng = random.Random(args.seed + 917)
    groups = []
    for group, files in sorted(domains.items()):
        shuffled = list(files)
        rng.shuffle(shuffled)
        groups.append([group, shuffled, 0])
    rng.shuffle(groups)
    deduper = Deduper()
    used = 0
    docs = 0
    per_group = max(100_000, max_chars // max(1, len(groups)))
    while used < max_chars and any(entry[1] for entry in groups):
        for entry in groups:
            group, files, group_used = entry
            while files and group_used < per_group and used < max_chars:
                path = files.pop()
                for doc in peek_docs(path, group, stats, n=8):
                    doc = _clean(doc)[:20_000]
                    if len(doc) < MIN_CHARS or deduper.is_dup(doc):
                        continue
                    used += len(doc)
                    group_used += len(doc)
                    docs += 1
                    yield doc
                    if group_used >= per_group or used >= max_chars:
                        break
            entry[2] = group_used
    args._tokenizer_train_chars = used
    args._tokenizer_train_docs = docs


def train_custom_bpe(documents, vocab_size: int, out_path: Path, max_chars=0):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast

    if vocab_size < 256 or vocab_size > 2**32 - 1:
        raise ValueError("--vocab-size must be between 256 and 2**32-1")
    n_docs = 0
    n_chars = 0

    def tracked_docs():
        nonlocal n_docs, n_chars
        for doc in documents:
            n_docs += 1
            n_chars += len(doc)
            emit_progress("tokenizer_training", docs=n_docs, chars=n_chars,
                          target_chars=max_chars or None, vocab_size=vocab_size)
            yield doc

    emit_progress("tokenizer_training", force=True, docs=0, chars=0,
                  target_chars=max_chars or None, vocab_size=vocab_size)
    backend = Tokenizer(models.BPE(unk_token=None))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False,
                                                     use_regex=True)
    backend.decoder = decoders.ByteLevel()
    backend.post_processor = processors.ByteLevel(trim_offsets=False)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size - 1,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
        special_tokens=[],
    )
    backend.train_from_iterator(tracked_docs(), trainer=trainer)
    base_size = backend.get_vocab_size(with_added_tokens=False)
    if base_size > vocab_size - 1:
        raise ValueError(f"BPE produced {base_size} tokens for vocab {vocab_size}")
    for i in range(vocab_size - 1 - base_size):
        backend.add_special_tokens([f"__unused{i}__"])
    backend.add_special_tokens([EOT_TOKEN])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    backend.save(str(out_path))
    eot_id = backend.token_to_id(EOT_TOKEN)
    if eot_id != vocab_size - 1:
        raise ValueError(f"EOT id {eot_id} != vocab-1 ({vocab_size - 1})")
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend,
                                        eos_token=EOT_TOKEN,
                                        unk_token=EOT_TOKEN)
    print(f"[tokenizer] custom BPE vocab {vocab_size:,} | eot {eot_id} -> {out_path}")
    emit_progress("tokenizer_ready", force=True, docs=n_docs, chars=n_chars,
                  vocab_size=vocab_size, tokenizer=str(out_path))
    return tokenizer


# ============================================================================
# Dry-run
# ============================================================================

def peek_docs(path: Path, domain: str, stats: _Stats, n: int = 3):
    """Parse the first ~n docs without full iteration (for --dry-run)."""
    always = lambda _key: True
    peeker = make_doc_iter(path, domain, always, stats)
    docs = []
    try:
        for doc in peeker:
            docs.append(doc)
            if len(docs) >= n:
                break
    except Exception as e:
        stats.warn(domain, f"{path.name}: peek failed ({e})")
    # ensure generators are closed (parquet file handles etc.)
    peeker.close()
    return docs


def run_dry_run(domains: dict[str, list[Path]], plan: dict, stats: _Stats, args):
    print("=" * 78)
    print("DRY RUN — coverage report (no tokenization)")
    print("=" * 78)
    col = "group" if GROUP_MODE == "path" else "domain"
    print(f"{col:<18}{'files':>6}{'est_tok':>14}{'budget':>14}{'rate':>8}")
    print("-" * 78)
    total_est = 0.0
    for domain, info in plan.items():
        total_est += info["est_tokens"]
        print(f"{domain:<18}{info['files']:>6}{info['est_tokens']:>14,.0f}"
              f"{info['budget_tokens']:>14,.0f}{info['sample_rate']:>8.3f}")
    print("-" * 78)
    print(f"{'TOTAL':<18}{'':>6}{total_est:>14,.0f}"
          f"{args.target_tokens:>14,.0f}")
    print()
    emit_progress("dry_run", force=True, groups=len(plan),
                  est_tokens=total_est, target_tokens=args.target_tokens)

    ok = bad = skipped = 0
    bad_files = []
    skipped_files = []
    for domain, files in sorted(domains.items()):
        for path in files:
            label = source_label(path, domain)
            if is_source_file(path, domain):
                status, reason = classify_source_file(path)
                if status == "ok":
                    docs = peek_docs(path, domain, stats, n=1)
                    if docs:
                        ok += 1
                    else:
                        bad += 1
                        bad_files.append(f"{label}: no docs yielded")
                else:
                    skipped += 1
                    skipped_files.append(f"{label}: {reason}")
                continue
            if path.suffix.lower() not in (".parquet", ".jsonl", ".json", ".csv", ".txt"):
                skipped += 1
                skipped_files.append(f"{label}: no handler")
                continue
            docs = peek_docs(path, domain, stats, n=2)
            if docs:
                ok += 1
            else:
                bad += 1
                bad_files.append(f"{label}: no docs yielded")

    print(f"files parseable: {ok:,} | files skipped (intentional): {skipped:,} "
          f"| files with problems: {bad:,}")
    if bad_files:
        print("\nPROBLEM FILES:")
        for line in bad_files[:40]:
            print("  -", line)
        if len(bad_files) > 40:
            print(f"  ... and {len(bad_files) - 40} more")
    if skipped_files:
        print(f"\nskipped file examples ({len(skipped_files)} total):")
        for line in skipped_files[:15]:
            print("  -", line)
    warns = {d: v["warnings"] for d, v in stats.by_domain.items() if v["warnings"]}
    if warns:
        print("\nwarnings:")
        for d, msgs in warns.items():
            for m in msgs[:5]:
                print(f"  [{d}] {m}")
    emit_progress("done", force=True, dry_run=True, groups=len(plan),
                  files_ok=ok, files_bad=bad, files_skipped=skipped)


# ============================================================================
# Main preprocessing run
# ============================================================================

def _budget_for_state(value):
    if value == float("inf"):
        return "inf"
    return value


def _budget_from_state(value):
    if value == "inf":
        return float("inf")
    return value


def _rng_state_for_state(state):
    return [state[0], list(state[1]), state[2]]


def _rng_state_from_state(data):
    if not isinstance(data, (list, tuple)) or len(data) != 3:
        return None
    return (int(data[0]), tuple(int(x) for x in data[1]), data[2])


def _build_fingerprint(domains, tok_info, args):
    files = []
    for domain, paths in sorted(domains.items()):
        for path in sorted(paths):
            try:
                st = path.stat()
                meta = [st.st_size, st.st_mtime_ns]
            except OSError:
                meta = [None, None]
            files.append([domain, str(path), meta])
    tok_file = None
    if args.tokenizer in ("custom-bpe", "qwen2-restricted"):
        path = OUT_DIR / "tokenizer.json"
        if path.exists():
            st = path.stat()
            tok_file = [str(path), st.st_size, st.st_mtime_ns]
        restriction = OUT_DIR / "tokenizer.restriction.json"
        if restriction.exists():
            st = restriction.stat()
            tok_file = [tok_file, str(restriction), st.st_size, st.st_mtime_ns]
    payload = {
        "version": BUILD_VERSION,
        "tokenizer": args.tokenizer,
        "tokenizer_family": tok_info["family"],
        "vocab_size": tok_info["vocab_size"],
        "eot_id": tok_info["eot_id"],
        "dtype": tok_info["dtype"],
        "native_vocab_size": tok_info.get("native_vocab_size"),
        "restriction_version": tok_info.get("restriction_version"),
        "tokenizer_sha256": tok_info.get("tokenizer_sha256"),
        "vocab_arg": args.vocab_size,
        "tokenizer_train_chars": getattr(args, "_tokenizer_train_chars", None),
        "tokenizer_train_docs": getattr(args, "_tokenizer_train_docs", None),
        "tokenizer_file": tok_file,
        "seed": args.seed,
        "val_fraction": args.val_fraction,
        "target_tokens": args.target_tokens,
        "domain_budget": args.domain_budget,
        "include": args.include,
        "exclude": args.exclude,
        "no_dedup": bool(args.no_dedup),
        "group_mode": GROUP_MODE,
        "input_labels": list(getattr(args, "_input_labels", [])),
        "inputs": files,
    }
    raw = json.dumps(payload, sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()


def _read_build_state():
    try:
        return json.loads((OUT_DIR / "build.json").read_text())
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None


def _write_build_state(data):
    _atomic_write_json(OUT_DIR / "build.json", data)


def _pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (OSError, TypeError, ValueError):
        return False
    return True


def _doc_batches(doc_iters, stats: _Stats, sampler: Sampler,
                 deduper: Deduper | None, skip_docs: int = 0,
                 consumed: list[int] | None = None):
    """Groups parsed documents into tokenization batches, tracking skips.

    Dedup runs here so duplicate documents do not consume the domain budget.
    Batches are bounded by both doc count and total chars, so a batch of huge
    documents (e.g. 50k-token agent transcripts) stays within memory bounds.
    """
    for domain, name, gen in doc_iters:
        batch = []
        batch_chars = 0
        for doc in gen:
            if skip_docs:
                skip_docs -= 1
                continue
            if consumed is not None:
                consumed[0] += 1
            if len(doc) < MIN_CHARS:
                stats.domain(domain)["short"] += 1
                continue
            if deduper is not None and deduper.is_dup(doc):
                stats.domain(domain)["dups"] += 1
                continue
            if batch and batch_chars + len(doc) > BATCH_CHARS:
                yield domain, name, batch
                batch, batch_chars = [], 0
            batch.append((domain, doc))
            batch_chars += len(doc)
            sampler.spend(domain, len(doc))
            if len(batch) >= BATCH_DOCS:
                yield domain, name, batch
                batch, batch_chars = [], 0
        if batch:
            yield domain, name, batch


def run_full(domains: dict[str, list[Path]], plan: dict, rates: dict[str, float],
             budgets_chars: dict[str, float | None], stats: _Stats, args,
             tokenizer, tok_info: dict):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fingerprint = _build_fingerprint(domains, tok_info, args)
    resume_state = None

    if args.resume:
        resume_state = _read_build_state()
        if resume_state is None:
            raise ValueError("--resume requires build.json in the output directory")
        if resume_state.get("version") != BUILD_VERSION:
            raise ValueError("build.json version is not compatible with this preprocessor")
        if resume_state.get("fingerprint") != fingerprint:
            raise ValueError("build fingerprint mismatch: inputs, tokenizer or settings changed")
        if resume_state.get("status") == "ok":
            raise ValueError("dataset build is already complete; start a fresh build instead")
        if resume_state.get("status") not in ("building", "interrupted", "error"):
            raise ValueError(f"cannot resume build in status {resume_state.get('status')!r}")
        counts = dict(resume_state.get("counts") or {})
        itemsize = np.dtype(tok_info["dtype"]).itemsize
        for split in ("train", "val"):
            path = OUT_DIR / f"{split}.bin"
            expected = counts.get(split)
            if expected is not None and path.exists() \
                    and path.stat().st_size != int(expected) * itemsize:
                raise ValueError(f"{split}.bin size does not match build.json; resume refused")
        if not args.no_dedup and int(counts.get("docs") or 0) > 0 \
                and not (OUT_DIR / "dedup.bin").exists():
            raise ValueError("dedup.bin is missing; resume refused to avoid duplicate documents")
    else:
        active = _read_build_state()
        if active and active.get("status") == "building" \
                and _pid_alive(active.get("pid")):
            raise ValueError(f"another build is active (pid {active.get('pid')})")
        build_id = uuid.uuid4().hex
        meta_path = OUT_DIR / "meta.json"
        if meta_path.exists():
            os.replace(meta_path, OUT_DIR / f"meta.stale-{build_id}.json")
        samples_path = OUT_DIR / "samples.json"
        if samples_path.exists():
            os.replace(samples_path, OUT_DIR / f"samples.stale-{build_id}.json")
        for name in ("train.bin", "val.bin", "dedup.bin", "build.json"):
            (OUT_DIR / name).unlink(missing_ok=True)
        resume_state = {
            "version": BUILD_VERSION,
            "build_id": build_id,
            "status": "building",
            "pid": os.getpid(),
            "started_at": time.time(),
            "updated_at": time.time(),
            "fingerprint": fingerprint,
            "tokenizer_train_chars": getattr(args, "_tokenizer_train_chars", None),
            "tokenizer_train_docs": getattr(args, "_tokenizer_train_docs", None),
            "resume_count": 0,
            "source_order": [],
            "completed_sources": [],
            "partial_source": None,
            "partial_docs": 0,
            "source_token_counts": {},
            "counts": {"train": 0, "val": 0, "docs": 0},
            "sampler_remaining": {},
            "rng_state": None,
            "stats": {},
            "samples": {},
        }
        _write_build_state(resume_state)

    state = dict(resume_state)
    build_id = state.get("build_id") or uuid.uuid4().hex
    resume_count = int(state.get("resume_count") or 0) + (1 if args.resume else 0)
    counts = dict(state.get("counts") or {})
    counts.setdefault("train", 0)
    counts.setdefault("val", 0)
    counts.setdefault("docs", 0)
    state.update({
        "version": BUILD_VERSION,
        "build_id": build_id,
        "status": "building",
        "pid": os.getpid(),
        "started_at": state.get("started_at") or time.time(),
        "updated_at": time.time(),
        "fingerprint": fingerprint,
        "resume_count": resume_count,
    })
    _write_build_state(state)

    sampler = Sampler(rates, args.seed, budgets_chars)
    saved_remaining = state.get("sampler_remaining")
    if isinstance(saved_remaining, dict):
        sampler.remaining = {k: _budget_from_state(v)
                             for k, v in saved_remaining.items()}
    rng = random.Random(args.seed)
    saved_rng = _rng_state_from_state(state.get("rng_state"))
    if saved_rng is not None:
        rng.setstate(saved_rng)

    deduper = None
    if not args.no_dedup:
        deduper = Deduper(OUT_DIR / "dedup.bin")

    budget_tokens_by_domain = {
        d: info["budget_tokens"] for d, info in plan.items()
        if info["budget_tokens"] != float("inf")
    }
    stream = TokenStream(OUT_DIR, dtype=np.dtype(tok_info["dtype"]),
                         max_vocab=int(tok_info["vocab_size"]))
    stream.counts["train"] = int(counts["train"])
    stream.counts["val"] = int(counts["val"])

    if not args.resume and args.tokenizer != "qwen2-restricted":
        try:
            tokenizer.backend_tokenizer.save(str(OUT_DIR / "tokenizer.json"))
            print(f"[plan] tokenizer.json -> {OUT_DIR / 'tokenizer.json'}")
        except Exception as e:
            print(f"[warn] could not snapshot tokenizer.json ({e})")

    stats.by_domain = state.get("stats") or {}
    samples = state.get("samples") or {}
    pbar = tqdm_module.tqdm(desc="tokenize", unit="doc", dynamic_ncols=True,
                            initial=int(counts["docs"]))
    emit_progress("resuming" if args.resume else "tokenizing", force=True,
                  docs=pbar.n, train_tokens=stream.counts["train"],
                  val_tokens=stream.counts["val"],
                  total_tokens=stream.counts["train"] + stream.counts["val"],
                  target_tokens=args.target_tokens, out=str(OUT_DIR),
                  build_id=build_id, resume_count=resume_count)

    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    handlers = {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            handlers[sig] = signal.signal(sig, request_stop)
        except (OSError, ValueError):
            pass

    def encode_batch(batch):
        return tokenizer([d for _, d in batch], add_special_tokens=False)["input_ids"]

    def build_meta(status="ok", error=None):
        n_train, n_val = stream.counts["train"], stream.counts["val"]
        duration_s = round(time.time() - float(state.get("started_at") or time.time()), 3)
        meta = {
            "status": status,
            "build_id": build_id,
            "resume_count": resume_count,
            "tokenizer": args.tokenizer,
            "tokenizer_family": tok_info["family"],
            "vocab_size": tok_info["vocab_size"],
            "eot_token_id": tok_info["eot_id"],
            "dtype": tok_info["dtype"],
            "vocab_requested": getattr(args, "vocab_size", None)
                if args.tokenizer in ("custom-bpe", "qwen2-restricted") else None,
            "native_vocab_size": tok_info.get("native_vocab_size")
                if tok_info.get("restricted_vocab") else None,
            "restricted_vocab": bool(tok_info.get("restricted_vocab")),
            "restriction_version": tok_info.get("restriction_version"),
            "tokenizer_sha256": tok_info.get("tokenizer_sha256"),
            "retained_added_token_count": tok_info.get("retained_added_token_count"),
            "merges_kept": tok_info.get("merges_kept"),
            "tokenizer_train_chars": getattr(args, "_tokenizer_train_chars", None),
            "tokenizer_train_docs": getattr(args, "_tokenizer_train_docs", None),
            "input_mode": args.group_mode,
            "group_mode": args.group_mode,
            "inputs": list(getattr(args, "_input_labels", [])),
            "target_tokens": args.target_tokens,
            "val_fraction": args.val_fraction,
            "dedup": not args.no_dedup,
            "total_documents": sum(v["docs_kept"] for v in stats.by_domain.values()),
            "docs_seen": pbar.n,
            "train_tokens": n_train,
            "val_tokens": n_val,
            "train_fraction": round(n_train / max(n_train + n_val, 1), 4),
            "duration_s": duration_s,
            "finished_at": time.time(),
            "domains": {
                domain: {
                    "files": v["files"],
                    "skipped_files": v["skipped_files"],
                    "est_tokens": round(plan[domain]["est_tokens"]) if domain in plan else None,
                    "sample_rate": rates.get(domain),
                    "budget_fraction": plan.get(domain, {}).get("budget_fraction"),
                    "docs_kept": v["docs_kept"],
                    "dups": v["dups"],
                    "short": v["short"],
                    "truncated": v["truncated"],
                    "tokens": v["tokens"],
                }
                for domain, v in sorted(stats.by_domain.items())
            },
            "files": {"train": str(stream.train_path), "val": str(stream.val_path)},
        }
        if error:
            meta["error"] = str(error)
        if status != "ok":
            meta["incomplete"] = True
            meta["incomplete_reason"] = (
                f"build {status}; resume with --resume" if status == "interrupted"
                else f"build {status}: {error}")
        return meta

    total_now = stream.counts["train"] + stream.counts["val"]
    last_checkpoint = time.monotonic()
    tokens_at_checkpoint = total_now
    current_source = None
    partial_source = state.get("partial_source")
    partial_docs = int(state.get("partial_docs") or 0)
    source_token_counts = dict(state.get("source_token_counts") or {})
    source_token_offset = (source_token_counts.get(partial_source, 0)
                           if args.resume and partial_source else 0)
    source_token_base = total_now

    def write_checkpoint(force=False):
        nonlocal last_checkpoint, tokens_at_checkpoint
        now = time.monotonic()
        total = stream.counts["train"] + stream.counts["val"]
        if not force and now - last_checkpoint < CHECKPOINT_INTERVAL_S \
                and total - tokens_at_checkpoint < CHECKPOINT_FLUSH_TOKENS:
            return
        stream.checkpoint()
        if deduper is not None:
            deduper.checkpoint()
        source_order = state.get("source_order") or []
        completed = completed_sources
        partial = current_source if current_source and current_source not in completed else None
        if current_source:
            source_token_counts[current_source] = (
                source_token_offset + max(0, total - source_token_base))
        state.update({
            "status": "interrupted" if stop_requested else "building",
            "updated_at": time.time(),
            "pid": os.getpid(),
            "resume_count": resume_count,
            "counts": {"train": stream.counts["train"],
                       "val": stream.counts["val"], "docs": pbar.n},
            "completed_sources": [n for n in source_order if n in completed],
            "partial_source": partial,
            "partial_docs": partial_docs if partial else 0,
            "source_token_counts": source_token_counts,
            "sampler_remaining": {k: _budget_for_state(v)
                                  for k, v in sampler.remaining.items()},
            "rng_state": _rng_state_for_state(rng.getstate()),
            "stats": stats.by_domain,
            "samples": samples,
        })
        _write_build_state(state)
        last_checkpoint = now
        tokens_at_checkpoint = total
        emit_progress("checkpoint", force=True, docs=pbar.n,
                      train_tokens=stream.counts["train"],
                      val_tokens=stream.counts["val"], total_tokens=total,
                      out=str(OUT_DIR), build_id=build_id,
                      resume_count=resume_count, source=current_source)

    def handle(domain, source, batch, enc):
        dstat = stats.domain(domain)
        budget_tokens = budget_tokens_by_domain.get(domain, float("inf"))
        for (dom, doc), ids in zip(batch, enc):
            ids = np.asarray(ids, dtype=np.int64)
            ids = np.append(ids, EOT_ID)
            split = "train" if rng.random() < (1.0 - args.val_fraction) else "val"
            stream.add(ids, split)
            with stats.lock:
                dstat["docs_kept"] += 1
                dstat["tokens"] += len(ids)
                if dstat["tokens"] >= budget_tokens:
                    sampler.remaining[domain] = 0.0
            bucket = samples.setdefault(domain, [])
            if len(bucket) < 5:
                bucket.append({
                    "source": source,
                    "split": split,
                    "text": doc[:160],
                    "n_tokens": int(len(ids)),
                })
        pbar.update(len(batch))
        pbar.set_postfix_str(
            f"{(stream.counts['train'] + stream.counts['val']) / 1e6:,.0f}M tok")
        total = stream.counts["train"] + stream.counts["val"]
        pct = (min(1.0, total / args.target_tokens)
               if args.target_tokens > 0 else None)
        emit_progress("tokenizing", docs=pbar.n,
                      train_tokens=stream.counts["train"],
                      val_tokens=stream.counts["val"],
                      total_tokens=total,
                      target_tokens=args.target_tokens, percent=pct,
                      group=domain, rate=pbar.format_dict.get("rate") or 0.0)

    doc_iters = []
    for domain, files in sorted(domains.items()):
        accept = sampler.acceptor(domain)
        for path in files:
            gen = make_doc_iter(path, domain, accept, stats)
            doc_iters.append((domain, source_label(path, domain), gen))
            if not state.get("stats"):
                stats.domain(domain)["files"] += 1

    source_order = state.get("source_order") or []
    if source_order:
        by_name = {name: (domain, gen) for domain, name, gen in doc_iters}
        pending = []
        for name in source_order:
            if name not in by_name:
                raise ValueError(f"input source {name!r} changed; resume refused")
            domain, gen = by_name[name]
            pending.append((domain, name, gen))
    else:
        rng.shuffle(doc_iters)
        pending = doc_iters
        state["source_order"] = [name for _, name, _ in pending]
        state["rng_state"] = _rng_state_for_state(rng.getstate())
        _write_build_state(state)

    completed_sources = set(state.get("completed_sources") or [])
    run_error = None
    n_threads = min(8, (MAX_INFLIGHT // 2) or 1)

    try:
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            futures = deque()
            for domain, name, gen in pending:
                if stop_requested:
                    break
                if name in completed_sources:
                    continue
                current_source = name
                source_token_base = (stream.counts["train"] +
                                     stream.counts["val"])
                source_token_offset = (source_token_counts.get(name, 0)
                                       if name == partial_source else 0)
                initial_skip = partial_docs if name == partial_source else 0
                consumed = [0]
                batches = _doc_batches([(domain, name, gen)], stats, sampler,
                                       deduper, skip_docs=initial_skip,
                                       consumed=consumed)
                more = True
                while more or futures:
                    while more and len(futures) < MAX_INFLIGHT and not stop_requested:
                        try:
                            bdomain, bsource, batch = next(batches)
                        except StopIteration:
                            more = False
                            break
                        futures.append((ex.submit(encode_batch, batch),
                                        bdomain, bsource, batch))
                    if not futures:
                        if more:
                            continue
                        break
                    fut, bdomain, bsource, batch = futures.popleft()
                    handle(bdomain, bsource, batch, fut.result())
                    partial_docs = initial_skip + consumed[0]
                    write_checkpoint()
                if stop_requested:
                    partial_source = current_source
                    partial_docs = initial_skip + consumed[0]
                    write_checkpoint(force=True)
                    break
                completed_sources.add(name)
                partial_source = None
                partial_docs = 0
                current_source = None
                write_checkpoint(force=True)
    except Exception as e:
        run_error = e
        raise
    finally:
        stream.close()
        if deduper is not None:
            deduper.close()
        pbar.close()
        for sig, handler in handlers.items():
            try:
                signal.signal(sig, handler)
            except (OSError, ValueError):
                pass
        status = "interrupted" if stop_requested else ("error" if run_error else "ok")
        meta = build_meta(status=status, error=run_error)
        finished = time.time()
        emit_progress("done" if status == "ok" else status, force=True,
                      docs=pbar.n, train_tokens=stream.counts["train"],
                      val_tokens=stream.counts["val"],
                      total_tokens=stream.counts["train"] + stream.counts["val"],
                      out=str(OUT_DIR), status=status,
                      duration_s=meta["duration_s"], build_id=build_id,
                      resume_count=resume_count)
        try:
            (OUT_DIR / "samples.json").write_text(json.dumps(samples, indent=2))
        except Exception:
            pass
        _atomic_write_json(OUT_DIR / "meta.json", meta)
        state.update({
            "status": status,
            "updated_at": finished,
            "finished_at": finished,
            "duration_s": meta["duration_s"],
            "pid": os.getpid(),
            "counts": {"train": stream.counts["train"],
                       "val": stream.counts["val"], "docs": pbar.n},
            "sampler_remaining": {k: _budget_for_state(v)
                                  for k, v in sampler.remaining.items()},
            "rng_state": _rng_state_for_state(rng.getstate()),
            "stats": stats.by_domain,
            "samples": samples,
            "partial_source": None if status == "ok" else partial_source,
            "partial_docs": 0 if status == "ok" else partial_docs,
            "source_token_counts": source_token_counts,
        })
        _write_build_state(state)
        if status == "ok":
            print(json.dumps(meta, indent=2))
            warns = {d: v["warnings"] for d, v in stats.by_domain.items() if v["warnings"]}
            if warns:
                print("\nwarnings (first 5 per domain):")
                for d, msgs in warns.items():
                    for m in msgs[:5]:
                        print(f"  [{d}] {m}")
            print(f"\n[done] wrote {stream.train_path.name} and {stream.val_path.name} to {OUT_DIR}")
        elif status == "interrupted":
            print(f"\n[interrupted] build state saved in {OUT_DIR}; "
                  f"resume with --resume --out {OUT_DIR.name}")
        else:
            print(f"\n[error] wrote partial meta.json to {OUT_DIR}: {run_error}")


# ============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="walk + parse sample docs, report coverage, no output files")
    parser.add_argument("--target-tokens", type=float, default=3_000_000_000,
                        help="approximate total token budget across all groups "
                             "(0 = process everything, no sampling)")
    parser.add_argument("--domain-budget", type=str, default="",
                        help='override per-group fractions, e.g. "Info=0.4,Chat=0.1"')
    parser.add_argument("--include", type=str, default="",
                        help="comma-separated groups to process (default: all)")
    parser.add_argument("--exclude", type=str, default="",
                        help="comma-separated groups to skip")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--no-dedup", action="store_true")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--group-mode", choices=["domain", "path"], default="domain",
                        help="domain: legacy data/raw/<domain>; path: explicit inputs "
                             "grouped by relative directory")
    parser.add_argument("--input", action="append", default=[],
                        help="file or directory to process in path mode (repeatable)")
    parser.add_argument("--input-manifest", default="",
                        help="text file with one input path per line")
    parser.add_argument("--tokenizer",
                        choices=["gpt2", "qwen2", "qwen2-restricted", "custom-bpe"],
                        default="gpt2")
    parser.add_argument("--vocab-size", type=int,
                        help="required with --tokenizer custom-bpe or "
                             "qwen2-restricted")
    parser.add_argument("--tokenizer-train-chars", type=int,
                        default=TOKENIZER_TRAIN_CHARS,
                        help="max characters used to train a custom BPE")
    parser.add_argument("--out", type=str, default="",
                        help="dataset name: writes to data/datasets/<name> "
                             "(default: the legacy flat data/processed)")
    parser.add_argument("--resume", action="store_true",
                        help="resume an interrupted build from build.json")
    parser.add_argument("--progress-file", type=str, default="",
                        help=argparse.SUPPRESS)
    args = parser.parse_args()

    try:
        parse_domain_budget(args.domain_budget)
    except ValueError as e:
        parser.error(f"--domain-budget: {e}")

    global OUT_DIR, GROUP_MODE, PROGRESS_FILE
    GROUP_MODE = args.group_mode
    if args.progress_file:
        PROGRESS_FILE = Path(args.progress_file).expanduser()
        if not PROGRESS_FILE.is_absolute():
            PROGRESS_FILE = PROJECT_ROOT / PROGRESS_FILE
    args._input_labels = []
    args._tokenizer_train_chars = None
    args._tokenizer_train_docs = None

    if args.out:
        if not re.fullmatch(r"[\w][\w.-]*", args.out):
            parser.error("--out: use letters, digits, '.', '_' or '-'")
        OUT_DIR = PROJECT_ROOT / "data" / "datasets" / args.out

    if args.resume:
        saved = _read_build_state()
        if saved:
            args._tokenizer_train_chars = saved.get("tokenizer_train_chars")
            args._tokenizer_train_docs = saved.get("tokenizer_train_docs")

    if args.val_fraction <= 0 or args.val_fraction >= 1:
        parser.error("--val-fraction must be in (0, 1)")
    needs_vocab = args.tokenizer in ("custom-bpe", "qwen2-restricted")
    if needs_vocab and args.vocab_size is None:
        parser.error(f"--vocab-size is required with --tokenizer {args.tokenizer}")
    if not needs_vocab and args.vocab_size is not None:
        parser.error("--vocab-size only applies to custom-bpe or qwen2-restricted")
    if args.tokenizer == "qwen2-restricted":
        if args.vocab_size < MIN_RESTRICTED_QWEN_VOCAB:
            parser.error("qwen2-restricted vocab must be >= "
                         f"{MIN_RESTRICTED_QWEN_VOCAB}")
    if args.tokenizer_train_chars <= 0:
        parser.error("--tokenizer-train-chars must be positive")
    if args.resume and args.dry_run:
        parser.error("--resume cannot be used with --dry-run")

    emit_progress("starting", force=True, tokenizer=args.tokenizer,
                  dry_run=args.dry_run, target_tokens=args.target_tokens,
                  out=str(OUT_DIR))
    random.seed(args.seed)
    np.random.seed(args.seed)

    stats = _Stats()
    if GROUP_MODE == "domain":
        if BASE_DIR.exists():
            RAW_DIR.mkdir(parents=True, exist_ok=True)
            moved = 0
            for src in sorted(BASE_DIR.iterdir()):
                dst = RAW_DIR / src.name
                if dst.exists():
                    continue
                shutil.move(str(src), str(dst))
                moved += 1
            try:
                BASE_DIR.rmdir()
            except OSError:
                pass
            if moved:
                print(f"[stage] moved {moved} source file(s) into data/raw/")
        if not RAW_DIR.exists():
            parser.error(f"{RAW_DIR} does not exist")
        domains = collect_domains()
    else:
        input_paths = [Path(p) for p in args.input]
        if args.input_manifest:
            manifest = Path(args.input_manifest).expanduser()
            if not manifest.is_absolute():
                manifest = PROJECT_ROOT / manifest
            try:
                for line in manifest.read_text().splitlines():
                    line = line.strip()
                    if line:
                        input_paths.append(Path(line))
            except OSError as e:
                parser.error(f"cannot read --input-manifest {manifest}: {e}")
        if not input_paths:
            parser.error("path mode requires --input or --input-manifest")
        args._input_labels = [str(p) for p in input_paths]
        domains = collect_inputs(input_paths)
        if not domains:
            parser.error("no readable input files found (check --input paths)")

    include = {d.strip() for d in args.include.split(",") if d.strip()}
    exclude = {d.strip() for d in args.exclude.split(",") if d.strip()}
    prefix = GROUP_MODE == "path"
    if include:
        domains = {d: f for d, f in domains.items() if matches_group(d, include, prefix)}
    domains = {d: f for d, f in domains.items()
               if not matches_group(d, exclude, prefix)}

    if not domains:
        parser.error("no groups to process (check --include/--exclude)")

    emit_progress("groups_ready", force=True, groups=len(domains),
                  files=sum(len(v) for v in domains.values()))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.tokenizer == "custom-bpe":
        if args.resume:
            tok_path = OUT_DIR / "tokenizer.json"
            if not tok_path.exists():
                parser.error("--resume requires the saved tokenizer.json")
            try:
                tok_info = load_tokenizer("custom-bpe", tok_path)
            except ValueError as e:
                parser.error(str(e))
        else:
            samples = iter_tokenizer_sample(domains, args, stats,
                                            args.tokenizer_train_chars)
            try:
                if args.dry_run:
                    with tempfile.TemporaryDirectory() as tmp:
                        tok_path = Path(tmp) / "tokenizer.json"
                        train_custom_bpe(samples, args.vocab_size, tok_path,
                                         args.tokenizer_train_chars)
                        tok_info = load_tokenizer("custom-bpe", tok_path)
                else:
                    tok_path = OUT_DIR / "tokenizer.json"
                    train_custom_bpe(samples, args.vocab_size, tok_path,
                                     args.tokenizer_train_chars)
                    tok_info = load_tokenizer("custom-bpe", tok_path)
            except ValueError as e:
                parser.error(str(e))
    elif args.tokenizer == "qwen2-restricted":
        if args.resume:
            tok_path = OUT_DIR / "tokenizer.json"
            if not tok_path.exists():
                parser.error("--resume requires the saved tokenizer.json")
            try:
                tok_info = load_tokenizer("qwen2-restricted", tok_path,
                                          args.vocab_size)
            except ValueError as e:
                parser.error(str(e))
        else:
            try:
                if args.dry_run:
                    with tempfile.TemporaryDirectory() as tmp:
                        tok_path = Path(tmp) / "tokenizer.json"
                        prepare_qwen_restricted(args.vocab_size, tok_path)
                        tok_info = load_tokenizer("qwen2-restricted", tok_path,
                                                  args.vocab_size)
                else:
                    tok_path = OUT_DIR / "tokenizer.json"
                    print("[plan] building restricted Qwen tokenizer...")
                    prepare_qwen_restricted(args.vocab_size, tok_path)
                    tok_info = load_tokenizer("qwen2-restricted", tok_path,
                                              args.vocab_size)
            except ValueError as e:
                parser.error(str(e))
    else:
        print(f"[plan] loading {args.tokenizer} tokenizer...")
        tok_info = load_tokenizer(args.tokenizer)

    tokenizer = tok_info["tokenizer"]
    print(f"[plan] vocab {tok_info['vocab_size']:,} | eot {tok_info['eot_id']} "
          f"| bins {tok_info['dtype']}")
    try:
        densities = measure_domain_density(domains, tokenizer, stats)
        plan, rates, budgets_chars = build_sampling_plan(domains, args, densities)
    except ValueError as e:
        parser.error(str(e))

    emit_progress("planning_done", force=True, groups=len(domains),
                  target_tokens=args.target_tokens, out=str(OUT_DIR))
    if args.dry_run:
        run_dry_run(domains, plan, stats, args)
        return

    run_full(domains, plan, rates, budgets_chars, stats, args, tokenizer, tok_info)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        emit_progress("error", force=True)
        raise
