import argparse
import hashlib
import json
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocess


class FakeTokenizer:
    def __init__(self, delay=0.0):
        self.delay = delay
        self.backend_tokenizer = self

    def save(self, path):
        Path(path).write_text("{}")

    def __call__(self, docs, add_special_tokens=False):
        if self.delay:
            time.sleep(self.delay)
        ids = []
        for doc in docs:
            h = hashlib.blake2b(doc.encode("utf-8"), digest_size=4).digest()
            base = int.from_bytes(h, "big") % 50257
            ids.append([(base + i) % 50257 for i in range(12)])
        return {"input_ids": ids}


TOK_INFO = {
    "tokenizer": "gpt2",
    "family": "gpt2",
    "vocab_size": 50257,
    "eot_id": 50256,
    "dtype": "uint16",
}


def make_args(inputs, out_dir, progress_file, resume=False, seed=1337,
              no_dedup=False):
    args = argparse.Namespace()
    args.seed = seed
    args.no_dedup = no_dedup
    args.resume = resume
    args.target_tokens = 0.0
    args.val_fraction = 0.25
    args.tokenizer = "gpt2"
    args.vocab_size = None
    args.group_mode = "path"
    args.domain_budget = ""
    args.include = ""
    args.exclude = ""
    args._input_labels = [str(p) for p in inputs]
    args._tokenizer_train_chars = None
    args._tokenizer_train_docs = None
    preprocess.OUT_DIR = Path(out_dir)
    preprocess.PROGRESS_FILE = Path(progress_file)
    preprocess.GROUP_MODE = "path"
    return args


def make_inputs(root, n_files=6, docs_per_file=40):
    files = []
    for fi in range(n_files):
        path = root / f"part-{fi}.txt"
        blocks = []
        for di in range(docs_per_file):
            blocks.append(f"document {fi}-{di} " + "x" * 40)
        path.write_text("\n\n\n".join(blocks))
        files.append(path)
    return files


def setup_run(files, out_dir, progress_file, resume=False, tokenizer=None,
              seed=1337, no_dedup=False):
    args = make_args(files, out_dir, progress_file, resume=resume, seed=seed,
                     no_dedup=no_dedup)
    domains = preprocess.collect_inputs(files)
    plan = {g: {"budget_tokens": float("inf"), "est_tokens": 0,
                "budget_fraction": 1.0 / len(domains)} for g in domains}
    rates = {g: 1.0 for g in domains}
    budgets = {g: None for g in domains}
    tok = tokenizer or FakeTokenizer()
    return args, domains, plan, rates, budgets, tok


def run_build(files, out_dir, progress_file, interrupt=False, resume=False,
              seed=1337, no_dedup=False, tokenizer=None):
    if interrupt and tokenizer is None:
        tokenizer = FakeTokenizer(delay=0.02)
    args, domains, plan, rates, budgets, tok = setup_run(
        files, out_dir, progress_file, resume=resume, tokenizer=tokenizer,
        seed=seed, no_dedup=no_dedup)
    stats = preprocess._Stats()
    timer = None
    if interrupt:
        timer = threading.Timer(0.08, lambda: os.kill(os.getpid(), signal.SIGTERM))
        timer.start()
    try:
        preprocess.run_full(domains, plan, rates, budgets, stats, args, tok, TOK_INFO)
    finally:
        if timer is not None:
            timer.join()
    return json.loads((Path(out_dir) / "meta.json").read_text())


def read_state(out_dir):
    return json.loads((Path(out_dir) / "build.json").read_text())


def check_tool_use_records():
    record = {
        "conversations": [
            {"role": "user", "content": "Look up ava@example.com"},
            {"role": "assistant", "content": " ",
             "tool_calls": [{"function": {
                 "name": "find_user_id_by_email",
                 "arguments": {"email": "ava@example.com"}}}]},
            {"role": "tool", "content": '{"user_id": "42"}'},
            {"role": "assistant", "content": "The user id is 42."},
        ],
        "tools": [{"name": "find_user_id_by_email"}],
    }
    key, build = preprocess.record_doc(record)
    assert key and build
    doc = build()
    assert "User: Look up ava@example.com" in doc
    assert ('Assistant tool calls: find_user_id_by_email('
            '{"email":"ava@example.com"})') in doc
    assert 'Tool: {"user_id": "42"}' in doc
    assert "Assistant: The user id is 42." in doc

    encoded = {"conversations": json.dumps(record["conversations"])}
    key, build = preprocess.record_doc(encoded)
    assert key and build
    assert "find_user_id_by_email" in build()

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "tool-use.jsonl"
        lines = [json.dumps(record) for _ in range(3)]
        path.write_text("\n".join(lines) + "\n")
        ratio = preprocess._jsonl_payload_ratio(path)
        assert ratio is not None and ratio > 0.35, ratio


def main():
    check_tool_use_records()
    assert preprocess.parse_domain_budget("Info=0.4,Chat=0.1") == \
        {"Info": 0.4, "Chat": 0.1}
    for bad, fragment in (("Base-L", "Name=fraction"),
                          ("Info=", "numeric"),
                          ("Info=abc", "numeric"),
                          ("Info=1.5", "[0, 1]")):
        try:
            preprocess.parse_domain_budget(bad)
        except ValueError as e:
            assert fragment in str(e), (bad, str(e))
        else:
            raise AssertionError(f"accepted invalid group budget {bad!r}")

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        inputs = root / "inputs"
        inputs.mkdir()
        files = make_inputs(inputs)

        interrupted_dir = root / "interrupted"
        progress = root / "interrupted-progress.json"
        meta = run_build(files, interrupted_dir, progress, interrupt=True)
        state = read_state(interrupted_dir)
        assert meta["status"] == "interrupted", meta["status"]
        assert state["status"] == "interrupted", state["status"]
        assert state.get("partial_source") or state.get("completed_sources"), state
        assert (interrupted_dir / "dedup.bin").exists()

        mismatch_dir = root / "mismatch"
        shutil.copytree(interrupted_dir, mismatch_dir)
        mismatch_state = read_state(mismatch_dir)
        mismatch_state["fingerprint"] = "changed"
        (mismatch_dir / "build.json").write_text(json.dumps(mismatch_state))
        try:
            run_build(files, mismatch_dir, root / "mismatch-progress.json",
                      resume=True)
        except ValueError as e:
            assert "fingerprint mismatch" in str(e), str(e)
        else:
            raise AssertionError("fingerprint mismatch was not rejected")

        resumed_dir = root / "resumed"
        shutil.copytree(interrupted_dir, resumed_dir)
        resumed_meta = run_build(files, resumed_dir,
                                 root / "resumed-progress.json", resume=True)
        assert resumed_meta["status"] == "ok", resumed_meta["status"]
        assert resumed_meta["resume_count"] == 1, resumed_meta["resume_count"]

        clean_dir = root / "clean"
        clean_meta = run_build(files, clean_dir, root / "clean-progress.json")
        assert clean_meta["status"] == "ok", clean_meta["status"]
        expected_docs = 6 * 40
        assert clean_meta["docs_seen"] == expected_docs, clean_meta["docs_seen"]
        assert resumed_meta["docs_seen"] == expected_docs, resumed_meta["docs_seen"]
        for split in ("train", "val"):
            clean_bytes = (clean_dir / f"{split}.bin").read_bytes()
            resumed_bytes = (resumed_dir / f"{split}.bin").read_bytes()
            assert clean_bytes == resumed_bytes, f"{split}.bin differs after resume"

        nodup_dir = root / "nodup"
        nodup_meta = run_build(files, nodup_dir, root / "nodup-progress.json",
                               no_dedup=True)
        assert nodup_meta["docs_seen"] == expected_docs, nodup_meta["docs_seen"]
        nodup_interrupt_dir = root / "nodup-interrupted"
        nodup_interrupt_meta = run_build(
            files, nodup_interrupt_dir, root / "nodup-interrupt-progress.json",
            interrupt=True, no_dedup=True)
        assert nodup_interrupt_meta["status"] == "interrupted"
        nodup_resumed_meta = run_build(
            files, nodup_interrupt_dir, root / "nodup-resume-progress.json",
            resume=True, no_dedup=True)
        assert nodup_resumed_meta["status"] == "ok"
        assert nodup_resumed_meta["docs_seen"] == expected_docs
        for split in ("train", "val"):
            assert (nodup_dir / f"{split}.bin").read_bytes() == \
                   (nodup_interrupt_dir / f"{split}.bin").read_bytes(), \
                   f"no-dedup {split}.bin differs after resume"
        assert np.dtype(TOK_INFO["dtype"]).itemsize == 2

    print("preprocess resume smoke tests passed")


if __name__ == "__main__":
    main()
