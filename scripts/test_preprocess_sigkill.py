import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard
import preprocess
from test_preprocess_resume import FakeTokenizer, TOK_INFO, make_inputs, run_build, setup_run


def child_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--out", required=True)
    parser.add_argument("--progress", required=True)
    parser.add_argument("--inputs-json", required=True)
    args = parser.parse_args()
    files = json.loads(args.inputs_json)
    settings, domains, plan, rates, budgets, tok = setup_run(
        files, args.out, args.progress,
        tokenizer=FakeTokenizer(delay=0.05))
    preprocess.run_full(domains, plan, rates, budgets, preprocess._Stats(),
                        settings, tok, TOK_INFO)


def dataset_row(hub, root, name):
    old = dashboard.PROJECT_ROOT
    dashboard.PROJECT_ROOT = root
    try:
        return hub.datasets()[f"datasets/{name}"]
    finally:
        dashboard.PROJECT_ROOT = old


def main():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        inputs = root / "inputs"
        inputs.mkdir()
        files = make_inputs(inputs)
        out = root / "data" / "datasets" / "killed"
        out.parent.mkdir(parents=True)
        progress = root / "killed-progress.json"
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()),
               "--child", "--out", str(out), "--progress", str(progress),
               "--inputs-json", json.dumps([str(p) for p in files])]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE)
        deadline = time.time() + 20.0
        while time.time() < deadline and not (out / "build.json").exists():
            time.sleep(0.05)
        if proc.poll() is None:
            proc.kill()
        stdout, stderr = proc.communicate()
        if not (out / "build.json").exists():
            raise AssertionError(f"child failed: {stderr.decode(errors='replace')}")

        state = json.loads((out / "build.json").read_text())
        assert state["status"] in ("building", "interrupted"), state["status"]
        meta_path = out / "meta.json"
        if meta_path.exists():
            assert json.loads(meta_path.read_text()).get("status") != "ok"

        hub = dashboard.Hub.__new__(dashboard.Hub)
        hub.state = {}
        assert dataset_row(hub, root, "killed")["incomplete"]

        resumed_progress = root / "resumed-progress.json"
        resumed_meta = run_build(files, out, resumed_progress, resume=True)
        assert resumed_meta["status"] == "ok", resumed_meta["status"]
        assert not dataset_row(hub, root, "killed")["incomplete"]

        clean = root / "data" / "datasets" / "clean"
        clean_meta = run_build(files, clean, root / "clean-progress.json")
        assert clean_meta["status"] == "ok", clean_meta["status"]
        assert resumed_meta["docs_seen"] == clean_meta["docs_seen"]
        for split in ("train", "val"):
            assert (out / f"{split}.bin").read_bytes() == \
                   (clean / f"{split}.bin").read_bytes(), f"{split}.bin differs"

    print("preprocess SIGKILL resume smoke tests passed")


if __name__ == "__main__":
    if "--child" in sys.argv:
        child_main()
    else:
        main()
