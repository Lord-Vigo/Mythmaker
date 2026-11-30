import json
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard
import train


def metrics_request(hub, run):
    handler = dashboard.Handler.__new__(dashboard.Handler)
    handler.path = "/metrics?run=" + run
    handler.server = SimpleNamespace(hub=hub)
    captured = {}

    def send(code, body, ctype):
        captured.update(code=code, body=json.loads(body))

    handler._send = send
    handler.do_GET()
    return captured


def main():
    n = 77_652_480
    ix = train.sample_indices(n, 4096)
    assert ix.numel() == 4096, ix.numel()
    assert int(ix.min()) == 0, int(ix.min())
    assert int(ix.max()) == n - 1, int(ix.max())
    assert int(ix.unique().numel()) == ix.numel(), "sample indices must be unique"
    small = train.sample_indices(4, 4096)
    assert small.tolist() == [0, 1, 2, 3], small.tolist()

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        path = root / "status.json"
        path.write_text(json.dumps({"status": "initializing", "step": 7,
                                    "t": time.time() - 600}))
        train.record_fatal(path, IndexError("index out of range"))
        st = json.loads(path.read_text())
        assert st["status"] == "dead", st
        assert st["step"] == 7, st
        assert st["error"] == "IndexError: index out of range", st
        assert st["t"] > time.time() - 10, st

        missing = root / "missing.json"
        train.record_fatal(missing, RuntimeError("early failure"))
        st = json.loads(missing.read_text())
        assert st["status"] == "dead" and st["step"] == 0, st

        runs = root / "runs"
        (runs / "stale").mkdir(parents=True)
        (runs / "stale" / "status.json").write_text(json.dumps({
            "status": "initializing", "step": 0, "pid": 99999999,
            "t": time.time() - 600}))
        (runs / "fresh").mkdir()
        (runs / "fresh" / "status.json").write_text(json.dumps({
            "status": "running", "step": 3, "pid": 99999999,
            "t": time.time()}))
        (runs / "done").mkdir()
        (runs / "done" / "status.json").write_text(json.dumps({
            "status": "finished", "step": 10, "pid": 99999999,
            "t": time.time() - 600}))
        hub = dashboard.Hub.__new__(dashboard.Hub)
        hub.state = {"active_run": None, "active_pid": None,
                     "last_settings": {}}
        hub.tails = {}
        hub._pid_alive = lambda pid: False
        old_runs = dashboard.RUNS_DIR
        dashboard.RUNS_DIR = runs
        try:
            assert metrics_request(hub, "stale")["body"]["status"]["status"] == "dead"
            assert metrics_request(hub, "fresh")["body"]["status"]["status"] == "running"
            assert metrics_request(hub, "done")["body"]["status"]["status"] == "finished"
        finally:
            dashboard.RUNS_DIR = old_runs

    print("training status regression tests passed")


if __name__ == "__main__":
    main()
