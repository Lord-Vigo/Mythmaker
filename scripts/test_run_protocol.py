import json
import os
import tempfile
import time
from pathlib import Path

import run_protocol


def main():
    with tempfile.TemporaryDirectory() as td:
        run = Path(td) / "run"
        run.mkdir()
        run_protocol.write_status(run, {"status": "running", "step": 3, "pid": 123, "t": time.time()})
        st = run_protocol.read_status(run)
        assert st["status"] == "running" and st["step"] == 3
        assert run_protocol.classify_status(st, pid_alive=lambda pid: True) == "running"
        assert run_protocol.classify_status({**st, "t": time.time() - 999}, pid_alive=lambda pid: False) == "dead"

        run_protocol.write_control(run, "pause")
        ctrl = run_protocol.read_control(run)
        assert ctrl["command"] == "pause"
        run_protocol.clear_control(run)
        assert run_protocol.read_control(run) == {}

        # legacy cmd key
        (run / "control.json").write_text(json.dumps({"cmd": "resume"}))
        assert run_protocol.read_control(run)["command"] == "resume"

        stale = {"status": "running", "step": 1, "pid": 99999999, "t": time.time() - 999}
        assert run_protocol.classify_status(stale, pid_alive=lambda pid: False) == "dead"
        live = {"status": "running", "step": 1, "pid": 123, "t": time.time() - 999}
        assert run_protocol.classify_status(live, pid_alive=lambda pid: True) == "running"
        done = {"status": "finished", "step": 9, "pid": 123, "t": time.time() - 999}
        assert run_protocol.classify_status(done, pid_alive=lambda pid: False) == "finished"

    print("run protocol tests passed")


if __name__ == "__main__":
    main()
