"""Shared run control/status protocol for dashboard and train.py."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

STATUS_NAME = "status.json"
CONTROL_NAME = "control.json"


def status_path(run_dir: Path) -> Path:
    return Path(run_dir) / STATUS_NAME


def control_path(run_dir: Path) -> Path:
    return Path(run_dir) / CONTROL_NAME


def atomic_write_json(path: Path, obj: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def read_json(path: Path) -> dict | None:
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def read_status(run_dir: Path) -> dict | None:
    return read_json(status_path(run_dir))


def write_status(run_dir: Path, status: dict) -> None:
    atomic_write_json(status_path(run_dir), status)


def read_control(run_dir: Path) -> dict:
    data = read_json(control_path(run_dir)) or {}
    # accept legacy "cmd" key from older train/dashboard loops
    if "command" not in data and data.get("cmd"):
        data = dict(data)
        data["command"] = data.get("cmd")
    return data


def write_control(run_dir: Path, command: str) -> None:
    atomic_write_json(control_path(run_dir), {"command": str(command), "t": time.time()})


def clear_control(run_dir: Path) -> None:
    try:
        control_path(run_dir).unlink()
    except OSError:
        pass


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


def pid_is_live_training(pid: Any) -> bool:
    if not pid_alive(pid):
        return False
    try:
        with open(f"/proc/{int(pid)}/cmdline", "rb") as f:
            cmd = f.read()
    except OSError:
        return True
    if b"train.py" not in cmd:
        return False
    try:
        with open(f"/proc/{int(pid)}/stat") as f:
            state = f.read().rsplit(")", 1)[-1].split()[0]
        if state == "Z":
            return False
    except OSError:
        pass
    return True


def classify_status(status: dict | None, *, now: float | None = None, stale_after: float = 90.0,
                    pid_alive=pid_is_live_training) -> str:
    if not status:
        return "unknown"
    raw = str(status.get("status") or "unknown")
    if raw in ("finished", "stopped", "dead"):
        return raw
    ts = status.get("t")
    pid = status.get("pid")
    now = time.time() if now is None else now
    try:
        age = now - float(ts)
    except (TypeError, ValueError):
        age = stale_after + 1
    if age > stale_after:
        if pid is None:
            return "dead"
        if not pid_alive(pid):
            return "dead"
    return raw


def is_active_status(status: dict | None, *, now: float | None = None) -> bool:
    return classify_status(status, now=now) in ("initializing", "running", "paused")
