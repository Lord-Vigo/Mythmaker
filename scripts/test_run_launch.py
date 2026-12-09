import subprocess
import sys
from pathlib import Path

import run_launch
from presets import PRESETS


def has_pair(cmd, flag, value):
    return any(a == flag and b == value for a, b in zip(cmd, cmd[1:]))


def main():
    settings = {
        "preset": "demo",
        "steps": 10,
        "batch_size": 2,
        "block_size": 128,
        "lr": 1e-3,
        "eval_every": 0,
        "dataset": "processed",
        "device": "cpu",
        "graph_plan": {"version": 1, "layers": [{"mixer": "attention"}] * 4},
    }
    norm = run_launch.normalize_settings(settings)
    assert norm["preset"] == "demo"
    assert norm["batch_size"] == 2
    assert norm["telemetry_detail"] == "compact"
    gp = run_launch.normalize_graph_plan(norm["graph_plan"], n_layer=4)
    assert gp["version"] == 1
    assert len(gp["layers"]) == 4

    # bad preset
    try:
        run_launch.normalize_settings({**settings, "preset": "nope"})
    except ValueError as e:
        assert "unknown preset" in str(e)
    else:
        raise AssertionError("expected")

    # bad graph
    try:
        run_launch.normalize_graph_plan({}, n_layer=4)
    except Exception:
        pass
    else:
        raise AssertionError("expected")

    cmd = run_launch.build_run_argv(python_exe="python", train_script=Path("/tmp/train.py"),
                                    settings=norm | {"graph_plan": gp}, run_name="r1", resume=None)
    assert "--preset" in cmd and "demo" in cmd
    assert "--graph-plan" in cmd
    assert "--device" in cmd

    # bool arch overrides are value flags (--rms-norm 1), never bare or --no-*
    bool_settings = run_launch.normalize_settings({
        **settings, "rms_norm": 1, "shared_expert_gate": 1,
        "attn_out_bias": 0, "expert_renorm": 0,
        "adam_states": "bf16", "save": True,
    })
    bcmd = run_launch.build_run_argv(python_exe="python", train_script=Path("/tmp/train.py"),
                                     settings=bool_settings, run_name="bools", resume=None)
    for flag, value in (("--rms-norm", "1"), ("--shared-expert-gate", "1"),
                        ("--attn-out-bias", "0"), ("--expert-renorm", "0")):
        assert has_pair(bcmd, flag, value), (flag, value, bcmd)
    assert not [t for t in bcmd if t.startswith("--no-")], bcmd
    assert "--save" in bcmd, bcmd

    # adam states: int8 uses --int8-states, bf16 uses --adam-states-dtype bf16
    for states in ("int8", "bf16", "fp32"):
        scmd = run_launch.build_run_argv(
            python_exe="python", train_script=Path("/tmp/train.py"),
            settings=run_launch.normalize_settings({**settings, "adam_states": states}),
            run_name="states", resume=None)
        if states == "int8":
            assert "--int8-states" in scmd, scmd
            assert "--adam-states-dtype" not in scmd, scmd
        elif states == "bf16":
            assert has_pair(scmd, "--adam-states-dtype", "bf16"), scmd
            assert "--int8-states" not in scmd, scmd
        else:
            assert "--adam-states-dtype" not in scmd, scmd
            assert "--int8-states" not in scmd, scmd

    # --save defaults on and is suppressed only when explicitly disabled
    no_save = run_launch.build_run_argv(
        python_exe="python", train_script=Path("/tmp/train.py"),
        settings=run_launch.normalize_settings({**settings, "save": False}),
        run_name="nosave", resume=None)
    assert "--save" not in no_save, no_save

    # --rope-scale is a resume-only context-extension override
    rope = run_launch.normalize_settings({**settings, "rope_scale": 4.0})
    fresh = run_launch.build_run_argv(python_exe="python", train_script=Path("/tmp/train.py"),
                                      settings=rope, run_name="fresh", resume=None)
    resumed = run_launch.build_run_argv(python_exe="python", train_script=Path("/tmp/train.py"),
                                        settings=rope, run_name="resume", resume="/tmp/ckpt.pt")
    assert "--rope-scale" not in fresh, fresh
    assert has_pair(resumed, "--rope-scale", "4.0"), resumed

    # named datasets use --data-dir <path>; train.py has no --dataset flag
    root = Path(__file__).resolve().parent.parent
    named = run_launch.build_run_argv(
        python_exe="python", train_script=Path("/tmp/train.py"),
        settings=run_launch.normalize_settings({**settings, "dataset": "datasets/gpt2-small"}),
        run_name="named", resume=None)
    assert has_pair(named, "--data-dir", str(root / "data" / "datasets" / "gpt2-small")), named
    assert "--dataset" not in named, named
    assert "--data-dir" not in cmd, cmd

    # end-to-end: train.py must accept the generated argv (named dataset,
    # bool arch overrides, int8 states and --save all in one payload)
    e2e = run_launch.build_run_argv(
        python_exe="python", train_script=Path("/tmp/train.py"),
        settings=run_launch.normalize_settings({
            **settings, "dataset": "datasets/gpt2-small", "adam_states": "int8",
            "rms_norm": 1, "shared_expert_gate": 0,
            "attn_out_bias": 1, "expert_renorm": 0, "save": True,
        }),
        run_name="e2e", resume=None)
    train_py = Path(__file__).resolve().parent / "train.py"
    proc = subprocess.run(
        [sys.executable, "-u", "-B", str(train_py)] + e2e[4:] + ["--summary-only"],
        capture_output=True, text=True)
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-2000:]

    print("run launch tests passed")


if __name__ == "__main__":
    main()
