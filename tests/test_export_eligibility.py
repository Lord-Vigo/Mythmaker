from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "models"))

import blueprint  # noqa: E402
import export_gguf  # noqa: E402
import export_hf  # noqa: E402
import runnable_spec  # noqa: E402
from exporters import registry  # noqa: E402
from moe_gpt import MoEConfig  # noqa: E402


def _graph_spec():
    bp = blueprint.new_blueprint("g", "demo")
    bp["nodes"][1]["config"]["n_layer"] = 4
    bp["nodes"].extend(
        [
            {"id": "attn", "type": "Attention Mixer", "config": {}},
            {"id": "mamba", "type": "Mamba Mixer", "config": {}},
            {"id": "par", "type": "Parallel Mixer", "config": {"combine": "gate"}},
            {"id": "b0", "type": "Transformer Block", "config": {"index": 0}},
            {"id": "b1", "type": "Transformer Block", "config": {"index": 1}},
            {"id": "b2", "type": "Transformer Block", "config": {"index": 2}},
            {"id": "b3", "type": "Transformer Block", "config": {"index": 3}},
            {"id": "stack", "type": "Block Stack", "config": {}},
        ]
    )

    def edge(s, sp, t, tp):
        return {"from_node": s, "from_port": sp, "to_node": t, "to_port": tp}

    bp["edges"] = [
        edge("attn", "mixer", "b0", "mixer"),
        edge("mamba", "mixer", "b1", "mixer"),
        edge("attn", "mixer", "par", "attention"),
        edge("mamba", "mixer", "par", "mamba"),
        edge("par", "mixer", "b2", "mixer"),
        edge("attn", "mixer", "b3", "mixer"),
    ] + [edge(f"b{i}", "block", "stack", "blocks") for i in range(4)]
    return blueprint.compile_blueprint(bp)["compiled"]["runnable_spec"]


def test_export_eligibility_uses_spec_blockers_before_writer_dispatch():
    spec = _graph_spec()
    for target in registry.TARGET_IDS:
        reasons = registry.check_target(target, spec=spec)
        assert reasons
        assert any("checkpoint-only" in r for r in reasons)
        caps = registry.capabilities(spec=spec)
        assert caps["checkpoint_pt"] is True
        assert caps[target] is False
        assert caps["reasons"]["checkpoint_pt"] == []

    with pytest.raises(ValueError) as exc:
        registry.writer_for("gguf_gpt")(object(), MoEConfig(), Path("/tmp/nope.gguf"))
    # writers no longer own graph gating; error comes from target contract, not graph_plan helper
    assert "not exportable" in str(exc.value).lower()


def test_export_clis_report_contract_blockers_not_writer_graph_gate(
    monkeypatch, capsys, tmp_path
):
    spec = _graph_spec()
    ckpt = tmp_path / "m.pt"
    ckpt.write_bytes(b"x")

    monkeypatch.setattr(
        export_gguf.torch,
        "load",
        lambda *a, **k: {
            "config": spec["config"],
            runnable_spec.CHECKPOINT_METADATA_KEY: {
                "module_plan": spec["module_plan"],
                "component_plan": spec.get("component_plan"),
                "versions": spec["versions"],
                "fingerprint": spec["fingerprint"],
            },
        },
    )
    monkeypatch.setattr(export_gguf, "_run_config", lambda *_: {})
    monkeypatch.setattr(export_gguf, "_meta", lambda *_: {"tokenizer": "gpt2"})
    monkeypatch.setattr(
        sys,
        "argv",
        ["export_gguf.py", "--ckpt", str(ckpt), "--target", "gguf_gpt", "--check-only"],
    )
    assert export_gguf.main() == 1
    err = capsys.readouterr().out
    assert "checkpoint-only" in err
    assert "graph_plan" not in err

    monkeypatch.setattr(
        export_hf.torch,
        "load",
        lambda *a, **k: {
            "config": spec["config"],
            runnable_spec.CHECKPOINT_METADATA_KEY: {
                "module_plan": spec["module_plan"],
                "component_plan": spec.get("component_plan"),
                "versions": spec["versions"],
                "fingerprint": spec["fingerprint"],
            },
        },
    )
    monkeypatch.setattr(export_hf, "_run_config", lambda *_: {})
    monkeypatch.setattr(export_hf, "_meta", lambda *_: {"tokenizer": "gpt2"})
    monkeypatch.setattr(
        sys, "argv", ["export_hf.py", "--ckpt", str(ckpt), "--check-only"]
    )
    assert export_hf.main() == 1
    err = capsys.readouterr().out
    assert "checkpoint-only" in err
    assert "graph_plan" not in err
