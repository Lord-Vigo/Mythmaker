import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))
sys.path.insert(0, str(ROOT / "scripts"))

from exporters.gpt2_dense import check_exportable as check_gpt2  # noqa: E402
from exporters.gpt2_dense import write_gguf as write_gpt2  # noqa: E402
from exporters.gpt2_moe import check_exportable as check_gpt2moe  # noqa: E402
from exporters.gpt2_moe import write_gguf as write_gpt2moe  # noqa: E402
from exporters.hf_safetensors import check_exportable as check_hf  # noqa: E402
from exporters.hf_safetensors import write_hf  # noqa: E402
from exporters.qwen2_dense import check_exportable as check_qwen2_dense  # noqa: E402
from exporters.qwen2_dense import write_gguf as write_qwen2_dense  # noqa: E402
from exporters.registry import TARGET_IDS, capabilities, writer_for  # noqa: E402
from gguf_writer import check_exportable, write_gguf  # noqa: E402
from graph_plan import (GRAPH_PLAN_VERSION, apply_graph_plan,  # noqa: E402
                        graph_plan_blockers, has_graph_plan,
                        validate_graph_plan)
from moe_gpt import (AdamBF16States, MoEConfig, MoEGPT, config_dict,  # noqa: E402
                     configure_optimizer, normalize_graph_plan,
                     parse_mixer_pattern, resolve_mixer_plan, summarize)
from presets import build_config, summarize_config  # noqa: E402
import train as train_module  # noqa: E402
from train import (CHECKPOINT_SCHEMA_VERSION, clamp_ce_chunk,  # noqa: E402
                   load_optimizer_state)


def small_cfg(**over) -> MoEConfig:
    cfg = MoEConfig(
        vocab_size=32, block_size=16, n_layer=4, d_model=32, n_heads=4,
        head_dim=8, n_experts=4, top_k=2, expert_d_ff=16,
        n_shared_experts=1, shared_d_ff=16, mamba_d_state=4,
        mamba_d_conv=2, mamba_expand=1, mamba_dt_rank=2)
    for key, value in over.items():
        setattr(cfg, key, value)
    return cfg


def expect_value_error(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("ValueError was not raised")


def optimizer_resume_smoke():
    model = torch.nn.Linear(2, 1, bias=False)
    param = next(model.parameters())
    optimizer = configure_optimizer(model, lr=0.1,
                                    states_dtype=torch.bfloat16)
    assert isinstance(optimizer, AdamBF16States)
    param.grad = torch.ones_like(param)
    optimizer.step()
    saved = optimizer.state_dict()
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "opt.pt"
        torch.save({"optimizer_state": saved}, path)
        loaded = torch.load(path, mmap=True, weights_only=True)
        resumed = configure_optimizer(model, lr=0.1,
                                      states_dtype=torch.bfloat16)
        load_optimizer_state(resumed, loaded["optimizer_state"])
        state = resumed.state[param]
        assert state["exp_avg"].dtype == torch.bfloat16
        assert resumed._pending_owned_states[param]["exp_avg"] is \
            state["exp_avg"]
        param.grad = torch.ones_like(param)
        resumed.step()
        pending = getattr(resumed, "_pending_owned_states", {})
        assert param not in pending
        assert state["exp_avg"].dtype == torch.bfloat16
        torch.save({"optimizer_state": resumed.state_dict()}, path)
        reloaded = torch.load(path, mmap=True, weights_only=True)
        final = configure_optimizer(model, lr=0.1,
                                    states_dtype=torch.bfloat16)
        load_optimizer_state(final, reloaded["optimizer_state"])
        assert final.state[param]["exp_avg"].dtype == torch.bfloat16
        assert final.state[param]["exp_avg_sq"].dtype == torch.bfloat16


def summary_smoke():
    plan = {"version": 1, "layers": [
        {"mixer": "attention"},
        {"mixer": "parallel", "combine": "gate"},
        {"mixer": "mamba"},
        {"mixer": "parallel", "combine": "add"},
    ]}
    cfg = small_cfg(graph_plan=plan, graph_schema_version=1)
    s = summarize_config(cfg)
    groups = s["mixer_breakdown"]
    assert [(g["mixer"], g["combine"], g["layers"]) for g in groups] == [
        ("attention", None, 1), ("parallel", "gate", 1),
        ("mamba", None, 1), ("parallel", "add", 1)]
    assert sum(g["params"] for g in groups) == s["mixer_params"]
    for kind, key in (("attention", "attention_params"),
                      ("mamba", "mamba_params"),
                      ("parallel", "parallel_params")):
        assert sum(g["params"] for g in groups
                   if g["mixer"] == kind) == s[key]
    gate_p = next(g["params"] for g in groups if g["combine"] == "gate")
    add_p = next(g["params"] for g in groups if g["combine"] == "add")
    assert gate_p != add_p
    assert s["parallel_params"] == gate_p + add_p
    assert s["config"]["mixer_type"] == "attention"
    assert s["config"]["mixer_pattern"] == ""
    assert s["effective_mixer_plan"] == [
        "attention", "parallel", "mamba", "parallel"]
    assert s["effective_mixer_type"] == "parallel"
    assert s["effective_model_family"] == "moe_hybrid_mamba"

    text = summarize(MoEGPT(cfg))
    assert "family=moe_hybrid_mamba  mixer=parallel" in text
    assert "raw mixer=attention" in text
    assert "plan=APMP" in text
    assert "parallel mixer gate (x1)" in text
    assert "parallel mixer add (x1)" in text

    attention_plan = {"version": 1, "layers": [
        {"mixer": "attention"} for _ in range(4)]}
    attn_cfg = small_cfg(mixer_type="mamba",
                         graph_plan=attention_plan, graph_schema_version=1)
    attn_summary = summarize_config(attn_cfg)
    assert attn_summary["effective_mixer_plan"] == ["attention"] * 4
    assert attn_summary["effective_mixer_type"] == "attention"
    assert attn_summary["effective_model_family"] == "moe_attention"
    assert attn_summary["config"]["mixer_type"] == "mamba"
    attn_text = summarize(MoEGPT(attn_cfg))
    assert "family=moe_attention  mixer=attention" in attn_text
    assert "raw mixer=mamba" in attn_text

    cli = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "train.py"),
         "--preset", "demo", "--n-layer", "4", "--summary-only",
         "--graph-plan", json.dumps(plan)],
        capture_output=True, text=True, cwd=ROOT)
    assert cli.returncode == 0, cli.stderr
    assert "family=moe_hybrid_mamba  mixer=parallel" in cli.stdout
    assert "parallel mixer gate (x1)" in cli.stdout
    assert "parallel mixer add (x1)" in cli.stdout


def summary_init_smoke():
    original_normal = torch.nn.init.normal_
    original_zeros = torch.nn.init.zeros_

    def fail_init(*args, **kwargs):
        raise AssertionError("summary must not initialize weights")

    torch.nn.init.normal_ = fail_init
    torch.nn.init.zeros_ = fail_init
    try:
        info = summarize_config(build_config("qwen-moe-shallow65k"),
                                "qwen-moe-shallow65k")
    finally:
        torch.nn.init.normal_ = original_normal
        torch.nn.init.zeros_ = original_zeros
    assert info["n_layer"] == 8
    assert info["n_experts"] == 96
    assert info["total_params"] > 0
    assert info["active_per_token"] > 0


def default_init_smoke():
    calls = []
    original = torch.nn.init.normal_

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    torch.nn.init.normal_ = counting
    try:
        model = MoEGPT(small_cfg())
    finally:
        torch.nn.init.normal_ = original
    assert calls
    assert torch.isfinite(model.wte.weight).all()


def main():
    optimizer_resume_smoke()
    summary_smoke()
    summary_init_smoke()
    default_init_smoke()
    assert parse_mixer_pattern("", 4) is None
    assert parse_mixer_pattern("AMAM", 4) == [
        "attention", "mamba", "attention", "mamba"]
    assert parse_mixer_pattern("A, M, M, A", 4) == [
        "attention", "mamba", "mamba", "attention"]
    try:
        parse_mixer_pattern("AM", 4)
    except ValueError:
        pass
    else:
        raise AssertionError("short mixer_pattern was accepted")

    cases = [
        small_cfg(),
        small_cfg(mixer_type="mamba"),
        small_cfg(mixer_type="hybrid", mixer_pattern="AMMA"),
        small_cfg(mixer_type="parallel", mamba_parallel_combine="gate"),
    ]
    expected = [
        ["attention"] * 4,
        ["mamba"] * 4,
        ["attention", "mamba", "mamba", "attention"],
        ["parallel"] * 4,
    ]
    torch.manual_seed(7)
    for cfg, plan in zip(cases, expected):
        assert resolve_mixer_plan(cfg) == plan
        model = MoEGPT(cfg).eval()
        assert model.mixer_plan == plan
        assert [b.mixer_kind for b in model.blocks] == plan
        idx = torch.randint(0, cfg.vocab_size, (2, 8))
        with torch.no_grad():
            logits, _, _, _, _, _ = model(idx)
        assert tuple(logits.shape) == (2, 8, cfg.vocab_size)
        clone = MoEGPT(cfg)
        clone.load_state_dict(model.state_dict(), strict=True)

        model.train()
        logits, _, _, _, _, _ = model(idx)
        logits.mean().backward()
        assert any(p.grad is not None for p in model.parameters())
        model.eval()

    dense_cases = [
        small_cfg(model_family="dense_attention", dense_target="qwen2",
                  dense_d_ff=24, position_type="rope", rms_norm=True,
                  attn_out_bias=False),
        small_cfg(model_family="dense_attention", dense_target="gpt2",
                  dense_d_ff=48, position_type="learned", rms_norm=False,
                  attn_out_bias=True),
    ]
    for cfg in dense_cases:
        assert resolve_mixer_plan(cfg) == ["attention"] * cfg.n_layer
        model = MoEGPT(cfg).eval()
        assert [b.mixer_kind for b in model.blocks] == ["attention"] * cfg.n_layer
        assert all(b.is_dense and b.ffn is not None and b.moe is None
                   for b in model.blocks)
        if cfg.position_type == "learned":
            assert model.wpe is not None and model.rope is None
        else:
            assert model.wpe is None and model.rope is not None
        idx = torch.randint(0, cfg.vocab_size, (2, 8))
        with torch.no_grad():
            logits, *_ = model(idx)
        assert tuple(logits.shape) == (2, 8, cfg.vocab_size)
        model.train()
        loss, *_ = model(idx, idx)
        loss.backward()
        assert any(p.grad is not None for p in model.parameters())
        clone = MoEGPT(cfg)
        clone.load_state_dict(model.state_dict(), strict=True)
        caps = capabilities(cfg)
        assert caps["checkpoint_pt"] and caps["hf_safetensors"]
        assert not caps["gguf_gpt2moe"]
        if cfg.dense_target == "qwen2":
            assert caps["gguf_qwen2_dense"] and not caps["gguf_gpt"]
            assert not caps["gguf_qwen2moe"]
        else:
            assert caps["gguf_gpt"] and not caps["gguf_qwen2_dense"]
            assert not caps["gguf_qwen2moe"]

    graph_plan = {"version": 1, "layers": [
        {"mixer": "attention"},
        {"mixer": "parallel", "combine": "gate"},
        {"mixer": "mamba"},
        {"mixer": "parallel", "combine": "add"},
    ]}
    graph_cfg = small_cfg(graph_plan=graph_plan, graph_schema_version=1)
    assert normalize_graph_plan(graph_cfg) == graph_plan["layers"]
    assert resolve_mixer_plan(graph_cfg) == [
        "attention", "parallel", "mamba", "parallel"]
    graph_model = MoEGPT(graph_cfg).eval()
    assert graph_model.mixer_plan == [
        "attention", "parallel", "mamba", "parallel"]
    assert [b.mixer_kind for b in graph_model.blocks] == graph_model.mixer_plan
    assert graph_model.blocks[1].attn.combine == "gate"
    assert graph_model.blocks[3].attn.combine == "add"
    idx = torch.randint(0, graph_cfg.vocab_size, (2, 8))
    with torch.no_grad():
        logits, _, _, _, _, _ = graph_model(idx)
    assert tuple(logits.shape) == (2, 8, graph_cfg.vocab_size)
    graph_clone = MoEGPT(MoEConfig(**config_dict(graph_cfg)))
    graph_clone.load_state_dict(graph_model.state_dict(), strict=True)
    graph_caps = capabilities(graph_cfg)
    assert graph_caps["checkpoint_pt"]
    for target in ("gguf_qwen2moe", "gguf_gpt", "gguf_qwen2_dense",
                   "gguf_gpt2moe", "hf_safetensors"):
        assert not graph_caps[target]
        assert any("graph-defined" in r
                   for r in graph_caps["reasons"][target])
    expect_value_error(lambda: resolve_mixer_plan(small_cfg(
        graph_plan={"version": 9, "layers": []}, graph_schema_version=1)))
    expect_value_error(lambda: resolve_mixer_plan(small_cfg(
        graph_plan={"version": 1, "layers": [
            {"mixer": "parallel", "combine": "concat"}] * 4},
        graph_schema_version=1)))

    for bad_plan in ({}, [], "", 0, "plan",
                     {"version": 1},
                     {"version": 1, "layers": [{"mixer": "nope"}] * 4},
                     {"version": 1, "layers": [{"mixer": "attention"}] * 3},
                     {"version": 1, "layers": [
                         {"mixer": "attention", "extra": 1}] * 4},
                     {"version": 1, "layers": [
                         {"mixer": "parallel", "combine": "add"}] * 4,
                      "extra": 1}):
        expect_value_error(lambda plan=bad_plan: validate_graph_plan(
            plan, 4, GRAPH_PLAN_VERSION))
        expect_value_error(lambda plan=bad_plan: apply_graph_plan(
            small_cfg(), plan))
    assert validate_graph_plan(None, 4, 0) is None
    empty_plan_cfg = small_cfg(graph_plan={})
    assert has_graph_plan(empty_plan_cfg)
    assert graph_plan_blockers(empty_plan_cfg)
    expect_value_error(lambda: apply_graph_plan(small_cfg(), None))

    schema_cfg = small_cfg()
    train_module.CHECKPOINT_SCHEMA_VERSION = 99
    try:
        apply_graph_plan(schema_cfg, {
            "version": GRAPH_PLAN_VERSION,
            "layers": [{"mixer": "attention"}] * 4,
        })
    finally:
        train_module.CHECKPOINT_SCHEMA_VERSION = CHECKPOINT_SCHEMA_VERSION
    assert schema_cfg.graph_schema_version == GRAPH_PLAN_VERSION

    assert clamp_ce_chunk(None) is None
    assert clamp_ce_chunk(0) == 1
    assert clamp_ce_chunk(-7) == 1
    assert clamp_ce_chunk(9) == 9

    for target in TARGET_IDS:
        assert callable(writer_for(target))
    failed_caps = capabilities(None, ["bad graph"])
    for target in TARGET_IDS:
        assert failed_caps["reasons"][target]

    export_cfg = small_cfg(
        rms_norm=True, shared_expert_gate=True, attn_out_bias=False,
        expert_renorm=False, graph_plan={
            "version": GRAPH_PLAN_VERSION,
            "layers": [{"mixer": "attention"}] * 4,
        }, graph_schema_version=GRAPH_PLAN_VERSION)
    for check in (check_exportable, check_gpt2, check_qwen2_dense,
                  check_gpt2moe, check_hf):
        assert any("graph-defined" in reason for reason in check(export_cfg))
    for target in TARGET_IDS:
        assert any("graph-defined" in reason
                   for reason in capabilities(export_cfg)["reasons"][target])
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "blocked.gguf"
        writers = (
            lambda: write_gguf(None, export_cfg, out),
            lambda: write_gpt2(None, export_cfg, out),
            lambda: write_qwen2_dense(None, export_cfg, out),
            lambda: write_gpt2moe(None, export_cfg, out),
            lambda: write_hf(None, export_cfg, out),
        )
        for write in writers:
            expect_value_error(write)
        assert not out.exists()

    expect_value_error(lambda: MoEGPT(small_cfg(
        model_family="dense_attention", dense_target="llama")))
    expect_value_error(lambda: MoEGPT(small_cfg(
        model_family="dense_attention", dense_target="qwen2",
        position_type="learned")))
    expect_value_error(lambda: MoEGPT(small_cfg(
        model_family="dense_attention", dense_target="gpt2", rms_norm=True)))
    expect_value_error(lambda: MoEGPT(small_cfg(
        model_family="dense_attention", dense_target="qwen2",
        mixer_type="mamba")))

    legacy = config_dict(small_cfg())
    for key in ("model_family", "mixer_type", "mixer_pattern",
                "mamba_d_state", "mamba_d_conv", "mamba_expand",
                "mamba_dt_rank", "mamba_norm", "mamba_parallel_combine"):
        legacy.pop(key)
    old = MoEGPT(MoEConfig(**legacy))
    new = MoEGPT(small_cfg())
    new.load_state_dict(old.state_dict(), strict=True)

    try:
        build_config("demo", overrides={"mixer_type": "hybrid",
                                        "mixer_pattern": "AM"})
    except ValueError:
        pass
    else:
        raise AssertionError("invalid mixer_pattern was accepted")

    mamba_cfg = small_cfg(mixer_type="mamba")
    attn_cfg = small_cfg(rms_norm=True, shared_expert_gate=True,
                         attn_out_bias=False, expert_renorm=False)
    assert not check_exportable(attn_cfg)
    assert any("mixer_type" in r for r in check_exportable(mamba_cfg))
    assert check_gpt2moe(small_cfg())
    assert any("rms_norm" in r for r in check_gpt2moe(attn_cfg))
    assert any("mixer_type" in r for r in check_gpt2moe(mamba_cfg))

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "mamba.pt"
        model = MoEGPT(mamba_cfg).eval()
        torch.save({"config": config_dict(mamba_cfg),
                    "model_state": model.state_dict()}, path)
        blob = torch.load(path, map_location="cpu", weights_only=True)
        restored = MoEGPT(MoEConfig(**blob["config"]))
        restored.load_state_dict(blob["model_state"], strict=True)

        dense_cfg = dense_cases[0]
        dense_path = Path(td) / "dense.pt"
        dense_model = MoEGPT(dense_cfg).eval()
        torch.save({"config": config_dict(dense_cfg),
                    "model_state": dense_model.state_dict()}, dense_path)
        blob = torch.load(dense_path, map_location="cpu", weights_only=True)
        restored = MoEGPT(MoEConfig(**blob["config"]))
        restored.load_state_dict(blob["model_state"], strict=True)

        graph_path = Path(td) / "graph-plan.pt"
        torch.save({
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "config": config_dict(graph_cfg),
            "model_state": graph_model.state_dict(),
        }, graph_path)
        blob = torch.load(graph_path, map_location="cpu", weights_only=True)
        assert blob["checkpoint_schema_version"] == CHECKPOINT_SCHEMA_VERSION
        restored = MoEGPT(MoEConfig(**blob["config"]))
        restored.load_state_dict(blob["model_state"], strict=True)
        assert restored.mixer_plan == graph_model.mixer_plan

        old_cfg = config_dict(small_cfg())
        for key in ("model_family", "mixer_type", "mixer_pattern",
                    "mamba_d_state", "mamba_d_conv", "mamba_expand",
                    "mamba_dt_rank", "mamba_norm", "mamba_parallel_combine",
                    "graph_schema_version", "graph_plan"):
            old_cfg.pop(key)
        old_model = MoEGPT(MoEConfig(**old_cfg)).eval()
        old_path = Path(td) / "legacy-no-schema.pt"
        torch.save({"config": old_cfg, "model_state": old_model.state_dict()},
                   old_path)
        old_blob = torch.load(old_path, map_location="cpu", weights_only=True)
        assert "checkpoint_schema_version" not in old_blob
        assert "graph_schema_version" not in old_blob["config"]
        assert "graph_plan" not in old_blob["config"]
        old_restored = MoEGPT(MoEConfig(**old_blob["config"]))
        old_restored.load_state_dict(old_blob["model_state"], strict=True)

    print("mamba mixer smoke tests passed")


if __name__ == "__main__":
    main()
