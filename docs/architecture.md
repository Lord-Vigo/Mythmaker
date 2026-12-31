# Architecture

Mythmaker is a local-first workbench for training GPT-style language models from
scratch and exporting them. Everything runs on one machine: a stdlib HTTP
dashboard, a Python preprocessing pipeline, a PyTorch training engine, and
command-line exporters. Generated datasets, checkpoints, exports, and run logs
stay on disk and out of Git.

This document explains *what the code is and how the pieces fit*. It is not a
roadmap; plans, reviews, and research live in the private dev docs
(see [ADR-0004](adr/0004-public-architecture-private-plans.md)).

## Runtime shape

| Piece | Path | Role |
| --- | --- | --- |
| Launcher | `Mythmaker.sh` | Starts/stops the dashboard in the background and reports status. |
| Dashboard | `scripts/dashboard.py` | Stdlib HTTP server plus inline HTML/JS UI. Spawns preprocessing/training as detached processes, tails `metrics.jsonl`, manages presets and blueprints. No authentication; bind it locally. |
| Model | `models/moe_gpt.py` | Model definitions, routing, attention/Mamba mixers, RoPE/YaRN, optimizer state types. |
| Preprocessing | `scripts/preprocess.py` | Builds `train.bin`/`val.bin`, `meta.json`, and `tokenizer.json` from raw datasets. |
| Training | `scripts/train.py` | Loads processed shards, builds the model, writes checkpoints, logs, and metrics. |
| Compiler | `scripts/blueprint.py`, `scripts/graph_plan.py`, `scripts/typed_ir.py`, `scripts/runnable_spec.py` | Turns a **Blueprint** into validated config, typed IR, a **Graph Plan**, and a **Runnable Spec**. |
| Runtime components | `scripts/component_runtime.py` | Executes lowered graph components and ops for the runtime/execution checks. |
| Presets | `scripts/presets.py` | Built-in, template, and user **Presets**; config validation and summaries. |
| Exporters | `scripts/export_gguf.py`, `scripts/export_hf.py`, `scripts/exporters/` | Capability-gated **Export targets**. |

## Control flow

### 1. Compile a model spec

The form-based Create tab and the Blueprint editor both produce a **Blueprint**.
Compilation is deterministic:

```text
Blueprint (dashboard JSON or CLI)
  -> normalize_blueprint      validate + canonicalize the raw dict
  -> build_graph_spec         typed graph (nodes, edges, ports)
  -> validate_arch/build_config   capacity knobs -> model config
  -> build_graph_plan         lower the graph to per-layer mixer/combine
  -> resolve_mixer_plan       expand a mixer pattern into layers
  -> lower_typed_ir           versioned typed IR + component plan
  -> build_runnable_spec      training/export contract, fingerprint + blockers
  -> train.py / exporters
```

The compiled result (including the Runnable Spec) is the single input training
and export act on. Exporters consume the spec and its blockers rather than
inspecting graph-plan primitives directly. The dashboard renders it; it does
not maintain hidden model state.

### 2. Preprocess

```text
input paths  or  data/raw/<domain>/...
  -> handlers (parquet, jsonl, json, csv, txt, source)
  -> per-group sampling budgets
  -> normalized-content dedup
  -> tokenizer (gpt2, qwen2, qwen2-restricted, or custom BPE)
  -> data/processed/<dataset>/{train.bin, val.bin, meta.json, tokenizer.json}
```

Builds are resumable: an interrupted build continues only when its build
fingerprint matches. `meta.json` records the tokenizer, vocab, EOT, dtype,
group statistics, input provenance, and recovery state.

### 3. Train

`scripts/train.py` loads the shards, builds `MoEGPT`, and optimizes next-token
cross-entropy plus Switch-style load-balancing aux loss and router z-loss.
Notable features:

- gradient checkpointing and chunked cross-entropy (logits are never fully
  materialized);
- plain, bf16-state, and int8-blockwise optimizer states;
- warmup + cosine LR schedule with decoupled weight decay;
- `--device auto|cpu|cuda`, `--amp`, `--resume`, and YaRN context extension;
- SSD-native knobs (default off): StickyMoE locality loss, Edge0 prerouter,
  RMSNorm, big experts, and routing telemetry.

Outputs land in `runs/<run>/` (`metrics.jsonl`, `status.json`, logs) and
`models/checkpoints/<run>.pt`.

### 4. Export

Export is capability-gated. `scripts/exporters/registry.py` maps each **Export
target** to a `check_target` and a writer; unsupported model shapes are rejected
before any file is written.

| Target | Output | Notes |
| --- | --- | --- |
| `checkpoint_pt` | `.pt` | Always available. The only target for graph-defined and research mixers. |
| `gguf_qwen2moe` | `.gguf` | Standard qwen2moe GGUF; `f32`, `f16`, `q8_0`. |
| `gguf_qwen2_dense` | `.gguf` | Dense Qwen2-compatible GGUF. |
| `gguf_gpt` | `.gguf` | Dense GPT-2-compatible GGUF. |
| `gguf_gpt2moe` | `.gguf` | Experimental; needs a custom runtime. |
| `hf_safetensors` | `models/hf/<name>/` | Dense Qwen2/GPT-2 and qwen2moe-compatible MoE. |

## Versioned schemas

Several schemas are versioned so stale artifacts fail loudly instead of
silently:

| Constant | Where | Gates |
| --- | --- | --- |
| `BLUEPRINT_VERSION`, `IR_VERSION`, `COMPILER_VERSION` | `scripts/blueprint.py` | Blueprint input format, typed IR, and compiler output/fingerprint. |
| `TYPED_IR_VERSION` | `scripts/typed_ir.py` | Typed IR graph format and component lowering. |
| `RUNNABLE_SPEC_VERSION`, `TRAINING_PLAN_VERSION`, `INIT_POLICY_VERSION` | `scripts/runnable_spec.py` | Runnable Spec, training plan, and initialization-policy contracts. |
| `GRAPH_PLAN_VERSION` | `scripts/graph_plan.py` | Per-layer graph plan format and checkpoint compatibility. |
| `BUILD_VERSION` | `scripts/preprocess.py` | Preprocessing output/resume compatibility. |
| `CHECKPOINT_SCHEMA_VERSION` | `scripts/train.py` | Checkpoint resume compatibility. |
| `METRICS_SCHEMA` | `scripts/train.py` | What the dashboard may parse from `metrics.jsonl`. |

The compiler version is part of the compiled fingerprint, so a compiler change
invalidates cached compile results by design.

## Caps and invariants

- **Graph caps** (`scripts/graph_plan.py`): `n_layer <= 256`, `<= 4096`
  nodes, `<= 16384` edges, block-stack fan-in `<= 256`.
- **Authoring surface**: the canvas (Blueprint editor v2) is the default authoring
  surface and JSON is an advanced view of the same canonical document
  (ADR-0006). The legacy editor remains available as a local rollback
  (`localStorage` key `blueprint_editor_v2`, unset/`1` = v2 default, `0` = legacy).
  The canvas currently renders up to 512 nodes / 2048 edges — a rendering concern,
  not a model limit.
- **Determinism**: for a given input and compiler version, compilation is
  deterministic; the fingerprint reflects that.
- **Checkpoint portability**: tensors are read on CPU and moved to the
  parameter device, so checkpoints and optimizer moments cross CPU/CUDA.

## Extension points

- **Presets**: load order is template -> built-in -> user; a user preset that
  collides with a template or built-in name is rejected.
- **Blueprint ops**: `NodeSpec`/`PortSpec` declare ports, config types, and
  whether an op lowers to architecture knobs.
- **Exporters**: add a target to `CAPABILITY_TARGET_IDS`, then wire
  `check_target` and `writer_for`.
- **Mixers**: `GRAPH_MIXERS` and the model mixer patterns define which
  attention/Mamba/parallel combinations exist.

## Tests

Tests live in `tests/` as pytest modules plus standalone `assert` scripts and
a JavaScript chart harness under `scripts/`. `tests/test_scripts.py` wraps the
standalone scripts so `pytest` is the one entry point.
See [development.md](development.md).
