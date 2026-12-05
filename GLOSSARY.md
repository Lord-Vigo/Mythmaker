# Mythmaker

A local-first workbench for building, training, and exporting GPT-style language
models from scratch.

## Language

### Model definition

**Blueprint**:
A declarative description of a model: a base **Preset** plus optional typed
nodes, edges, and architecture overrides. Compiled into a **Typed IR** and a
**Graph Plan** before training.
_Avoid_: graph config, architecture spec, model json

**Typed IR**:
The validated, canonical node-and-edge form of a **Blueprint**, with typed ports
and config. The compiler produces it; training and export never read raw
blueprints.
_Avoid_: graph spec, AST

**Graph Plan**:
The per-layer lowering of a **Typed IR**: a list of layers, each with a **Mixer
pattern** and combine mode. Stored in checkpoints so resume and export agree
with training.
_Avoid_: layer plan, architecture plan

**Compiler**:
The deterministic pipeline that turns a **Blueprint** into a **Typed IR**, a
model config, a **Graph Plan**, and a capability/fingerprint bundle.
_Avoid_: builder, generator

**Preset**:
A named set of capacity knobs that starts a model config. Presets come in three
kinds, loaded template -> built-in -> user.
_Avoid_: profile, config

**Template preset**:
A repo-owned starter **Preset** under `presets/templates/`, safe to edit and
share.
_Avoid_: default preset

**Built-in preset**:
A **Preset** defined in `scripts/presets.py` and shipped with the code.
_Avoid_: system preset

**User preset**:
A local **Preset** under `presets/user/`. Gitignored; a name that collides with
a template or built-in is rejected.
_Avoid_: custom preset

**Mixer pattern**:
A per-layer choice of sequence mixing: `attention`, `mamba`, or `parallel`, with
an `add` or `gate` combine.
_Avoid_: layer type

### Data and runs

**Run**:
One training execution, identified by name, with its own `runs/<run>/` logs,
`metrics.jsonl`, and `status.json`.
_Avoid_: job, experiment

**Preprocessing build**:
One execution of the dataset builder, producing `train.bin`, `val.bin`,
`meta.json`, and `tokenizer.json`. A build is resumable only when its
fingerprint matches.
_Avoid_: dataset job

**Checkpoint**:
A versioned snapshot written by a **Run** (weights, optimizer state, config,
graph plan) that training can resume and exporters can read.
_Avoid_: model file, save

### Export

**Export target**:
A named output format a **Checkpoint** can be converted to, each with its own
capability check. Graph-defined and research-mixer models are checkpoint-only.
_Avoid_: format, backend

### Devices

**Device resolution**:
The `auto|cpu|cuda` decision that picks a training device, preferring CUDA only
when it is usable. See [ADR-0001](docs/adr/0001-cpu-first-optional-cuda.md).
_Avoid_: device selection
