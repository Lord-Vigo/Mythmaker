# Mythmaker

A local-first workbench for building, training, and exporting GPT-style language
models from scratch.

## Language

### Model definition

**Blueprint**:
The canonical document describing a model's computation, written in the
project's visual scripting language: a typed node-and-edge graph, plus a base
**Preset** and overrides. Authored primarily in the **Blueprint editor** and
compiled into a **Typed IR**, **Graph Plan**, and **Runnable Spec** before
training.
_Avoid_: graph config, architecture spec, model json

**Blueprint editor**:
The canvas-first visual scripting surface where a **Blueprint** is authored as a
typed node-and-edge graph with per-node inspectors. It is the primary authoring
interface; the same document can also be viewed and edited as text.
_Avoid_: graph canvas, node editor, visual editor

**Advanced View**:
An operator-level view in the **Blueprint editor** that exposes a **Component**'s
internal **Operators** and nested components.
_Avoid_: operator mode, low-level mode, debug view

**Quick Tuning**:
A coarse, form-based view over the knob/settings subset of a **Blueprint**. Edits
write back into the Blueprint while preserving hand-routed topology and nodes
outside that subset; a model authored purely in Quick Tuning synthesizes a
starter Blueprint.
_Avoid_: preset editor, config form

**Component**:
A first-class compute unit in a **Blueprint** with named typed ports, config, and
its own weights; either built-in or defined by a **Subgraph template**.
_Avoid_: block, module, layer

**Subgraph template**:
A named, reusable **Component** defined by a graph of components and
**Operators**; each placement is an independent instance, and templates may nest
without recursion. Distinct from a **Template preset**.
_Avoid_: macro, function, custom node

**Operator** (op):
A primitive compute node; the leaves of a **Component**'s internal graph, exposed
in **Advanced View**.
_Avoid_: primitive, kernel, atomic node

**Boundary node**:
A source or sink **Component** that exposes a model's inputs and outputs as named
typed ports with semantic roles.
_Avoid_: entry point, dummy node, model input/output

**Auxiliary term** (aux):
An additional output of a **Forward graph** beyond its predictions, such as a MoE
load-balance term, which the trainer folds into the final loss.
_Avoid_: aux loss, side output

**Forward graph**:
The phase (a) part of a **Blueprint**: a pure, acyclic dataflow from **Boundary
nodes** to predictions and **Auxiliary terms**, with no training logic.
_Avoid_: model graph, inference graph

**Typed IR**:
The validated, operator-level canonical form of a **Blueprint**, with typed ports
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

**Runnable Spec**:
The compiler-owned, resolved, execution-ready description of a model: resolved
config, normalized **Graph Plan**, effective mixer plan, summary, capabilities
and blockers, and fingerprint. Dashboard, training, and export consume it rather
than re-resolving the model themselves.
_Avoid_: model spec, compiled spec, runnable config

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
