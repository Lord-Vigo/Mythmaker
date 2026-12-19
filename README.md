# Mythmaker

<img width="1903" height="883" alt="Screenshot_20261129_230934" src="https://github.com/user-attachments/assets/a37da062-9216-4f04-bbfd-e02edabb7455" />
<img width="1902" height="836" alt="Screenshot_20261129_231123" src="https://github.com/user-attachments/assets/00c5bbea-fba3-4c45-9903-ed5e2fd7eafc" />
<img width="1911" height="890" alt="Screenshot_20261129_232546" src="https://github.com/user-attachments/assets/b62838d1-720c-48de-9336-cb0618b73aa3" />

Mythmaker is a local-first workbench for training GPT-style language models from scratch. It combines a browser dashboard, a preprocessing pipeline, a PyTorch training engine, live telemetry, checkpoint/resume tooling, and GGUF/Hugging Face exporters. It is designed for experimentation with sparse Mixture-of-Experts (MoE) and dense transformer architectures on CPU-first machines, with optional CUDA acceleration when available.

**Status:** the dashboard, preprocessing, training, monitoring, checkpointing, and command-line exporters are usable. **Blueprints are Work in Progress and are not fully implemented yet.** Several research features are experimental and are marked as such below.

Datasets, checkpoints, exported models, and run logs are generated locally and ignored by Git. A fresh checkout contains code only.

## Documentation

- [Architecture](docs/architecture.md) — how the pieces fit together.
- [Glossary](GLOSSARY.md) — the project's vocabulary.
- [Development](docs/development.md) — setup, workflow, and releases.
- [Architecture decisions](docs/adr/) — settled trade-offs.

## Requirements

- Linux or another POSIX environment. The launcher and training scripts are not designed for Windows.
- Python 3.10 or newer. The tested environment used Python 3.14.4.
- `bash`, `curl`, `pkill`, `setsid`, and `nohup` for the launcher.
- CPU-only PyTorch is pinned in `requirements.txt`. An optional CUDA-enabled PyTorch build can be installed separately for GPU training.
- Around 15 GiB of RAM for larger presets, or comparable free VRAM when using CUDA. The dashboard estimates memory use and blocks runs that do not fit the selected device.
- Internet access to Hugging Face, or a warm Hugging Face cache, for first-time tokenizer downloads.
- Node.js 20+ for the JavaScript dashboard test harness and the dashboard completeness test.
- Chart.js and the zoom plugin are vendored in `scripts/vendor/`; no CDN is required.

## Installation

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Verify the environment:

```bash
.venv/bin/python scripts/verify_env.py
```

The virtual environment must be named `.venv` at the repository root because `Mythmaker.sh` runs `.venv/bin/python` directly.

## Execution devices

Training defaults to `--device auto`: it uses CUDA when a usable CUDA device is present and otherwise CPU. The Training tab exposes the same choice and shows the resolved device. CPU-only installations remain fully supported; `cuda` is disabled in the dashboard when no usable GPU is available.

Optional CUDA install (replace `cu128` with the wheel index matching your driver):

```bash
python -m pip uninstall -y torch
python -m pip install --force-reinstall --index-url https://download.pytorch.org/whl/cu128 torch==2.15.0
.venv/bin/python scripts/verify_env.py
```

Checkpoints and int8/bf16 optimizer moments load across CPU and CUDA: tensors are read on CPU first and moved to the parameter device after resume. The dashboard's memory guard checks free VRAM for CUDA runs and host RAM for CPU runs. `requirements.txt` remains CPU-only; re-running it will replace the CUDA wheel, so install the CUDA build last or use a separate environment.

## Quick start

Start the dashboard:

```bash
./Mythmaker.sh
```

Open <http://localhost:8000> in a browser. The launcher also accepts:

```bash
./Mythmaker.sh start
./Mythmaker.sh status
./Mythmaker.sh stop
./Mythmaker.sh restart
```

Set `PORT` to change the port:

```bash
PORT=8001 ./Mythmaker.sh
```

You can also run the dashboard directly:

```bash
.venv/bin/python scripts/dashboard.py --port 8000
.venv/bin/python scripts/dashboard.py --latest
.venv/bin/python scripts/dashboard.py --run my-run
```

The launcher binds to `127.0.0.1` only. Running `scripts/dashboard.py --host 0.0.0.0` exposes the dashboard on your network, and the server has no authentication.

Stopping the dashboard does not stop detached training runs. Use the dashboard's **Stop** control before quitting the server if you want a run to finish cleanly and save a checkpoint.

## Typical workflow

1. **Prepare a dataset** in **Pre-Process**, or with `scripts/preprocess.py`.
2. **Choose a model** in **Create** using a built-in or saved preset.
3. **Start training** in the **Training** tab and watch live metrics.
4. **Inspect diagnostics** for routing, gradients, attention, and loss landscape data.
5. **Resume or export** from saved checkpoints using the CLI exporters.

## Features

### Browser dashboard

The dashboard is organized into **Training**, **Create**, and **Pre-Process** tabs. It polls local run state every two seconds, shows live metrics, starts and controls detached training processes, scans available datasets and checkpoints, and provides a browser-based file picker for preprocessing inputs.
A note on browser compatibility: This was built/tested using Brave and thus Firefox, Chrome, Safari or... Edge (shudder) may not work as expected.

### Pre-Process

Build tokenized `train.bin` / `val.bin` datasets from parquet, JSONL, JSON, CSV, TXT, and source-code inputs. Features include:

- path-mode file/folder selection or legacy `data/raw/<domain>` mode
- GPT-2, Qwen2, restricted-Qwen, and custom BPE tokenizers
- target-token budgets, validation fraction, group filters and budgets, deduplication, and seeds
- dry runs, resumable interrupted builds, and live progress/log output
- named outputs under `data/datasets/<name>/`, automatically offered to the Training tab

### Create

Quick Tuning starts from a preset and exposes architecture controls for MoE, dense, and mixer configurations. The page shows live parameter counts, active parameters, activation and memory estimates, position/RoPE details, and export blockers. Repo-owned starter templates for each supported model type live in `presets/templates/`. User presets can be saved, updated, and deleted from the UI; each is written to its own file under `presets/user/`, which is gitignored so local experiments never enter the repository.

### Training

The training engine supports:

- sparse top-k MoE FFNs with shared experts and optional load-balancing, z-loss, sticky, anchor, and prerouter losses
- dense GPT-2-style and Qwen2-style transformer variants
- attention, Mamba, alternating hybrid, and parallel mixer research configurations
- CPU/CUDA device selection (`auto`, `cpu`, `cuda`) with resolved-device status in the dashboard
- Adam states in fp32, bf16, or int8 blockwise form
- warmup plus cosine learning-rate schedules, checkpointed cross-entropy, gradient checkpointing, and optional CUDA/CPU AMP
- periodic checkpoints, save-on-finish, loss-spike rollback, deterministic seeds, and interrupted-run detection
- RoPE/YaRN-style context scaling for experimental longer-context runs

Training settings are remembered between dashboard visits. The dashboard's memory guard prevents launches it estimates will not fit available VRAM (CUDA) or RAM (CPU).

### Checkpoints and resume

Checkpoints are written to `models/checkpoints/` when enabled, on stop, or during periodic saves. Resume accepts a discovered checkpoint or an explicit path. A resumed run keeps the checkpoint's architecture; steps, LR, warmup, and batch size come from the current request. The step counter continues while the LR schedule restarts over the newly requested steps.

The dashboard validates dataset vocabulary and tokenizer compatibility before launch. Periodic checkpoints are required for spike rollback to have something to roll back to.

### Live charts and diagnostics

Live KPIs include train/validation cross-entropy, generalization gap, LR, auxiliary losses, router entropy, switch rate, load CV, throughput, active TFLOP/s, and peak RSS. Charts cover losses, LR, routing, gradients, memory, and throughput, with zoom/pan and historical run data.

The diagnostics viewer can replay or follow telemetry frames and visualize expert load, layer-by-expert heatmaps, an isometric routing field, gradient spread, attention samples, and a precomputed loss-landscape artifact. Diagnostics depend on compatible telemetry settings.

### Export readiness and exporters

The dashboard checks architecture compatibility and reports blockers, but it does not execute exports. Use the CLI exporters after training. Export support is narrower than training support, as shown below.

### Blueprints (Work in Progress)

**Blueprints are Work in Progress.** The Blueprint editor v2 (canvas + inspector + JSON view of the same document) is the default Create > Blueprint path. Uncheck “Blueprint editor v2” in the Blueprint tab to roll back to the legacy editor (stored locally in the browser as `blueprint_editor_v2=0`). The editor can create, edit, compile, validate, save, load, and launch typed node graphs. Full operator configuration remains available through Advanced JSON. Graph-defined models are checkpoint-only until export adapters support graph plans, and “Train this blueprint” starts a fresh run using the Training tab's runtime settings.

## Command-line tools

All commands below assume the virtual environment is active and the current directory is the repository root.

| Tool | Purpose | Example |
| --- | --- | --- |
| `scripts/preprocess.py` | Build tokenized datasets | `.venv/bin/python scripts/preprocess.py --dry-run` |
| `scripts/train.py` | Train models or print architecture summaries | `.venv/bin/python scripts/train.py --preset demo --steps 10 --save` |
| `scripts/export_gguf.py` | Export to GGUF targets | `.venv/bin/python scripts/export_gguf.py --ckpt models/checkpoints/my-run.pt --check-only` |
| `scripts/export_hf.py` | Export dense models or qwen2moe-compatible MoE to Transformers safetensors | `.venv/bin/python scripts/export_hf.py --ckpt models/checkpoints/my-run.pt --out models/hf/my-run` |
| `scripts/analyze_loss_landscape.py` | Build a loss-landscape artifact for an existing run | `.venv/bin/python scripts/analyze_loss_landscape.py --ckpt models/checkpoints/my-run.pt --run my-run` |
| `scripts/show_samples.py` | Verify tokenizer round-trips and dataset/loader alignment | `.venv/bin/python scripts/show_samples.py` |
| `scripts/verify_env.py` | Check Python, dependencies, CPU features, accelerators, and a matmul sanity test | `.venv/bin/python scripts/verify_env.py` |

Useful preprocessing examples:

```bash
.venv/bin/python scripts/preprocess.py --target-tokens 3e9 --out mydata
.venv/bin/python scripts/preprocess.py --group-mode path --input /path/to/file.parquet
.venv/bin/python scripts/preprocess.py --tokenizer custom-bpe --vocab-size 65536
```

A useful architecture-only check before allocating model memory:

```bash
.venv/bin/python scripts/train.py --preset demo --summary-only
```

## Export targets

| Target | Output | Notes |
| --- | --- | --- |
| `gguf_qwen2moe` | `models/gguf/*.gguf` | Standard qwen2moe GGUF for llama.cpp-family runtimes, InferSSD, LM Studio, and Ollama. Quantization supports `f32`, `f16`, and `q8_0`. |
| `gguf_qwen2_dense` | `models/gguf/*.gguf` | Dense Qwen2-compatible GGUF. |
| `gguf_gpt` | `models/gguf/*.gguf` | Dense GPT-2-compatible GGUF. |
| `gguf_gpt2moe` | `models/gguf/*.gguf` | Experimental; requires explicit `--target` and a custom runtime. Stock llama.cpp, LM Studio, and Ollama will not load it. |
| HF safetensors | `models/hf/<name>/` | Dense Qwen2/GPT-2 and qwen2moe-compatible MoE; writes `model.safetensors`, `config.json`, `generation_config.json`, and tokenizer files. MoE output loads as `Qwen2MoeForCausalLM`. |

Export examples:

```bash
.venv/bin/python scripts/export_gguf.py --ckpt models/checkpoints/my-run.pt
.venv/bin/python scripts/export_gguf.py --ckpt models/checkpoints/my-run.pt --target gguf_gpt --quant f16
.venv/bin/python scripts/export_hf.py --ckpt models/checkpoints/my-run.pt --check-only
.venv/bin/python scripts/export_hf.py --ckpt models/checkpoints/my-run.pt --out models/hf/my-run
```

## WIP and limitations

- **Blueprints are Work in Progress and not fully implemented.** Visual editing is partial and graph plans have no export adapter.
- Mamba, hybrid, and parallel mixers are research features and are checkpoint-only for export.
- Big/little expert pools and prerouter heads are experimental and checkpoint-only.
- GPT-2 MoE GGUF export is experimental and needs a custom runtime.
- Graph-defined models, scaled/temperature-adjusted RoPE/YaRN, and heterogeneous expert sizes are not exportable to the standard targets.
- HF safetensors export supports dense models and qwen2moe-compatible MoE. Other MoE variants (graph plans, research mixers, big/little expert pools, scaled RoPE/YaRN, GPT-2 MoE) remain checkpoint-only.
- SSD-native presets can be slow. Presets tuned around 15 GiB RAM may need batch size 1.
- CUDA is optional and not exercised by the CPU-only test suite; validate a real GPU install with the manual smoke checklist below before long runs.
- The dashboard has no export button and no authentication.
- User presets in `presets/user/` are local-only and do not appear in Git status; share them by copying the individual JSON files.

## Tests

Run everything through pytest:

```bash
.venv/bin/python -m pytest
```

Single-command Blueprint migration parity/compat harness (G0 baseline, #62):

```bash
.venv/bin/python -m pytest -q tests/test_blueprint_parity_harness.py
```

`tests/test_scripts.py` wraps the standalone checks in `scripts/test_*.py` and
drives the JavaScript chart harness from `scripts/dashboard.py` plus a committed
metrics fixture. To run a single script directly:

```bash
.venv/bin/python scripts/test_blueprint.py
```

The JavaScript chart harness can also be run by hand against a live server:

```bash
curl -s http://localhost:8000/ | sed -n '/<script>/,/<\/script>/p' | sed '1d;$d' > /tmp/dash.js
DASH_JS=/tmp/dash.js node scripts/test_dashboard_charts.js runs/my-run/metrics.jsonl
```

### Manual CUDA smoke test (GPU host only)

1. Run `scripts/verify_env.py` and confirm `auto device: cuda` plus the expected GPU name.
2. Start a short training run from the dashboard with **auto** selected; confirm `runs/<run>/status.json` records `"device": "cuda"`.
3. Save a checkpoint, resume it with `--device cpu`, then resume that same checkpoint with `--device cuda`; both should start without device/optimizer-state errors.
4. Confirm the dashboard shows free VRAM for CUDA and that forcing **cuda** on a CPU-only host fails with a clear message.

## Troubleshooting

- `./Mythmaker.sh status` checks whether the dashboard responds at `/hub`. If it says "not responding", check the port and `runs/dashboard.log`.
- Training output is in `runs/<run>/stdout.log`; preprocessing output is in `runs/preprocess/stdout.log` and `runs/preprocess/progress.json`.
- If training cannot find `train.bin` or `val.bin`, run preprocessing first.
- If a launch is blocked by the memory guard, reduce batch size or try a smaller preset such as `spec32`.
- If **cuda** is unavailable or disabled, run `scripts/verify_env.py`; install an optional CUDA PyTorch wheel as shown in **Execution devices**.
- If preprocessing fails with an import error about `pyarrow`, reinstall with `python -m pip install -r requirements.txt`.
- The dashboard reads stale `runs/hub.json` state on startup; use the UI controls to clear stale active runs if status looks wrong.
- The launcher depends on `curl`; without it, `start` and `status` cannot detect a running dashboard.
- `./Mythmaker.sh stop` only stops the dashboard process. Stop training from the dashboard before quitting the server.

## Project layout

```text
Mythmaker.sh                 launcher for the local dashboard
requirements.txt             pinned Python dependencies
requirements-dev.txt         test/lint/hook tooling
pytest.ini                   pytest configuration
GLOSSARY.md                  project vocabulary
VERSION                      release version
tests/                       pytest wrapper and fixtures
docs/                        architecture, development, and ADRs
models/moe_gpt.py            model definitions, routing, mixers, RoPE/YaRN
scripts/dashboard.py         browser UI and local HTTP server
scripts/device_support.py    CPU/CUDA detection, resolution, and VRAM probe
scripts/preprocess.py        dataset builder
scripts/train.py             training engine
scripts/export_gguf.py       GGUF export CLI
scripts/export_hf.py         Transformers safetensors export CLI
scripts/exporters/           export targets and writers
scripts/presets.py           built-in/template/user preset loading and validation
scripts/blueprint.py         Blueprint/graph compiler
scripts/vendor/              vendored Chart.js assets
presets/templates/           repo-owned starter preset templates
presets/user/                local user presets (gitignored)
data/                        generated datasets and raw inputs
models/                      generated checkpoints and exports
runs/                        generated logs, metrics, and run state
```

Generated directories are ignored by Git except for placeholder files.
