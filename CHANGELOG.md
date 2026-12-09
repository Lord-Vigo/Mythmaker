# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.2] - 2026-12-08

### Added

- HF safetensors export now supports qwen2moe-compatible MoE checkpoints,
  loading as `Qwen2MoeForCausalLM`. The GGUF and HF exporters share one
  qwen2moe compatibility contract.
- Tests covering the shared launch plan, run status/control protocol, and
  dataset artifact contract.

### Changed

- Refactored run startup into a shared launch plan (`scripts/run_launch.py`)
  and a shared status/control protocol (`scripts/run_protocol.py`); the
  dashboard and `train.py` now validate, launch, and monitor runs through the
  same code instead of duplicating command-building and lifecycle logic.
- Extracted the dataset artifact contract (build/meta/tokenizer state, artifact
  checks, and compatibility) into `scripts/dataset_artifacts.py`, shared by
  preprocessing, the dashboard, training, and export.
- Consolidated the qwen2moe compatibility rules used by the GGUF and HF
  exporters into one shared contract.

### Fixed

- Dashboard/train launches no longer fail at argument parsing: boolean
  architecture overrides are emitted as `--flag 0|1`, int8 Adam states use
  `--int8-states`, `--rope-scale` stays resume-only, and `--save` reaches
  `train.py` so final checkpoints are written. Fixes #36.
- Interrupted preprocessing builds stay visible in the dataset list before
  `train.bin` exists, so they can be resumed. Fixes #37.
- Training on a named dataset now passes `--data-dir <path>` (previously the
  launcher emitted the invalid `--dataset` flag), and the dashboard follows a
  newly launched run even if it exits immediately, so `watching` matches
  `active run`. Fixes #38.

## [0.1.1] - 2026-12-05

### Fixed

- CI tests no longer depend on generated datasets or gitignored user presets:
  restricted-Qwen parity falls back to a synthetic tokenizer fixture, and the
  summary smoke test uses the built-in `spec8` preset.
- `train.py --summary-only` no longer requires a `train.bin` dataset.

## [0.1.0] - 2026-12-04

First tagged snapshot of the workbench.

### Added

- Local-first browser dashboard for preprocessing, training, monitoring, and
  checkpoints, with a stdlib HTTP server and vendored Chart.js.
- Blueprint compiler: typed IR, deterministic lowering to a per-layer graph plan,
  capability checks, and a visual graph editor (JSON authoritative).
- Preset system with repo templates, built-in presets, and gitignored user
  presets.
- Preprocessing pipeline with resumable builds, crash recovery, and multiple
  tokenizers (gpt2, qwen2, qwen2-restricted, custom BPE).
- PyTorch training engine with gradient checkpointing, chunked cross-entropy,
  bf16/int8 optimizer states, YaRN context extension, and optional CUDA.
- GGUF and HF safetensors exporters behind a capability-gated target registry.
- Test suite: standalone Python test scripts plus a dashboard chart harness,
  now driven by `pytest`.

### Changed

- Adopted a tracked documentation set (architecture, glossary, ADRs) and a
  documented development workflow.
- Added CI (lint + tests), ruff, pre-commit, and a MIT license.
