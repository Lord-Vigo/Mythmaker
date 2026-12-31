# Development

How changes are made in this repo. Architecture lives in
[architecture.md](architecture.md); vocabulary lives in
[GLOSSARY.md](../GLOSSARY.md); hard decisions live in [adr/](adr/).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pre-commit install
```

`requirements-dev.txt` adds the test, lint, and hook tooling on top of the
runtime pins in `requirements.txt`.

## Everyday commands

```bash
pytest                      # all Python tests + the JS chart harness
ruff check .                # lint
ruff format tests           # format new code under tests/
node scripts/test_dashboard_charts.js runs/<run>/metrics.jsonl   # JS harness directly
```

`pytest` is the single entry point. `tests/test_scripts.py` runs each standalone
`scripts/test_*.py` in a subprocess and drives the dashboard chart harness from
`scripts/dashboard.py` plus a committed metrics fixture.

## Workflow

- `main` is always green: CI must pass before a change lands.
- Work on short-lived branches: `feat/<slug>`, `fix/<slug>`, `docs/<slug>`.
- Open a PR for multi-file changes so CI and the diff get a second look. Trivial
  single-file or docs tweaks may go straight to `main`.
- Squash-merge, so `main` stays linear.
- Commit subjects are imperative and one line ("Add preset templates", not
  "added stuff"). Use the body for *why* and reference issues (`Refs #12`).

## Definition of done

A change is done when:

1. `pytest` passes.
2. `ruff check .` passes.
3. New behavior has a test: add a `scripts/test_*.py`, a `tests/` test, or both.
4. Docs moved with the code: update `docs/architecture.md` when structure
   changes, `GLOSSARY.md` when a term is resolved or renamed, and add an ADR for
   a hard-to-reverse decision.
5. No generated artifacts, secrets, or user presets are committed.

## Testing notes

- Integration and behavior tests are pytest modules under `tests/`.
  Standalone `assert` scripts under `scripts/` are also wrapped by
  `tests/test_scripts.py`; follow the existing style in either location.
- The dashboard is mostly inline JS. `scripts/test_dashboard_charts.js` stubs the
  DOM and Chart.js and asserts real page behavior. If you add an element the page
  touches, add its ID to the harness's `idsWithEl` set or the harness will fail.
- Preprocessing and training tests may spawn processes; keep them bounded.

## Documentation rules

- **Public vs private**: this repo is public. Publish what the code is and why
  (architecture, glossary, ADRs). Keep plans, reviews, research, and roadmaps in
  the private dev docs. See [ADR-0004](adr/0004-public-architecture-private-plans.md).
- **Glossary**: define project-specific terms only, tight and opinionated, with
  `_Avoid_` synonyms. General programming terms do not belong.
- **ADRs**: add one only when a decision is hard to reverse, surprising without
  context, and the result of a real trade-off. When a decision changes, write a
  new ADR and delete the old one; Git keeps the history.

## Versioning and releases

- Semantic versioning from `0.1.0`; bump for releases and tag them
  (`git tag -a v0.1.0 -m "..."`).
- Keep `CHANGELOG.md` in Keep-a-Changelog form; add entries under `Unreleased`.
- `VERSION` at the repo root is the human-facing version; schema versions in the
  code are separate and only change when that schema changes.

## CI

GitHub Actions (`.github/workflows/ci.yml`) runs on pushes to `main` and on PRs:
install `requirements-dev.txt`, `ruff check .`, `ruff format --check tests`, then
`pytest`. It is CPU-only; validate CUDA with the manual smoke checklist in the
README.
