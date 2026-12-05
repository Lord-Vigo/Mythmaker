# Publish architecture and decisions, keep plans private

The code repository is public, but Mythmaker's plans, reviews, research notes,
and roadmaps are internal development material. Components, architecture, the
glossary, and settled decisions are published in this repo; speculative and
in-progress planning stays in the private dev-docs repo.

## Considered Options

- **Publish everything**: simplest, but exposes unfinished thinking and internal
  review notes.
- **Publish nothing beyond the README**: keeps planning private, but leaves the
  code's shape and settled trade-offs undocumented for readers and agents.

## Consequences

- New tracked docs must be public-safe: describe what exists and why, not what is
  planned or being debated.
- Decisions that reference private material stay at the level of the decision,
  not its internal supporting notes.
