# Canvas is the primary Blueprint authoring surface

The Blueprint is a visual scripting language for models, so the node/edge canvas
is now the primary authoring surface and the single canonical Blueprint document
is authoritative — not its JSON text. Every supported node must be configurable
on the canvas via per-node inspectors, with no JSON required; JSON becomes an
advanced view of that same document. This supersedes ADR-0003. The change is a
target rolled out incrementally, preserving working Quick Tuning, training,
export, and existing blueprint-v1 documents.

## Considered Options

- **JSON authoritative (ADR-0003)**: JSON as the source of truth, the canvas a
  convenience view. Dropped because it forces non-coders into JSON for full
  operator configuration and contradicts the visual-scripting goal.
- **Separate canvas and JSON documents with conversion**: rejected; two
  representations make round-tripping fragile — the very failure mode ADR-0003
  was avoiding.

## Consequences

- Canvas edits and the advanced text view mutate one canonical document; neither
  is a derived second copy.
- The former 512-node / 2048-edge canvas limit becomes a rendering concern owned
  by the editor work, not a statement of authoring authority; it may be raised or
  removed.
- Per-node inspector forms and backward-compatible migration of existing
  blueprint-v1 documents are required before the canvas can claim primacy.
- ADR-0002 (deterministic lowering) and ADR-0005 (compiler owns the Runnable
  Spec) are unaffected.
