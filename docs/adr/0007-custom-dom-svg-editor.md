# Blueprint editor extends the custom DOM/SVG implementation

The **Blueprint editor** is built by extending the existing custom DOM/SVG editor
incrementally, not by adopting a bundled node-editor library. It stays in place
in the single inline dashboard page served by the Python stdlib HTTP server: no
npm/build step, no runtime CDN, and third-party JavaScript only as vendored,
license-clean files under `scripts/vendor/` (as Chart.js already is). The editor
targets smooth interaction at roughly 300 nodes / 600 edges on both the
component-level canvas and a drilled-in **Advanced View**; above the UI cap,
editing falls back to the JSON view as a non-error escape hatch. Rendering keeps
the full-redraw model with `requestAnimationFrame` coalescing, viewport culling,
and cached port-handle geometry, moving to incremental patching only if
profiling shows it is needed. The 512-node / 2048-edge limits remain tunable
rendering constants (ADR-0006), not authority limits.

A flip trigger is codified but not acted on: if the ~300/600 target cannot stay
interactive after those optimizations, adopt vendored LiteGraph.js (MIT) behind a
view-only adapter that reads and writes the canonical **Blueprint** document.
Nothing else is pre-vendored.

## Considered Options

- **A bundled node-editor library (LiteGraph / Rete / React Flow / Blockly)**:
  rejected as the default. At the target scale it buys little over the existing
  editor, while adding a view-only adapter plus accessibility and performance
  ownership, and a new breakage surface. Some options need a build/React stack
  that contradicts the no-build stdlib dashboard, and a library with its own
  document model risks schema/migration drift from the canonical Blueprint.
- **Incremental/virtualized rendering from the start**: deferred. Full redraw is
  simpler and lower-breakage; patching is a profiling-triggered follow-up, not an
  up-front commitment.
- **Adopt a library now, with a separate document model**: rejected, for the same
  drift reason that motivated the single canonical document (ADR-0006).

## Consequences

- UE5-style affordances — pan/zoom, drag-to-wire port handles, minimap, marquee
  multi-select, snap, undo/redo, copy/paste — are added on the existing
  nodes/edges model; the concrete interaction spec lives with the editor UX work,
  not this decision.
- The UI cap stays a rendering concern; graphs beyond it remain editable as JSON,
  and raising the cap is profiling-driven rather than promised.
- Adopting any node-editor library later is gated by the flip trigger and must
  present as a view-only adapter over the canonical document.
- No build step or CDN dependency is introduced; vendored files remain the only
  third-party runtime code.
- ADR-0002 (deterministic lowering), ADR-0005 (compiler owns the Runnable Spec),
  and ADR-0006 (canvas-primary authoring) are unaffected.
