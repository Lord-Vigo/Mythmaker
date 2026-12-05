# Typed IR with deterministic lowering

Blueprints compile through a typed intermediate representation (`Typed IR`)
before becoming model layers. The IR validates ports, node types, and edges;
lowering is deterministic and versioned (`COMPILER_VERSION`), and its result is
part of the compiled fingerprint.

## Considered Options

- **Ad-hoc knob dictionary**: simpler to start, but two front ends (form and
  graph editor) would each reimplement validation and drift apart.
- **Build the model directly from the graph**: fewer steps, but no stable
  boundary between validation and execution, and nothing clean to fingerprint or
  capability-check.

## Consequences

- Adding a blueprint op means adding a `NodeSpec` and defining how it lowers.
- A compiler change invalidates cached compiles by design.
- The same validated form feeds training, export capability checks, and the
  dashboard summary.
