# Compiler owns the runnable model spec

Graph Plan and model-config resolution were duplicated across blueprint compile,
the dashboard, training, and export: each rebuilt config from preset plus
overrides plus plan and re-validated the plan on its own path. The compiler now
emits a single **Runnable Spec** (resolved config, normalized Graph Plan,
effective mixer plan, summary, capabilities/blockers, fingerprint), and the
dashboard, training, and export consume it instead of calling graph-plan
primitives or rebuilding config. This preserves ADR-0002 (deterministic
lowering); the authoring surface (ADR-0006) does not change this spec contract.

## Considered Options

- **Adapters each resolve the model**: simpler locally, but validation and
  resolution drift across entry points, and every adapter repeats graph-plan
  parsing.
- **A bare dict contract**: fewer types, but no stable field ownership and no
  precise way to test cross-entry-point agreement.

## Consequences

- One validation/application path for Graph Plans; callers stop touching the
  primitives directly.
- The spec fingerprint is computed from the resolved model and plan, so the same
  model derived from a blueprint, run settings, or a checkpoint agrees.
- Adding a runnable input means extending the spec builder, not each adapter.
