# Graph JSON is authoritative over the visual editor

The Blueprint editor keeps JSON as the source of truth; the node/edge canvas is
a convenience view over it. The canvas renders up to 512 nodes / 2048 edges;
above that, or for anything the canvas cannot express, the JSON editor remains
authoritative.

## Considered Options

- **Canvas as source of truth**: friendlier for small graphs, but caps the
  model size, complicates the data model, and makes round-tripping fragile.

## Consequences

- Canvas edits write back to JSON; JSON edits re-render the canvas.
- UI limits are not model limits: the compiler accepts larger graphs than the
  canvas draws.
