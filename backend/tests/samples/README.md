# Saved data samples

Data folders written by released versions of WeightSpace Lab. `../test_saved_data.py` checks that the current application still opens them.

**Never regenerate them with newer code, and never edit them.** They stand for what users already have on disk. If the test fails,
fix the application. A later release that saves something new gets a folder of its own next to these.

## v0.3.0

Made with the code of the tag `v0.3.0`, through its HTTP API (`TestClient` with a mock LLM transport), with no real provider or key:

- `models/mlp-2d.pt`: the example, trained by `POST /api/models/example`.
- `models/compacta.pt`: a proposed architecture (8 and 4 neurons, one activation written as a formula), trained with 2 seeds and
  60 steps and saved as a model, with its `origin` and the proposal in it.
- `versions/mlp-2d`: `v1` has operations by blocks, a discarded weight and a weight by hand; `v2`, a child of `v1`, a whole matrix.
- `versions/compacta/v1.json`: one operation on top of the new model.
- `proposals`: two of weights (statements and a matrix), one of architecture and one invalid.
- `protocols`: a copy of the default one, and an uploaded one that reads matrices.

`expected.json` holds what 0.3.0 itself answered when reading them: figures and weights of every version, the origin, the log and
the protocols.
