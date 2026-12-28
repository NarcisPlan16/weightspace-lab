---
title: "Measure your network"
---

WeightSpace Lab can run a network opened from a file of weights and measure it: the original, each patch and each version. It needs two things. The network has to be computable, from its [card](/weightspace-lab/docs/open-your-network/) or from a [`network.py`](/weightspace-lab/docs/open-your-network/#networkpy). And it needs an **evaluation**, which says what the network should give. An evaluation run by a [server](#a-server-the-endpoint) is the exception: the server computes the network itself.

## Choose an evaluation

In the evaluation panel, press **Choose an evaluation** (or **Evaluations** if the model already has one). The dialog lists your evaluations, each with **Use for this model**, **Edit**, **Duplicate**, **Download** and **Delete**. An evaluation is a folder of `data/evaluations` with an `evaluation.toml`, and it can be used by several models.

**New evaluation** has three ways to make one:

- **Files**: a data file, your `evaluation.py` or a `.zip`. They are copied into the app's folder.
- **Data by path**: the full path of a data file that stays where it is.
- **Server**: the address of a server that measures.

### The built-in evaluations

With a data file and no code, choose a **Task**:

| Task | What the network gives | Metrics |
|---|---|---|
| Classification | One value per example (class 1 if its probability reaches 0.5, or the **Threshold**) or one score per class. `y` is the class, a whole number from 0, or a text in a `.csv` or `.npz`. | Accuracy, hits of each class (with at most 10), loss (cross-entropy) and broken examples. |
| Regression | Numbers with the shape of `y`. | Mean squared error, mean absolute error and R². |
| Reconstruction | Numbers with the shape of `x`, or of `y` if there is one. | Reconstruction error, squared and absolute. |

For fault detection, choose **Reconstruction**, write a **Threshold** and tick **The targets say which examples are faulty**. Then `y` is a label (0 is normal), the target of the network is `x`, an example whose mean squared error is above the threshold raises an alarm, and you also get detected faults (FDR), false alarms (FAR) and broken examples.

### The data file

A `.npz`, `.csv` or `.pt` file with these arrays, one row per example:

| Array | What it holds |
|---|---|
| `x` | The inputs. Required. |
| `y` | The targets or classes. |
| `group` | A name or number: examples of the same group belong together, such as the samples of one run. |
| `split` | `val` or `test` for each example. |

Instead of `split` you can use suffixes: `x_val`, `y_val`, `group_val`, `x_test`, `y_test`. A `.csv` needs a header; `split` and `group` are optional columns, you name the **Target columns** and every other column is an input. A `.pt` holds a dictionary of tensors. Arrays of Python objects are not accepted.

This script writes `weights.pt` and `data.npz` for the small CNN of [Open your network](/weightspace-lab/docs/open-your-network/#networkpy). Run it in the folder of `network.py`. The weights are random and so are the classes, so the figures mean nothing; it only lets you try the steps.

```python title="make.py"
import numpy as np
import torch

from network import build

torch.manual_seed(0)
torch.save(build().state_dict(), "weights.pt")

rng = np.random.default_rng(0)
x = rng.normal(size=(300, 1, 8, 8)).astype("float32")
y = rng.integers(0, 3, 300)
split = np.array(["val"] * 200 + ["test"] * 100)
np.savez("data.npz", x=x, y=y, split=split)
```

## evaluation.py

When the three tasks are not enough, write an `evaluation.py`. It goes in the folder of the evaluation, and you add it under **Files** together with the data.

```python title="evaluation.py"
METRICS = [Metric("accuracy", "Accuracy", unit="%", better="max", min=0, max=100)]


def evaluate(net, data, ctx):
    predicted = net(data.x).argmax(1)
    ok = predicted == data.y
    examples = [{"id": i, "ok": o, "output": p} for i, o, p in zip(data.ids, ok.tolist(), predicted.tolist())]
    return Result({"accuracy": ok.float().mean().item() * 100}, examples=examples)


def loss(output, data):
    return torch.nn.functional.cross_entropy(output, data.y, reduction="sum")
```

| Name | What it is |
|---|---|
| `METRICS` | Required. A list of `Metric(id, label, unit, better, min, max, integer)`. `better` is `max` or `min`. `label` and `unit` are a text or `{"en": ..., "ca": ...}`. |
| `evaluate(net, data, ctx)` | Required. `net(x)` gives the output without gradient. Returns a `Result(metrics, examples, views)` or a dictionary of metrics. |
| `loss(output, data)` | Optional. Summed over the examples. With it, the LLM can ask which neurons weigh most on the error. |
| `load(ctx)` | Optional. Returns the dictionary of arrays, instead of a data file. |

- `data` has only the examples asked for: `data.x`, `data.y`, `data.group`, `data.ids` (the position of each one in its split) and `data["name"]` for other arrays of the file with one row per example.
- `ctx` has `ctx.folder`, `ctx.options` (the `[options]` table of `evaluation.toml`), `ctx.split`, `ctx.part` and `ctx.progress(0..1)`.
- `Metric`, `Result`, `torch` and `np` are already there. `from weightspace_eval import Metric, Result` also works.
- If the code writes files to reuse them later, it should do so in a `cache` folder inside its own. Any other file of the folder counts as part of the evaluation: when it changes, the earlier results are kept apart.
- If every example has `ok`, the app adds the **broken examples** metric itself.

It runs in a process of its own with a time limit, 600 s by default (**Time limit of one measurement**). Read [Security](#security).

### What the LLM is told of the examples

When you [iterate with an LLM](/weightspace-lab/docs/iterate-with-llm/), the app describes some examples one by one. If a list is not what helps, add `describe(data, result, ctx)` to the `evaluation.py`, and return a text. Add this to the one above:

```python title="evaluation.py"
def describe(data, result, ctx):
    mixed = {}
    for true, x in zip(data.y.tolist(), result["examples"]):
        if not x["ok"]:
            mixed[true, x["output"]] = mixed.get((true, x["output"]), 0) + 1
    lines = [f"- class {a} taken for class {b}: {n} examples" for (a, b), n in sorted(mixed.items(), key=lambda p: -p[1])]
    return "\n".join(["Mistakes in the exploration half:", *lines])
```

With the data of `make.py`, the request says:

```text
Validation with the starting weights: accuracy 32.5.
65 correct out of 200 examples.
Mistakes in the exploration half:
- class 1 taken for class 2: 29 examples
- class 0 taken for class 2: 22 examples
- class 2 taken for class 1: 7 examples
- class 0 taken for class 1: 5 examples
- class 2 taken for class 0: 3 examples
- class 1 taken for class 0: 3 examples
```

- `data` and `result` are of the starting weights on the examples that may be told: the exploration half, or all validation if there are no halves. `result` has `metrics` and, if `evaluate` gives them, `examples`. `ctx` is like in `evaluate`.
- The text takes the place of the list of examples and of the figures by group. The figures of the metrics stay, and after a patch the LLM still gets the examples fixed and broken, with their line. A protocol in Python still gets `ctx.examples`.
- At most 20,000 characters; the rest is cut.
- If it fails or does not return a text, you are told why, and the LLM gets the standard examples.

:::caution
**What `describe` returns is sent to the LLM**, which may be an external service. The app does not filter it. Do not put in it anything that may not leave your computer, and do not read test data or other files from it.
:::

## A server: the endpoint

If the measurement has to happen somewhere else, such as on a machine with a GPU or one that holds the data, write a server. Create the evaluation with **Server**, giving its **Address** and, if it asks for a key, the **Name of the key**: the key itself goes in the `.secrets` file or in an environment variable with that name.

The app speaks this protocol, with `Authorization: Bearer <key>` if there is a key. It does not follow redirects.

| Request | What it is |
|---|---|
| `GET {url}/info` | `{"format": 1, "name", "version", "metrics": [...], "splits": ["val"] or ["val", "test"], "parts": true or false, "models": [SHA-256 of weight files it already has]}`, and optionally `"sizes": {"val": 200}`. |
| `POST {url}/jobs` | `{"format": 1, "kind": "evaluate", "model": {"name", "sha256"}, "split", "part": null, "explore" or "confirm", "weights": "full" or "changed"}`. Answers `{"id"}`. |
| `PUT {url}/jobs/{id}/weights` | The body is safetensors: every tensor, or only the changed ones if `/info` listed the model's SHA-256. |
| `GET {url}/jobs/{id}` | `{"status": "queued", "running", "done" or "failed", "progress": 0.4, "result", "error"}`. |
| `DELETE {url}/jobs/{id}` | Cancels the job. |

`metrics` are the definitions of the metrics, with the fields of `Metric`. `result` is the [result format](#the-result-format).

[`backend/scripts/evaluation_server.py`](https://github.com/NarcisPlan16/weightspace-lab/blob/main/backend/scripts/evaluation_server.py) is a complete server to copy. It measures how well a network of linear layers reconstructs a `.npz`; it needs torch, numpy and safetensors, and it has no halves. To try it, make a small autoencoder and its data:

```python title="make.py"
import numpy as np
import torch

torch.manual_seed(0)
torch.save({"enc.weight": torch.randn(3, 8) * 0.3, "enc.bias": torch.zeros(3),
            "dec.weight": torch.randn(8, 3) * 0.3, "dec.bias": torch.zeros(8)}, "original.pt")

rng = np.random.default_rng(0)
x = rng.normal(size=(300, 8)).astype("float32")
split = np.array(["val"] * 200 + ["test"] * 100)
np.savez("data.npz", x=x, split=split)
```

```bash
python make.py
python evaluation_server.py --data data.npz --activations tanh,identity --model original.pt
```

Then open `original.pt` in the app, create an evaluation with the address `http://localhost:9000` and use it for the model. To ask for a key, set `EVALUATION_SERVER_KEY` before starting the server. It listens only on this computer unless you pass `--host`.

## The result format

What `evaluate` returns, what a server answers and what you [import from a file](#results-measured-outside) have the same shape:

```json
{"format": 1, "metrics": {"accuracy": 91.5}, "examples": [{"id": 0, "ok": true, "output": 1}]}
```

| Field | What it holds |
|---|---|
| `format` | `1`. Optional. |
| `metrics` | Required. From 1 to 50 finite numbers, by id (a letter or `_`, then letters, digits, `_`, `.` or `-`, 40 characters at most). If the metrics are declared, exactly those. `broken` cannot be given. |
| `examples` | Optional, at most 20,000. `id` (required), `ok`, `output`, `error` and `group`. |
| `views` | Optional, at most 10. Charts and tables, each with a `kind`. |

| `kind` | Fields (all also take `title`) |
|---|---|
| `table` | `columns`, `rows`. |
| `lines` | `series` of `{name, y}`; optionally `x`, `threshold`, `x_label`, `y_label`. |
| `distribution` | `edges`, `series` of `{name, counts}`; optionally `threshold`, `x_label`, `y_label`. |
| `confusion` | `labels`, `counts`. |
| `boundary` | `grid`; optionally `bounds` and `points` `{x, y}`, both or neither. |

A view of another kind is not drawn.

## Measuring

The **Original** is not measured when you open a model, because it can take long: press **Measure**. A patch is measured with **Evaluate**, on validation only. Saving a version keeps that result and then measures the test. **Measure again** repeats the measurement, and **Cancel** stops it.

A change of evaluation or of network does not rewrite old results. They are kept apart under **Measured with**, and results measured in different ways are never compared.

## A known figure

If you know a result of the original weights from elsewhere, write it in the **Card**, under **A figure you know**: the metric, the value and whether it was on validation or test. In `model.toml`:

```toml
[known]
metric = "accuracy"
value = 91.5
split = "val"
tolerance = 0.01   # relative, 0.01 by default
```

The panel says whether the original weights give the same here. If they do not, something assumed may be wrong, such as an activation or how the data is prepared. A match does not prove that everything is right.

## Results measured outside

**Add results measured outside** takes a JSON file with what your own script measured:

```json
{"name": "My script", "results": {"val": {"metrics": {"accuracy": 91.5}}, "test": {"metrics": {"accuracy": 90.2}}}}
```

A single result, with `metrics`, is also accepted: you then say if it was validation or test. You see them under **Measured with**, they are never compared with the app's figures, and you can delete them.

## Halves, groups and warnings

The LLM can learn from the data it is told about, so the app keeps two things apart:

- **Test.** Without a test there is nothing that the iteration has not seen, so you get a warning: an improvement measured on validation may not be real.
- **Two halves.** With a test and at least two validation examples (or groups), validation is split once, always the same way. In queries and trials the LLM sees one half and the other decides.
- **Groups.** A group is never in both halves. Without `group`, examples are taken as independent; if they are not, such as samples of one run, the figures look better than they are. A group that is both in validation and in test also gives a warning.

## Output change without data

A network that runs but has no evaluation can still say how much a patch moves its output: press **See how much the output changes**. The app gives the original and the patched weights the same 256 generated inputs (random numbers, not your data) and shows the relative change and the mean and largest difference. It does not say whether the change is better or worse.

## Errors that are not obvious

| What you read | What it means |
|---|---|
| *The network cannot be computed with an input of shape …* | The data does not have the shape the network takes, or `shape` in the card is wrong. |
| *… does not match the file of weights* | The names or shapes of the module in `network.py` differ from the file's. A common prefix such as `module.` is tolerated. |
| *… was not declared* or *… is missing, although it was declared* | The result does not have exactly the metrics of `METRICS` or of `/info`. |
| *… did not finish within … s* | Raise **Time limit of one measurement** in the evaluation. |
| *… answered with a redirect …* | Write the final address in the evaluation. |
| *… is the key of an LLM provider* | Use another name for the server's key. |
| *The Python interpreter … cannot import …* | Install torch and numpy in the interpreter of the card. |

## Security

- **The code of a `network.py` or an `evaluation.py` is not isolated.** It runs with your user and can do whatever you can: read and delete files, use the network. A separate process keeps a crash or an endless loop away from the app, and nothing else.
- Importing a model or an evaluation with code shows it to you, and it is saved only if you press **Save and allow the code**. What you copy into `data/` by hand is not asked about. Run only code you trust.
- The **keys of LLM providers are never sent to a server** of measurement.
- A server receives **the weights**, the name of the model and its SHA-256. For a server that is not on this computer, you have to press **Allow sending the weights**, once for each model and address. Nothing is sent before. An address of this computer (`localhost`, `127.0.0.1`) needs no permission.

## What it does not do

It does not train, it does not use a GPU for you, and it does not know whether your data is representative or your metric is the right one.
