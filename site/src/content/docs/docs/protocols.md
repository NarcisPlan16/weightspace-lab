---
title: "LLM exchange protocols"
---

A protocol decides what the LLM receives and how its reply is read. WeightSpace Lab sends what the protocol builds, applies the limits and measures the proposal.

Protocols are for weight proposals, both round by round and automatic.

A protocol is a folder, `data/protocols/<name>/`, with a text file, `protocol.md`, and optionally a Python file, `protocol.py`. The one called **Default** comes with the app and cannot be changed.

## Make your own

1. In the **Proposal** tab, under provider, model and effort, open **View and manage** next to **Protocol**. Select **Default** and press **Duplicate**.
2. Edit the copy. Either open its folder in VS Code, or press **Download**, edit the file and bring it back with **Upload a protocol**.
3. Check it. **Exact request** shows what would be sent for the open version and your goal in a first round, without a patch or earlier rounds. In **Reading test**, paste a reply and press **Check the reading** to see what would change. Neither sends anything or adds changes to the patch.
4. Press **Use this one**, or choose it under **Protocol**, and ask for a proposal as usual.

The files are read again on each preview, so save and press **Reload**, or **Check again** after an error. A request that is already prepared keeps the protocol it was made with.

A protocol without code is downloaded as a `.md` file. One with code is downloaded as a `.zip` with both files. Before uploading one with code, the app shows the code and asks you to allow it. Each file must be UTF-8 text of at most 1 MB. If the name is already taken, you choose between replacing that protocol and saving a copy.

## A complete template

This `protocol.md` asks for whole matrices instead of statements:

```markdown title="protocol.md"
---
name: Whole matrices
description: Sends the weights with 4 figures and asks for whole matrices back.
reply: matrices
---
# System
You edit the weights of a neural network to reach the user's goal.
{{reply_format}}
Change as few matrices as you can. Write summary and reason in {{language}}.

# User
{{task}}

{{weights digits=4}}

{{examples}}

{{best}}

{{last}}

{{discarded}}

{{history rounds=5}}

{{error}}

{{goal}}
```

The heading, between the two `---` lines, holds the options. `# System` is the system prompt and `# User` is the first message. `# User` is required. `# System` is optional and goes first: written after `# User`, it is an error. No text can come before them.

Each section is cut into blocks at the blank lines. A block that ends up empty is not sent: with no earlier rounds, `{{history}}` leaves no gap. A block with other text is sent even if its field is empty, so write no titles of your own above a field that may be empty.

Fields are replaced once, by name. Nothing in a template is run.

## Fields

| Field | What it gives | Options |
|---|---|---|
| `{{task}}` | What the network does: inputs, outputs and how it is computed. | |
| `{{weights}}` | The current weights, as integers with one scale per matrix. With queries and trials, if they take more tokens than the threshold, a summary of the network instead. | `digits`, from 1 to 9 (default 3). `only`, parameter names separated by commas and no spaces, such as `only=capa2.weight,capa2.bias`. |
| `{{stats}}` | Figures for each parameter. | |
| `{{influential}}` | The most influential neurons on the misclassified points or, in a network opened from a file, on the wrong or worst exploration examples. | |
| `{{examples}}` | Figures on validation and some examples: for the 2D MLP, correct predictions, misclassified points and a sample of correct ones. See [what is sent](/weightspace-lab/docs/iterate-with-llm/#what-the-llm-is-sent). | |
| `{{best}}` | The evaluated patch to start from, and its effect. Empty in the first round. | |
| `{{last}}` | The last attempt, if it did not improve. | |
| `{{discarded}}` | The weights you discarded. | |
| `{{history}}` | One line for each earlier round. | `rounds`, how many at most (default 20). |
| `{{error}}` | Why the last reply was not valid. | |
| `{{criteria}}` | The criteria of the automatic iteration. Empty round by round. | |
| `{{goal}}` | The goal you wrote. In automatic mode, the criteria, the best result so far and your hint. | |
| `{{tools}}` | The queries and trials available, one per line. Empty without **Can query and try**. | |
| `{{language}}` | `English` or `Catalan`, the language of the interface. | |
| `{{max_statements}}` | The most statements a proposal can have, or `any number of`. It is `any number of` for protocols that are not read as statements by the app. | |
| `{{reply_format}}` | The instructions for the reply format: statements or matrices, with or without queries. | |

An unknown field or option is an error that names the line.

## Heading options

Each line is `option: value`. All are optional.

| Option | Values | Default |
|---|---|---|
| `name` | The name shown in the app. | The folder name. |
| `description` | One line shown in the app. | Empty. |
| `reply` | `statements` or `matrices`: how the app reads the reply. | `statements` |
| `tools` | `no`, `optional` or `always`. With `always`, **Can query and try** is required. With `no`, it is ignored. | `optional`; `no` if `protocol.py` has `reply` and this line is missing. |
| `schema` | `yes` or `no`. With `yes`, a template sends the JSON schema of the reply to the provider. `no` is for servers or formats that do not take one. | `yes` |
| `max_statements` | The most statements in a proposal, or `none`. | 256 |
| `max_list` | The most values in the list of one statement, or `none`. | 64 |
| `max_value` | The largest absolute value a statement can leave in a weight, or `none`. | 100 |

A tensor with more than two dimensions takes an index or a range in each one, as in `conv.weight[3, :, 0, 0] *= 0.5`.

The three limits apply to statements. A whole matrix only has to have the right shape and finite values. When the app reads statements, **Max changes per proposal** applies too, and the smaller number counts.

## Statement and matrix replies

With `reply: statements`, the reply is this JSON:

```json
{"summary": "…", "edits": [{"statement": "capa2.weight[6:8, :] *= 0.5", "reason": "…"}]}
```

With `reply: matrices`:

```json
{
  "summary": "…",
  "matrices": [
    {"param": "capa1.bias", "values": [[0.5, -1, 0, 0, 0, 0, 0, 2]], "reason": "…"}
  ]
}
```

Each entry replaces a whole parameter. With more than two dimensions, `values` is nested to the full shape. Otherwise, `values` has its rows, with final numbers (not integers with a scale) and the same shape as now. A bias is one row. A parameter can appear only once. A matrix equal to the current one is not counted as a change. The current one has more figures than the LLM was sent, so a matrix written back from rounded numbers counts as changed.

With **Can query and try**, the template asks for one JSON per step, with `action` (`look`, `try` or `propose`), `tool`, `args`, `summary` and `edits`, and also `matrices` for matrix protocols. `{{reply_format}}` explains it to the LLM. Trials are always written as statements.

## Python

Add `protocol.py` when a template is not enough. Define at the top level one or both of these functions:

- `request(ctx)` returns a `Request`: what is sent first.
- `reply(ctx, answer)` reads `answer.text` and returns a `Proposal`, or an `Ask` to go on with the conversation.

The function you do not define is done by `protocol.md`. `protocol.md` is still needed, with its heading and a `# User` section. If you write only `reply`, the template still sends its JSON schema: add `schema: no` if your format is different.

`Request`, `Proposal`, `Ask` and `Answer` are already there, with no import.

| Class | Fields |
|---|---|
| `Request` | `system` (text), `messages` (a text, or a list of `{"role", "content"}` with roles `user` and `assistant` that ends with `user`) and `schema` (a JSON schema, or `None`). |
| `Proposal` | `summary`, `statements` (texts, or `{"statement", "reason"}`), `weights` (parameter name to rows: lists, NumPy arrays or tensors) and `reasons` (parameter name to text). Matrices are applied first, then statements. |
| `Ask` | `text`: the next message to the LLM. |

### What `ctx` has

| Name | Contents |
|---|---|
| `ctx.weights` | Parameter name to NumPy array, with the starting weights. 16-bit floats arrive as 32-bit. |
| `ctx.goal` | The goal, as in `{{goal}}` but without the words before it. |
| `ctx.language` | `"English"` or `"Catalan"`. |
| `ctx.criteria` | The criteria of the automatic iteration, or `""`. |
| `ctx.error` | Why the last reply was not valid, or `""`. |
| `ctx.layers` | The layers: `id`, `name`, `type`, `inputs`, `outputs`, `activation` and more. |
| `ctx.task` | From the card: `name`, `task`, `description` and `inputs`. |
| `ctx.metric_info` | For each metric: `id`, `label`, `unit`, `better` (`max` or `min`), `min` and `max` (`None` if there is no limit). |
| `ctx.blocks` | The layers nested in blocks: each has `id`, `name`, `kind`, `params` and, where they apply, `children` or `layer`. `None` unless there are more than 30 layers. |
| `ctx.metrics` | The value of each metric with the starting weights, by id. For the 2D MLP, `accuracy`, `recall0`, `recall1`, `loss` and `broken`. |
| `ctx.examples` | Validation examples that may be seen, at most 200, the worst first: `id`, `x` (at most 64 values), `target`, `output`, `error` and `ok`, each key only where it is known. Only the exploration half when there are halves. For the 2D MLP, points `{"x": [a, b], "class": 0, "predicted": 1}`, and only exploration with queries and trials. |
| `ctx.best` | The evaluated patch to start from, or `None`: `statements`, `changes` (`param`, `index`, `before`, `after`, `author`), `metrics` and `effect`. A whole matrix only says that it is new; `ctx.field("best")` also writes its values. |
| `ctx.previous` | The last attempt that did not improve, like `best`, or `None`. |
| `ctx.history` | Earlier rounds, each like `best`. |
| `ctx.discarded` | `{"param", "index"}` of each discarded weight. |
| `ctx.max_statements` | A number, or `None`. |
| `ctx.tools` | The tools available: `name`, `description` and `args`. Empty without queries and trials. |
| `ctx.left` | `{"queries": n, "trials": n}`. |
| `ctx.last` | In `reply`: `True` if this reply has to be a proposal. Also `True` without queries and trials, and in the reading test. |
| `ctx.messages` | In `reply`: the conversation so far, without the reply being read. |
| `ctx.field(name, ...)` | The same text as the template field, such as `ctx.field("weights", digits=4)`. |
| `ctx.query(tool, args)` | Only in `reply` with queries and trials. Runs a tool and returns its answer as text. |
| `ctx.trial(statements)` | The same for trying statements without keeping them. |

`reply_format` is not available through `ctx.field`.

In a network opened from a file, the tools speak of examples and not of points: `activations` takes `layer` and `examples`, a list of up to 8 exploration indices. In the 2D MLP it takes `points`. Read the names of the arguments in `ctx.tools`. In a layer with more than two dimensions, a neuron is an output channel. `top_neurons` offers `error_influence` only if the evaluation has a loss.

With a network that is not [measured](/weightspace-lab/docs/measure-your-network/), `ctx.metrics` is `{}`, `ctx.examples` is `[]`, the `metrics` of `best`, `previous` and `history` are `{}`, and `ctx.tools` has nothing that measures. Do not count on any of them. In `ctx.layers`, `inputs` and `outputs` can be `None` and `activation` empty.

### Example: weights as CSV

It is written for vectors and matrices, not for tensors with more dimensions.

```markdown title="protocol.md"
---
name: CSV weights
description: Sends each parameter as CSV and reads CSV back.
---
# User
{{goal}}
```

```python title="protocol.py"
import csv
import io


def request(ctx):
    tables = []
    for name, values in ctx.weights.items():
        # A bias becomes one row. 9 figures keep a 32-bit number exactly,
        # so a table sent back unchanged changes nothing.
        rows = values.reshape(-1, values.shape[-1])
        lines = [",".join(f"{x:.9g}" for x in row) for row in rows]
        tables.append("\n".join([f"# {name}", *lines]))
    parts = [ctx.field("task"), *tables]
    parts += [ctx.field(x) for x in ("examples", "best", "last", "discarded", "history", "error")]
    parts.append(f"Goal: {ctx.goal}")
    return Request(
        system="You edit the weights of a neural network. Reply only with the tables you change, "
               "each one complete, in the same CSV format and after its '# name' line.",
        messages="\n\n".join(x for x in parts if x),
    )


def reply(ctx, answer):
    weights = {}
    for block in answer.text.split("# ")[1:]:
        name, table = block.split("\n", 1)
        rows = csv.reader(io.StringIO(table.strip()))
        weights[name.strip()] = [[float(x) for x in row] for row in rows]
    if not weights:
        raise ValueError("The reply has no tables.")
    return Proposal(summary="Tables read from CSV", weights=weights)
```

To try it, paste this into **Reading test**. It reports 8 changed weights in `capa1.bias`:

```text
# capa1.bias
1,1,1,1,1,1,1,1
```

### Example: a conversation

Here the LLM tries statements before proposing, in a plain text format.

```markdown title="protocol.md"
---
name: Try then propose
description: The LLM tries statements in plain text and then gives the final ones.
tools: always
---
# User
{{goal}}
```

```python title="protocol.py"
def request(ctx):
    parts = [ctx.field(x) for x in ("task", "weights", "examples", "best", "last", "discarded", "history", "error")]
    parts.append(f"Goal: {ctx.goal}")
    return Request(
        system="You change the weights of a neural network with statements such as capa1.bias[0:3] += 0.5. "
               "The first line of each reply is TRY or FINAL, and each line after it is one statement. "
               f"TRY measures the statements without keeping them: you have {ctx.left['trials']} trials. "
               "FINAL is your proposal.",
        messages="\n\n".join(x for x in parts if x),
    )


def reply(ctx, answer):
    lines = [x.strip() for x in answer.text.splitlines() if x.strip()]
    action, statements = (lines[0].upper(), lines[1:]) if lines else ("", [])
    if action == "FINAL":
        return Proposal(statements=statements)
    can_try = not ctx.last and ctx.left["trials"] > 0
    if action == "TRY" and can_try:
        result = ctx.trial(statements)
        then = "TRY or FINAL" if ctx.left["trials"] else "FINAL"
        return Ask(f"{result}\n\nTrials left: {ctx.left['trials']}. Reply with {then}.")
    raise ValueError("The reply had to start with TRY or FINAL." if can_try else "The reply had to start with FINAL.")
```

Every `Ask` is one more request to the LLM, with the whole conversation, and one more cost. Queries and trials are counted against the budget you set. An `Ask` when `ctx.last` is `True` ends the round with an error. The reading test reads one reply as a proposal, so paste a `FINAL` one:

```text
FINAL
capa1.bias[0:3] += 0.5
```

## Code: what to watch for

- Each call to `request` or `reply` runs in a new process. Nothing you keep in a variable is there in the next call: use `ctx.messages`.
- A call is stopped after 120 seconds.
- The code runs with the Python of the backend, so NumPy and PyTorch are there. It runs in a temporary folder of its own: it cannot import or open files of its own folder by a relative path.
- What it prints is only shown if it fails, with the error and its line.
- **There is no sandbox.** The code can read your files and use the internet. Environment variables with `KEY`, `TOKEN`, `SECRET` or `PASSWORD` in their name are not passed to it, but it can still read files such as `.secrets`. Only use code that you trust, including code you find already in `data/protocols`: it runs as soon as you look at it in **View and manage**, and in the reading test too.
- Do not run the LLM's text with `eval` or `exec`, or in a shell. Read it as data.

## What WeightSpace Lab always guarantees

Whatever the protocol, the app itself:

- Hands the protocol no test data and, with queries and trials, nothing from the confirmation half of validation. Python code that reads files on its own is outside this.
- With an external provider, sends a proposal round only after you have seen the first request. In automatic mode, you confirm the first one and the limits.
- Rejects the whole proposal if anything in it is not valid: an unknown parameter, a wrong shape, a value that is not finite, a statement outside the limits, or no change at all.
- Keeps your decision on weights you set by hand or discarded, and rejects repeated proposals.
- Measures the result itself when the network can be evaluated, says that it is not measured when it cannot, and never modifies the original.
- Saves a copy of the protocol's files with each proposal and with the versions that use it.

## Not covered

- The tool calling of each provider's API is not used. Queries and trials are text in the conversation.
