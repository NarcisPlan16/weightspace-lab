---
title: "Open your network"
---

WeightSpace Lab opens any file of PyTorch weights, knowing nothing else about the network. You can explore it, edit it, compare versions, save them and export. It can also run the network and measure it, if you say how to compute it and what it should give: see [Measure your network](/weightspace-lab/docs/measure-your-network/).

## What you can open

| What | Notes |
|---|---|
| A `.pt` or `.pth` file | A state dict, also inside a training checkpoint under a key such as `state_dict`. |
| A `.safetensors` file | |
| A folder | One file of weights and its card, `model.toml`. |
| A package, `.zip` | `model.toml`, one file of weights and, if it has them, `.py` files and an `evaluation/` folder, alone or inside one folder. It is imported; anything else in it gets it rejected. |

## If you have a whole model

A file saved with `torch.save(model, ...)` holds Python objects, and loading it can run any code that whoever made it wrote. WeightSpace Lab refuses files that need to run code to be read. Save only the weights, from the program that has the model:

```python
import torch

model = torch.load("model.pt", weights_only=False)  # only for a file you trust
torch.save(model.state_dict(), "weights.pt")
```

## Add it

Import it from the app, or copy it to `data/models` and reload the page.

- **Import.** Choose the files, with the `.py` files of the network if it has any. Code in them is shown first and only runs if you allow it. Before anything is saved, the app shows what it has understood: the name, the layers and tensors, the card, and what is assumed. If the name is taken, it offers a free one. A 2D MLP saved by WeightSpace Lab is imported as it is.
- **Copy.** A file goes straight into `data/models`, with its card beside it if you have one: `mynet.pt` and `mynet.toml`. Or make a folder with the card and the weights:

```text
data/models/
  mynet.safetensors
  mynet.toml          (optional)
  digits/
    model.toml
    weights.pt
```

If two files have the same name with a different ending, the second one shows its whole name, such as `mynet.safetensors`.

Versions belong to the file of weights: if it changes, they are not loaded on the new one. Changing the card does not affect them.

## What is recognised and what is assumed

The names and shapes of the tensors say a lot: which layers there are, of which type and how large. Other things are not in the weights. **Activations are never there**, and often neither is how the layers connect. The app recognises what follows from the tensors and says what it assumes, on screen and to the LLM. Read the warnings before trusting the picture, and correct the card where it is wrong. Arrows between layers are only drawn when they are recognised as a chain.

## The card

`model.toml` describes the network. You do not have to write it: the app proposes one, which you can change when importing or later. This one is for a small network with a convolution, a normalization and a linear layer:

```toml title="model.toml"
name = "Digit classifier"
task = "classification"
description = "Handwritten digits, 28 × 28 grey images."
inputs = ["image"]

[network]
kind = "layers"

[[network.layers]]
type = "convolution"
params = "conv"
source = "recognised"

[[network.layers]]
type = "normalization"
params = "bn"
source = "recognised"

[[network.layers]]
type = "activation"
activation = "relu"
source = "user"

[[network.layers]]
type = "linear"
params = "head"
source = "recognised"
```

| Field | What it says |
|---|---|
| `name` | The name of the network. Required. |
| `task` | `classification`, `regression`, `reconstruction` or `other`. Required. |
| `description` | What the network is for. |
| `inputs` | A name for each input. |
| `evaluation` | The id of the [evaluation](/weightspace-lab/docs/measure-your-network/) that measures it. The app writes it. |
| `network.kind` | `layers` if the layers run as listed; `python` if [`network.py`](#networkpy) builds it; `unknown` if they are known but not how they connect. Required. |
| `network.entry` | With `python`, the file and the function: `network.py:build`. |
| `network.shape`, `network.python` | See [network.py](#networkpy). |
| `known` | A [figure you know](/weightspace-lab/docs/measure-your-network/#a-known-figure) of the original weights. |
| `network.layers` | One table for each layer, `[[network.layers]]`, in order. |
| `type` | `linear`, `convolution`, `embedding`, `normalization`, `activation`, `dropout` or `other`. Required in each layer. |
| `params` | The prefix of the layer's tensors: `conv` for `conv.weight` and `conv.bias`. Layers of type `activation` and `dropout` have none. |
| `activation` | A name such as `relu`, `tanh`, `gelu` or `sigmoid`, or a formula in `x`. Required in a layer of type `activation`. |
| `source` | Where the layer comes from: `recognised` (all of it follows from the tensors), `assumed` (something is a guess) or `user` (you wrote it). |

A card that does not fit the weights is not accepted, and the message says why. With `kind = "layers"`, each layer must take as many values as the one before gives: in the example, `head` has as many inputs as `conv` has output channels.

## network.py

The card alone computes networks whose layers run one after another and are `linear`, `normalization` (batch or layer normalization), `activation` or `dropout`. With convolutions, embeddings, branches or anything else, write a `network.py` with a function that returns a `torch.nn.Module`. Here is a small CNN, complete. Put both files and the weights (`weights.pt`) in one folder of `data/models`:

```python title="network.py"
from torch import nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 4, 3)
        self.bn = nn.BatchNorm2d(4)
        self.head = nn.Linear(4 * 6 * 6, 3)

    def forward(self, x):
        x = self.bn(self.conv(x)).relu()
        return self.head(x.flatten(1))


def build():
    return Net()
```

```toml title="model.toml"
name = "Small CNN"
task = "classification"

[network]
kind = "python"
entry = "network.py:build"
shape = [1, 8, 8]
```

The names and shapes of the parameters and buffers of the module must be those of the file of weights; a common prefix such as `module.` or `model.` is tolerated. The module is not modified: the weights of each version are given to it when it runs, in evaluation mode. The [script of Measure your network](/weightspace-lab/docs/measure-your-network/#the-data-file) writes a `weights.pt` for it.

`shape` is the shape of **one** input, without the batch. You only need it if it cannot be deduced from the layers or the data: a chain of linear layers says it itself. `python` is the full path of another interpreter, for code that needs libraries the app does not have; it must be Python 3.10 or later with torch and numpy. It is not included in exported packages.

In the app, these are in **Card**, under **Running it**. What `network.py` does is not isolated: see [Security](/weightspace-lab/docs/measure-your-network/#security).

## Tensors with more than two dimensions

A tensor is shown as the matrix of its first two dimensions, at one position of the others, which you pick above the matrix. The weight of a convolution has the shape [outputs, inputs, height, width]: each matrix is outputs × inputs for one position of the kernel.

[Statements](/weightspace-lab/docs/weight-explorer/#change-many-weights-at-once) give a position or a range in every dimension:

```text
conv.weight[3, :, 0, 0] *= 0.5
```

This halves, for output 3, the weight of every input at the first position of the kernel.

## Internal memories and shared weights

- **Internal memories**, such as `running_mean`, `running_var` and `num_batches_tracked`, and any tensor that is not floating point, are shown but cannot be edited.
- **Shared weights** are one tensor with several names. It is listed once, with the other names; editing it changes all of them, and the export writes every name.

## Without a measure

A network that has no evaluation, or that cannot be computed, can still be:

- explored, with every weight;
- edited by hand, one weight or many at once;
- sent to an LLM for changes, [round by round](/weightspace-lab/docs/iterate-with-llm/#without-a-measure);
- compared, version to version;
- saved and exported.

There are no metrics, no test set, no fixed or broken examples and no automatic iteration. Changes are checked and saved, and shown as **not measured**. Nothing says that they are an improvement. If it can be computed, you can see [how much the output changes](/weightspace-lab/docs/measure-your-network/#output-change-without-data), which is not a measure of quality.

## Export and use in PyTorch

**Export** downloads the chosen version as a package: a `.zip` with the card, the weights, the `.py` files of the model and its evaluation. The data of the evaluation goes in only if you tick it, and a server evaluation is not included. Unzip it and load the weights into your model:

```python
import torch

state = torch.load("weights.pt", weights_only=True)
model.load_state_dict(state)
```

With `.safetensors`, use `safetensors.torch.load_file("weights.safetensors")` instead of `torch.load`. The exported weights are always a flat state dict, even if the original file kept them under a key.
