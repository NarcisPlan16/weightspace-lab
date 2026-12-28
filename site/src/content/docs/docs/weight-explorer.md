---
title: "Weight explorer"
---

## The screen

This page follows the 2D MLP. [A network of your own](/weightspace-lab/docs/open-your-network/) is explored and edited the same way. It is [measured](/weightspace-lab/docs/measure-your-network/) if it can be computed and has an evaluation; otherwise its changes are saved as **not measured**.

- **Header:** the model, the open version and whether it has a draft, **Export** and the language selector.
- **Left:** the model's layers, with the size of their weights, and the list of versions. The name selects the layer and the size opens the matrix. With more than 12 layers, they are folded into the model's blocks.
- **Centre:** the **Structure**, **Matrix** and **Proposal** tabs.
- **Right:** the evaluation: a table of correct predictions, where you also pick validation or test, the points fixed and broken, and the decision boundary. You can choose which version to compare with.
- **Bottom bar:** the state and the actions of the patch.

## Language

The app is available in English and Catalan. It starts in Catalan if the browser is in Catalan, and in English otherwise. The choice made in the selector is remembered in that browser, and switching language keeps your draft.

The summary and explanations written by the LLM come in the language selected when the request was made. What was already saved keeps its original text.

## Inspect

**Structure** shows the layers from input to output, with dimensions, parameters and activation. In small models, each layer heads its column of neurons. Layers with changes are marked. The matrix opens from here.

Every neuron and connection is drawn when the layers are consecutive (each one takes what the one before gives out), no layer has more than 64 neurons or inputs and there are at most 6,000 connections. Larger models are shown **by blocks**:

- You go from the model into a repeated group (×12), a block, a layer, a map of its matrix and the neurons of one zone.
- A click selects a block and shows its data. A double click, Enter or **Open** goes inside. Esc or the path at the top goes back. Inside a block, the previous and next ones are one step away.
- Arrows are only drawn between blocks when the model says they run in series. “+ input” marks a part whose input is added to its output.
- A matrix of up to 64 × 64 is shown neuron by neuron. A larger one is shown as a map of at most 32 × 32 zones, coloured by the mean of each zone; each one gives its rows, columns, mean and largest absolute value. Opening a zone shows up to 32 × 32 neurons, with arrows to the ones next to them. A neuron opens its row in the matrix.
- A block or zone with changed weights carries a mark with the number of changes.

**Matrix** shows the weights and biases of the layer. Large matrices are shown in 32 × 32 pieces. A tensor with more than two dimensions is shown as the matrix of the first two, at the position you pick in the others. Internal memories cannot be edited, and shared weights appear once, with their other names.

## Edit a weight

Double-click or press Enter on a cell and type the new value, between −100 and 100. The change goes into the draft patch. The original is not modified.

## Change many weights at once

**Change by hand** multiplies, adds to or zeroes a whole block, a layer, one neuron or a zone of a map. It appears under the data of a block, on a zone and in **Matrix**, and says how many weights it touches before you add it.

In **Proposal**, each of these operations is one row, with the weights it touches, its author and a box to leave it out. Its statement is written under it: `capa2.weight[6, :] = 0`. Rows and columns in a statement start at 0, and a range leaves out its end. A tensor with more dimensions takes a position or a range in each one: `conv.weight[3, :, 0, 0] *= 0.5`.

Operations are applied in order on the starting weights. A weight you discarded or set by hand keeps your decision. The number you type goes from −100 to 100; the result can go beyond that, but it has to be finite.

A version with operations is saved in a new format. **App versions before 0.2.0 ignore the operations and show wrong weights**, so do not open those versions with them.

## Ask the LLM for a patch

In **Proposal**, choose the model and the effort and write the goal. The proposal fills the same patch as hand editing. When there are changes, they appear at the top, before the form, and you can untick or remove them before evaluating. With the default [protocol](/weightspace-lab/docs/protocols/), the LLM answers with statements like those above; another protocol can ask for something else, such as whole matrices. Tokens, the maximum number of statements and, if the provider does not say it, the model's context are under **Reply options**.

## Evaluate and save

1. Press **Evaluate** (Ctrl+Enter, or ⌘+Enter on a Mac).
2. Look at the points fixed and broken, not only at accuracy.
3. Name the version and press **Save the version** (Ctrl+S or ⌘+S), or **Discard**.

- If the patch changes after being evaluated, it has to be evaluated again before saving.
- The test set is measured on saving, not on every evaluation.

## Export

For a network of your own, **Export** downloads a package: see [Export and use in PyTorch](/weightspace-lab/docs/open-your-network/#export-and-use-in-pytorch). For the 2D MLP, **Export** downloads the chosen version as a complete model: sizes, activations, weights and data. To open it again, copy the file to `data/models` and reload the page. The exported version is its "Original".

Models created from an architecture proposal with version 0.3.0 or earlier still open, and the "Proposal" tab shows where they come from (an export keeps it only for the original). Old architecture proposals stay in the log. To ask for architectures, use version 0.3.0.

The file carries the data, including the test points, because without them it cannot be evaluated. Keep that in mind before sharing it.

The weights are in `state`:

```python
import torch

model = torch.load("mlp-2d-v2.pt", weights_only=True)
model["state"]["capa1.weight"]
```

## What the LLM receives

With an external provider, the app shows the full request and does not send it until you confirm. The LLM gets validation data, never test data. For a network of your own that is not measured there is no data: it is told what is assumed about the network and that nothing is measured.
