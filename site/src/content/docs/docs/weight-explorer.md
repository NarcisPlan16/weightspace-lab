---
title: "Weight explorer"
---

## The screen

- **Header:** the model, the open version and whether it has a draft, **Export** and the language selector.
- **Left:** the model's layers, with the size of their weights, and the list of versions. The name selects the layer and the size opens the matrix.
- **Centre:** the **Structure**, **Matrix** and **Proposal** tabs.
- **Right:** the evaluation: a table of correct predictions, where you also pick validation or test, the points fixed and broken, and the decision boundary. You can choose which version to compare with.
- **Bottom bar:** the state and the actions of the patch.

## Language

The app is available in English and Catalan. It starts in Catalan if the browser is in Catalan, and in English otherwise. The choice made in the selector is remembered in that browser, and switching language keeps your draft.

The summary and explanations written by the LLM come in the language selected when the request was made. What was already saved keeps its original text.

## Inspect

**Structure** shows the layers from input to output, with dimensions, parameters and activation. In small models, each layer heads its column of neurons. Layers with changes are marked. The matrix opens from here.

**Matrix** shows the weights and biases of the layer. Large matrices are shown in 32 × 32 pieces.

## Edit a weight

Double-click or press Enter on a cell and type the new value, between −100 and 100. The change goes into the draft patch. The original is not modified.

## Ask the LLM for a patch

In **Proposal**, choose the model and the effort and write the goal. The proposal fills the same patch as hand editing. When there are changes, they appear at the top, before the form, and you can untick or remove them before evaluating. Tokens and maximum changes are under **Reply options**.

## Evaluate and save

1. Press **Evaluate** (Ctrl+Enter, or ⌘+Enter on a Mac).
2. Look at the points fixed and broken, not only at accuracy.
3. Name the version and press **Save the version** (Ctrl+S or ⌘+S), or **Discard**.

- If the patch changes after being evaluated, it has to be evaluated again before saving.
- The test set is measured on saving, not on every evaluation.

## Export

**Export** downloads the chosen version as a complete model: sizes, activations, weights and data. To open it again, copy the file to `data/models` and reload the page. The exported version is its "Original".

The file carries the data, including the test points, because without them it cannot be evaluated. Keep that in mind before sharing it.

The weights are in `state`:

```python
import torch

model = torch.load("mlp-2d-v2.pt", weights_only=True)
model["state"]["capa1.weight"]
```

## What the LLM receives

With an external provider, the app shows the full request and does not send it until you confirm. The LLM gets validation data, never test data. Weights are only sent when you ask it for weight changes.
