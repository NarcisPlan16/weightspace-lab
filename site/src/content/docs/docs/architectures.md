---
title: "Architectures"
---

In **Proposal**, choose **Architecture** instead of **Weights**. It works round by round and automatically.

## Objective

- **Improve the current one.** The LLM gets the architecture and its errors, and proposes a few edits each time (2 by default).
- **Make a new one.** Without a base, the LLM does not know the current architecture. With a base (a saved model or one written by hand), it gets it as a reference and may move away from it.

## Fair comparison

The proposal and the reference (the base or, failing that, the current one) are trained from scratch with the same configuration and the same seeds. "Better" or "Worse" only appears if the ranges of correct predictions do not overlap and the points that changed are not explained by chance (sign test, p < 0.05). Otherwise it is a tie. The median seed by validation loss is shown, not the best one. With a single seed there is no verdict.

In automatic mode, meeting more criteria counts first. Then the best main metric and, among those tied, the one with fewest parameters (and, if needed, fewest layers). The reference takes part too.

**Simplify without losing performance.** In automatic mode, "Simplify without losing performance" fills in two editable criteria: a parameter reduction of 50% or more and an accuracy loss of 1 percentage point or less. Both are measured against the reference, trained the same way. Accuracy lost is the difference between the means over the seeds, and is 0 if the proposal gets more right. Instead of parameters you can choose operations per prediction: one product and one sum per weight, plus those of the activations (one for each named activation, and those written out in a formula). It is an estimate of the cost, not a measured time. If no proposal keeps the performance, the reference stays. Leave the reduction as the main metric: that way, among those that keep the performance, the one that reduces most wins.

## Maximum size

8 hidden layers, 256 units per layer and 4,000 parameters, all editable. An empty field means no limit, with a cap of one million parameters.

## Training

Adam optimizer with a learning rate of 0.01.

| Field | Default |
|---|---|
| Seeds | 5 |
| Max steps | 3,000 |
| Steps without improvement | 500 (empty: never stops early) |
| Watch | loss (or correct) |
| Minimum improvement | 0.0001 |
| Training points held out to decide when to stop | 80 |

## Activations

Each layer has its own: a PyTorch name (`tanh`, `relu`, `gelu`, `silu`, `mish`…) or a formula in `x`, such as `x * sigmoid(1.5 * x)`, of at most 200 characters. Formulas accept numbers, `+ - * / **`, parentheses and `exp log sqrt abs sin cos tanh sigmoid relu erf softplus min max`. They are read as mathematics: code from the LLM is never executed.

## Save

The architecture is saved as a new model in `data/models`, with its origin noted, and the test set is measured then. The starting model does not change and its weight changes do not carry over to the new one. Until you save it, the result lives in the backend's memory: if you restart it, it has to be trained again.
