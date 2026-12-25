---
title: "Home"
---

WeightSpace Lab is for exploring a model's weights, changing them by hand or with an LLM, and measuring what gets better and what gets worse. Every edit is a reversible version and the original is never touched. You can also ask the LLM for another architecture, train it here and compare it with the current one.

**Current scope:** a 2D classification MLP. The autoencoder for FDD (Tennessee Eastman) and small open-weight LLMs are planned, but not there yet.

## Where to start

1. [Installation](/weightspace-lab/docs/installation/): run the app and connect an LLM.
2. [Weight explorer](/weightspace-lab/docs/weight-explorer/): inspect, edit, evaluate and save.
3. [Iterate with an LLM](/weightspace-lab/docs/iterate-with-llm/): round by round or automatically.
4. [Architectures](/weightspace-lab/docs/architectures/): ask for, train and compare another network.

For the code: [Internals](/weightspace-lab/docs/internals/) and [Development](/weightspace-lab/docs/development/).

## Principles

- No change without its measured effect.
- From the overview to a single weight without losing context.
- Everything can be undone and reproduced.
- The core is shared; what is specific to a model lives in its adapter.
- Both improvements and regressions are shown.

## Vocabulary

| Term | What it means |
|---|---|
| Model | The original `.pt` file, in `data/models`. |
| Adapter | The code specific to a family of models: structure, evaluation and metrics. |
| Patch | A draft list of weight changes. The name says what it is for: whether it succeeds is up to the evaluation. |
| Version | A patch that was evaluated and saved, with a parent and its evaluation. |
| Evaluation | The result of a model or version on the validation or test data. |
