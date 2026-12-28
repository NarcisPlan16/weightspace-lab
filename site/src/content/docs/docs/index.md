---
title: "Home"
---

WeightSpace Lab is for exploring a model's weights, changing them by hand or with an LLM, and measuring what gets better and what gets worse. Every edit is a reversible version and the original is never touched.

**Current scope:** [any file of PyTorch weights](/weightspace-lab/docs/open-your-network/) can be explored, edited, compared and exported; a network that can be computed can also be [measured](/weightspace-lab/docs/measure-your-network/), with your data or your server. Small open-weight LLMs are planned, but not there yet.

## Where to start

1. [Installation](/weightspace-lab/docs/installation/): run the app and connect an LLM.
2. [Open your network](/weightspace-lab/docs/open-your-network/): any file of PyTorch weights.
3. [Measure your network](/weightspace-lab/docs/measure-your-network/): run it and see what a change does.
4. [Weight explorer](/weightspace-lab/docs/weight-explorer/): inspect, edit, evaluate and save.
5. [Iterate with an LLM](/weightspace-lab/docs/iterate-with-llm/): round by round or automatically.
6. [Bring your own network](/weightspace-lab/docs/bring-your-own-network/): one example, from opening to exporting.

For the code: [Internals](/weightspace-lab/docs/internals/) and [Development](/weightspace-lab/docs/development/).

## Principles

- No change is presented as an improvement without its measured effect.
- From the overview to a single weight without losing context.
- Everything can be undone and reproduced.
- The core is shared; what is specific to a model lives in its adapter.
- Both improvements and regressions are shown.

## Vocabulary

| Term | What it means |
|---|---|
| Model | The original file of weights, in `data/models`. |
| Card | `model.toml`: what a network is for and how it is built from its tensors. |
| Package | A `.zip` with a card and a file of weights. |
| Adapter | The code specific to a family of models. |
| Endpoint | A server of yours that measures the weights it receives. |
| Known figure | A result of the original weights that you know, to check that the network is computed well. |
| Patch | A draft list of weight changes. The name says what it is for: whether it succeeds is up to the evaluation. |
| Version | A patch that was evaluated and saved, with a parent and its evaluation. |
| Evaluation | What measures a network (a task and its data, an `evaluation.py` or a server), and also its result on validation or test. |
