# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack
React and TypeScript in the frontend; Python, FastAPI and PyTorch in the backend.

## Users
ML engineers and researchers who want to understand and modify a model locally.

Secondary user (to be confirmed): whoever visits the GitHub repository to assess the project.

## Product Purpose
Load a model, inspect its structure and weights, modify them (by hand or with an editor LLM) and check what changes in its behaviour. Success is being able to answer, for every edit: what was touched, what got better and what got worse.

## Positioning
Every weight edit is a reversible version, tied to its evaluation, whether a person or an LLM makes it.

## Operating Context
1. Load a model and its evaluation adapter.
2. Navigate: model, layer, matrix, weight.
3. Create a patch (manual or proposed by the LLM).
4. Evaluate it and compare it with the original or another version.
5. Save or export.

## Capabilities and Constraints
- PyTorch models. Opens any file of PyTorch weights (`.pt`, `.pth`, `.safetensors`, a folder or a package) to explore, edit, compare, save versions and export. Files that need to run code are refused.
- Without an evaluation, edits are kept and shown as not measured. What is assumed about a network (such as its activations) is said, on screen and to the LLM.
- Planned families: MLP, autoencoder for FDD (Tennessee Eastman) and small open-weight LLMs.
- End-to-end order: first a 2D classification MLP; then the FDD autoencoder with TEP; then small LLMs as the inspected model.
- The editor LLM can be local or behind an external API, and is configurable. Each proposal says which LLM made it and what data it received.
- The LLM can iterate knowing the effect of the previous patch: round by round, or on its own up to a target, with a limit on rounds, time or cost.
- WeightSpace Lab does not train: models come already trained.
- A patch proposed by the LLM can be accepted only in part.
- The user can define how the model is told to the LLM and how its reply is read: a protocol, written as a template and, if needed, Python. It can propose statements or whole matrices. A whole matrix is accepted or discarded at once.
- One adapter per family defines the evaluation: decision boundary and accuracy; reconstruction, alarm, FDR and FAR; answers and tests.
- Large matrices are shown summarised and in pieces.
- The original model is never modified. Patches are saved separately.
- The computation happens in the backend. Long evaluations show progress and can be cancelled.
- The FDD detector is trained on normal operation only. The interface must tell apart edits that have seen faults from those that have not.
- Terms: model, card, package, adapter, patch, version, evaluation, protocol.
- Languages: English (default) and Catalan, in the app, the website and the README. Code and LLM instructions in English.
- To be decided: maximum LLM size and hardware.

## Evidence on Hand
- Own FDD autoencoder and the Tennessee Eastman benchmark (not yet integrated; to be confirmed that they can be published).
- HTML prototype with invented data: a reference for features, not for design.
- There are no results yet. None should be invented.

## Product Principles
1. No change is presented as an improvement without its measured effect.
2. From the overview to a single weight without losing context.
3. Everything can be undone and reproduced.
4. The core is shared; what is specific to a model lives in its adapter.
5. Both improvements and regressions are shown.

## Brand Commitments
- Look: the standard of ML tools, well executed. Neutral panels, a single accent colour and familiar controls, without visual metaphors.
- Quality references: Linear (finish and density), GitHub's diff view (review), Weights & Biases (version comparison) and Netron (model structure).

## Accessibility & Inclusion
Proposed: WCAG 2.1 AA, keyboard use and no information conveyed by colour alone.
