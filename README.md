# <picture><source media="(prefers-color-scheme: dark)" srcset="logo/logo-horitzontal-fosc.svg"><img src="logo/logo-horitzontal.svg" alt="WeightSpace Lab" height="56"></picture>

**English** · [Català](README.ca.md)

Explore a model's weights, change them by hand or with an LLM, and measure what gets better and what gets worse. Every edit is a reversible version and the original is never touched.

You can also ask the LLM for another architecture, train it here and compare it with the current one.

This first release works with a 2D classification MLP.

The app and the [website](site/) are available in English and Catalan, with English as the default. In the app, you pick the language in the header: it starts in Catalan if your browser is in Catalan, the choice is remembered and switching keeps your draft. The LLM's explanations come in the selected language.

## Run it

Each [release](https://github.com/NarcisPlan16/weightspace-lab/releases) has a zip with the interface already built. You can also clone the repository.

You need Python 3.11 or later. In PowerShell, from this folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
cd backend
python -m uvicorn --factory weightspace.app:create_app --port 8000
```

Open http://localhost:8000. The first time, the app offers to train the example MLP.

The backend serves the interface from `frontend/dist`. If it is not there, build it with `npm ci` and `npm run build` inside `frontend` (you need Node 20.19 or later).

## Connect an LLM

Keys go in the `.secrets` file, at the root of the project. Git ignores it and it never reaches the browser. Create it from the example and fill in the ones you use:

```powershell
Copy-Item .secrets.example .secrets
notepad .secrets
```

An environment variable with the same name takes precedence over the file. The file is unencrypted text: do not share it.

**Claude.** Put the key in `ANTHROPIC_API_KEY`.

The models listed are the ones the API offers to your key.

**Effort.** Next to the model you choose how much it should reason. With Claude you get the levels each model declares; with Ollama and servers compatible with the OpenAI API, low, medium and high (sent as `reasoning_effort`, which not every model accepts). With "Default" nothing is sent.

**Ollama.** If it is running on `localhost:11434`, the downloaded models show up on their own.

**Other servers compatible with the OpenAI API.** Copy `llm.example.json` to `llm.json`, edit it and restart the backend. `key_env` is the name of the key inside `.secrets`, not the key.

With an external provider, the app shows the full request and does not send it until you confirm (in automatic mode, you confirm the first one and the limits). The LLM gets validation data, never test data. Weights are only sent when you ask it for weight changes.

## Iterate with the LLM

- **Round by round.** Once the patch is evaluated, the next request tells the LLM what it fixed and what it broke. Every evaluated round is kept in a list and can be restored.
- **Automatic.** You set a main metric and, if you like, more conditions. The app proposes and evaluates on its own until all of them are met on validation. The best round is left as a draft: saving it is up to you.
- **Protocols.** You decide what the LLM gets and how its reply is read, with a text template and, if needed, Python. See [LLM exchange protocols](site/src/content/docs/docs/protocols.md).

**No repeats.** The history the LLM receives says which changes were tried in each round. If the set that would be evaluated (including hand-made changes and excluding unticked ones) was already tried, at the 4 decimals the LLM sees, or changes no weight, the proposal is invalid and is not evaluated. It only compares with the rounds the backend still holds in memory: if it restarts, earlier ones do not count.

**Log.** Every LLM reply, valid or not, is kept in `data/proposals` with the request, the literal reply, the error if any and the validation results of everything evaluated or trained from it. Never anything from the test set. The reply can be read in saved versions.

**Criteria.** With the 2D MLP you can combine accuracy, correct predictions of each class, loss (cross-entropy) and a maximum of points broken compared with the starting version. The best round is the one meeting most conditions; on a tie, the main metric decides.

**When it stops.** All controls are in the form and an empty field means no limit:

| Control | Default |
|---|---|
| Rounds | 10 |
| Total time | no limit |
| Cost | no limit |
| Rounds in a row without improvement | no limit |
| Invalid proposals in a row | 2 |
| API errors in a row | 1 |
| Wait per reply | 5 min |

At least rounds, time or cost must be set. If you tolerate more than one API error, it retries with a pause that grows up to one minute. A rejected key or request always stops it.

**Reply size.** In both modes you can choose the maximum tokens per reply (with Claude, 64,000 by default or the model's maximum if lower) and the maximum changes per proposal (64 by default). Reasoning uses tokens too. With a high effort, raise the wait per reply as well. A request that does not fit in the LLM's context is rejected before it is sent.

Cost is an estimate from the tokens the API reports and the prices in the form. With Claude, the app trims the maximum reply so that a round does not exceed what is left, and counts replies cut off halfway at the maximum. With other providers it can only check between rounds, so the last one may go over. An interrupted request may be billed without appearing in the cost shown. For a firm cap, also set a spending limit on your provider account.

The iteration lives in the backend's memory: it goes on if you close the page, but not if you stop the backend.

## Ask for an architecture

In the "Proposal" tab, choose **Architecture** instead of **Weights**. It works round by round and automatically.

- **Improve the current one.** The LLM gets the architecture and its errors, and proposes a few edits each time (2 by default).
- **Make a new one.** Without a base, the LLM does not know the current architecture. With a base (a saved model or one written by hand), it gets it as a reference and may move away from it.

**How it is compared.** The proposal and the reference (the base or, failing that, the current architecture) are trained from scratch with the same configuration and the same seeds. "Better" or "Worse" only appears if the ranges of correct predictions do not overlap and the points fixed and broken are not explained by chance (sign test, p < 0.05). Otherwise it is a tie. The median seed is shown, not the best one.

**Which is best, in automatic mode.** Meeting more criteria counts first. Among those meeting the same ones, it looks for the best main metric and, of all that tie on it, keeps the one with fewest parameters (and, if needed, fewest layers). The reference takes part too: a smaller proposal that ties with it counts as an improvement. With a single seed there is no way to tell a tie and the metric rules.

**Simplify without losing performance.** In automatic mode, "Simplify without losing performance" fills in two editable criteria: a parameter reduction of 50% or more and an accuracy loss of 1 percentage point or less. Both are measured against the reference, trained the same way. Accuracy lost is the difference between the means over the seeds, and is 0 if the proposal gets more right. Instead of parameters you can choose operations per prediction: one product and one sum per weight, plus those of the activations (one for each named activation, and those written out in a formula). It is an estimate of the cost, not a measured time. If no proposal keeps the performance, the reference stays. Leave the reduction as the main metric: that way, among those that keep the performance, the one that reduces most wins.

**Maximum size.** 8 hidden layers, 256 units per layer and 4,000 parameters, all editable. An empty field means no limit, with a cap of one million parameters.

**When training stops.**

| Field | Default |
|---|---|
| Seeds | 5 |
| Max steps | 3,000 |
| Steps without improvement | 500 (empty: never stops early) |
| Watch | loss (or correct) |
| Minimum improvement | 0.0001 |
| Training points held out to decide it | 80 |

**Activations.** Each layer has its own: a PyTorch name (`tanh`, `gelu`, `silu`, `mish`…) or a formula in `x`, such as `x * sigmoid(1.5 * x)`. Formulas accept numbers, `+ - * / **`, parentheses and `exp log sqrt abs sin cos tanh sigmoid relu erf softplus min max`. They are read as mathematics and no code from the LLM is ever executed.

**Save.** The architecture is saved as a new model in `data/models`, with its origin noted, and the test set is measured then. The starting model does not change, and its weight changes do not carry over to the new one. Until you save it, the result lives in the backend's memory: if you restart it, it has to be trained again.

## Export a model

"Export" downloads the chosen version as a complete model (format `weightspace-mlp-2d-2`): sizes, activations, weights and data. To open it again, copy the file to `data/models` and reload the page. The exported version is its "Original". The origin of an architecture is only kept if you export the original.

**The file carries the data**, including the test points, because without them it cannot be evaluated. Keep that in mind before sharing it.

The weights are in `state`:

```python
import torch

model = torch.load("mlp-2d-v2.pt", weights_only=True)
model["state"]["capa1.weight"]  # the weights
model["exported"]               # where it comes from: model, version and date
```

## Development

```powershell
cd backend; python -m pytest -n auto    # tests
cd frontend; npm ci; npm run dev        # interface with hot reload, with the backend on port 8000
```

- `backend/weightspace/store.py`: shared core (patches and versions).
- `backend/weightspace/adapters.py`: what is specific to each family of models. The FDD autoencoder will be another adapter.
- `backend/weightspace/llm.py`: connection to the LLMs.
- `backend/weightspace/rounds.py`: rounds and automatic iteration.
- `backend/weightspace/architecture.py`, `activations.py`, `training.py`: architectures, activations and training.
- `backend/weightspace/arch_rounds.py`: rounds and automatic iteration for architectures.
- `backend/weightspace/i18n.py` and `frontend/src/i18n.ts`: English and Catalan.
- `data/`: models, versions and proposals. Not pushed to Git.

## License

[Apache License 2.0](LICENSE). Copyright 2026 NarcisPlan16.
