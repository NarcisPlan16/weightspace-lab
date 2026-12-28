# <picture><source media="(prefers-color-scheme: dark)" srcset="logo/logo-horitzontal-fosc.svg"><img src="logo/logo-horitzontal.svg" alt="WeightSpace Lab" height="56"></picture>

**English** · [Català](README.ca.md)

Explore a model's weights, change them by hand or with an LLM, and measure what gets better and what gets worse. Every edit is a reversible version and the original is never touched.

It opens any file of PyTorch weights (`.pt`, `.pth`, `.safetensors`) to explore, edit, compare and export it: see [Open your network](site/src/content/docs/docs/open-your-network.md). It also runs and measures your network, with your data, your `evaluation.py` or your own server: see [Measure your network](site/src/content/docs/docs/measure-your-network.md). The code of a network or an evaluation is not isolated: run only code you trust.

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

Open http://localhost:8000. The first time, the app offers to open the example MLP, which comes already trained.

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

With an external provider, the app shows the full request and does not send it until you confirm (in automatic mode, you confirm the first one and the limits). The LLM gets validation data, never test data.

## Iterate with the LLM

It works with the 2D MLP and with any network that is measured: [Bring your own network](site/src/content/docs/docs/bring-your-own-network.md) is a complete example, and [what is sent](site/src/content/docs/docs/iterate-with-llm.md) says what leaves your computer.

- **Round by round.** Once the patch is evaluated, the next request tells the LLM what it fixed and what it broke. Every evaluated round is kept in a list and can be restored.
- **Automatic.** You set a main metric and, if you like, more conditions. The app proposes and evaluates on its own until all of them are met on validation. The best round is left as a draft: saving it is up to you. It needs a measure. For a network that is not measured the LLM proposes round by round and nobody has measured the effect.
- **Protocols.** You decide what the LLM gets and how its reply is read, with a text template and, if needed, Python. See [LLM exchange protocols](site/src/content/docs/docs/protocols.md).

**No repeats.** The history the LLM receives says which changes were tried in each round. If the set that would be evaluated (including hand-made changes and excluding unticked ones) was already tried, at the 4 decimals the LLM sees, or changes no weight, the proposal is invalid and is not evaluated. It only compares with the rounds the backend still holds in memory: if it restarts, earlier ones do not count.

**Log.** Every LLM reply, valid or not, is kept in `data/proposals` with the request, the literal reply, the error if any and the validation results of everything evaluated from it. Never anything from the test set. The reply can be read in saved versions.

**Criteria.** You can combine any metrics of the evaluation, higher or lower being better, and a maximum of examples broken compared with the starting version. With the 2D MLP they are accuracy, correct predictions of each class, loss (cross-entropy) and broken points. The best round is the one meeting most conditions; on a tie, the main metric decides.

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

## Export a model

For a network of your own, "Export" downloads a package: a `.zip` with its card, the weights of the version, its code and its evaluation. The rest of this section is about the 2D MLP.

"Export" downloads the chosen version as a complete model (format `weightspace-mlp-2d-2`): sizes, activations, weights and data. To open it again, copy the file to `data/models` and reload the page. The exported version is its "Original".

Models created from an architecture proposal with version 0.3.0 or earlier still open, and the "Proposal" tab shows where they come from (an export keeps it only for the original). Old architecture proposals stay in the log; to ask for architectures, use version 0.3.0.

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
- `backend/weightspace/adapters.py`: what the core asks of a model, the 2D MLP and any file of weights.
- `backend/weightspace/weights.py`, `recognise.py`, `generic.py`, `imports.py` and `package.py`: read and write a file of weights, recognise its layers, and open, import and package models.
- `backend/weightspace/card.py`: the card of a network (`model.toml`). The 2D MLP is converted to one in memory.
- `backend/weightspace/network.py`: the network of a card, from its layers or from a `.py`.
- `backend/weightspace/datasets.py`, `measuring.py`, `bench.py`, `runner.py` and `remote.py`: measure it, here, in a process or by a server.
- `backend/weightspace/evaluations.py`: the library of evaluations.
- `backend/weightspace/results.py`: the shape of a result and how two are compared.
- `backend/weightspace/llm.py`: connection to the LLMs.
- `backend/weightspace/rounds.py`: rounds and automatic iteration.
- `backend/weightspace/activations.py`: activations by name or by formula.
- `backend/weightspace/i18n.py` and `frontend/src/i18n.ts`: English and Catalan.
- `backend/scripts/recipe.py`: trains models for scripts and tests. The app does not use it.
- `data/`: models, versions and proposals. Not pushed to Git.

## License

[Apache License 2.0](LICENSE). Copyright 2026 NarcisPlan16.
