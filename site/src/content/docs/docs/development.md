---
title: "Development"
---

## Tests

```powershell
cd backend
python -m pytest -n auto
```

The tests cover the backend. The interface is checked with `npm run build`, which includes type checking, and with a script that walks through it in Chrome: editing, evaluating, saving and opening large models. It calls no LLM. From the root of the project, with the interface built:

```powershell
pip install playwright
python frontend/tests/check_ui.py --data C:\temp\weightspace-check
$env:WEIGHTSPACE_DATA = "C:\temp\weightspace-check"   # then start the backend from this terminal
python frontend/tests/check_ui.py http://localhost:8000  # from another one
```

Two more scripts check parts of the interface in the browser: `frontend/tests/check_views.py` (the views and the example of a neuron; no backend needed) and `frontend/tests/check_measures.py` (measuring any network, with a made-up backend). Each one says at the top how to run it.

Every pull request runs the tests, walks through the interface and builds it and the website (`Tests` workflow).

## Interface with hot reload

With the backend on port 8000:

```powershell
cd frontend
npm ci
npm run dev
```

Vite forwards `/api` to the backend.

## Trial with a real LLM

`backend/scripts/llm_trial.py` trains a 2-256-256-256-1 MLP, breaks three copies of it in known ways and asks Claude to repair them, once with every weight in the request and once with queries and trials. It trains with `backend/scripts/recipe.py`, which the app does not use. It spends API credit, so it asks for a cap:

```powershell
.venv\Scripts\python backend\scripts\llm_trial.py --estimate     # request sizes; nothing is sent
.venv\Scripts\python backend\scripts\llm_trial.py --max-usd 20
```

It reads the key from `.secrets`, writes to `data/trial/` and can be run again without repeating what is done. With `--protocol name` it uses the [protocol](/weightspace-lab/docs/protocols/) in `data/protocols/name`, to compare it with the default one.

`backend/scripts/broken_models.py` makes the three faults on their own. Both scripts also take any network the app can measure, with `--model-file`: a file of weights with its card, or a folder. It is damaged on copies, in `data/trial-<name>/`:

```powershell
.venv\Scripts\python backend\scripts\llm_trial.py --model-file data\models\sensor-autoencoder --metric far --estimate
```

`--evaluation FOLDER` uses another evaluation than the one of the card. `--metric` is the one the faults make worse and the LLM is asked to improve; every other metric is reported too. In `broken_models.py`, `--loss` says how much worse it must get.

## Versions and releases

Versions are `0.x.y`. `x` goes up with new features or changes that break the format of exported models, of `data/` or of `llm.json`; `y` with fixes. `1.0.0` waits until those formats are stable.

The number is `__version__` in `backend/weightspace/__init__.py`, repeated in `frontend/package.json` and `package-lock.json` (a test checks that they match). The app shows it, and saved versions, exported models and proposals record it in `app_version`.

To release, change the number through a pull request and then tag `main`:

```powershell
git switch main; git pull
git tag v0.1.0
git push origin v0.1.0
```

The `Release` workflow runs the tests, builds the interface and publishes the release with its zip and notes generated from the pull requests.

## Conventions

- Everything the user sees, in English and Catalan: `tr(en, ca)` in the backend and `t(en, ca)` in the interface. Decimal point in English and comma in Catalan, and a typographic minus sign.
- Code, comments, tests and LLM instructions, in English.
- Every change to the website goes in both languages: `site/src/content/docs` and `site/src/content/docs/ca`.
- WCAG 2.1 AA and full keyboard use.
- No information by colour alone: better and worse are also stated in text.
- Text from the LLM is never executed.
- The original is not modified.

The tests run in Catalan (`tests/conftest.py`); `tests/test_i18n.py` checks the language switch.

The visual system is in `DESIGN.md` and the product definition in `PRODUCT.md`, in the repository.
