---
title: "Installation"
---

## Requirements

- Python 3.11 or later.
- Node 20.19 or later, only if the interface has to be built.

## Get it

Download the `weightspace-lab-v….zip` file of a version from [Releases](https://github.com/NarcisPlan16/weightspace-lab/releases) and unzip it. It comes with the interface built, so you do not need Node.

You can also clone the repository, which has the latest changes. These pages describe what is in `main`, which may be ahead of the latest release.

## Run it

In PowerShell, from the folder of the project:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
cd backend
python -m uvicorn --factory weightspace.app:create_app --port 8000
```

Open http://localhost:8000. The backend only accepts `localhost` and `127.0.0.1`.

The backend serves the interface from `frontend/dist`. If it is not there, build it and restart the backend:

```powershell
cd frontend
npm ci
npm run build
```

## First model

WeightSpace Lab does not train: models come already trained. The first time, the app offers to open the example MLP: 2-8-8-1 with `tanh`, 105 parameters, on synthetic two-moons data. Its training was stopped early on purpose, to leave room for improvement.

If you already have a 2D MLP saved by WeightSpace Lab, copy it to `data/models` and reload the page.

For a network of your own, see [Open your network](/weightspace-lab/docs/open-your-network/).

## Connect an LLM

Keys go in the `.secrets` file, at the root. Git ignores it and it never reaches the browser.

```powershell
Copy-Item .secrets.example .secrets
notepad .secrets
```

An environment variable with the same name takes precedence. The file is unencrypted text: do not share it.

| Provider | Setup |
|---|---|
| Claude | `ANTHROPIC_API_KEY` in `.secrets`. |
| Ollama | If it is running on `localhost:11434`, its models show up on their own. |
| Compatible with the OpenAI API | Copy `llm.example.json` to `llm.json`, edit it and restart the backend. `key_env` is the name of the key inside `.secrets`, not the key. |

If you create `llm.json`, it replaces the default list: keep the Claude and Ollama entries in it if you want them.

## Local data

Everything is saved in `data/` (not pushed to Git). The `WEIGHTSPACE_DATA` variable lets you pick another folder.

| Folder | Contents |
|---|---|
| `data/models` | Models: `.pt`, `.pth` or `.safetensors` files, their cards and folders with a `model.toml`. |
| `data/versions` | Saved versions of each model, as JSON, and in `measures/` what was measured later. |
| `data/evaluations` | One folder for each evaluation, with its data if it was copied. |
| `data/allowed.json` | The servers you let each model's weights be sent to. |
| `data/proposals` | What was sent to each LLM, what it replied and what was measured. |
| `data/drafts` | Whole matrices that an LLM proposed and are not in any version. |
| `data/settings.json` | What you chose in **Settings**. |
