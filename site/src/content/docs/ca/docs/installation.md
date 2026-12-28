---
title: "Instal·lació"
---

## Requisits

- Python 3.11 o posterior.
- Node 20.19 o posterior, només si cal generar la interfície.

## Aconseguir-lo

Baixa el fitxer `weightspace-lab-v….zip` d'una versió a [Releases](https://github.com/NarcisPlan16/weightspace-lab/releases) i descomprimeix-lo. Porta la interfície generada, així que no et cal Node.

També pots clonar el repositori, que té els últims canvis. Aquestes pàgines descriuen el que hi ha a `main`, que pot anar per davant de l'última release.

## Engegar-lo

A PowerShell, des de la carpeta del projecte:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
cd backend
python -m uvicorn --factory weightspace.app:create_app --port 8000
```

Obre http://localhost:8000. El backend només accepta `localhost` i `127.0.0.1`.

El backend serveix la interfície de `frontend/dist`. Si no hi és, genera-la i reinicia el backend:

```powershell
cd frontend
npm ci
npm run build
```

## Primer model

WeightSpace Lab no entrena: els models arriben ja entrenats. La primera vegada, l'aplicació ofereix obrir l'MLP d'exemple: 2-8-8-1 amb `tanh`, 105 paràmetres, sobre dades sintètiques de dues llunes. L'entrenament es va aturar aviat a propòsit, perquè hi hagi marge de millora.

Si ja tens un MLP 2D desat per WeightSpace Lab, copia'l a `data/models` i recarrega la pàgina.

Per a una xarxa pròpia, consulta [Obre la teva xarxa](/weightspace-lab/ca/docs/open-your-network/).

## Connectar un LLM

Les claus van al fitxer `.secrets`, a l'arrel. Git l'ignora i no arriba al navegador.

```powershell
Copy-Item .secrets.example .secrets
notepad .secrets
```

Una variable d'entorn amb el mateix nom té preferència. El fitxer és text sense xifrar: no el comparteixis.

| Proveïdor | Configuració |
|---|---|
| Claude | `ANTHROPIC_API_KEY` a `.secrets`. |
| Ollama | Si està en marxa a `localhost:11434`, els models surten sols. |
| Compatible amb l'API d'OpenAI | Copia `llm.example.json` a `llm.json`, edita'l i reinicia el backend. `key_env` és el nom de la clau dins de `.secrets`, no la clau. |

Si crees `llm.json`, substitueix la llista per defecte: deixa-hi també les entrades de Claude i Ollama si les vols.

## Dades locals

Tot es desa a `data/` (no es puja a Git). La variable `WEIGHTSPACE_DATA` permet triar una altra carpeta.

| Carpeta | Contingut |
|---|---|
| `data/models` | Models: fitxers `.pt`, `.pth` o `.safetensors`, les seves fitxes i carpetes amb un `model.toml`. |
| `data/versions` | Les versions desades de cada model, en JSON, i a `measures/` el que s'ha mesurat després. |
| `data/evaluations` | Una carpeta per avaluació, amb les dades si s'hi han copiat. |
| `data/allowed.json` | Els servidors on has permès enviar els pesos de cada model. |
| `data/proposals` | Què s'ha enviat a cada LLM, què ha respost i què se n'ha mesurat. |
| `data/drafts` | Matrius senceres que ha proposat un LLM i que no són a cap versió. |
| `data/settings.json` | El que has triat a **Configuració**. |
