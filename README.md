# WeightSpace Lab

Explora els pesos d'un model, modifica'ls a mà o amb un LLM i mesura què millora i què empitjora. Cada edició és una versió reversible i l'original no es toca mai.

Aquesta primera versió treballa amb un MLP de classificació 2D.

## Engegar-lo

Cal Python 3.11 o posterior. A PowerShell, des d'aquesta carpeta:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
cd backend
python -m uvicorn --factory weightspace.app:create_app --port 8000
```

Obre http://localhost:8000. La primera vegada, l'aplicació t'ofereix entrenar l'MLP d'exemple.

El backend serveix la interfície de `frontend/dist`. Si no hi és, genera-la amb `npm ci` i `npm run build` dins de `frontend` (cal Node 20.19 o posterior).

## Connectar un LLM

Les claus van al fitxer `.secrets`, a l'arrel del projecte. Git l'ignora i no arriba mai al navegador. Crea'l a partir de l'exemple i omple-hi les que facis servir:

```powershell
Copy-Item .secrets.example .secrets
notepad .secrets
```

Una variable d'entorn amb el mateix nom té preferència sobre el fitxer. El fitxer és text sense xifrar: no el comparteixis.

**Claude.** Escriu la clau a `ANTHROPIC_API_KEY`.

Els models de la llista són els que l'API ofereix a la teva clau.

**Effort.** Al costat del model es tria quant ha de raonar. Amb Claude surten els nivells que declara cada model; amb Ollama i els servidors compatibles amb l'API d'OpenAI, baix, mitjà i alt (s'envien com a `reasoning_effort`, i no tots els models l'admeten). Amb «Per defecte» no s'envia res.

**Ollama.** Si està en marxa a `localhost:11434`, els models descarregats surten sols.

**Altres servidors compatibles amb l'API d'OpenAI.** Copia `llm.example.json` a `llm.json`, edita'l i reinicia el backend. `key_env` és el nom de la clau dins de `.secrets`, no la clau.

Amb un proveïdor extern, l'aplicació ensenya la petició completa i no l'envia fins que ho confirmes (en mode automàtic, confirmes la primera i els límits). L'LLM rep els pesos i dades de validació, mai les de prova.

## Iterar amb l'LLM

- **Ronda a ronda.** Quan el pegat està avaluat, la petició següent explica a l'LLM què ha arreglat i què ha espatllat. Cada ronda avaluada queda en una llista i es pot recuperar.
- **Automàtic.** Defineixes una mètrica principal i, si vols, més condicions. L'aplicació proposa i avalua sola fins que es compleixen totes a validació. El millor pegat queda en esborrany: desar-lo és cosa teva.

**Criteris.** Amb l'MLP 2D pots combinar la precisió, els encerts de cada classe, la pèrdua (entropia creuada) i el màxim de punts espatllats respecte de la versió de partida. El millor pegat és el que compleix més condicions; si empaten, decideix la mètrica principal.

**Quan s'atura.** Tots els controls són al formulari i un camp buit vol dir sense límit:

| Control | Per defecte |
|---|---|
| Rondes | 10 |
| Temps total | sense límit |
| Cost | sense límit |
| Rondes seguides sense millorar | sense límit |
| Propostes no vàlides seguides | 2 |
| Errors seguits de l'API | 1 |
| Espera per resposta | 5 min |

Cal posar com a mínim rondes, temps o cost. Si toleres més d'un error de l'API, es torna a provar amb una pausa que creix fins a un minut. Una clau o una petició rebutjada atura sempre.

**Mida de la resposta.** En tots dos modes pots triar els tokens màxims per resposta (amb Claude, 64.000 per defecte o el màxim del model si és més baix) i els canvis màxims per pegat (64 per defecte). El raonament també gasta tokens. Amb un effort alt, apuja també l'espera per resposta. Els models de més de 4.000 paràmetres encara no es poden enviar a l'LLM.

El cost és una estimació a partir dels tokens que informa l'API i dels preus del formulari. Amb Claude, l'aplicació retalla la resposta màxima perquè una ronda no superi el que queda, i compta pel màxim les respostes que es tallen a mitges. Amb altres proveïdors només ho pot comprovar entre rondes i l'última pot passar-se. Una petició interrompuda es pot cobrar sense sortir al cost que es mostra. Per tenir un topall segur, posa també un límit de despesa al compte del proveïdor.

La iteració viu a la memòria del backend: continua si tanques la pàgina, però no si l'atures.

## Desenvolupament

```powershell
cd backend; python -m pytest            # tests
cd frontend; npm ci; npm run dev        # interfície amb recàrrega, amb el backend al port 8000
```

- `backend/weightspace/store.py`: nucli comú (pegats i versions).
- `backend/weightspace/adapters.py`: el que és propi de cada família de models. L'autoencoder FDD hi serà un altre adaptador.
- `backend/weightspace/llm.py`: connexió amb els LLM.
- `backend/weightspace/rounds.py`: rondes i iteració automàtica.
- `data/`: models i versions. No es puja a Git.
