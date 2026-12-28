# <picture><source media="(prefers-color-scheme: dark)" srcset="logo/logo-horitzontal-fosc.svg"><img src="logo/logo-horitzontal.svg" alt="WeightSpace Lab" height="56"></picture>

[English](README.md) · **Català**

Explora els pesos d'un model, modifica'ls a mà o amb un LLM i mesura què millora i què empitjora. Cada edició és una versió reversible i l'original no es toca mai.

Obre qualsevol fitxer de pesos de PyTorch (`.pt`, `.pth`, `.safetensors`) per explorar-lo, editar-lo, comparar-lo i exportar-lo: consulta [Obre la teva xarxa](site/src/content/docs/ca/docs/open-your-network.md). També executa i mesura la teva xarxa, amb les teves dades, el teu `evaluation.py` o el teu servidor: consulta [Mesura la teva xarxa](site/src/content/docs/ca/docs/measure-your-network.md). El codi d'una xarxa o d'una avaluació no està aïllat: executa només codi del qual et refiïs.

L'aplicació i el [lloc web](site/) són en anglès i en català, amb l'anglès per defecte. A l'aplicació, l'idioma es tria a la capçalera: comença en català si el navegador ho està, es recorda i canviar-lo no fa perdre l'esborrany. Les explicacions de l'LLM surten en l'idioma triat.

## Engegar-lo

Cada [release](https://github.com/NarcisPlan16/weightspace-lab/releases) porta un zip amb la interfície ja generada. També pots clonar el repositori.

Cal Python 3.11 o posterior. A PowerShell, des d'aquesta carpeta:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
cd backend
python -m uvicorn --factory weightspace.app:create_app --port 8000
```

Obre http://localhost:8000. La primera vegada, l'aplicació t'ofereix obrir l'MLP d'exemple, que ja ve entrenat.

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

Amb un proveïdor extern, l'aplicació ensenya la petició completa i no l'envia fins que ho confirmes (en mode automàtic, confirmes la primera i els límits). L'LLM rep dades de validació, mai les de prova.

## Iterar amb l'LLM

Funciona amb l'MLP 2D i amb qualsevol xarxa que es mesuri: [Porta la teva xarxa](site/src/content/docs/ca/docs/bring-your-own-network.md) és un exemple sencer, i [què s'envia](site/src/content/docs/ca/docs/iterate-with-llm.md) diu què surt del teu ordinador.

- **Ronda a ronda.** Quan la millora està avaluada, la petició següent explica a l'LLM què ha arreglat i què ha espatllat. Cada ronda avaluada queda en una llista i es pot recuperar.
- **Automàtic.** Defineixes una mètrica principal i, si vols, més condicions. L'aplicació proposa i avalua sola fins que es compleixen totes a validació. La millor ronda queda en esborrany: desar-la és cosa teva. Necessita una mesura. D'una xarxa que no es mesura, l'LLM proposa ronda a ronda i ningú no n'ha mesurat l'efecte.
- **Protocols.** Tu decideixes què rep l'LLM i com es llegeix la seva resposta, amb una plantilla de text i, si cal, Python. Consulta [Protocols d'intercanvi amb l'LLM](site/src/content/docs/ca/docs/protocols.md).

**Sense repetir.** L'historial que rep l'LLM diu quins canvis s'han provat a cada ronda. Si el conjunt que s'avaluaria (amb els canvis fets a mà i sense els desmarcats) ja s'ha provat, amb els 4 decimals que veu l'LLM, o no canvia cap pes, la proposta no és vàlida i no s'avalua. Només es compara amb les rondes que el backend encara té a la memòria: si es reinicia, les anteriors no compten.

**Registre.** Cada resposta de l'LLM, vàlida o no, queda a `data/proposals` amb la petició, la resposta literal, l'error si n'hi ha i els resultats de validació de tot el que se n'ha avaluat. Mai res de la prova. La resposta es pot llegir a les versions desades.

**Criteris.** Pots combinar qualsevol mètrica de l'avaluació, sigui millor més alta o més baixa, i un màxim d'exemples espatllats respecte de la versió de partida. Amb l'MLP 2D són la precisió, els encerts de cada classe, la pèrdua (entropia creuada) i els punts espatllats. La millor ronda és la que compleix més condicions; si empaten, decideix la mètrica principal.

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

**Mida de la resposta.** En tots dos modes pots triar els tokens màxims per resposta (amb Claude, 64.000 per defecte o el màxim del model si és més baix) i els canvis màxims per proposta (64 per defecte). El raonament també gasta tokens. Amb un effort alt, apuja també l'espera per resposta. Una petició que no cap al context de l'LLM es rebutja abans d'enviar-la.

El cost és una estimació a partir dels tokens que informa l'API i dels preus del formulari. Amb Claude, l'aplicació retalla la resposta màxima perquè una ronda no superi el que queda, i compta pel màxim les respostes que es tallen a mitges. Amb altres proveïdors només ho pot comprovar entre rondes i l'última pot passar-se. Una petició interrompuda es pot cobrar sense sortir al cost que es mostra. Per tenir un topall segur, posa també un límit de despesa al compte del proveïdor.

La iteració viu a la memòria del backend: continua si tanques la pàgina, però no si l'atures.

## Exportar un model

D'una xarxa pròpia, «Exporta» baixa un paquet: un `.zip` amb la fitxa, els pesos de la versió, el codi i l'avaluació. La resta d'aquest apartat és sobre l'MLP 2D.

«Exporta» baixa la versió triada com un model complet (format `weightspace-mlp-2d-2`): mides, activacions, pesos i dades. Per tornar-lo a obrir, copia el fitxer a `data/models` i recarrega la pàgina. La versió exportada n'és l'«Original».

Els models creats a partir d'una proposta d'arquitectura amb la versió 0.3.0 o anterior s'obren igual, i la pestanya «Proposta» en mostra l'origen (una exportació només el conserva si és de l'original). Les propostes d'arquitectura antigues continuen al registre; per demanar arquitectures, fes servir la versió 0.3.0.

**El fitxer porta les dades**, també els punts de prova, perquè sense elles no es pot avaluar. Tingues-ho present abans de compartir-lo.

Els pesos són a `state`:

```python
import torch

model = torch.load("mlp-2d-v2.pt", weights_only=True)
model["state"]["capa1.weight"]  # els pesos
model["exported"]               # d'on surt: model, versió i data
```

## Desenvolupament

```powershell
cd backend; python -m pytest -n auto    # tests
cd frontend; npm ci; npm run dev        # interfície amb recàrrega, amb el backend al port 8000
```

- `backend/weightspace/store.py`: nucli comú (millores i versions).
- `backend/weightspace/adapters.py`: el que el nucli demana a un model, l'MLP 2D i qualsevol fitxer de pesos.
- `backend/weightspace/weights.py`, `recognise.py`, `generic.py`, `imports.py` i `package.py`: llegir i escriure un fitxer de pesos, reconèixer-ne les capes, i obrir, importar i empaquetar models.
- `backend/weightspace/card.py`: la fitxa d'una xarxa (`model.toml`). L'MLP 2D es converteix en una fitxa en memòria.
- `backend/weightspace/network.py`: la xarxa d'una fitxa, a partir de les capes o d'un `.py`.
- `backend/weightspace/datasets.py`, `measuring.py`, `bench.py`, `runner.py` i `remote.py`: mesurar-la, aquí, en un procés o amb un servidor.
- `backend/weightspace/evaluations.py`: la biblioteca d'avaluacions.
- `backend/weightspace/results.py`: la forma d'un resultat i com se'n comparen dos.
- `backend/weightspace/llm.py`: connexió amb els LLM.
- `backend/weightspace/rounds.py`: rondes i iteració automàtica.
- `backend/weightspace/activations.py`: activacions per nom o per fórmula.
- `backend/weightspace/i18n.py` i `frontend/src/i18n.ts`: anglès i català.
- `backend/scripts/recipe.py`: entrena models per als scripts i els tests. L'aplicació no el fa servir.
- `data/`: models, versions i propostes. No es puja a Git.

## Llicència

[Apache License 2.0](LICENSE). Copyright 2026 NarcisPlan16.
