# <picture><source media="(prefers-color-scheme: dark)" srcset="logo/logo-horitzontal-fosc.svg"><img src="logo/logo-horitzontal.svg" alt="WeightSpace Lab" height="56"></picture>

[English](README.md) · **Català**

Explora els pesos d'un model, modifica'ls a mà o amb un LLM i mesura què millora i què empitjora. Cada edició és una versió reversible i l'original no es toca mai.

També pots demanar a l'LLM una altra arquitectura, entrenar-la aquí i comparar-la amb l'actual.

Aquesta primera versió treballa amb un MLP de classificació 2D.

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

Amb un proveïdor extern, l'aplicació ensenya la petició completa i no l'envia fins que ho confirmes (en mode automàtic, confirmes la primera i els límits). L'LLM rep dades de validació, mai les de prova. Els pesos només s'envien quan li demanes canvis de pesos.

## Iterar amb l'LLM

- **Ronda a ronda.** Quan la millora està avaluada, la petició següent explica a l'LLM què ha arreglat i què ha espatllat. Cada ronda avaluada queda en una llista i es pot recuperar.
- **Automàtic.** Defineixes una mètrica principal i, si vols, més condicions. L'aplicació proposa i avalua sola fins que es compleixen totes a validació. La millor ronda queda en esborrany: desar-la és cosa teva.
- **Protocols.** Tu decideixes què rep l'LLM i com es llegeix la seva resposta, amb una plantilla de text i, si cal, Python. Consulta [Protocols d'intercanvi amb l'LLM](site/src/content/docs/ca/docs/protocols.md).

**Sense repetir.** L'historial que rep l'LLM diu quins canvis s'han provat a cada ronda. Si el conjunt que s'avaluaria (amb els canvis fets a mà i sense els desmarcats) ja s'ha provat, amb els 4 decimals que veu l'LLM, o no canvia cap pes, la proposta no és vàlida i no s'avalua. Només es compara amb les rondes que el backend encara té a la memòria: si es reinicia, les anteriors no compten.

**Registre.** Cada resposta de l'LLM, vàlida o no, queda a `data/proposals` amb la petició, la resposta literal, l'error si n'hi ha i els resultats de validació de tot el que se n'ha avaluat o entrenat. Mai res de la prova. La resposta es pot llegir a les versions desades.

**Criteris.** Amb l'MLP 2D pots combinar la precisió, els encerts de cada classe, la pèrdua (entropia creuada) i el màxim de punts espatllats respecte de la versió de partida. La millor ronda és la que compleix més condicions; si empaten, decideix la mètrica principal.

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

## Demanar una arquitectura

A la pestanya «Proposta», tria **Arquitectura** en lloc de **Pesos**. Funciona ronda a ronda i en automàtic.

- **Millora l'actual.** L'LLM rep l'arquitectura i els seus errors, i proposa pocs canvis cada vegada (2 per defecte).
- **Fes-ne una de nova.** Sense base, l'LLM no sap quina és l'arquitectura actual. Amb base (un model desat o una d'escrita a mà), la rep com a referència i se'n pot allunyar.

**Com es compara.** La proposta i la referència (la base o, si no n'hi ha, l'arquitectura actual) s'entrenen des de zero amb la mateixa configuració i les mateixes llavors. Només surt «Millor» o «Pitjor» si els rangs d'encerts no se solapen i els punts arreglats i espatllats no s'expliquen per l'atzar (prova de signes, p < 0,05). Si no, és un empat. Es mostra la llavor mediana, no la millor.

**Quina és la millor, en automàtic.** Primer compta complir més criteris. Entre les que en compleixen els mateixos, es busca la de millor mètrica principal i, de totes les que hi empaten, es queda la que té menys paràmetres (i, si cal, menys capes). La referència també hi entra: una proposta més petita que hi empati compta com a millora. Amb una sola llavor no es pot saber si hi ha empat i mana la mètrica.

**Simplificar sense perdre rendiment.** En automàtic, «Simplifica sense perdre rendiment» omple dos criteris, editables: una reducció de paràmetres del 50 % o més i una precisió perduda d'1 punt percentual o menys. Tots dos es mesuren respecte de la referència, entrenada igual. La precisió perduda és la diferència entre les mitjanes de les llavors, i val 0 si la proposta encerta més. En lloc dels paràmetres pots triar les operacions per predicció: un producte i una suma per pes, més les de les activacions (una per a cada activació amb nom, i les que surtin escrites en una fórmula). És una estimació del cost, no un temps mesurat. Si cap proposta no manté el rendiment, es queda la referència. Deixa la reducció com a mètrica principal: així, entre les que mantenen el rendiment, guanya la que més redueix.

**Mida màxima.** 8 capes ocultes, 256 neurones per capa i 4.000 paràmetres, tot editable. Un camp buit vol dir sense límit, amb un topall d'un milió de paràmetres.

**Quan para l'entrenament.**

| Camp | Per defecte |
|---|---|
| Llavors | 5 |
| Passos màxims | 3.000 |
| Passos sense millorar | 500 (buit: no para sol) |
| Mira | pèrdua (o encerts) |
| Millora mínima | 0,0001 |
| Punts d'entrenament separats per decidir-ho | 80 |

**Activacions.** Cada capa té la seva: un nom de PyTorch (`tanh`, `gelu`, `silu`, `mish`…) o una fórmula amb `x`, com `x * sigmoid(1.5 * x)`. Les fórmules admeten nombres, `+ - * / **`, parèntesis i `exp log sqrt abs sin cos tanh sigmoid relu erf softplus min max`. Es llegeixen com a matemàtiques i no s'executa mai cap codi de l'LLM.

**Desar.** L'arquitectura es desa com un model nou a `data/models`, amb l'origen anotat, i llavors es mesura la prova. El model de partida no canvia, i els seus canvis de pesos no passen al nou. Fins que no la desis, el resultat viu a la memòria del backend: si el reinicies, cal tornar-la a entrenar.

## Exportar un model

«Exporta» baixa la versió triada com un model complet (format `weightspace-mlp-2d-2`): mides, activacions, pesos i dades. Per tornar-lo a obrir, copia el fitxer a `data/models` i recarrega la pàgina. La versió exportada n'és l'«Original». L'origen d'una arquitectura només es conserva si exportes l'original.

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
- `backend/weightspace/adapters.py`: el que és propi de cada família de models. L'autoencoder FDD hi serà un altre adaptador.
- `backend/weightspace/llm.py`: connexió amb els LLM.
- `backend/weightspace/rounds.py`: rondes i iteració automàtica.
- `backend/weightspace/architecture.py`, `activations.py`, `training.py`: arquitectures, activacions i entrenament.
- `backend/weightspace/arch_rounds.py`: rondes i iteració automàtica d'arquitectures.
- `data/`: models, versions i propostes. No es puja a Git.

## Llicència

[Apache License 2.0](LICENSE). Copyright 2026 NarcisPlan16.
