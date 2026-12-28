---
title: "Mesura la teva xarxa"
---

WeightSpace Lab pot executar una xarxa oberta d'un fitxer de pesos i mesurar-la: l'original, cada millora i cada versió. Li calen dues coses. La xarxa s'ha de poder calcular, a partir de la [fitxa](/weightspace-lab/ca/docs/open-your-network/) o d'un [`network.py`](/weightspace-lab/ca/docs/open-your-network/#networkpy). I li cal una **avaluació**, que diu què ha de donar la xarxa. L'avaluació feta per un [servidor](#un-servidor-lendpoint) és l'excepció: el servidor calcula la xarxa pel seu compte.

## Tria una avaluació

Al panell d'avaluació, prem **Tria una avaluació** (o **Avaluacions** si el model ja en té una). El diàleg llista les teves avaluacions, cadascuna amb **Fes-la servir**, **Edita**, **Duplica**, **Descarrega** i **Esborra**. Una avaluació és una carpeta de `data/evaluations` amb un `evaluation.toml`, i la poden fer servir diversos models.

**Avaluació nova** té tres maneres de fer-ne una:

- **Fitxers**: un fitxer de dades, el teu `evaluation.py` o un `.zip`. Es copien a la carpeta de l'aplicació.
- **Dades per ruta**: la ruta completa d'un fitxer de dades que es queda on és.
- **Servidor**: l'adreça d'un servidor que mesura.

### Les avaluacions incorporades

Amb un fitxer de dades i sense codi, tria una **Tasca**:

| Tasca | Què dona la xarxa | Mètriques |
|---|---|---|
| Classificació | Un valor per exemple (classe 1 si la probabilitat arriba a 0,5, o al **Llindar**) o una puntuació per classe. `y` és la classe, un enter a partir de 0, o un text en un `.csv` o `.npz`. | Precisió, encerts de cada classe (si n'hi ha 10 com a màxim), pèrdua (entropia creuada) i exemples espatllats. |
| Regressió | Números amb la forma de `y`. | Error quadràtic mitjà, error absolut mitjà i R². |
| Reconstrucció | Números amb la forma de `x`, o de `y` si n'hi ha. | Error de reconstrucció, quadràtic i absolut. |

Per detectar fallades, tria **Reconstrucció**, escriu un **Llindar** i marca **Els objectius diuen quins exemples són defectuosos**. Aleshores `y` és una etiqueta (0 és normal), l'objectiu de la xarxa és `x`, un exemple amb un error quadràtic mitjà per sobre del llindar fa saltar l'alarma, i també tens les fallades detectades (FDR), les falses alarmes (FAR) i els exemples espatllats.

### El fitxer de dades

Un fitxer `.npz`, `.csv` o `.pt` amb aquestes taules, una fila per exemple:

| Taula | Què té |
|---|---|
| `x` | Les entrades. Obligatòria. |
| `y` | Els objectius o les classes. |
| `group` | Un nom o número: els exemples del mateix grup van junts, com ara les mostres d'una mateixa execució. |
| `split` | `val` o `test` per a cada exemple. |

En lloc de `split` pots fer servir sufixos: `x_val`, `y_val`, `group_val`, `x_test`, `y_test`. Un `.csv` necessita capçalera; `split` i `group` són columnes opcionals, tu dius les **Columnes objectiu** i totes les altres són entrades. Un `.pt` porta un diccionari de tensors. No s'accepten taules d'objectes de Python.

Aquest script escriu `weights.pt` i `data.npz` per a la CNN petita d'[Obre la teva xarxa](/weightspace-lab/ca/docs/open-your-network/#networkpy). Executa'l a la carpeta de `network.py`. Els pesos i les classes són aleatoris, així que les xifres no volen dir res; només serveix per provar els passos.

```python title="make.py"
import numpy as np
import torch

from network import build

torch.manual_seed(0)
torch.save(build().state_dict(), "weights.pt")

rng = np.random.default_rng(0)
x = rng.normal(size=(300, 1, 8, 8)).astype("float32")
y = rng.integers(0, 3, 300)
split = np.array(["val"] * 200 + ["test"] * 100)
np.savez("data.npz", x=x, y=y, split=split)
```

## evaluation.py

Quan les tres tasques no són prou, escriu un `evaluation.py`. Va a la carpeta de l'avaluació, i l'afegeixes a **Fitxers** juntament amb les dades.

```python title="evaluation.py"
METRICS = [Metric("accuracy", "Accuracy", unit="%", better="max", min=0, max=100)]


def evaluate(net, data, ctx):
    predicted = net(data.x).argmax(1)
    ok = predicted == data.y
    examples = [{"id": i, "ok": o, "output": p} for i, o, p in zip(data.ids, ok.tolist(), predicted.tolist())]
    return Result({"accuracy": ok.float().mean().item() * 100}, examples=examples)


def loss(output, data):
    return torch.nn.functional.cross_entropy(output, data.y, reduction="sum")
```

| Nom | Què és |
|---|---|
| `METRICS` | Obligatori. Una llista de `Metric(id, label, unit, better, min, max, integer)`. `better` és `max` o `min`. `label` i `unit` són un text o `{"en": ..., "ca": ...}`. |
| `evaluate(net, data, ctx)` | Obligatòria. `net(x)` dona la sortida sense gradient. Torna un `Result(metrics, examples, views)` o un diccionari de mètriques. |
| `loss(output, data)` | Opcional. Sumada sobre els exemples. Amb ella, l'LLM pot demanar quines neurones pesen més en l'error. |
| `load(ctx)` | Opcional. Torna el diccionari de taules, en lloc d'un fitxer de dades. |

- `data` té només els exemples demanats: `data.x`, `data.y`, `data.group`, `data.ids` (la posició de cadascun dins la seva part) i `data["nom"]` per a les altres taules del fitxer amb una fila per exemple.
- `ctx` té `ctx.folder`, `ctx.options` (la taula `[options]` d'`evaluation.toml`), `ctx.split`, `ctx.part` i `ctx.progress(0..1)`.
- `Metric`, `Result`, `torch` i `np` ja hi són. `from weightspace_eval import Metric, Result` també funciona.
- Si el codi desa fitxers per reaprofitar-los, que ho faci en una carpeta `cache` dins la seva. Qualsevol altre fitxer de la carpeta compta com a part de l'avaluació: si canvia, els resultats anteriors queden a part.
- Si tots els exemples tenen `ok`, l'aplicació hi afegeix la mètrica d'**exemples espatllats**.

S'executa en un procés a part amb un temps màxim, 600 s per defecte (**Temps màxim d'una mesura**). Llegeix [Seguretat](#seguretat).

### Què s'explica dels exemples a l'LLM

Quan [iteres amb un LLM](/weightspace-lab/ca/docs/iterate-with-llm/), l'aplicació descriu alguns exemples un per un. Si una llista no és el que ajuda, afegeix `describe(data, result, ctx)` a l'`evaluation.py` i torna un text. Afegeix això al de dalt:

```python title="evaluation.py"
def describe(data, result, ctx):
    mixed = {}
    for true, x in zip(data.y.tolist(), result["examples"]):
        if not x["ok"]:
            mixed[true, x["output"]] = mixed.get((true, x["output"]), 0) + 1
    lines = [f"- class {a} taken for class {b}: {n} examples" for (a, b), n in sorted(mixed.items(), key=lambda p: -p[1])]
    return "\n".join(["Mistakes in the exploration half:", *lines])
```

Amb les dades de `make.py`, la petició diu:

```text
Validation with the starting weights: accuracy 32.5.
65 correct out of 200 examples.
Mistakes in the exploration half:
- class 1 taken for class 2: 29 examples
- class 0 taken for class 2: 22 examples
- class 2 taken for class 1: 7 examples
- class 0 taken for class 1: 5 examples
- class 2 taken for class 0: 3 examples
- class 1 taken for class 0: 3 examples
```

- `data` i `result` són dels pesos de partida sobre els exemples que es poden explicar: la meitat d'exploració, o tota la validació si no hi ha meitats. `result` té `metrics` i, si `evaluate` els dona, `examples`. `ctx` és com a `evaluate`.
- El text substitueix la llista d'exemples i les xifres per grup. Les xifres de les mètriques hi continuen, i després d'una millora l'LLM encara rep els exemples arreglats i espatllats, amb la seva línia. Un protocol en Python continua rebent `ctx.examples`.
- 20 000 caràcters com a màxim; la resta es talla.
- Si falla o no torna un text, se t'explica per què i l'LLM rep els exemples de sempre.

:::caution
**El que torna `describe` s'envia a l'LLM**, que pot ser un servei extern. L'aplicació no ho filtra. No hi posis res que no pugui sortir del teu ordinador, i no hi llegeixis dades de prova ni altres fitxers.
:::

## Un servidor: l'endpoint

Si la mesura s'ha de fer en un altre lloc, com ara en una màquina amb GPU o en la que té les dades, escriu un servidor. Crea l'avaluació amb **Servidor**, amb l'**Adreça del servidor** i, si demana clau, el **Nom de la clau**: la clau va al fitxer `.secrets` o en una variable d'entorn amb aquest nom.

L'aplicació parla aquest protocol, amb `Authorization: Bearer <clau>` si n'hi ha. No segueix redireccions.

| Petició | Què és |
|---|---|
| `GET {url}/info` | `{"format": 1, "name", "version", "metrics": [...], "splits": ["val"] o ["val", "test"], "parts": true o false, "models": [SHA-256 dels fitxers de pesos que ja té]}`, i opcionalment `"sizes": {"val": 200}`. |
| `POST {url}/jobs` | `{"format": 1, "kind": "evaluate", "model": {"name", "sha256"}, "split", "part": null, "explore" o "confirm", "weights": "full" o "changed"}`. Respon `{"id"}`. |
| `PUT {url}/jobs/{id}/weights` | El cos és safetensors: tots els tensors, o només els canviats si `/info` llista el SHA-256 del model. |
| `GET {url}/jobs/{id}` | `{"status": "queued", "running", "done" o "failed", "progress": 0.4, "result", "error"}`. |
| `DELETE {url}/jobs/{id}` | Cancel·la la feina. |

`metrics` són les definicions de les mètriques, amb els camps de `Metric`. `result` té el [format de resultat](#el-format-de-resultat).

[`backend/scripts/evaluation_server.py`](https://github.com/NarcisPlan16/weightspace-lab/blob/main/backend/scripts/evaluation_server.py) és un servidor complet per copiar. Mesura com reconstrueix un `.npz` una xarxa de capes lineals; necessita torch, numpy i safetensors, i no té meitats. Per provar-lo, fes un autoencoder petit i les seves dades:

```python title="make.py"
import numpy as np
import torch

torch.manual_seed(0)
torch.save({"enc.weight": torch.randn(3, 8) * 0.3, "enc.bias": torch.zeros(3),
            "dec.weight": torch.randn(8, 3) * 0.3, "dec.bias": torch.zeros(8)}, "original.pt")

rng = np.random.default_rng(0)
x = rng.normal(size=(300, 8)).astype("float32")
split = np.array(["val"] * 200 + ["test"] * 100)
np.savez("data.npz", x=x, split=split)
```

```bash
python make.py
python evaluation_server.py --data data.npz --activations tanh,identity --model original.pt
```

Després obre `original.pt` a l'aplicació, crea una avaluació amb l'adreça `http://localhost:9000` i fes-la servir al model. Per demanar clau, defineix `EVALUATION_SERVER_KEY` abans d'engegar el servidor. Només escolta en aquest ordinador si no li passes `--host`.

## El format de resultat

El que torna `evaluate`, el que respon un servidor i el que [importes d'un fitxer](#resultats-mesurats-fora) tenen la mateixa forma:

```json
{"format": 1, "metrics": {"accuracy": 91.5}, "examples": [{"id": 0, "ok": true, "output": 1}]}
```

| Camp | Què té |
|---|---|
| `format` | `1`. Opcional. |
| `metrics` | Obligatori. D'1 a 50 números finits, per id (una lletra o `_` i després lletres, xifres, `_`, `.` o `-`, 40 caràcters com a màxim). Si les mètriques estan declarades, exactament aquestes. `broken` no es pot donar. |
| `examples` | Opcional, 20 000 com a màxim. `id` (obligatori), `ok`, `output`, `error` i `group`. |
| `views` | Opcional, 10 com a màxim. Gràfics i taules, cadascun amb un `kind`. |

| `kind` | Camps (tots accepten també `title`) |
|---|---|
| `table` | `columns`, `rows`. |
| `lines` | `series` de `{name, y}`; opcionalment `x`, `threshold`, `x_label`, `y_label`. |
| `distribution` | `edges`, `series` de `{name, counts}`; opcionalment `threshold`, `x_label`, `y_label`. |
| `confusion` | `labels`, `counts`. |
| `boundary` | `grid`; opcionalment `bounds` i `points` `{x, y}`, tots dos o cap. |

Una vista d'un altre tipus no es dibuixa.

## Mesurar

L'**Original** no es mesura en obrir un model, perquè pot trigar: prem **Mesura**. Una millora es mesura amb **Avalua**, només a validació. En desar una versió es conserva aquest resultat i després es mesura la prova. **Torna a mesurar** repeteix la mesura, i **Cancel·la** l'atura.

Canviar d'avaluació o de xarxa no reescriu els resultats antics. Es conserven a part a **Mesurat amb**, i els resultats mesurats de maneres diferents no es comparen mai.

## Una xifra coneguda

Si saps d'un altre lloc un resultat dels pesos originals, escriu-lo a la **Fitxa**, a **Una xifra que coneixes**: la mètrica, el valor i si era a validació o a prova. A `model.toml`:

```toml
[known]
metric = "accuracy"
value = 91.5
split = "val"
tolerance = 0.01   # relativa, 0,01 per defecte
```

El panell diu si els pesos originals donen el mateix aquí. Si no, potser alguna cosa suposada no és certa, com una activació o com es preparen les dades. Que coincideixi no demostra que tot sigui correcte.

## Resultats mesurats fora

**Afegeix resultats mesurats fora** accepta un fitxer JSON amb el que ha mesurat el teu script:

```json
{"name": "My script", "results": {"val": {"metrics": {"accuracy": 91.5}}, "test": {"metrics": {"accuracy": 90.2}}}}
```

També s'accepta un sol resultat, amb `metrics`: aleshores dius si era de validació o de prova. Els veus a **Mesurat amb**, mai es comparen amb les xifres de l'aplicació i els pots esborrar.

## Meitats, grups i avisos

L'LLM pot aprendre de les dades de les quals se li parla, i l'aplicació en separa dues coses:

- **Prova.** Sense prova no hi ha res que la iteració no hagi vist, i per això surt un avís: una millora mesurada a validació pot no ser real.
- **Dues meitats.** Amb prova i almenys dos exemples (o grups) de validació, la validació es parteix un cop, sempre igual. A les consultes i proves l'LLM en veu una meitat i l'altra decideix.
- **Grups.** Un grup mai és a les dues meitats. Sense `group`, els exemples es donen per independents; si no ho són, com les mostres d'una mateixa execució, les xifres semblen millors del que són. Un grup que és a validació i a prova també fa sortir un avís.

## Canvi de la sortida sense dades

Una xarxa que s'executa però no té avaluació encara pot dir quant mou la sortida una millora: prem **Mira quant canvia la sortida**. L'aplicació dona als pesos originals i als canviats les mateixes 256 entrades generades (números aleatoris, no les teves dades) i ensenya el canvi relatiu i la diferència mitjana i la més gran. No diu si el canvi és millor o pitjor.

## Errors que no són evidents

| Què llegeixes | Què vol dir |
|---|---|
| *La xarxa no es pot calcular amb una entrada de forma …* | Les dades no tenen la forma que rep la xarxa, o el `shape` de la fitxa està malament. |
| *… no encaixa amb el fitxer de pesos* | Els noms o les formes del mòdul de `network.py` no són els del fitxer. Un prefix comú com ara `module.` es tolera. |
| *… no s'havia declarat* o *… hi falta, tot i que s'havia declarat* | El resultat no té exactament les mètriques de `METRICS` o de `/info`. |
| *… no ha acabat en … s* | Puja el **Temps màxim d'una mesura** de l'avaluació. |
| *… ha respost amb una redirecció …* | Escriu l'adreça final a l'avaluació. |
| *… és la clau d'un proveïdor d'LLM* | Fes servir un altre nom per a la clau del servidor. |
| *L'intèrpret de Python … no pot importar …* | Instal·la torch i numpy a l'intèrpret de la fitxa. |

## Seguretat

- **El codi d'un `network.py` o d'un `evaluation.py` no està aïllat.** S'executa amb el teu usuari i pot fer tot el que tu puguis: llegir i esborrar fitxers, fer servir la xarxa. El procés a part només evita que una caiguda o un bucle infinit s'enduguin l'aplicació.
- Quan importes un model o una avaluació amb codi, l'aplicació te'l mostra, i només es desa si prems **Desa i permet el codi**. El que copiïs a mà a `data/` no et demana res. Executa només codi del qual et refiïs.
- Les **claus dels proveïdors d'LLM no s'envien mai a un servidor** de mesura.
- Un servidor rep **els pesos**, el nom del model i el seu SHA-256. Si no és en aquest ordinador, has de prémer **Permet enviar els pesos**, un cop per a cada model i adreça. Abans no s'envia res. Una adreça d'aquest ordinador (`localhost`, `127.0.0.1`) no necessita permís.

## Què no fa

No entrena, no fa servir cap GPU pel teu compte i no sap si les teves dades són representatives ni si la mètrica és la bona.
