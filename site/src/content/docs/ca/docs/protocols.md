---
title: "Protocols d'intercanvi amb l'LLM"
---

Un protocol decideix què rep l'LLM i com es llegeix la seva resposta. WeightSpace Lab envia el que construeix el protocol, aplica els límits i mesura la proposta.

Els protocols són per a les propostes de pesos, tant ronda a ronda com en automàtic.

Un protocol és una carpeta, `data/protocols/<nom>/`, amb un fitxer de text, `protocol.md`, i opcionalment un fitxer de Python, `protocol.py`. El que es diu **Per defecte** ve amb l'aplicació i no es pot modificar.

## Fes-ne un de propi

1. A la pestanya **Proposta**, sota el proveïdor, el model i l'effort, obre **Veure i gestionar** al costat de **Protocol**. Selecciona **Per defecte** i prem **Duplica**.
2. Edita la còpia. Pots obrir-ne la carpeta a VS Code, o bé prémer **Descarrega**, editar el fitxer i tornar-lo amb **Puja un protocol**.
3. Comprova'l. **Petició exacta** ensenya el que s'enviaria amb la versió oberta i el teu objectiu en una primera ronda, sense millora ni rondes anteriors. A **Prova de lectura**, enganxa una resposta i prem **Comprova la lectura** per veure què canviaria. Cap de les dues coses envia res ni afegeix canvis a la millora.
4. Prem **Fes servir aquest**, o tria'l a **Protocol**, i demana una proposta com sempre.

Els fitxers es tornen a llegir a cada previsualització: desa i prem **Recarrega**, o **Torna-ho a comprovar** després d'un error. Una petició ja preparada conserva el protocol amb què es va fer.

Un protocol sense codi es baixa com un fitxer `.md`. Un amb codi es baixa com un `.zip` amb els dos fitxers. Abans de pujar-ne un amb codi, l'aplicació ensenya el codi i et demana que el permetis. Cada fitxer ha de ser un text UTF-8 d'1 MB com a màxim. Si el nom ja existeix, tries entre substituir aquell protocol o desar-ne una còpia.

## Una plantilla completa

Aquest `protocol.md` demana matrius senceres en lloc de sentències:

```markdown title="protocol.md"
---
name: Whole matrices
description: Sends the weights with 4 figures and asks for whole matrices back.
reply: matrices
---
# System
You edit the weights of a neural network to reach the user's goal.
{{reply_format}}
Change as few matrices as you can. Write summary and reason in {{language}}.

# User
{{task}}

{{weights digits=4}}

{{examples}}

{{best}}

{{last}}

{{discarded}}

{{history rounds=5}}

{{error}}

{{goal}}
```

La capçalera, entre les dues línies `---`, té les opcions. `# System` són les instruccions de sistema i `# User` és el primer missatge. `# User` és obligatori. `# System` és opcional i va primer: si l'escrius després de `# User`, és un error. No hi pot haver text abans.

Cada secció es parteix en blocs per les línies en blanc. Un bloc que queda buit no s'envia: si no hi ha rondes anteriors, `{{history}}` no deixa cap forat. Un bloc amb més text s'envia encara que el camp sigui buit; per tant, no posis títols propis damunt d'un camp que pugui quedar buit.

Els camps se substitueixen una sola vegada, pel nom. Res d'una plantilla s'executa.

## Camps

| Camp | Què dona | Opcions |
|---|---|---|
| `{{task}}` | Què fa la xarxa: entrades, sortides i com es calcula. | |
| `{{weights}}` | Els pesos actuals, com a enters amb una escala per matriu. Amb consultes i proves, si ocupen més tokens que el llindar, un resum de la xarxa. | `digits`, d'1 a 9 (per defecte 3). `only`, noms de paràmetres separats per comes i sense espais, com ara `only=capa2.weight,capa2.bias`. |
| `{{stats}}` | Xifres de cada paràmetre. | |
| `{{influential}}` | Les neurones més influents en els punts mal classificats o, en una xarxa oberta d'un fitxer, en els exemples d'exploració erronis o pitjors. | |
| `{{examples}}` | Xifres de validació i alguns exemples: al MLP 2D, els encerts, els punts mal classificats i una mostra d'encerts. Mira [què s'envia](/weightspace-lab/ca/docs/iterate-with-llm/#què-senvia-a-lllm). | |
| `{{best}}` | La millora avaluada de la qual s'ha de partir, i el seu efecte. Buit a la primera ronda. | |
| `{{last}}` | L'últim intent, si no ha millorat. | |
| `{{discarded}}` | Els pesos que has descartat. | |
| `{{history}}` | Una línia per cada ronda anterior. | `rounds`, quantes com a màxim (per defecte 20). |
| `{{error}}` | Per què l'última resposta no era vàlida. | |
| `{{criteria}}` | Els criteris de la iteració automàtica. Buit ronda a ronda. | |
| `{{goal}}` | L'objectiu que has escrit. En automàtic, els criteris, el millor resultat fins ara i la teva pista. | |
| `{{tools}}` | Les consultes i proves disponibles, una per línia. Buit sense **Pot consultar i provar**. | |
| `{{language}}` | `English` o `Catalan`, l'idioma de la interfície. | |
| `{{max_statements}}` | El màxim de sentències d'una proposta, o `any number of`. És `any number of` en els protocols que l'aplicació no llegeix com a sentències. | |
| `{{reply_format}}` | Les instruccions del format de resposta: sentències o matrius, amb consultes o sense. | |

Un camp o una opció que no existeix és un error que diu la línia.

## Opcions de la capçalera

Cada línia és `opció: valor`. Totes són opcionals.

| Opció | Valors | Per defecte |
|---|---|---|
| `name` | El nom que es veu a l'aplicació. | El nom de la carpeta. |
| `description` | Una línia que es veu a l'aplicació. | Buida. |
| `reply` | `statements` o `matrices`: com llegeix l'aplicació la resposta. | `statements` |
| `tools` | `no`, `optional` o `always`. Amb `always`, **Pot consultar i provar** és obligatori. Amb `no`, s'ignora. | `optional`; `no` si `protocol.py` té `reply` i falta aquesta línia. |
| `schema` | `yes` o `no`. Amb `yes`, una plantilla envia al proveïdor l'esquema JSON de la resposta. `no` és per a servidors o formats que no n'admeten. | `yes` |
| `max_statements` | El màxim de sentències d'una proposta, o `none`. | 256 |
| `max_list` | El màxim de valors de la llista d'una sentència, o `none`. | 64 |
| `max_value` | El valor absolut més gran que una sentència pot deixar en un pes, o `none`. | 100 |

Un tensor de més de dues dimensions demana un índex o un rang a cadascuna, com a `conv.weight[3, :, 0, 0] *= 0.5`.

Els tres límits s'apliquen a les sentències. Una matriu sencera només ha de tenir la forma correcta i valors finits. Quan l'aplicació llegeix sentències, també s'aplica **Canvis màxims per proposta**, i compta el nombre més petit.

## Respostes amb sentències i amb matrius

Amb `reply: statements`, la resposta és aquest JSON:

```json
{"summary": "…", "edits": [{"statement": "capa2.weight[6:8, :] *= 0.5", "reason": "…"}]}
```

Amb `reply: matrices`:

```json
{
  "summary": "…",
  "matrices": [
    {"param": "capa1.bias", "values": [[0.5, -1, 0, 0, 0, 0, 0, 2]], "reason": "…"}
  ]
}
```

Cada entrada substitueix un paràmetre sencer. Amb més de dues dimensions, `values` són llistes imbricades amb la forma completa. Si no, `values` en té les files, amb els nombres finals (no enters amb escala) i la mateixa forma que ara. Un biaix és una sola fila. Un paràmetre només pot sortir una vegada. Una matriu igual a l'actual no compta com a canvi. L'actual té més xifres que les que s'han enviat a l'LLM; per tant, una matriu reescrita a partir de nombres arrodonits compta com a canviada.

Amb **Pot consultar i provar**, la plantilla demana un JSON per pas, amb `action` (`look`, `try` o `propose`), `tool`, `args`, `summary` i `edits`, i també `matrices` en els protocols de matrius. `{{reply_format}}` ho explica a l'LLM. Les proves sempre s'escriuen com a sentències.

## Python

Afegeix `protocol.py` quan una plantilla no n'hi ha prou. Defineix al nivell superior una d'aquestes funcions, o totes dues:

- `request(ctx)` torna un `Request`: el que s'envia primer.
- `reply(ctx, answer)` llegeix `answer.text` i torna un `Proposal`, o un `Ask` per continuar la conversa.

La funció que no defineixis la fa `protocol.md`. `protocol.md` continua sent necessari, amb la capçalera i una secció `# User`. Si només escrius `reply`, la plantilla continua enviant el seu esquema JSON: afegeix `schema: no` si el teu format és diferent.

`Request`, `Proposal`, `Ask` i `Answer` ja hi són, sense cap import.

| Classe | Camps |
|---|---|
| `Request` | `system` (text), `messages` (un text, o una llista de `{"role", "content"}` amb els rols `user` i `assistant` que acaba amb `user`) i `schema` (un esquema JSON, o `None`). |
| `Proposal` | `summary`, `statements` (textos, o `{"statement", "reason"}`), `weights` (de nom de paràmetre a files: llistes, arrays de NumPy o tensors) i `reasons` (de nom de paràmetre a text). Primer s'apliquen les matrius i després les sentències. |
| `Ask` | `text`: el missatge següent per a l'LLM. |

### Què té `ctx`

| Nom | Contingut |
|---|---|
| `ctx.weights` | De nom de paràmetre a array de NumPy, amb els pesos de partida. Els de 16 bits arriben com a 32 bits. |
| `ctx.goal` | L'objectiu, com a `{{goal}}` però sense les paraules del davant. |
| `ctx.language` | `"English"` o `"Catalan"`. |
| `ctx.criteria` | Els criteris de la iteració automàtica, o `""`. |
| `ctx.error` | Per què l'última resposta no era vàlida, o `""`. |
| `ctx.layers` | Les capes: `id`, `name`, `type`, `inputs`, `outputs`, `activation` i més. |
| `ctx.task` | De la fitxa: `name`, `task`, `description` i `inputs`. |
| `ctx.metric_info` | Per a cada mètrica: `id`, `label`, `unit`, `better` (`max` o `min`), `min` i `max` (`None` si no hi ha límit). |
| `ctx.blocks` | Les capes dins de blocs: cada un té `id`, `name`, `kind`, `params` i, si escau, `children` o `layer`. `None` si no hi ha més de 30 capes. |
| `ctx.metrics` | El valor de cada mètrica amb els pesos de partida, per id. Al MLP 2D, `accuracy`, `recall0`, `recall1`, `loss` i `broken`. |
| `ctx.examples` | Exemples de validació que es poden veure, 200 com a màxim, els pitjors primer: `id`, `x` (64 valors com a màxim), `target`, `output`, `error` i `ok`, cada clau només quan se sap. Només la meitat d'exploració quan n'hi ha. Al MLP 2D, punts `{"x": [a, b], "class": 0, "predicted": 1}`, i només l'exploració amb consultes i proves. |
| `ctx.best` | La millora avaluada de la qual s'ha de partir, o `None`: `statements`, `changes` (`param`, `index`, `before`, `after`, `author`), `metrics` i `effect`. D'una matriu sencera només diu que és nova; `ctx.field("best")` també n'escriu els valors. |
| `ctx.previous` | L'últim intent que no ha millorat, com `best`, o `None`. |
| `ctx.history` | Les rondes anteriors, cadascuna com `best`. |
| `ctx.discarded` | `{"param", "index"}` de cada pes descartat. |
| `ctx.max_statements` | Un nombre, o `None`. |
| `ctx.tools` | Les eines disponibles: `name`, `description` i `args`. Buit sense consultes i proves. |
| `ctx.left` | `{"queries": n, "trials": n}`. |
| `ctx.last` | A `reply`: `True` si aquesta resposta ha de ser una proposta. També és `True` sense consultes i proves, i a la prova de lectura. |
| `ctx.messages` | A `reply`: la conversa fins ara, sense la resposta que s'està llegint. |
| `ctx.field(name, ...)` | El mateix text que el camp de la plantilla, com ara `ctx.field("weights", digits=4)`. |
| `ctx.query(tool, args)` | Només a `reply` amb consultes i proves. Executa una eina i en torna la resposta com a text. |
| `ctx.trial(statements)` | El mateix per provar sentències sense conservar-les. |

`reply_format` no es pot demanar amb `ctx.field`.

En una xarxa oberta d'un fitxer, les eines parlen d'exemples i no de punts: `activations` rep `layer` i `examples`, una llista de fins a 8 índexs d'exploració. A l'MLP 2D rep `points`. Llegeix els noms dels arguments a `ctx.tools`. En una capa de més de dues dimensions, una neurona és un canal de sortida. `top_neurons` només ofereix `error_influence` si l'avaluació té pèrdua.

Amb una xarxa que no es [mesura](/weightspace-lab/ca/docs/measure-your-network/), `ctx.metrics` és `{}`, `ctx.examples` és `[]`, les `metrics` de `best`, `previous` i `history` són `{}`, i a `ctx.tools` no hi ha res que mesuri. No hi comptis. A `ctx.layers`, `inputs` i `outputs` poden ser `None` i `activation` buida.

### Exemple: pesos en CSV

Els exemples són en anglès, com les instruccions a l'LLM. Aquest està pensat per a vectors i matrius, no per a tensors de més dimensions.

```markdown title="protocol.md"
---
name: CSV weights
description: Sends each parameter as CSV and reads CSV back.
---
# User
{{goal}}
```

```python title="protocol.py"
import csv
import io


def request(ctx):
    tables = []
    for name, values in ctx.weights.items():
        # A bias becomes one row. 9 figures keep a 32-bit number exactly,
        # so a table sent back unchanged changes nothing.
        rows = values.reshape(-1, values.shape[-1])
        lines = [",".join(f"{x:.9g}" for x in row) for row in rows]
        tables.append("\n".join([f"# {name}", *lines]))
    parts = [ctx.field("task"), *tables]
    parts += [ctx.field(x) for x in ("examples", "best", "last", "discarded", "history", "error")]
    parts.append(f"Goal: {ctx.goal}")
    return Request(
        system="You edit the weights of a neural network. Reply only with the tables you change, "
               "each one complete, in the same CSV format and after its '# name' line.",
        messages="\n\n".join(x for x in parts if x),
    )


def reply(ctx, answer):
    weights = {}
    for block in answer.text.split("# ")[1:]:
        name, table = block.split("\n", 1)
        rows = csv.reader(io.StringIO(table.strip()))
        weights[name.strip()] = [[float(x) for x in row] for row in rows]
    if not weights:
        raise ValueError("The reply has no tables.")
    return Proposal(summary="Tables read from CSV", weights=weights)
```

Per provar-lo, enganxa això a **Prova de lectura**. Diu que canviarien 8 pesos de `capa1.bias`:

```text
# capa1.bias
1,1,1,1,1,1,1,1
```

### Exemple: una conversa

Aquí l'LLM prova sentències abans de proposar, amb un format de text pla.

```markdown title="protocol.md"
---
name: Try then propose
description: The LLM tries statements in plain text and then gives the final ones.
tools: always
---
# User
{{goal}}
```

```python title="protocol.py"
def request(ctx):
    parts = [ctx.field(x) for x in ("task", "weights", "examples", "best", "last", "discarded", "history", "error")]
    parts.append(f"Goal: {ctx.goal}")
    return Request(
        system="You change the weights of a neural network with statements such as capa1.bias[0:3] += 0.5. "
               "The first line of each reply is TRY or FINAL, and each line after it is one statement. "
               f"TRY measures the statements without keeping them: you have {ctx.left['trials']} trials. "
               "FINAL is your proposal.",
        messages="\n\n".join(x for x in parts if x),
    )


def reply(ctx, answer):
    lines = [x.strip() for x in answer.text.splitlines() if x.strip()]
    action, statements = (lines[0].upper(), lines[1:]) if lines else ("", [])
    if action == "FINAL":
        return Proposal(statements=statements)
    can_try = not ctx.last and ctx.left["trials"] > 0
    if action == "TRY" and can_try:
        result = ctx.trial(statements)
        then = "TRY or FINAL" if ctx.left["trials"] else "FINAL"
        return Ask(f"{result}\n\nTrials left: {ctx.left['trials']}. Reply with {then}.")
    raise ValueError("The reply had to start with TRY or FINAL." if can_try else "The reply had to start with FINAL.")
```

Cada `Ask` és una petició més a l'LLM, amb tota la conversa, i un cost més. Les consultes i les proves es descompten del pressupost que has posat. Un `Ask` quan `ctx.last` és `True` acaba la ronda amb un error. La prova de lectura llegeix una sola resposta com a proposta; per tant, enganxa-n'hi una de `FINAL`:

```text
FINAL
capa1.bias[0:3] += 0.5
```

## Codi: què cal vigilar

- Cada crida a `request` o `reply` s'executa en un procés nou. El que guardis en una variable no hi serà a la crida següent: fes servir `ctx.messages`.
- Una crida s'atura al cap de 120 segons.
- El codi s'executa amb el Python del backend, de manera que hi ha NumPy i PyTorch. S'executa en una carpeta temporal pròpia: no pot importar ni obrir fitxers de la seva carpeta amb un camí relatiu.
- El que escriu amb `print` només es veu si falla, amb l'error i la línia.
- **No hi ha aïllament.** El codi pot llegir els teus fitxers i fer servir internet. Les variables d'entorn amb `KEY`, `TOKEN`, `SECRET` o `PASSWORD` al nom no se li passen, però pot llegir igualment fitxers com `.secrets`. Fes servir només codi del qual et refiïs, també el que ja trobis a `data/protocols`: s'executa tan bon punt el mires a **Veure i gestionar**, i també a la prova de lectura.
- No executis el text de l'LLM amb `eval` o `exec`, ni en una consola. Llegeix-lo com a dades.

## Què garanteix sempre WeightSpace Lab

Faci el que faci el protocol, l'aplicació:

- No li dona cap dada de prova i, amb consultes i proves, res de la meitat de confirmació de la validació. El codi de Python que llegeixi fitxers pel seu compte en queda fora.
- Amb un proveïdor extern, només envia una ronda de proposta després que hagis vist la primera petició. En automàtic, confirmes la primera i els límits.
- Rebutja la proposta sencera si hi ha res que no és vàlid: un paràmetre desconegut, una forma incorrecta, un valor no finit, una sentència fora dels límits o cap canvi.
- Manté la teva decisió en els pesos que has posat a mà o has descartat, i rebutja les propostes repetides.
- Mesura ella mateixa el resultat quan la xarxa es pot avaluar, diu que no està mesurat quan no es pot, i no modifica mai l'original.
- Desa una còpia dels fitxers del protocol amb cada proposta i amb les versions que la fan servir.

## Què no cobreix

- No es fa servir la crida d'eines de l'API de cada proveïdor. Les consultes i les proves són text dins de la conversa.
