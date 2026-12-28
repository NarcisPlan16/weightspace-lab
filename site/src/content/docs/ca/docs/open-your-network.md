---
title: "Obre la teva xarxa"
---

WeightSpace Lab obre qualsevol fitxer de pesos de PyTorch, sense saber res més de la xarxa. La pots explorar, editar, comparar-ne versions, desar-les i exportar-les. També pot executar la xarxa i mesurar-la, si li dius com calcular-la i què ha de donar: mira [Mesura la teva xarxa](/weightspace-lab/ca/docs/measure-your-network/).

## Què pots obrir

| Què | Notes |
|---|---|
| Un fitxer `.pt` o `.pth` | Un *state dict*, també dins d'un punt de control de l'entrenament, sota una clau com ara `state_dict`. |
| Un fitxer `.safetensors` | |
| Una carpeta | Un fitxer de pesos i la seva fitxa, `model.toml`. |
| Un paquet, `.zip` | `model.toml`, un fitxer de pesos i, si en té, fitxers `.py` i una carpeta `evaluation/`, sols o dins d'una carpeta. S'importa; si conté res més, es rebutja. |

## Si tens el model sencer

Un fitxer desat amb `torch.save(model, ...)` porta objectes de Python, i carregar-lo pot executar qualsevol codi que hi hagi escrit qui l'ha fet. WeightSpace Lab rebutja els fitxers que per llegir-se han d'executar codi. Desa només els pesos, des del programa que té el model:

```python
import torch

model = torch.load("model.pt", weights_only=False)  # només per a un fitxer del qual et refiïs
torch.save(model.state_dict(), "weights.pt")
```

## Afegeix-la

Importa-la des de l'aplicació, o copia-la a `data/models` i recarrega la pàgina.

- **Importar.** Tria els fitxers, amb els `.py` de la xarxa si en té. El codi que hi hagi es mostra abans i només s'executa si ho permets. Abans de desar res, l'aplicació ensenya el que ha entès: el nom, les capes i els tensors, la fitxa i el que se suposa. Si el nom ja existeix, en proposa un de lliure. Un MLP 2D desat per WeightSpace Lab s'importa tal com és.
- **Copiar.** Un fitxer va directament a `data/models`, amb la fitxa al costat si en tens: `mynet.pt` i `mynet.toml`. O bé fes una carpeta amb la fitxa i els pesos:

```text
data/models/
  mynet.safetensors
  mynet.toml          (opcional)
  digits/
    model.toml
    weights.pt
```

Si dos fitxers tenen el mateix nom amb una extensió diferent, el segon surt amb el nom sencer, com ara `mynet.safetensors`.

Les versions són del fitxer de pesos: si canvia, no es carreguen sobre el nou. Canviar la fitxa no les afecta.

## Què es reconeix i què se suposa

Els noms i les formes dels tensors diuen moltes coses: quines capes hi ha, de quin tipus i de quina mida. Altres coses no són als pesos. **Les activacions no hi són mai**, i sovint tampoc com es connecten les capes. L'aplicació reconeix el que es dedueix dels tensors i diu què suposa, a la pantalla i a l'LLM. Llegeix els avisos abans de refiar-te del dibuix, i corregeix la fitxa on calgui. Només es dibuixen fletxes entre capes quan es reconeix que van en cadena.

## La fitxa

`model.toml` descriu la xarxa. No cal que l'escriguis: l'aplicació en proposa una, que pots canviar en importar o més endavant. Aquesta és d'una xarxa petita amb una convolució, una normalització i una capa lineal:

```toml title="model.toml"
name = "Classificador de xifres"
task = "classification"
description = "Xifres escrites a mà, imatges de 28 × 28 en escala de grisos."
inputs = ["image"]

[network]
kind = "layers"

[[network.layers]]
type = "convolution"
params = "conv"
source = "recognised"

[[network.layers]]
type = "normalization"
params = "bn"
source = "recognised"

[[network.layers]]
type = "activation"
activation = "relu"
source = "user"

[[network.layers]]
type = "linear"
params = "head"
source = "recognised"
```

| Camp | Què diu |
|---|---|
| `name` | El nom de la xarxa. Obligatori. |
| `task` | `classification`, `regression`, `reconstruction` o `other`. Obligatori. |
| `description` | Per a què serveix la xarxa. |
| `inputs` | Un nom per a cada entrada. |
| `evaluation` | L'id de l'[avaluació](/weightspace-lab/ca/docs/measure-your-network/) que la mesura. L'escriu l'aplicació. |
| `network.kind` | `layers` si les capes s'executen tal com es llisten; `python` si la construeix [`network.py`](#networkpy); `unknown` si es coneixen però no com es connecten. Obligatori. |
| `network.entry` | Amb `python`, el fitxer i la funció: `network.py:build`. |
| `network.shape`, `network.python` | Mira [network.py](#networkpy). |
| `known` | Una [xifra que coneixes](/weightspace-lab/ca/docs/measure-your-network/#una-xifra-coneguda) dels pesos originals. |
| `network.layers` | Una taula per cada capa, `[[network.layers]]`, en ordre. |
| `type` | `linear`, `convolution`, `embedding`, `normalization`, `activation`, `dropout` o `other`. Obligatori a cada capa. |
| `params` | El prefix dels tensors de la capa: `conv` per a `conv.weight` i `conv.bias`. Les capes de tipus `activation` i `dropout` no en tenen. |
| `activation` | Un nom com ara `relu`, `tanh`, `gelu` o `sigmoid`, o una fórmula en `x`. Obligatori en una capa de tipus `activation`. |
| `source` | D'on surt la capa: `recognised` (tota es dedueix dels tensors), `assumed` (alguna cosa és una suposició) o `user` (l'has escrita tu). |

Una fitxa que no encaixa amb els pesos no s'accepta, i el missatge diu per què. Amb `kind = "layers"`, cada capa ha de rebre tants valors com en dona l'anterior: a l'exemple, `head` té tantes entrades com canals de sortida té `conv`.

## network.py

La fitxa sola calcula les xarxes amb capes que van una darrere l'altra i són `linear`, `normalization` (normalització per lots o per capes), `activation` o `dropout`. Amb convolucions, *embeddings*, branques o qualsevol altra cosa, escriu un `network.py` amb una funció que torni un `torch.nn.Module`. Aquí tens una CNN petita, sencera. Posa els dos fitxers i els pesos (`weights.pt`) en una carpeta de `data/models`:

```python title="network.py"
from torch import nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 4, 3)
        self.bn = nn.BatchNorm2d(4)
        self.head = nn.Linear(4 * 6 * 6, 3)

    def forward(self, x):
        x = self.bn(self.conv(x)).relu()
        return self.head(x.flatten(1))


def build():
    return Net()
```

```toml title="model.toml"
name = "Small CNN"
task = "classification"

[network]
kind = "python"
entry = "network.py:build"
shape = [1, 8, 8]
```

Els noms i les formes dels paràmetres i memòries del mòdul han de ser els del fitxer de pesos; un prefix comú com ara `module.` o `model.` es tolera. El mòdul no es modifica: els pesos de cada versió se li donen quan s'executa, en mode d'avaluació. L'[script de Mesura la teva xarxa](/weightspace-lab/ca/docs/measure-your-network/#el-fitxer-de-dades) n'escriu un `weights.pt`.

`shape` és la forma d'**una** entrada, sense el lot. Només cal si no es pot deduir de les capes o de les dades: una cadena de capes lineals ja ho diu. `python` és la ruta completa d'un altre intèrpret, per a codi que necessita llibreries que l'aplicació no té; ha de ser Python 3.10 o posterior amb torch i numpy. No s'inclou als paquets exportats.

A l'aplicació són a **Fitxa**, a **Com s’executa**. El que fa `network.py` no està aïllat: mira [Seguretat](/weightspace-lab/ca/docs/measure-your-network/#seguretat).

## Tensors de més de dues dimensions

Un tensor es veu com la matriu de les dues primeres dimensions, en una posició de les altres, que es tria damunt de la matriu. El pes d'una convolució té la forma [sortides, entrades, alçada, amplada]: cada matriu és de sortides × entrades per a una posició del nucli.

Les [sentències](/weightspace-lab/ca/docs/weight-explorer/#canviar-molts-pesos-alhora) donen una posició o un rang a cada dimensió:

```text
conv.weight[3, :, 0, 0] *= 0.5
```

Això redueix a la meitat, per a la sortida 3, el pes de totes les entrades a la primera posició del nucli.

## Memòries internes i pesos compartits

- Les **memòries internes**, com ara `running_mean`, `running_var` i `num_batches_tracked`, i qualsevol tensor que no sigui de coma flotant, es veuen però no es poden editar.
- Els **pesos compartits** són un sol tensor amb diversos noms. Surt una vegada, amb els altres noms; editar-lo els canvia tots, i l'exportació els escriu tots.

## Sense mesura

Una xarxa que no té avaluació, o que no es pot calcular, encara es pot:

- explorar, amb cada pes;
- editar a mà, un pes o molts alhora;
- enviar a un LLM perquè hi proposi canvis, [ronda a ronda](/weightspace-lab/ca/docs/iterate-with-llm/#sense-mesura);
- comparar entre versions;
- desar i exportar.

No hi ha mètriques, ni conjunt de prova, ni exemples arreglats o espatllats, ni iteració automàtica. Els canvis es comproven i es desen, i surten com a **sense mesurar**. Res no diu que siguin una millora. Si es pot calcular, pots veure [quant canvia la sortida](/weightspace-lab/ca/docs/measure-your-network/#canvi-de-la-sortida-sense-dades), que no mesura la qualitat.

## Exportar i fer servir a PyTorch

**Exporta** baixa la versió triada com un paquet: un `.zip` amb la fitxa, els pesos, els `.py` del model i l'avaluació. Les dades de l'avaluació només hi van si ho marques, i una avaluació de servidor no s'hi inclou. Descomprimeix-lo i carrega els pesos al teu model:

```python
import torch

state = torch.load("weights.pt", weights_only=True)
model.load_state_dict(state)
```

Amb `.safetensors`, fes servir `safetensors.torch.load_file("weights.safetensors")` en lloc de `torch.load`. Els pesos exportats són sempre un *state dict* pla, encara que al fitxer original fossin sota una clau.
