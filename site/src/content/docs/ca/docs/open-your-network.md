---
title: "Obre la teva xarxa"
---

WeightSpace Lab obre qualsevol fitxer de pesos de PyTorch, sense saber res més de la xarxa. La pots explorar, editar, comparar-ne versions, desar-les i exportar-les. No executa la xarxa i, per tant, no mesura res: encara no es pot avaluar una xarxa pròpia.

## Què pots obrir

| Què | Notes |
|---|---|
| Un fitxer `.pt` o `.pth` | Un *state dict*, també dins d'un punt de control de l'entrenament, sota una clau com ara `state_dict`. |
| Un fitxer `.safetensors` | |
| Una carpeta | Un fitxer de pesos i la seva fitxa, `model.toml`. |
| Un paquet, `.zip` | `model.toml` i un fitxer de pesos, sols o dins d'una carpeta. S'importa; si conté res més, es rebutja. |

## Si tens el model sencer

Un fitxer desat amb `torch.save(model, ...)` porta objectes de Python, i carregar-lo pot executar qualsevol codi que hi hagi escrit qui l'ha fet. WeightSpace Lab rebutja els fitxers que per llegir-se han d'executar codi. Desa només els pesos, des del programa que té el model:

```python
import torch

model = torch.load("model.pt", weights_only=False)  # només per a un fitxer del qual et refiïs
torch.save(model.state_dict(), "weights.pt")
```

## Afegeix-la

Importa-la des de l'aplicació, o copia-la a `data/models` i recarrega la pàgina.

- **Importar.** Tria els fitxers. Abans de desar res, l'aplicació ensenya el que ha entès: el nom, les capes i els tensors, la fitxa i el que se suposa. Si el nom ja existeix, en proposa un de lliure. Un MLP 2D desat per WeightSpace Lab s'importa tal com és.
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
| `network.kind` | `layers` si les capes s'executen tal com es llisten; `unknown` si es coneixen però no com es connecten. Obligatori. |
| `network.layers` | Una taula per cada capa, `[[network.layers]]`, en ordre. |
| `type` | `linear`, `convolution`, `embedding`, `normalization`, `activation`, `dropout` o `other`. Obligatori a cada capa. |
| `params` | El prefix dels tensors de la capa: `conv` per a `conv.weight` i `conv.bias`. Les capes de tipus `activation` i `dropout` no en tenen. |
| `activation` | Un nom com ara `relu`, `tanh`, `gelu` o `sigmoid`, o una fórmula en `x`. Obligatori en una capa de tipus `activation`. |
| `source` | D'on surt la capa: `recognised` (tota es dedueix dels tensors), `assumed` (alguna cosa és una suposició) o `user` (l'has escrita tu). |

Una fitxa que no encaixa amb els pesos no s'accepta, i el missatge diu per què. Amb `kind = "layers"`, cada capa ha de rebre tants valors com en dona l'anterior: a l'exemple, `head` té tantes entrades com canals de sortida té `conv`.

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

Pots:

- explorar les capes i cada pes;
- editar a mà, un pes o molts alhora;
- demanar canvis a un LLM, [ronda a ronda](/weightspace-lab/ca/docs/iterate-with-llm/#sense-mesura);
- comparar quins pesos canvien entre dues versions;
- desar versions i exportar-les.

No pots avaluar: no hi ha mètriques, ni conjunt de prova, ni punts arreglats o espatllats, ni iteració automàtica. Els canvis es comproven i es desen, i surten com a **sense mesurar**. Res no diu que siguin una millora. L'LLM pot proposar, però **ningú no ha mesurat l'efecte** del que proposa.

## Exportar i fer servir a PyTorch

**Exporta** baixa la versió triada com un paquet: un `.zip` amb la fitxa i els pesos. Descomprimeix-lo i carrega els pesos al teu model:

```python
import torch

state = torch.load("weights.pt", weights_only=True)
model.load_state_dict(state)
```

Amb `.safetensors`, fes servir `safetensors.torch.load_file("weights.safetensors")` en lloc de `torch.load`. Els pesos exportats són sempre un *state dict* pla, encara que al fitxer original fossin sota una clau.
