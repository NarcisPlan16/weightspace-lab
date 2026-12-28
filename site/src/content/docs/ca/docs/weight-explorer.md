---
title: "Explorador de pesos"
---

## La pantalla

Aquesta pàgina segueix l'MLP 2D. [Una xarxa pròpia](/weightspace-lab/ca/docs/open-your-network/) s'explora i s'edita igual. Es [mesura](/weightspace-lab/ca/docs/measure-your-network/) si es pot calcular i té una avaluació; si no, els canvis es desen com a **sense mesurar**.

- **Capçalera:** el model, la versió oberta i si té un esborrany, **Exporta** i el selector d'idioma.
- **Esquerra:** capes del model, amb les mides dels pesos, i llista de versions. El nom selecciona la capa i la mida obre la matriu. Amb més de 12 capes, surten plegades dins dels blocs del model.
- **Centre:** les pestanyes **Estructura**, **Matriu** i **Proposta**.
- **Dreta:** l'avaluació: una taula d'encerts, on també es tria validació o prova, els punts arreglats i espatllats i la frontera de decisió. Es pot triar amb quina versió es compara.
- **Barra inferior:** l'estat i les accions de la millora.

## Idioma

L'aplicació és en anglès i en català. Comença en català si el navegador és en català, i en anglès si no. La tria del selector es recorda en aquest navegador, i canviar d'idioma no fa perdre l'esborrany.

El resum i les explicacions que escriu l'LLM surten en l'idioma triat en el moment de fer la petició. El que ja estava desat conserva el text original.

## Inspeccionar

**Estructura** mostra les capes de l'entrada a la sortida, amb dimensions, paràmetres i activació. En models petits, cada capa fa de capçalera de la seva columna de neurones. Les capes amb canvis porten una marca. Des d'aquí s'obre la matriu.

Es dibuixen totes les neurones i connexions quan les capes són consecutives (cadascuna rep el que dona l'anterior), cap capa té més de 64 neurones o entrades i hi ha com a màxim 6.000 connexions. Els models més grans es veuen **per blocs**:

- Del model s'entra en un grup repetit (×12), un bloc, una capa, un mapa de la seva matriu i les neurones d'una zona.
- Un clic selecciona un bloc i en mostra les dades. Un doble clic, Retorn o **Obre** hi entren. Esc o la ruta de dalt tornen enrere. Dins d'un bloc, l'anterior i el següent són a un pas.
- Només hi ha fletxes entre blocs quan el model diu que van en sèrie. «+ entrada» marca una part que suma l'entrada a la sortida.
- Una matriu de fins a 64 × 64 es veu neurona a neurona. Una de més gran es veu com un mapa de com a màxim 32 × 32 zones, acolorit per la mitjana de cada zona; cadascuna diu files, columnes, mitjana i màxim absolut. Obrir una zona mostra fins a 32 × 32 neurones, amb fletxes per passar a les del costat. Una neurona obre la seva fila a la matriu.
- Un bloc o una zona amb pesos canviats porta una marca amb el nombre de canvis.

**Matriu** mostra els pesos i els biaixos de la capa. Les matrius grans es veuen per fragments de 32 × 32. Un tensor de més de dues dimensions es veu com la matriu de les dues primeres, a la posició que triïs de les altres. Les memòries internes no es poden editar, i els pesos compartits surten una vegada, amb els altres noms.

## Editar un pes

Fes doble clic o prem Retorn sobre una cel·la i escriu el valor nou, entre −100 i 100. El canvi entra a la millora en esborrany. L'original no es modifica.

## Canviar molts pesos alhora

**Canvia a mà** multiplica, suma o posa a zero un bloc sencer, una capa, una neurona o una zona d'un mapa. Surt sota les dades d'un bloc, en una zona i a **Matriu**, i diu quants pesos toca abans d'afegir-ho.

A **Proposta**, cada operació és una fila, amb els pesos que toca, l'autor i una casella per deixar-la fora. A sota hi ha la sentència: `capa2.weight[6, :] = 0`. Les files i columnes d'una sentència comencen a 0, i un rang no inclou el final. Un tensor de més dimensions demana una posició o un rang a cadascuna: `conv.weight[3, :, 0, 0] *= 0.5`.

Les operacions s'apliquen en ordre sobre els pesos de partida. En un pes que hagis descartat o posat a mà mana la teva decisió. El número que escrius va de −100 a 100; el resultat en pot passar, però ha de ser finit.

Una versió amb operacions es desa amb un format nou. **Les aplicacions anteriors a la 0.2.0 ignoren les operacions i mostren pesos incorrectes**: no hi obris aquestes versions.

## Demanar una millora a l'LLM

A **Proposta**, tria el model i l'effort i escriu l'objectiu. La proposta omple la mateixa millora que l'edició a mà. Quan hi ha canvis, surten a dalt, abans del formulari, i els pots desmarcar o treure abans d'avaluar. Amb el [protocol](/weightspace-lab/ca/docs/protocols/) per defecte, l'LLM respon amb sentències com les de dalt; un altre protocol pot demanar una altra cosa, com ara matrius senceres. Els tokens, el màxim de sentències i, si el proveïdor no el diu, el context del model són a **Opcions de la resposta**.

## Avaluar i desar

1. Prem **Avalua** (Ctrl+Retorn, o ⌘+Retorn al Mac).
2. Revisa els punts arreglats i els espatllats, no només la precisió.
3. Posa nom a la versió i prem **Desa la versió** (Ctrl+S o ⌘+S), o **Descarta**.

- Si la millora canvia després d'avaluar-la, cal tornar-la a avaluar abans de desar.
- La mesura sobre el conjunt de prova es fa en desar, no a cada avaluació.

## Exportar

D'una xarxa pròpia, **Exporta** baixa un paquet: consulta [Exportar i fer servir a PyTorch](/weightspace-lab/ca/docs/open-your-network/#exportar-i-fer-servir-a-pytorch). De l'MLP 2D, **Exporta** baixa la versió triada com un model complet: mides, activacions, pesos i dades. Per tornar-lo a obrir, copia el fitxer a `data/models` i recarrega la pàgina. La versió exportada n'és l'«Original».

Els models creats a partir d'una proposta d'arquitectura amb la versió 0.3.0 o anterior s'obren igual, i la pestanya «Proposta» en mostra l'origen (una exportació només el conserva si és de l'original). Les propostes d'arquitectura antigues continuen al registre. Per demanar arquitectures, fes servir la versió 0.3.0.

El fitxer porta les dades, també els punts de prova, perquè sense elles no es pot avaluar. Tingues-ho present abans de compartir-lo.

Els pesos són a `state`:

```python
import torch

model = torch.load("mlp-2d-v2.pt", weights_only=True)
model["state"]["capa1.weight"]
```

## Què rep l'LLM

Amb un proveïdor extern, l'aplicació ensenya la petició completa i no l'envia fins que ho confirmes. L'LLM rep dades de validació, mai les de prova. D'una xarxa pròpia que no es mesura no hi ha dades: se li diu què se suposa de la xarxa i que no hi ha res mesurat.
