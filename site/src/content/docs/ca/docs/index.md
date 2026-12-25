---
title: "Inici"
---

WeightSpace Lab serveix per explorar els pesos d'un model, modificar-los a mà o amb un LLM i mesurar què millora i què empitjora. Cada edició és una versió reversible i l'original no es toca mai. També pots demanar a l'LLM una altra arquitectura, entrenar-la aquí i comparar-la amb l'actual.

**Abast actual:** un MLP de classificació 2D. L'autoencoder per a FDD (Tennessee Eastman) i els LLM petits de pesos oberts estan previstos, però encara no hi són.

## Per on començar

1. [Instal·lació](/weightspace-lab/ca/docs/installation/): engegar l'aplicació i connectar un LLM.
2. [Explorador de pesos](/weightspace-lab/ca/docs/weight-explorer/): inspeccionar, editar, avaluar i desar.
3. [Iterar amb un LLM](/weightspace-lab/ca/docs/iterate-with-llm/): ronda a ronda o en automàtic.
4. [Arquitectures](/weightspace-lab/ca/docs/architectures/): demanar, entrenar i comparar una altra xarxa.

Per al codi: [Disseny intern](/weightspace-lab/ca/docs/internals/) i [Desenvolupament](/weightspace-lab/ca/docs/development/).

## Principis

- Cap canvi sense el seu efecte mesurat.
- De la visió general al pes concret sense perdre el context.
- Tot es pot desfer i reproduir.
- El nucli és comú; el que és específic d'un model viu a l'adaptador.
- Es mostren tant les millores com les regressions.

## Vocabulari

| Terme | Què vol dir |
|---|---|
| Model | El fitxer `.pt` original, a `data/models`. |
| Adaptador | El codi propi d'una família de models: estructura, avaluació i mètriques. |
| Millora | Una llista de canvis de pesos en esborrany. El nom diu què es busca: si ho aconsegueix, ho diu l'avaluació. |
| Versió | Una millora avaluada i desada, amb un pare i la seva avaluació. |
| Avaluació | El resultat d'un model o versió sobre les dades de validació o de prova. |
