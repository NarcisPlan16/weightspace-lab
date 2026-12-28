---
title: "Inici"
---

WeightSpace Lab serveix per explorar els pesos d'un model, modificar-los a mà o amb un LLM i mesurar què millora i què empitjora. Cada edició és una versió reversible i l'original no es toca mai.

**Abast actual:** [qualsevol fitxer de pesos de PyTorch](/weightspace-lab/ca/docs/open-your-network/) es pot explorar, editar, comparar i exportar; una xarxa que es pot calcular també es pot [mesurar](/weightspace-lab/ca/docs/measure-your-network/), amb les teves dades o el teu servidor. Els LLM petits de pesos oberts estan previstos, però encara no hi són.

## Per on començar

1. [Instal·lació](/weightspace-lab/ca/docs/installation/): engegar l'aplicació i connectar un LLM.
2. [Obre la teva xarxa](/weightspace-lab/ca/docs/open-your-network/): qualsevol fitxer de pesos de PyTorch.
3. [Mesura la teva xarxa](/weightspace-lab/ca/docs/measure-your-network/): executa-la i mira què fa un canvi.
4. [Explorador de pesos](/weightspace-lab/ca/docs/weight-explorer/): inspeccionar, editar, avaluar i desar.
5. [Iterar amb un LLM](/weightspace-lab/ca/docs/iterate-with-llm/): ronda a ronda o en automàtic.
6. [Porta la teva xarxa](/weightspace-lab/ca/docs/bring-your-own-network/): un exemple, d'obrir-lo a exportar-lo.

Per al codi: [Disseny intern](/weightspace-lab/ca/docs/internals/) i [Desenvolupament](/weightspace-lab/ca/docs/development/).

## Principis

- Cap canvi es presenta com a millora sense el seu efecte mesurat.
- De la visió general al pes concret sense perdre el context.
- Tot es pot desfer i reproduir.
- El nucli és comú; el que és específic d'un model viu a l'adaptador.
- Es mostren tant les millores com les regressions.

## Vocabulari

| Terme | Què vol dir |
|---|---|
| Model | El fitxer de pesos original, a `data/models`. |
| Fitxa | `model.toml`: per a què és una xarxa i com es construeix a partir dels seus tensors. |
| Paquet | Un `.zip` amb una fitxa i un fitxer de pesos. |
| Adaptador | El codi propi d'una família de models. |
| Endpoint | Un servidor teu que mesura els pesos que rep. |
| Xifra coneguda | Un resultat dels pesos originals que coneixes, per comprovar que la xarxa es calcula bé. |
| Millora | Una llista de canvis de pesos en esborrany. El nom diu què es busca: si ho aconsegueix, ho diu l'avaluació. |
| Versió | Una millora avaluada i desada, amb un pare i la seva avaluació. |
| Avaluació | El que mesura una xarxa (una tasca i les seves dades, un `evaluation.py` o un servidor), i també el resultat a validació o a prova. |
