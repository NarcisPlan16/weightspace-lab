---
target: frontend/src/App.tsx
p3_count: 2
url: "http://localhost:8000"
pr: 
title: "WeightSpace Lab"
total_score: 27
max_score: 40
na_heuristics: 
p0_count: 0
p1_count: 0
p2_count: 6
heuristics: [{"n":1,"score":3},{"n":2,"score":3},{"n":3,"score":3},{"n":4,"score":2},{"n":5,"score":3},{"n":6,"score":3},{"n":7,"score":2},{"n":8,"score":3},{"n":9,"score":3},{"n":10,"score":2}]
target_identity: "file:/tmp/repo/frontend/src/App.tsx"
target_fingerprint: "sha256:f1efdac51ac59577aacb1b20b214c53014e93e89da780c94a47c144b417107cd"
target_path: /tmp/repo/frontend/src/App.tsx
timestamp: 2026-12-25T15-56-57Z
slug: frontend-src-app-tsx
---
⚠️ DEGRADED: single-context (subagents no demanats per l'usuari)

# Crítica: explorador principal (branca identitat-visual, e069fd2)

## Puntuació
| # | Heurística | Punts | Problema principal |
|---|---|---|---|
| 1 | Estat visible | 3 | F1, F2 debiliten la selecció |
| 2 | Llenguatge | 3 | F6 |
| 3 | Control i llibertat | 3 | Descartar es pot desfer; les versions no s'esborren |
| 4 | Consistència | 2 | F1, F2, F6 |
| 5 | Prevenció d'errors | 3 | |
| 6 | Reconèixer millor que recordar | 3 | |
| 7 | Eficiència | 2 | Sense dreceres per avaluar o desar |
| 8 | Disseny minimalista | 3 | F3, F7 |
| 9 | Recuperació d'errors | 3 | |
| 10 | Ajuda | 2 | L'ajuda és només al README i als textos en pantalla |
| Total | | 27/40 | Acceptable |

## Especificitat
La frontera de decisió, la matriu amb abans i després i els punts arreglats i espatllats són propis d'aquest producte. El marc càlid de la marca és discret.

Detector: cap troballa al codi font. A la pàgina, una: `cream-palette` (fons #faf7f0). És el color de la marca, demanat pel propietari, i es manté.
Sense capa visual superposada. Carrega cognitiva moderada: el formulari de la proposta ensenya massa opcions alhora (F7).

## Què funciona
- Cada canvi porta l'efecte al costat, amb regressions visibles.
- Un sol botó principal a la barra inferior.
- Els colors de dades van sempre amb forma o text.

## Personatges
- Alex (expert): no té drecera per avaluar ni desar.
- Sam (accessibilitat): la selecció es debilita en passar-hi el ratolí (F1, F2); el diagrama és il·legible en estret (F4).
- Enginyer de ML: el flux de matriu a avaluació és clar; «pegat» i «Proposta» anomenen la mateixa cosa (F6).

## Totes les troballes
| ID | P | H | On | Què | Arreglo |
|---|---|---|---|---|---|
| F1 | P2 | 1, 4 | Pestanyes | La vora de hover trepitja la de la pestanya activa (blau clar, 2,4:1) | Excloure l'activa del hover |
| F2 | P2 | 1, 4 | Capes | El mateix amb la capa seleccionada | Excloure-la del hover |
| F3 | P2 | 8 | Fletxes entre capes | Blau clar decoratiu i fluix | Tornar a gris |
| F4 | P2 | 8 | Diagrama a 400 px | Números de neurona d'uns 5 px | Amplada mínima amb desplaçament |
| F5 | P3 | 8 | Diagrama | La capa d'entrada queda 12 px endins respecte del títol | Alinear |
| F6 | P2 | 2, 4 | Textos | «Pegat» i «Proposta» | Ja previst a plans/millores-previes-fdd.md |
| F7 | P2 | 8 | Proposta | Massa opcions visibles | /impeccable distill, amb decisió del propietari |
| F8 | P3 | 8 | Proposta | El nom del proveïdor es talla | Donar-li més amplada |
