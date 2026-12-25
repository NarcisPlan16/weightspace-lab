# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack
React i TypeScript al frontend; Python, FastAPI i PyTorch al backend.

## Users
Enginyers i investigadors de ML que volen entendre i modificar un model en local.

Usuari secundari (per confirmar): qui visita el repositori de GitHub per valorar el projecte.

## Product Purpose
Carregar un model, inspeccionar-ne l'estructura i els pesos, modificar-los (a mà o amb un LLM editor) i comprovar què canvia en el comportament. L'èxit és poder respondre, per a cada edició: què s'ha tocat, què ha millorat i què ha empitjorat.

## Positioning
Cada edició de pesos és una versió reversible, lligada a la seva avaluació, tant si la fa una persona com un LLM.

## Operating Context
1. Carregar un model i el seu adaptador d'avaluació.
2. Navegar: model, capa, matriu, pes.
3. Crear una millora (manual o proposada per l'LLM).
4. Avaluar-la i comparar-la amb l'original o amb una altra versió.
5. Desar o exportar.

## Capabilities and Constraints
- Models de PyTorch. Famílies previstes: MLP, autoencoder per a FDD (Tennessee Eastman) i LLM petits de pesos oberts.
- Ordre de cap a cap: primer un MLP de classificació 2D; després l'autoencoder FDD amb TEP; després els LLM petits com a model inspeccionat.
- L'LLM editor pot ser local o per API externa, i és configurable. Cada proposta indica quin LLM l'ha fet i quines dades ha rebut.
- L'LLM pot iterar sabent l'efecte de la millora anterior: ronda a ronda, o sol fins a una fita, amb límit de rondes, temps o cost.
- L'LLM també pot proposar una arquitectura, millorant l'actual o fent-ne una de nova. S'entrena aquí, es compara amb una referència entrenada igual i es desa com a model a part.
- D'una millora proposada per l'LLM se'n pot acceptar només una part.
- Un adaptador per família defineix l'avaluació: frontera de decisió i precisió; reconstrucció, alarma, FDR i FAR; respostes i proves.
- Les matrius grans es mostren resumides i per fragments.
- El model original no es modifica mai. Les millores es guarden a part.
- El càlcul es fa al backend. Les avaluacions llargues mostren progrés i es poden cancel·lar.
- El detector FDD s'entrena només amb normalitat. La interfície ha de distingir les edicions que han vist fallades de les que no.
- Termes: model, adaptador, millora, versió, avaluació.
- Per decidir: mida màxima de LLM i maquinari.

## Evidence on Hand
- Autoencoder FDD propi i benchmark Tennessee Eastman (encara no integrats; cal confirmar que es poden publicar).
- Prototip HTML amb dades inventades: referència de funcions, no de disseny.
- Encara no hi ha resultats. No se n'han d'inventar.

## Product Principles
1. Cap canvi sense el seu efecte mesurat.
2. De la visió general al pes concret sense perdre el context.
3. Tot es pot desfer i reproduir.
4. El nucli és comú; el que és específic d'un model viu a l'adaptador.
5. Es mostren tant les millores com les regressions.

## Brand Commitments
- Aspecte: l'estàndard de les eines de ML, ben executat. Panells neutres, un sol color d'accent i controls coneguts, sense metàfores visuals.
- Referències de qualitat: Linear (acabat i densitat), la vista de canvis de GitHub (revisió), Weights & Biases (comparació de versions) i Netron (estructura del model).

## Accessibility & Inclusion
Proposta: WCAG 2.1 AA, ús amb teclat i cap informació transmesa només amb el color.
