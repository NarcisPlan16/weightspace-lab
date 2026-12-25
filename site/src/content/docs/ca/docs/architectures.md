---
title: "Arquitectures"
---

A **Proposta**, tria **Arquitectura** en lloc de **Pesos**. Funciona ronda a ronda i en automàtic.

## Objectiu

- **Millora l'actual.** L'LLM rep l'arquitectura i els seus errors, i proposa pocs canvis cada vegada (2 per defecte).
- **Fes-ne una de nova.** Sense base, l'LLM no sap quina és l'arquitectura actual. Amb base (un model desat o una d'escrita a mà), la rep com a referència i se'n pot allunyar.

## Comparació justa

La proposta i la referència (la base o, si no n'hi ha, l'actual) s'entrenen des de zero amb la mateixa configuració i les mateixes llavors. Només surt «Millor» o «Pitjor» si els rangs d'encerts no se solapen i els punts canviats no s'expliquen per l'atzar (prova de signes, p < 0,05). Si no, és un empat. Es mostra la llavor mediana per pèrdua de validació, no la millor. Amb una sola llavor no hi ha veredicte.

En automàtic, primer compta complir més criteris. Després, la millor mètrica principal i, entre les que hi empaten, la de menys paràmetres (i, si cal, menys capes). La referència també hi entra.

**Simplificar sense perdre rendiment.** En automàtic, «Simplifica sense perdre rendiment» omple dos criteris, editables: una reducció de paràmetres del 50 % o més i una precisió perduda d'1 punt percentual o menys. Tots dos es mesuren respecte de la referència, entrenada igual. La precisió perduda és la diferència entre les mitjanes de les llavors, i val 0 si la proposta encerta més. En lloc dels paràmetres pots triar les operacions per predicció: un producte i una suma per pes, més les de les activacions (una per a cada activació amb nom, i les que surtin escrites en una fórmula). És una estimació del cost, no un temps mesurat. Si cap proposta no manté el rendiment, es queda la referència. Deixa la reducció com a mètrica principal: així, entre les que mantenen el rendiment, guanya la que més redueix.

## Mida màxima

8 capes ocultes, 256 neurones per capa i 4.000 paràmetres, tot editable. Un camp buit vol dir sense límit, amb un topall d'un milió de paràmetres.

## Entrenament

Optimitzador Adam amb taxa d'aprenentatge 0,01.

| Camp | Per defecte |
|---|---|
| Llavors | 5 |
| Passos màxims | 3.000 |
| Passos sense millorar | 500 (buit: no para sol) |
| Mira | pèrdua (o encerts) |
| Millora mínima | 0,0001 |
| Punts d'entrenament separats per decidir quan parar | 80 |

## Activacions

Cada capa té la seva: un nom de PyTorch (`tanh`, `relu`, `gelu`, `silu`, `mish`…) o una fórmula amb `x`, com `x * sigmoid(1.5 * x)`, de 200 caràcters com a màxim. Les fórmules admeten nombres, `+ - * / **`, parèntesis i `exp log sqrt abs sin cos tanh sigmoid relu erf softplus min max`. Es llegeixen com a matemàtiques: no s'executa mai codi de l'LLM.

## Desar

L'arquitectura es desa com un model nou a `data/models`, amb l'origen anotat, i llavors es mesura la prova. El model de partida no canvia i els seus canvis de pesos no passen al nou. Fins que no la desis, el resultat viu a la memòria del backend: si el reinicies, cal tornar-la a entrenar.
