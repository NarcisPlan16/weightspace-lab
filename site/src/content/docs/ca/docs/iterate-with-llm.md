---
title: "Iterar amb un LLM"
---

## Dos modes

- **Ronda a ronda.** Quan la millora està avaluada, la petició següent explica a l'LLM què ha arreglat i què ha espatllat. Les rondes avaluades queden en una llista i es poden recuperar.
- **Automàtic.** Defineixes una mètrica principal i, si vols, més condicions. L'aplicació proposa i avalua sola fins que es compleixen totes a validació. La millor ronda queda en esborrany: desar-la és cosa teva.

En automàtic confirmes la primera petició i els límits. Les altres es poden consultar.

## Sense repetir

L'historial que rep l'LLM diu quins canvis s'han provat a cada ronda. Una proposta no és vàlida, i no s'avalua, si no canvia cap pes o si els pesos que en surten ja s'han provat, encara que s'escriguin d'una altra manera. Es compara amb 4 decimals i comptant els canvis fets a mà.

En automàtic, una proposta repetida compta com a no vàlida. Amb els valors per defecte, dues de seguides aturen la iteració.

Només es compara amb les rondes que el backend té a la memòria: si el reinicies, les anteriors no compten.

## Criteris

Precisió, encerts de cada classe, pèrdua (entropia creuada) i màxim de punts espatllats respecte de la versió de partida. La millor ronda és la que compleix més condicions; si empaten, decideix la mètrica principal.

## Quan s'atura

Un camp buit vol dir sense límit. Rondes, temps i cost es veuen sempre; la resta de controls són a **Més controls d'aturada**.

| Control | Per defecte |
|---|---|
| Rondes | 10 |
| Temps total | sense límit |
| Cost | sense límit |
| Rondes seguides sense millorar | sense límit |
| Propostes no vàlides seguides | 2 |
| Errors seguits de l'API | 1 |
| Espera per resposta | 5 min |

Cal posar com a mínim rondes, temps o cost. Si toleres més d'un error de l'API, es torna a provar amb una pausa que creix fins a un minut. Una clau o una petició rebutjada atura sempre.

## Mida de la petició

Els tokens, els canvis màxims i el context del model són a **Opcions de la resposta**.

- Tokens màxims per resposta: amb Claude, 64.000 per defecte o el màxim del model si és més baix. El raonament també en gasta.
- Canvis màxims per proposta: 64 sentències per defecte, fins a 256. Una sentència pot canviar una matriu sencera.
- Els pesos s'envien com a enters amb una escala per matriu, amb un error inferior al 0,5 % del valor més gran de cada una.
- Es rebutja la petició si l'estimació, a l'alça, no cap al context del model. L'API de Claude el diu; amb altres proveïdors l'escrius tu, 200.000 tokens per defecte. Les xarxes grans surten cares: un model de 132.609 pesos són uns quants centenars de milers de tokens per petició.
- Amb un effort alt, apuja també l'espera per resposta.

## Cost

És una estimació a partir dels tokens que informa l'API i dels preus del formulari. Amb Claude, l'aplicació retalla la resposta màxima perquè una ronda no superi el que queda. Amb altres proveïdors només ho pot comprovar entre rondes, i l'última pot passar-se. Una petició interrompuda es pot cobrar sense sortir al cost mostrat. Per tenir un topall segur, posa també un límit de despesa al compte del proveïdor.

La iteració viu a la memòria del backend: continua si tanques la pàgina, però no si atures el backend.
