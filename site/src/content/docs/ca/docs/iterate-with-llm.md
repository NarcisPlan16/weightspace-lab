---
title: "Iterar amb un LLM"
---

## Dos modes

- **Ronda a ronda.** Quan la millora està avaluada, la petició següent explica a l'LLM què ha arreglat i què ha espatllat. Les rondes avaluades queden en una llista i es poden recuperar.
- **Automàtic.** Defineixes una mètrica principal i, si vols, més condicions. L'aplicació proposa i avalua sola fins que es compleixen totes a validació. La millor ronda queda en esborrany: desar-la és cosa teva.

En automàtic confirmes la primera petició i els límits. Les altres es poden consultar.

## La teva xarxa

Qualsevol xarxa que es [mesura](/weightspace-lab/ca/docs/measure-your-network/) es pot iterar, en tots dos modes. De moment, el que s'explica a l'LLM d'una xarxa teva és text senzill: les capes, les xifres i alguns exemples, una línia cadascun. Les consultes i proves necessiten que la xarxa s'executi en aquest ordinador i dades, així que no van amb una avaluació de servidor.

## Sense mesura

Amb una xarxa que no es mesura, no es mesura res. L'LLM pot igualment proposar canvis ronda a ronda: es comproven i es poden desar, però **ningú no n'ha mesurat l'efecte**, i la petició següent no pot dir què han arreglat o espatllat. No hi ha iteració automàtica ni proves, i per tant no s'hi apliquen les parts d'aquesta pàgina sobre criteris, controls d'aturada i consultes.

## Protocols

Què rep l'LLM i com es llegeix la seva resposta ho decideix un [protocol](/weightspace-lab/ca/docs/protocols/), que es tria a **Protocol**. El que es diu **Per defecte** envia els pesos com a enters i llegeix sentències. En pots fer de propis, per exemple per rebre matrius senceres. Quan hi ha diferències, aquesta pàgina descriu el que es fa per defecte.

## Consultar i provar

Amb **Pot consultar i provar**, l'LLM no ha de proposar a cegues. Durant una ronda pot llegir trossos dels pesos i les seves xifres, buscar les neurones més influents, mirar activacions i provar canvis abans de proposar. Tu poses les consultes (20) i les proves (5) màximes de cada ronda. La casella surt marcada quan els pesos del model ocupen més de 50.000 tokens. Un protocol pot exigir-la o no fer-la servir.

- **Dues meitats.** L'LLM només veu una meitat dels punts de validació, també a l'historial. L'altra, la de confirmació, decideix els criteris i la millor ronda. La interfície ensenya les dues xifres. Amb 100 punts per meitat el marge d'error encara és considerable: una diferència de pocs punts pot ser atzar.
- **Xarxes grans.** Amb el protocol per defecte, o amb una plantilla que faci servir `{{weights}}`, si els pesos ocupen més tokens que el llindar d'**Opcions de la resposta**, no s'envien tots: l'LLM rep l'estructura, les xifres de cada matriu i les 20 neurones més influents, i demana el que necessita.
- **Què autoritzes.** Veus la primera petició i el pressupost, i això autoritza la ronda sencera: les respostes a les consultes s'envien sense tornar-te a preguntar. Surten a mesura que passen, **Atura** acaba la iteració conservant la millor ronda confirmada, i cada pas queda desat amb la proposta.
- **Cost.** Cada pas és una petició més que porta la conversa fins llavors. Amb Claude, la memòria cau abarateix la part repetida, i l'estimació la compta al seu preu.

El conjunt de prova continua mesurant-se només en desar, i no surt mai del teu ordinador.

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
- Canvis màxims per proposta, quan la resposta es llegeix com a sentències: 64 per defecte, fins a 256 amb el protocol per defecte. Una sentència pot canviar una matriu sencera. Cada protocol posa el seu màxim.
- Amb el protocol per defecte, els pesos s'envien com a enters amb una escala per matriu, amb un error inferior al 0,5 % del valor més gran de cada una.
- Es rebutja la petició si l'estimació, a l'alça, no cap al context del model. L'API de Claude el diu; amb altres proveïdors l'escrius tu, 200.000 tokens per defecte. Les xarxes grans surten cares: un model de 132.609 pesos són uns quants centenars de milers de tokens per petició.
- Amb un effort alt, apuja també l'espera per resposta.

## Espai al disc

Quan un LLM proposa matrius senceres, esperen a `data/drafts` fins que les deses en una versió. **Configuració**, la roda dentada de dalt, decideix què se'n fa:

- **Guarda-les al disc**, l'opció per defecte: continuen allà si s'atura l'app.
- **Només a la memòria**: no ocupen disc, però es perden quan s'atura l'app. El text de cada petició i resposta es continua escrivint a `data/proposals`.
- **Límit**: 2 GB per defecte. Per sobre, s'esborren les que fa més temps que no es fan servir. Un camp buit vol dir sense límit. També val per a la memòria.
- **Allibera espai**: esborra ara tot el que es pot esborrar, després de preguntar-t'ho.

Ni el límit ni el botó esborren les matrius de les versions desades, les dels teus esborranys actuals, ni la millor i l'última de la darrera iteració de cada model. Les que s'acaben de proposar o d'avaluar també es conserven durant dos minuts. Per això poden ocupar més que el límit. Els esborranys d'un navegador que fa 30 dies que no obre el model deixen d'estar protegits, i també els d'una pestanya que fa més d'un dia que està oberta però adormida, si una altra pestanya els ha substituït.

Una ronda amb les matrius esborrades continua a la llista amb els seus resultats, però ja no es pot recuperar: torna a demanar la proposta.

El registre de `data/proposals` no té límit si no n'hi poses un. Per sobre, s'esborren les entrades més antigues.

### Esborrar a mà

**Configuració › Gestiona el que hi ha desat** mostra el registre, les versions desades i les matrius sense desar, amb el que ocupa cada cosa. Pots esborrar-ne una, unes quantes o totes les d'un model.

- **Registre**: les versions desades conserven la seva còpia de les propostes d'on venen. Les rondes sense desar perden aquest registre.
- **Versions**: es perden amb la seva avaluació. Exporta-les abans si les pots necessitar. L'original no es pot esborrar.
- **Matrius sense desar**: les rondes que les feien servir no es poden recuperar.

El que fa servir un esborrany actual o una iteració en marxa queda bloquejat. Descarta l'esborrany per alliberar-ho.

Cada versió conserva tots els canvis des de l'original, i per això pots esborrar la versió d'on ve. Continua dient quina era, marcada com a esborrada. Els canvis heretats s'hi queden, i també les matrius que necessita: esborrar una versió pot alliberar menys del que ocupa. El número d'una versió esborrada no es torna a fer servir.

## Cost

És una estimació a partir dels tokens que informa l'API i dels preus del formulari. Amb Claude, l'aplicació retalla la resposta màxima perquè una ronda no superi el que queda. Amb altres proveïdors només ho pot comprovar entre rondes, i l'última pot passar-se. Una petició interrompuda es pot cobrar sense sortir al cost mostrat. Per tenir un topall segur, posa també un límit de despesa al compte del proveïdor.

La iteració viu a la memòria del backend: continua si tanques la pàgina, però no si atures el backend.
