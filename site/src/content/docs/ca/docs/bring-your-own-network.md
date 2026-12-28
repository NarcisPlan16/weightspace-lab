---
title: "Porta la teva xarxa"
---

Aquesta guia segueix un exemple de principi a fi: un autoencoder petit que vigila vuit sensors d'una màquina. L'obres, comproves que es calcula bé, mires com va, canvies un pes, demanes canvis a un LLM, deses i exportes. [Al final](#amb-la-teva-xarxa), el mateix amb la teva xarxa.

Tot el de l'exemple és sintètic. Les xifres de sota surten de mesurar-lo sense cap LLM real. El que proposa un LLM canvia d'un cop a l'altre, i per això no s'ensenya cap resposta seva.

## Fes l'exemple

Amb l'aplicació [instal·lada](/weightspace-lab/ca/docs/installation/), executa això des de l'arrel del projecte, amb el mateix Python:

```bash
python backend/scripts/make_autoencoder.py
```

Escriu un model a `data/models/sensor-autoencoder` i una avaluació a `data/evaluations/sensor-autoencoder`. No sobreescriu res: si ja hi són, s'atura. Amb `--out CARPETA` escriu en una altra carpeta de dades.

L'autoencoder rep les vuit lectures i aprèn a tornar les normals. Un error gran diu que alguna cosa va malament: per sobre d'un llindar, la mostra fa saltar l'alarma. La validació i la prova tenen cadascuna 24 execucions de 40 mostres, 16 de normals i 8 amb un sensor defectuós.

## Obre'l

Engega l'aplicació, o recarrega la pàgina, i tria **sensor-autoencoder** a **Model**. La pestanya **Estructura** ensenya quatre capes lineals: `encoder.0`, `encoder.2`, `decoder.0` i `decoder.2`.

L'**Original** no es mesura en obrir-lo. Al panell d'avaluació, prem **Mesura**.

## Comprova la xifra coneguda

La fitxa diu que l'error de reconstrucció dels pesos originals a validació és 0,0164787. Després de mesurar, el panell diu si l'aplicació obté el mateix. Aquí sí, o sigui que la xarxa es calcula com esperava qui l'ha fet. Una [xifra coneguda](/weightspace-lab/ca/docs/measure-your-network/#una-xifra-coneguda) no demostra que tot sigui correcte.

## Mira l'avaluació

| Mètrica | Validació | Prova |
|---|---|---|
| Error de reconstrucció (quadràtic) | 0,0165 | 0,0219 |
| Fallades detectades (FDR), com més alt millor | 82,5 % | 99,4 % |
| Falses alarmes (FAR), com més baix millor | 0,9 % | 2,8 % |

La validació i la prova són diferents perquè ho són les execucions i les fallades. El panell també dibuixa l'error de cada mostra davant del llindar, i com es reparteixen els errors.

## Edita un pes i mesura

1. A **Estructura**, obre la capa `encoder.0` i ves a la pestanya **Matriu**.
2. Al seu **Biaix**, fes doble clic al primer valor, d'uns 0,5042. Escriu `0,4042` i prem Retorn.
3. Prem **Avalua 1 canvi**.

A validació, l'FDR passa del 82,5 % al 87,8 % i la FAR es queda al 0,9 %, amb 18 mostres arreglades i 1 d'espatllada. L'error de reconstrucció empitjora, de 0,0165 a 0,0178. Es veu tot: tu decideixes què importa.

Per conservar-ho, escriu un nom i prem **Desa la versió**. Aleshores es mesura la prova. Diu una cosa que la validació no deia: l'FDR es queda al 99,4 % i la FAR puja del 2,8 % al 3,3 %.

## Demana una ronda a un LLM

Et cal un [proveïdor](/weightspace-lab/ca/docs/installation/): Claude, Ollama o un servidor compatible amb l'API d'OpenAI.

1. Tria **Original** a la llista de versions i obre la pestanya **Proposta**.
2. Amb **Ronda a ronda**, escriu un objectiu, com ara *Detecta més fallades sense fer saltar més falses alarmes*.
3. Prem **Revisa la petició** (amb un model local, **Demana una millora**). Llegeix què sortirà del teu ordinador i envia-ho.
4. Prem **Avalua** per mesurar la proposta.

La petició diu què és la xarxa, com es mesura, què vol dir cada mètrica, els pesos, les xifres de validació i algunes mostres, les pitjors primer. No hi va cap dada de prova. Mira [què s'envia](/weightspace-lab/ca/docs/iterate-with-llm/#què-senvia-a-lllm). Si demanes una altra ronda, l'LLM també rep què ha arreglat i espatllat la millora.

## Engega una iteració automàtica

1. Prem **Descarta** per treure la millora i queda't a **Original**.
2. A **Proposta**, tria **Automàtic**.
3. Posa la mètrica principal a **Fallades detectades (FDR)**. Al costat veus el que dona ara la versió, i l'objectiu comença una mica millor: escriu 90. Després **Afegeix una condició**: **Falses alarmes (FAR)** amb 3.
4. Deixa les 10 rondes, o posa els teus límits, i confirma la primera petició.

S'atura quan totes dues es compleixen a validació, o al primer límit. La millor ronda queda en esborrany.

Aquests criteris es poden complir. Per exemple, restar 0,1 al sisè biaix d'`encoder.0` (de 0,0733 a −0,0267) dona una FDR del 91,3 % i una FAR del 2,3 % a validació. Si el teu LLM troba això o un altre camí, ho diu l'avaluació.

Deixa **Pot consultar i provar** sense marcar perquè els criteris es decideixin amb tota la validació, com aquí. Si la marques, l'LLM només veu una meitat de la validació i l'altra meitat [decideix](/weightspace-lab/ca/docs/iterate-with-llm/#consultar-i-provar). Aquí les meitats són força diferents: l'original detecta el 89,4 % de les fallades en una i el 75,6 % a l'altra.

## Desa i exporta

Escriu un nom i prem **Desa la versió**. Llegeix les xifres de prova abans de refiar-te'n: complir un criteri a validació no vol dir complir-lo a la prova. Amb el canvi d'exemple de dalt, l'FDR de prova és del 100 %, però la FAR és del 4,7 %, per sobre del 3 % demanat.

Després prem **Exporta**, seguit del nom de la versió. Reps un `.zip` amb `model.toml`, `weights.pt` i l'avaluació. Les dades només hi van si marques **Inclou les dades de l'avaluació**. Per fer servir els pesos, mira [Exportar i fer servir a PyTorch](/weightspace-lab/ca/docs/open-your-network/#exportar-i-fer-servir-a-pytorch).

## Amb la teva xarxa

Els passos són els mateixos. Canvia el que dones a l'aplicació:

| Què | Tria |
|---|---|
| Els pesos | Un [fitxer de pesos](/weightspace-lab/ca/docs/open-your-network/#què-pots-obrir), importat o copiat a `data/models`. |
| Com es calcula | La [fitxa](/weightspace-lab/ca/docs/open-your-network/#la-fitxa), si les capes van una darrere l'altra. Si no, un [`network.py`](/weightspace-lab/ca/docs/open-your-network/#networkpy). No cal amb un servidor. |
| Què la mesura | Un [fitxer de dades](/weightspace-lab/ca/docs/measure-your-network/#el-fitxer-de-dades) amb una tasca incorporada, un [`evaluation.py`](/weightspace-lab/ca/docs/measure-your-network/#evaluationpy) o un [servidor](/weightspace-lab/ca/docs/measure-your-network/#un-servidor-lendpoint). |

Abans d'iterar:

- Escriu a la fitxa una [xifra que coneixes](/weightspace-lab/ca/docs/measure-your-network/#una-xifra-coneguda) i comprova que coincideix.
- Posa a les dades una part de prova, i grups si les mostres tenen relació. Mira [Meitats, grups i avisos](/weightspace-lab/ca/docs/measure-your-network/#meitats-grups-i-avisos).
- Llegeix [què s'envia a l'LLM](/weightspace-lab/ca/docs/iterate-with-llm/#què-senvia-a-lllm): hi van noms, descripcions i exemples de validació teus.
- Amb un servidor, l'LLM no pot consultar ni provar, i no rep les entrades dels exemples.
