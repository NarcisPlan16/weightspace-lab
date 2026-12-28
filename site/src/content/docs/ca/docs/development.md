---
title: "Desenvolupament"
---

## Tests

```powershell
cd backend
python -m pytest -n auto
```

Els tests són del backend. La interfície es comprova amb `npm run build`, que inclou la comprovació de tipus, i amb un script que la recorre amb Chrome: editar, avaluar, desar i obrir models grans. No crida cap LLM. Des de l'arrel del projecte, amb la interfície compilada:

```powershell
pip install playwright
python frontend/tests/check_ui.py --data C:\temp\weightspace-check
$env:WEIGHTSPACE_DATA = "C:\temp\weightspace-check"   # després engega el backend des d'aquest terminal
python frontend/tests/check_ui.py http://localhost:8000  # des d'un altre
```

Dos scripts més comproven parts de la interfície al navegador: `frontend/tests/check_views.py` (les vistes i l'exemple d'una neurona; no cal el backend) i `frontend/tests/check_measures.py` (mesurar qualsevol xarxa, amb un backend inventat). Cadascun diu a dalt com s'executa.

Cada pull request passa els tests, recorre la interfície i la compila, amb la web (workflow `Tests`).

## Interfície amb recàrrega

Amb el backend al port 8000:

```powershell
cd frontend
npm ci
npm run dev
```

Vite redirigeix `/api` al backend.

## Prova amb un LLM real

`backend/scripts/llm_trial.py` entrena un MLP 2-256-256-256-1, n'espatlla tres còpies de manera coneguda i demana a Claude que les repari, un cop amb tots els pesos a la petició i un altre amb consultes i proves. Entrena amb `backend/scripts/recipe.py`, que l'aplicació no fa servir. Gasta crèdit de l'API, i per això demana un límit:

```powershell
.venv\Scripts\python backend\scripts\llm_trial.py --estimate     # mida de les peticions; no s'envia res
.venv\Scripts\python backend\scripts\llm_trial.py --max-usd 20
```

Llegeix la clau de `.secrets`, escriu a `data/trial/` i es pot tornar a executar sense repetir el que ja està fet. Amb `--protocol nom` fa servir el [protocol](/weightspace-lab/ca/docs/protocols/) de `data/protocols/nom`, per comparar-lo amb el per defecte.

`backend/scripts/broken_models.py` fa les tres avaries per separat. Tots dos scripts accepten també qualsevol xarxa que l'aplicació pugui mesurar, amb `--model-file`: un fitxer de pesos amb la seva fitxa, o una carpeta. S'espatllen còpies, a `data/trial-<nom>/`:

```powershell
.venv\Scripts\python backend\scripts\llm_trial.py --model-file data\models\sensor-autoencoder --metric far --estimate
```

`--evaluation CARPETA` fa servir una avaluació diferent de la de la fitxa. `--metric` és la que les avaries empitjoren i la que es demana a l'LLM que millori; les altres mètriques també s'informen. A `broken_models.py`, `--loss` diu quant ha d'empitjorar.

## Versions i releases

Les versions són `0.x.y`. La `x` puja amb funcions noves o canvis que trenquen el format dels models exportats, de `data/` o de `llm.json`; la `y`, amb correccions. La `1.0.0` espera que aquests formats siguin estables.

El número és `__version__` a `backend/weightspace/__init__.py`, repetit a `frontend/package.json` i `package-lock.json` (un test comprova que coincideixen). L'aplicació el mostra, i les versions desades, els models exportats i les propostes el guarden a `app_version`.

Per publicar una release, canvia el número amb una pull request i després etiqueta `main`:

```powershell
git switch main; git pull
git tag v0.1.0
git push origin v0.1.0
```

El workflow `Release` passa els tests, genera la interfície i publica la release amb el zip i les notes fetes a partir de les pull requests.

## Convencions

- Tot el que veu l'usuari, en anglès i en català: `tr(en, ca)` al backend i `t(en, ca)` a la interfície. Punt decimal en anglès i coma en català, i signe menys tipogràfic.
- Codi, comentaris, tests i instruccions a l'LLM, en anglès.
- Cada canvi a la web va a les dues llengües: `site/src/content/docs` i `site/src/content/docs/ca`.
- WCAG 2.1 AA i ús complet amb teclat.
- Cap informació només amb el color: millor i pitjor s'indiquen també amb text.
- El text de l'LLM no s'executa mai.
- L'original no es modifica.

Els tests s'executen en català (`tests/conftest.py`); `tests/test_i18n.py` comprova el canvi d'idioma.

El sistema visual és a `DESIGN.md` i la definició del producte a `PRODUCT.md`, al repositori.
