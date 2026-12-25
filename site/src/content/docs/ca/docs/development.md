---
title: "Desenvolupament"
---

## Tests

```powershell
cd backend
python -m pytest
```

Els tests són del backend. El frontend no en té: es comprova amb `npm run build`, que inclou la comprovació de tipus.

## Interfície amb recàrrega

Amb el backend al port 8000:

```powershell
cd frontend
npm ci
npm run dev
```

Vite redirigeix `/api` al backend.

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
