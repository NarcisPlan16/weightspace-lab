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

- Interfície, errors i comentaris en català, amb coma decimal i signe menys tipogràfic.
- WCAG 2.1 AA i ús complet amb teclat.
- Cap informació només amb el color: millor i pitjor s'indiquen també amb text.
- El text de l'LLM no s'executa mai.
- L'original no es modifica.

El sistema visual és a `DESIGN.md` i la definició del producte a `PRODUCT.md`, al repositori.
