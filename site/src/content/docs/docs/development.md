---
title: "Development"
---

## Tests

```powershell
cd backend
python -m pytest
```

The tests cover the backend. The frontend has none: it is checked with `npm run build`, which includes type checking.

## Interface with hot reload

With the backend on port 8000:

```powershell
cd frontend
npm ci
npm run dev
```

Vite forwards `/api` to the backend.

## Conventions

- Everything the user sees, in English and Catalan: `tr(en, ca)` in the backend and `t(en, ca)` in the interface. Decimal point in English and comma in Catalan, and a typographic minus sign.
- Code, comments, tests and LLM instructions, in English.
- Every change to the website goes in both languages: `site/src/content/docs` and `site/src/content/docs/ca`.
- WCAG 2.1 AA and full keyboard use.
- No information by colour alone: better and worse are also stated in text.
- Text from the LLM is never executed.
- The original is not modified.

The tests run in Catalan (`tests/conftest.py`); `tests/test_i18n.py` checks the language switch.

The visual system is in `DESIGN.md` and the product definition in `PRODUCT.md`, in the repository.
