# Estil del logo de WeightSpace Lab

Aprovat el 25 de desembre de 2026. Full visual: https://claude.ai/artifact/EQEjcwAHVtyBVHrshUQDxV

## Símbol
Una «W» feta de cinc nodes i quatre connexions. Una sola connexió, la tercera, va més gruixuda i fosca: és el pes editat.

## Colors
| Ús | Valor |
|---|---|
| Fons blanc trencat | `#faf7f0` |
| Nodes i connexió destacada (accent de l'app) | `#274bb5` |
| Altres connexions | `#93a5da` |
| Text del nom (tinta) | `#1b1f23` |

`#faf7f0` és només el fons del logo, no de la interfície. `#93a5da` hi fa de blau clar per a detalls (vegeu `DESIGN.md`).

## Geometria (llenç de 64 × 64)
- Nodes: (11,19), (21,46), (32,27), (43,46), (53,19), radi 4,5.
- Connexions: gruix 2,5. La destacada, de (32,27) a (43,46), gruix 5.
- Rectangle de fons: radi de cantonada 14.

## Tipografia
Public Sans, pes 650, per a «WeightSpace Lab». Al fitxer horitzontal el text està convertit a traços.

## Versions
| Fitxer | Ús |
|---|---|
| `simbol.svg` | Símbol amb fons |
| `logo-horitzontal.svg` | Símbol i nom, per exemple al README |
| `simbol-un-color.svg` | Una sola tinta, sense fons. Per defecte `#1b1f23`; també val `#274bb5` |
| `favicon.svg` | Pestanya del navegador |

## Favicon
Porta nodes, per decisió del propietari. Per fer-los visibles són més grossos (radi 6,5) i les línies més gruixudes (4 i 7). A 16 px queden força empastats.

## SVG del símbol
```svg
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <rect width="64" height="64" rx="14" fill="#faf7f0"/>
  <path d="M11 19L21 46L32 27M43 46L53 19" fill="none" stroke="#93a5da" stroke-width="2.5"/>
  <path d="M32 27L43 46" stroke="#274bb5" stroke-width="5"/>
  <g fill="#274bb5">
    <circle cx="11" cy="19" r="4.5"/><circle cx="21" cy="46" r="4.5"/><circle cx="32" cy="27" r="4.5"/>
    <circle cx="43" cy="46" r="4.5"/><circle cx="53" cy="19" r="4.5"/>
  </g>
</svg>
```

## A l'app
La capçalera, la benvinguda i la pestanya fan servir aquest logo. `frontend/public/` en té còpies de `simbol.svg` i `favicon.svg`: si canvien aquí, cal tornar-les a copiar.
