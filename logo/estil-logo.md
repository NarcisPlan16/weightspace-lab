# WeightSpace Lab logo style

Redesigned on 25 December 2026 (replaces the "W" of nodes).

## Symbol
Two matrix brackets with a cell in the middle: the weight being edited.

## Colors
| Use | Value |
|---|---|
| Brackets and "WeightSpace" | `#1b1f23` |
| Cell | `#274bb5` |
| "Lab" | `#555d65` |
| Tile on dark backgrounds | `#ffffff` |

The logo does not change colours with the theme: on dark it sits on a white tile.

## Geometry (64 × 64 canvas)
- Brackets: stroke of 6, from x = 9 to 19 and 45 to 55, from y = 9 to 55.
- Cell: 20 × 20 at (22, 22), radius 2.

## Typography
Public Sans: "WeightSpace" at 700 and "Lab" at 400. In the horizontal files the text is converted to paths.

## Versions
| File | Use |
|---|---|
| `simbol.svg` | Symbol, no background |
| `logo-horitzontal.svg` | Symbol and name on light |
| `logo-horitzontal-fosc.svg` | The same logo on a white tile (GitHub README in dark mode) |
| `simbol-un-color.svg` | A single ink |
| `favicon.svg` | Tab: the symbol in its colours on a white tile, the same in light and dark themes |

`frontend/public/` has copies of `simbol.svg` and `favicon.svg`: if they change here, copy them again.
