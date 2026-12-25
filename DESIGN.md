---
name: WeightSpace Lab
description: Eina de ML sòbria per editar pesos i mesurar-ne l'efecte
colors:
  accent: "#274bb5"
  accent-hover: "#1e3c95"
  accent-tint: "#e6ebfa"
  accent-light: "#93a5da"
  background: "#f3f4f5"
  surface: "#ffffff"
  sunken: "#eceeef"
  line: "#d9dcdf"
  line-strong: "#82898f"
  ink: "#1b1f23"
  ink-secondary: "#555d65"
  data-negative: "#0c7a74"
  data-positive: "#c4570f"
  good: "#1b6e35"
  bad: "#b0261e"
  warning-background: "#fdf0cf"
  warning-ink: "#674600"
typography:
  headline: { fontFamily: "Public Sans Variable, system-ui, sans-serif", fontSize: "16px", fontWeight: 650 }
  body: { fontFamily: "Public Sans Variable, system-ui, sans-serif", fontSize: "14px", fontWeight: 400, lineHeight: 1.45 }
  label: { fontFamily: "Public Sans Variable, system-ui, sans-serif", fontSize: "12px", fontWeight: 550 }
rounded:
  control: "6px"
  panel: "8px"
components:
  button-primary: { backgroundColor: "{colors.accent}", textColor: "{colors.surface}", rounded: "{rounded.control}", height: "32px", padding: "0 12px" }
  button-primary-hover: { backgroundColor: "{colors.accent-hover}" }
  matrix-cell-edited: { backgroundColor: "{colors.accent-tint}", textColor: "{colors.accent}", height: "40px" }
---

## Overview
L'estàndard de les eines de ML, ben executat: panells neutres, un sol accent i controls coneguts. Tema clar, pensat per a moltes hores davant d'un monitor.

## Colors
L'accent blau marca tres coses: l'acció principal, la selecció i tot el que ha canviat. El verd blavós i el taronja són només per a dades: pesos negatius i positius, classe 0 i classe 1. Verd i vermell indiquen punts arreglats i espatllats. Cap color va sol: el signe, la forma, el traç o el text diuen el mateix.

## Marca
El símbol són dos claudàtors de matriu amb una cel·la d'accent: el pes que s'edita. El nom va en Public Sans, «WeightSpace» a 700 i «Lab» a 400 en tinta secundària. Geometria i versions a `logo/estil-logo.md`.

- A la capçalera i a la benvinguda: `simbol.svg`, sense rajola. Per sota de 640 px la capçalera només ensenya el símbol.
- Pestanya del navegador: `favicon.svg`, amb els colors del logo sobre una rajola blanca, igual en tema clar i fosc. Els dos fitxers que fa servir l'app són còpies a `frontend/public/`.
- El blau clar `#93a5da` és la cel·la del logo sobre fosc i la vora en passar el ratolí per les pestanyes. No porta mai text ni estat sobre blanc.

## Typography
Public Sans per a tot, amb xifres tabulars a les taules. La lletra monoespaiada queda per als identificadors de pesos i les dades enviades.

## Layout
Capçalera de 48 px amb el context: marca, model i versió oberta. Tres columnes: model i versions (236 px), treball (flexible) i avaluació (388 px). Per sota de 1240 px l'avaluació passa a sota; per sota de 820 px l'arbre es plega. La barra inferior conté l'estat i les accions de la millora a totes les pestanyes. La pestanya ja diu on ets: no es repeteix com a títol.

## Elevation & Depth
Pla. Les superfícies se separen amb to i línies d'un píxel.

## Components
- Controls de 32 px (44 px en pantalles estretes). Els desplegables porten la mateixa fletxa i les unitats van dins del camp.
- Un sol botó principal visible, amb l'acció següent del flux. Si hi ha canvis, «Revisa la petició» passa a secundari.
- Dreceres: Ctrl/⌘ + Retorn avalua i Ctrl/⌘ + S desa; el botó les ensenya.
- Formulari: a la vista, el que cal decidir cada vegada; la resta, plegada amb un resum del valor.
- Proposta: els canvis o el resultat van abans del formulari.
- Estructura: les capes són les capçaleres de les columnes del diagrama, alineades amb les neurones.
- Avaluació: una taula d'encerts que també tria el conjunt; després l'efecte, el gràfic i la llegenda (punts i fronteres).
- Cel·la editada: fons d'accent, valor nou destacat i valor anterior ratllat a sota.
- Iteració automàtica: un sol panell amb l'estat, cada criteri amb el valor, la fita i si es compleix i cada consum al costat del seu límit.
- Arquitectura: abans i després en una taula, amb cada canvi escrit, i el veredicte en una frase abans de les xifres.
- Gràfic: frontera actual en tinta i la de comparació més fina; triangle amunt per als arreglats i avall per als espatllats.

## Do's and Don'ts
- Mostra sempre els punts espatllats al costat dels arreglats, encara que siguin zero.
- Escriu els nombres amb coma decimal i signe menys tipogràfic.
- No facis servir l'accent com a decoració ni els colors de dades en controls.
