---
name: WeightSpace Lab
description: A plain ML tool for editing weights and measuring the effect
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
The standard of ML tools, well executed: neutral panels, a single accent and familiar controls. Light theme, meant for long hours in front of a monitor.

## Colors
The blue accent marks three things: the main action, the selection and everything that has changed. Teal and orange are for data only: negative and positive weights, class 0 and class 1. Green and red mark points fixed and broken. No colour stands alone: the sign, shape, stroke or text says the same.

## Brand
The symbol is two matrix brackets with an accent cell: the weight being edited. The name is set in Public Sans, "WeightSpace" at 700 and "Lab" at 400 in secondary ink. Geometry and versions in `logo/estil-logo.md`.

- In the header and on the welcome screen: `simbol.svg`, without a tile. Below 640 px the header shows only the symbol.
- Browser tab: `favicon.svg`, with the logo's colours on a white tile, the same in light and dark themes. The two files the app uses are copies in `frontend/public/`.
- The light blue `#93a5da` is only the hover border of the tabs. It never carries text or state on white.

## Typography
Public Sans for everything, with tabular figures in tables. Monospace is kept for weight identifiers and the data sent.

## Layout
A 48 px header with the context: brand, model and open version, then export and the language selector. Three columns: model and versions (236 px), work (flexible) and evaluation (388 px). Below 1240 px the evaluation moves underneath; below 820 px the tree folds. The bottom bar holds the state and actions of the patch on every tab. The tab already says where you are: it is not repeated as a title.

## Elevation & Depth
Flat. Surfaces are separated by tone and one-pixel lines.

## Components
- 32 px controls (44 px on narrow screens). Dropdowns have the same arrow and units go inside the field.
- A single visible primary button, with the next action of the flow. If there are changes, "Review the request" becomes secondary.
- Shortcuts: Ctrl/⌘ + Enter evaluates and Ctrl/⌘ + S saves; the button shows them.
- Form: what has to be decided every time is visible; the rest is folded with a summary of the value.
- Proposal: the changes go before the form.
- Structure: the layers are the column headings of the diagram, aligned with the neurons.
- Large models: blocks as bordered cards, one level at a time, with the path above; a repeated group has a second edge and «×N». A matrix map marks negative zones with a minus sign and changed ones with their count on the accent.
- Evaluation: a table of correct predictions that also picks the set; then the effect, the chart and the legend (points and boundaries).
- Edited cell: accent background, new value highlighted and previous value struck through below.
- Protocol manager: opens in the Proposal tab with the path above. The list of protocols, each with its kind, and the chosen one: description, actions, its folder, and a switch between the exact request and the reading test. An upload shows the code, if any, with a warning before the button that allows it.
- Settings: a dialog from the gear in the header, so that nothing behind it is lost. Each group has its own title. Deleting asks again in place, with the focus on Cancel. What is stored is a list with one checkbox per row, its size on the right and, if it is locked, a padlock with the reason.
- Matrix change: one row for a whole parameter, with the weights it changes, its biggest change and the author. It unfolds two maps, before and after, on the same colour scale, with a minus sign in the negative zones.
- Slice selectors: a tensor with more than two dimensions has one labelled field per further dimension, above the matrix, with its range. They start at 0 and never appear for vectors and matrices. The position shown is always visible next to the shape, and a change outside it is still counted.
- Import review: nothing is saved before it is confirmed. Name, files and size, layers and tensors, the card (editable) and the notes; assumptions and warnings are told apart by text, not colour alone, and come before the button that saves. An error says which layer and key.
- Views: a catalogue by kind (table, lines, distribution, confusion, boundary), each with its title; the example of a neuron has a picker.
- Measured with: a selector above the metrics when a version has other results; differences only between results measured the same way.
- Authorisation notice: what would be sent, how much and where, with one button; nothing is sent before.
- Evaluations dialog: the list with use, edit, duplicate, download and delete; a new one from files, a data path or a server; code is shown with a warning before the button that allows it.
- Not measured: said in words wherever a result would be (panel, version list, proposal), in neutral ink, never as zero, a dash alone, good or bad. No chart, test set or automatic iteration is offered.
- Metrics table: one row per metric with before, now and difference, and “better” or “worse” in words beside the difference.
- Automatic iteration: a single panel with the state, each criterion with its value, target and whether it is met, and each consumption next to its limit.
- Chart: current boundary in ink and the comparison one thinner; triangle up for fixed and down for broken.

## Languages
Every visible text exists in English and Catalan, written together where it is used. Layouts must fit the longer of the two.

## Do's and Don'ts
- Always show broken points next to fixed ones, even when they are zero.
- Write numbers with the decimal separator of the language (point in English, comma in Catalan) and a typographic minus sign.
- Do not use the accent as decoration or the data colours in controls.
