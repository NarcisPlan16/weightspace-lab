"""Rondes d'arquitectura: l'LLM proposa una xarxa, s'entrena i torna a proposar sabent com ha anat."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .architecture import Layers, Size, check, describe, edits, signature
from .problem import Problem
from .rounds import HISTORY
from .store import Workspace

Trained = dict[str, Any]


def arch_brief(w: Workspace, objective: str, reference: Trained, goal: str, *, base_known: bool = True,
               best: Trained | None = None, last: Trained | None = None, history: list[Trained] = (), error: str = "",
               judge: Callable[[Trained], str] | None = None) -> str:
    """El text que rep l'LLM. Amb `base_known` fals, no se li diu quina és l'arquitectura de comparació."""
    a = w.adapter
    known = base_known or objective == "improve"
    parts = [a.arch_context()]

    def show(title: str, t: Trained, ref: Trained | None = None, known: bool = True) -> None:
        parts.append("\n".join([title, a.arch_effect(t, ref, known), *([f"Criteris: {judge(t)}."] if judge else [])]))

    if objective == "improve":
        if best:
            show("Arquitectura de la qual has de partir:", best, reference)
            parts.append(f"Referència amb què es compara: {a.arch_line(reference)}.")
        else:
            show("Arquitectura de la qual has de partir, que també és la referència amb què es compara:", reference)
    else:
        show("Arquitectura de base. Fes-la servir com a referència, però te'n pots allunyar tant com vulguis:" if known
             else "Resultat que cal superar, d'una arquitectura que no et diem perquè dissenyis amb llibertat:", reference, None, known)
        if best:
            show("La teva proposta a millorar:", best, reference)
    if last:
        show("Últim intent, que no ha millorat el resultat:", last, reference)
    if history:
        parts.append("\n".join(["Arquitectures ja provades:",
                                *(f"- {a.arch_line(t)}" + (f"; {judge(t)}" if judge else "") for t in history[-HISTORY:])]))
    if error:
        parts.append(f"La teva última resposta no era vàlida: {error}")
    if goal:
        parts.append(f"Objectiu de l'usuari: {goal}")
    return "\n\n".join(parts)


def accept(layers: Layers, size: Size, start: Layers, max_edits: int | None, tried: list[Layers]) -> tuple[Layers, int]:
    """Valida una proposta. Retorna l'arquitectura i els canvis respecte de `start`."""
    layers = check(layers, size)
    if signature(layers) in {signature(x) for x in tried}:
        raise Problem(f"L'arquitectura {describe(layers)} ja s'ha provat.", 422)
    n = edits(start, layers)
    if max_edits is not None and n > max_edits:
        raise Problem(f"Té {n} canvis respecte de {describe(start)} i el màxim és {max_edits}.", 422)
    return layers, n
