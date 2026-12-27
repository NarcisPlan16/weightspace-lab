"""What a protocol is: how the model is told to the LLM and how its reply is read. The core gives it a `Context`, sends what it
returns, applies every limit and measures what it proposes. The default protocol has no other way in."""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from . import matrices
from .edits import LIMITS, Limits, Op, State, apply_ops, parse_statement, split, whole
from .llm import Reply, Task, clean, name
from .problem import Problem

if TYPE_CHECKING:
    from .context import Context

KEPT = 4000  # Characters of each answer that are shown and saved.
Messages = list[dict[str, str]]


def mended(text: Any) -> str:
    """Half a character, which an LLM's JSON can carry, can be neither saved nor sent."""
    return str(text).encode("utf-8", "replace").decode()


@dataclass
class Request:
    """The first request of a round."""
    system: str = ""
    messages: Messages = field(default_factory=list)
    schema: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.messages, str):
            self.messages = [{"role": "user", "content": self.messages}]
        ok = (isinstance(self.system, str) and isinstance(self.messages, list) and self.messages
              and all(isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)
                      for m in self.messages) and self.messages[-1]["role"] == "user" and isinstance(self.schema, dict | None))
        try:
            json.dumps(self.schema, allow_nan=False)
        except (ValueError, TypeError, RecursionError):
            ok = False
        if not ok:
            raise Problem("The protocol must return a Request with a system text, a list of messages that ends with the user's and, if any, a JSON schema.",
                          "El protocol ha de tornar un Request amb un text de sistema, una llista de missatges que acabi amb el de l'usuari i, si n'hi ha, un esquema JSON.", 422)
        self.system = mended(self.system)
        self.messages = [{"role": m["role"], "content": mended(m["content"])} for m in self.messages]

    @property
    def text(self) -> str:
        """What is saved and shown as sent."""
        return self.messages[0]["content"] if len(self.messages) == 1 else "\n\n".join(
            f"{m['role'].upper()}\n{m['content']}" for m in self.messages)

    def task(self, talk: bool) -> Task:
        return Task(self.system, self.schema, "step" if talk else "patch")


@dataclass
class Answer:
    text: str


@dataclass
class Ask:
    """Go on with the conversation: this text is sent to the LLM."""
    text: str

    def __post_init__(self) -> None:
        self.text = mended(self.text)


@dataclass
class Proposal:
    """What the LLM wants to change: statements, whole parameters by name, or both. The matrices go first."""
    summary: str = ""
    statements: list[Any] = field(default_factory=list)  # Texts, or {"statement", "reason"}.
    weights: dict[str, Any] = field(default_factory=dict)  # Name: nested lists, an array or a tensor.
    reasons: dict[str, str] = field(default_factory=dict)  # Of each matrix.

    def __post_init__(self) -> None:
        self.summary = clean(self.summary, 600)


class Protocol:
    """`limits` are those of the statements it accepts. `tools` says if the round can be a conversation."""
    id = name = description = ""
    limits: Limits = LIMITS
    tools = "optional"
    code = False
    files: dict[str, str] = {}

    def request(self, ctx: Context) -> Request:
        raise NotImplementedError

    def reply(self, ctx: Context, answer: Answer) -> Ask | Proposal:
        raise NotImplementedError


def converse(protocol: Protocol, ctx: Context, request: Request, ask: Callable[[Messages], Reply],
             on_step: Callable[[dict[str, Any]], None] = lambda step: None) -> Reply:
    """One round: sends the request and what follows until the protocol reads a proposal. Returns the last reply, with it."""
    ctx.messages = [dict(m) for m in request.messages]
    n = 0
    while True:
        ctx.steps = n
        ctx.last = not ctx.tools_on or not any(ctx.left.values()) or n >= ctx.most
        reply = ask(ctx.messages)
        if reply.error:
            return reply
        ctx.calls = []
        try:
            out = protocol.reply(ctx, Answer(reply.text))
            if isinstance(out, Ask) and ctx.last:
                raise Problem("The protocol wants to go on, but there are no queries or trials left." if ctx.tools_on else
                              "The protocol wants to go on with the conversation. Tick “Can query and try” to allow it.",
                              "El protocol vol continuar, però no queden consultes ni proves." if ctx.tools_on else
                              "El protocol vol continuar la conversa. Marca «Pot consultar i provar» per permetre-ho.", 422)
            if not isinstance(out, Ask | Proposal):
                raise Problem("The protocol must return a Proposal or an Ask.", "El protocol ha de tornar un Proposal o un Ask.", 422)
        except Problem as e:
            reply.error = e
            return reply
        if isinstance(out, Proposal):
            reply.out = out
            return reply
        n += 1
        calls = ctx.calls or [("", "", out.text)]
        on_step({"n": n, "tool": clean(", ".join(c[0] for c in calls), 60), "args": clean("\n".join(c[1] for c in calls), KEPT),
                 "result": clean("\n\n".join(c[2] for c in calls), 8000), "reply": clean(reply.text, KEPT), "left": dict(ctx.left)})
        ctx.messages += [{"role": "assistant", "content": reply.text}, {"role": "user", "content": out.text}]


def as_matrix(state: State, param: Any, values: Any) -> torch.Tensor:
    """The proposed values with the type of the parameter. The shape has to be the same."""
    if param not in state:
        raise Problem(f"There is no parameter “{name(param)}”.", f"No existeix cap paràmetre «{name(param)}».", 422)
    old = state[param]
    if old.dim() not in (1, 2):
        raise Problem(f"Only vectors and matrices can be changed, and {param} has shape {list(old.shape)}.",
                      f"Només es poden canviar vectors i matrius, i {param} té forma {list(old.shape)}.", 422)
    try:
        new = torch.as_tensor(values, dtype=torch.float64)
    except (ValueError, TypeError, RuntimeError, OverflowError):
        raise Problem(f"{param}: the values are not numbers in rows of the same length.",
                      f"{param}: els valors no són números en files de la mateixa llargada.", 422) from None
    if old.dim() == 1 and new.dim() == 2 and 1 in new.shape:
        new = new.reshape(-1)  # A bias written as one row or one column.
    if new.shape != old.shape:
        raise Problem(f"{param} has shape {list(old.shape)}, and the reply gives {list(new.shape)}.",
                      f"{param} té forma {list(old.shape)}, i la resposta en dona {list(new.shape)}.", 422)
    new = new.to(old.dtype)
    if not bool(torch.isfinite(new).all()):
        raise Problem(f"{param}: some value is not finite.", f"{param}: algun valor no és finit.", 422)
    return new


def read_proposal(state: State, p: Proposal, limits: Limits, drafts: matrices.Drafts | None, most: int | None = None,
                  model: str = "") -> tuple[list[Op], list[dict[str, Any]]]:
    """The proposal as operations and changes weight by weight. Whatever is not valid rejects it whole.
    Without `drafts` the matrices are not kept. `most` is the user's limit of statements."""
    from .store import check_changes
    if not (isinstance(p.weights, dict) and isinstance(p.statements, list | tuple)):
        raise Problem("The protocol returned a proposal with the wrong shape.", "El protocol ha tornat una proposta amb una forma incorrecta.", 422)
    found = [s if isinstance(s, dict) else {"statement": s} for s in p.statements]
    if most is not None and len(found) > most:
        raise Problem(f"It has {len(found)} statements and the maximum is {most}.", f"Té {len(found)} sentències i el màxim és {most}.", 422)
    ops: list[Op] = []
    for param, values in p.weights.items():
        new = as_matrix(state, param, values)
        if torch.equal(new, state[param]):
            continue
        ops.append(whole(state, param, drafts.put(new, {"model": model, "param": param}) if drafts else matrices.hold(new), {"author": "llm", "reason": clean(p.reasons.get(param, ""), 300)}))
    if drafts:
        drafts.prune()
    after = apply_ops(state, ops)
    written = [{**parse_statement(name(s.get("statement")), state, n, limits), "author": "llm", "reason": clean(s.get("reason", ""), 300)}
               for n, s in enumerate(found, 1)]
    apply_ops(after, written, limits)  # The range of the results, naming the statement.
    if not ops and not written:
        raise Problem("The proposal changes no weight.", "La proposta no canvia cap pes.", 422)
    ops, changes = split([*ops, *written])
    return ops, [{**c, "proposed": None} for c in check_changes(state, changes)]


def loads(text: str) -> Any:
    """JSON without the values that are not JSON, such as NaN."""
    def bad(_: str) -> float:
        raise ValueError
    return json.loads(text, parse_constant=bad)


__all__ = ["Answer", "Ask", "Proposal", "Protocol", "Request", "converse", "read_proposal"]
