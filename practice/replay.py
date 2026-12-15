"""Replay a recorded session from sessions/ with no key and no network.

Each step is printed with whether it ran as plain code or called a model, and with the tokens and cost that were recorded
(they are printed as recorded, never recomputed). For the chess session, the board tool steps are also run again here with
python-chess and each recomputed observation is compared with the recorded one. The values this needs that the recording
leaves out come from config/replay.json, which says where each one is read from.
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import chess

from practice import apps as practice_apps
from practice import money_format
from practice.chess_board import chess_tools

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ROOT / "sessions"
WORDING = json.loads((ROOT / "config" / "cli-wording.json").read_text(encoding="utf-8"))
REPLAY = json.loads((ROOT / "config" / "replay.json").read_text(encoding="utf-8"))
ALIASES = {"chess": "chess-app", "languages": "languages-app"}


def session_names() -> list[str]:
    return sorted(ALIASES)


def load(name: str) -> dict | None:
    path = SESSIONS / f"{ALIASES.get(name, name)}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _cost(value: float) -> str:
    return money_format.money(float(value))


def _wrap(text: str, indent: str = "    ") -> str:
    return "\n".join(textwrap.fill(line, width=110, initial_indent=indent, subsequent_indent=indent)
                     for line in str(text).splitlines() if line.strip())


def print_step(step: dict, say) -> tuple[int, int, int, int, float]:
    """Prints one recorded step; (plain steps, model steps, input tokens, output tokens, cost) it adds to the totals."""
    w = WORDING["replay"]
    model = step.get("model")
    template = w["stepModel"] if step["kind"] == "model" else w["stepCode"]
    say(template.format(id=step["id"], actor=step["actor"], label=step["label"]))
    content = step.get("content") or {}
    if content.get("text"):
        say(w["text"])
        say(_wrap(content["text"], "      "))
    if model:
        say(w["tier"].format(tier=model["tier"], inputTokens=model["inputTokens"], outputTokens=model["outputTokens"],
                             cost=_cost(model["costUsd"])))
        inner_steps = (step.get("trace") or {}).get("steps") or []
        if inner_steps:
            say(w["inner"])
        for inner in inner_steps:
            if inner["kind"] == "code":
                say(w["innerCode"].format(ms=inner["ms"], label=inner["label"]))
            elif inner["kind"] == "tool":
                say(w["innerTool"].format(ms=inner["ms"], tool=inner["tool"], input=inner["input"],
                                          output=inner["output"]))
            else:
                m = inner["model"]
                say(w["innerModel"].format(ms=inner["ms"], inputTokens=m["inputTokens"], outputTokens=m["outputTokens"],
                                           cost=_cost(m["costUsd"]), label=inner["label"]))
        return 0, 1, int(model["inputTokens"]), int(model["outputTokens"]), float(model["costUsd"])
    return 1, 0, 0, 0, 0.0


def rebuild_puzzle() -> dict:
    cfg = REPLAY["chess"]
    return {"fen": cfg["fen"], "solution": list(cfg["solution"])}


def _placement(fen: str) -> str:
    return " ".join(fen.split()[:2])


def recompute_chess(session: dict, say) -> tuple[int, int]:
    """Runs the recorded board tool steps again; (values equal to the recorded ones, values compared)."""
    w = WORDING["replay"]
    cfg = REPLAY["chess"]
    puzzle = rebuild_puzzle()
    steps = {s["id"]: s for s in session["steps"]}
    same = total = 0
    say("")
    say(w["recomputeHeading"])
    say(w["basis"].format(basis=REPLAY["_about"]))

    def report(what: str, recorded, recomputed, kind: str = "same", differs: str = "differs") -> None:
        nonlocal same, total
        total += 1
        if recorded == recomputed:
            same += 1
            say(w[kind].format(what=what))
        else:
            say(w[differs].format(what=what, recorded=recorded, recomputed=recomputed))

    first = steps["s1"]["content"]["position"]["fen"]
    report("The starting position (step s1)", _placement(first), _placement(puzzle["fen"]), "positionSame",
           "positionDiffers")
    for row in cfg["positions"]:
        board = chess.Board(puzzle["fen"])
        for uci in row["after"]:
            board.push(chess.Move.from_uci(uci))
        recorded = steps[row["step"]]["content"]["position"]["fen"]
        report(row["what"], _placement(recorded), _placement(board.fen()), "positionSame", "positionDiffers")
    limit = int(practice_apps.SETTINGS["apps"]["chess"]["maxLineMoves"])
    for step in session["steps"]:
        for inner in (step.get("trace") or {}).get("steps") or []:
            if inner.get("kind") != "tool":
                continue
            call = cfg["tools"].get(inner["tool"])
            if call is None:
                say(w["differs"].format(what=f"{step['id']} {inner['tool']}", recorded=inner["output"],
                                        recomputed="cannot be recomputed, the replay file has no call for this tool"))
                total += 1
                continue
            board, next_index = chess_tools.position(puzzle, {"moves": []})
            hide = chess_tools.Redactor(puzzle, next_index, cfg["learnerText"], False)
            _, got = chess_tools.run_tool(call["name"], call["args"], board, next_index, False, puzzle, limit, hide)
            what = f"{step['id']}, {inner['tool']}"
            report(what + ", input", inner["input"], got["input"])
            report(what + ", output", inner["output"], got["output"])
    for step_id, reason in cfg["notRecomputed"].items():
        say(w["cannot"].format(id=step_id, reason=reason))
    return same, total


def replay(name: str, say=print) -> int:
    w = WORDING["replay"]
    session = load(name)
    if session is None:
        say(WORDING["noSession"].format(name=name, names=", ".join(session_names())))
        return 1
    say(w["heading"].format(title=session["title"]))
    say(w["meta"].format(date=session["recordedOn"], source=session["source"]))
    say(w["summary"].format(summary=session["summary"]))
    say("")
    plain = models = tokens_in = tokens_out = 0
    cost = 0.0
    for step in session["steps"]:
        p, m, i, o, c = print_step(step, say)
        plain, models, tokens_in, tokens_out, cost = plain + p, models + m, tokens_in + i, tokens_out + o, cost + c
    say("")
    say(w["plainCount"].format(plain=plain, models=models))
    totals = session["totals"]
    say(w["totals"].format(steps=totals["steps"], modelCalls=totals["modelCalls"], cost=_cost(totals["costUsd"]),
                           sumCost=_cost(cost), sumInput=tokens_in, sumOutput=tokens_out))
    say(w["costNote"])
    if session["app"] == "chess":
        same, total = recompute_chess(session, say)
        say(w["recomputeSummary"].format(same=same, total=total))
        return 0 if same == total else 2
    say(w["notRecomputed"])
    return 0
