"""The chess mentor practice app: one curated puzzle and a narrow mentor that coaches, clarifies and answers about it.

start() picks one puzzle at random from chess_puzzles.json (public domain, Lichess puzzle database, CC0), names the side to
move and the theme as a hint, and returns the puzzle, whose moves are checked against the solution at no cost.
reply() runs a small tool loop through deps.complete_tools: each model call
either asks for the board tools in chess_tools.py (check a move is legal, play out a line, compare with the solution),
whose observations are fed back, or writes the reply. The loop is capped at apps.chess.maxModelCallsPerTurn calls; the
last allowed call, or the first after half of apps.chess.maxTurnSeconds has passed, is made with the tools switched off,
so it must answer. The tier, the output ceiling and every limit are read from the practice configuration, never written
here. The prompt's rules: a language model, not an engine, that states a concrete fact about a move or a line only when a
tool observation or the given solution line supports it.

Every reply returns its trace steps. Until the solution is released (solved, or asked for twice), a tool step
that would reveal a solution move the visitor has not named, or whether a move other than the visitor's own matches the
solution, is shown as hidden; the model still reads the real observation.
"""
from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path

from practice.apps import SETTINGS, WORDING, elapsed_ms, plural, words
from practice.chess_board import chess_tools

APP_ID = "chess"

PUZZLES_FILE = Path(__file__).resolve().parents[2] / "data" / "chess_puzzles.json"

# Every rule and limit is read from apps.chess of the practice configuration, and every sentence the visitor or the
# model reads from the chess wording. A configuration handed to start() or reply() may override a rule; the
# configuration in config/practice.json supplies any it leaves out.
_S = SETTINGS["apps"]["chess"]
_W = WORDING["chess"]

# The theme named in the hint, in the order a puzzle's own themes are checked.
THEME_WORDS = dict(_S["themeWords"])
SIDE_WORDS = dict(_S["sideWords"])

# A visitor message that asks for the answer outright. ASKS_NEEDED of them (this turn included) release the solution.
ASKS_FOR_SOLUTION = re.compile(_S["solutionRequestPattern"], re.IGNORECASE)
ASKS_NEEDED = int(_S["solutionRequestsNeeded"])

MAX_TOOLS_PER_CALL = int(_S["maxToolsPerCall"])  # tool uses run per model call; any more are answered "not run"
MAX_SAID_CHARS = int(_S["maxSaidChars"])
HIDDEN = chess_tools.HIDDEN
HIDDEN_INPUT = chess_tools.HIDDEN_INPUT
GIVEN_FIRST = _W["given"]["first"]
GIVEN_NEXT = _W["given"]["next"]
GIVEN_FINAL = _W["given"]["final"]


def rule(cfg: dict, key: str):
    """A rule of the chess block: the handed configuration's own value, else the one in config/practice.json."""
    return cfg[key] if key in cfg else _S[key]


def load_puzzles() -> list[dict]:
    doc = json.loads(PUZZLES_FILE.read_text(encoding="utf-8"))
    return doc["puzzles"]


def app_config(config: dict) -> dict:
    """The apps.chess section of the practice configuration (a bare app section is accepted as it is)."""
    apps = (config or {}).get("apps")
    if isinstance(apps, dict):
        return apps["chess"]
    return config


def theme_hint(puzzle: dict) -> str:
    for key in THEME_WORDS:
        if key in puzzle["themes"]:
            return THEME_WORDS[key]
    return _W["themeFallback"]


def pick_puzzle(puzzles: list[dict], order: dict | None, rng) -> dict:
    """The puzzle for one start. With the person's order (a seed naming the person and the window, and the index of this
    start in it) the puzzles are shuffled once by that seed and dealt in turn, so one person's exercises of a window
    never repeat while the source holds at least that many; with none, one at random."""
    if not order:
        return rng.choice(puzzles)
    ids = sorted(puzzles, key=lambda p: p["puzzleId"])
    random.Random(str(order["seed"])).shuffle(ids)
    return ids[int(order["index"]) % len(ids)]


def start(config: dict, deps) -> dict:
    rng = getattr(deps, "rng", None)  # a source of choice a caller hands in (a test pins the puzzle through it)
    puzzle = pick_puzzle(load_puzzles(), None if rng else (config or {}).get("personOrder"), rng or random)
    side = SIDE_WORDS[puzzle["sideToMove"]]
    text = _W["opening"].format(side=side, hint=theme_hint(puzzle))
    return {"opening": {"text": text}, "puzzle": puzzle, "context": {"puzzle": puzzle}}


def solution_requests(transcript: list[dict], message: str) -> int:
    """How many visitor messages, this one included, ask for the answer outright."""
    texts = [t["text"] for t in transcript or [] if t.get("role") == "visitor"]
    if not texts or texts[-1] != message:
        texts.append(message)
    return sum(1 for t in texts if ASKS_FOR_SOLUTION.search(t or ""))


def build_system_prompt(puzzle: dict, state: dict, reveal: bool) -> str:
    state = state or {}
    solved = bool(state.get("solved"))
    fen = state.get("fen") or puzzle["fen"]
    moves = [m for m in (state.get("moves") or []) if isinstance(m, str)][:int(_S["maxPromptMoves"])]
    side = SIDE_WORDS[puzzle["sideToMove"]]
    prompt = _W["prompt"]
    lines = list(prompt["rules"]) + [
        prompt["puzzle"].format(side=side, fen=fen, themes=", ".join(puzzle["themes"]), rating=puzzle["rating"]),
        prompt["solution"].format(line=" ".join(puzzle["solution"])),
        prompt["moves"].format(moves=" ".join(moves) if moves else prompt["noMoves"]),
        prompt["status"]["solved" if solved else "open"],
    ]
    lines.append(prompt["released"]["solved" if solved else "asked" if reveal else "held"])
    return "\n".join(lines)


def build_messages(transcript: list[dict], message: str) -> list[dict]:
    """The transcript as model turns, ending in this message, starting with a visitor turn and alternating."""
    turns = []
    for t in transcript or []:
        role = "user" if t.get("role") == "visitor" else "assistant"
        text = (t.get("text") or "").strip()
        if text:
            turns.append({"role": role, "content": text})
    if not turns or turns[-1]["role"] != "user" or turns[-1]["content"] != message.strip():
        turns.append({"role": "user", "content": message.strip()})
    while turns and turns[0]["role"] != "user":
        turns.pop(0)
    merged: list[dict] = []
    for turn in turns:
        if merged and merged[-1]["role"] == turn["role"]:
            merged[-1]["content"] += "\n" + turn["content"]
        else:
            merged.append(dict(turn))
    return merged


def loop_shape(config: dict) -> dict:
    """The tool loop's worst case for the budget (the optional loop_shape): the most model calls a turn may
    make, the tokens the tool definitions add to a call, and the most tokens one round of tool results adds (each
    observation is at most chess_tools.MAX_OBSERVATION_CHARS, at two characters a token, plus framing)."""
    cfg = app_config(config)
    per_token = int(SETTINGS["limits"]["charsPerToken"])
    tools = json.dumps(chess_tools.definitions(int(rule(cfg, "maxLineMoves"))))
    return {"calls": int(rule(cfg, "maxModelCallsPerTurn")),
            "toolTokens": -(-len(tools) // per_token),
            "roundTokens": int(rule(cfg, "maxToolsPerCall")) * (chess_tools.MAX_OBSERVATION_CHARS // per_token
                                                                + int(rule(cfg, "toolResultOverheadTokens")))}


def redactor(puzzle: dict, next_index: int | None, transcript: list, message: str, released: bool):
    """What the trace may show before the solution is released: the board tools' Redactor, reading
    everything the visitor wrote."""
    said = " ".join([t.get("text") or "" for t in transcript or [] if t.get("role") == "visitor"] + [message])
    return chess_tools.Redactor(puzzle, next_index, said, released)


def _run_tool(name: str, args: dict, board, next_index, left: bool, puzzle, cfg, redactor) -> tuple[str, dict]:
    """(the observation the model reads, the trace step), from the board tools' one tool step."""
    return chess_tools.run_tool(name, args, board, next_index, left, puzzle, int(rule(cfg, "maxLineMoves")), redactor)


def reply(context, transcript, message, state, config, deps):
    cfg = app_config(config)
    puzzle = context["puzzle"]
    state = state or {}
    steps: list[dict] = []

    started = time.perf_counter()
    asks = solution_requests(transcript, message)
    needed = int(rule(cfg, "solutionRequestsNeeded"))
    released = bool(state.get("solved")) or asks >= needed
    steps.append({"kind": "code", "ms": elapsed_ms(started),
                  "label": (_W["steps"]["released"] if state.get("solved")
                            else _W["steps"]["requests"].format(asks=words(min(asks, needed)), needed=words(needed)))})

    started = time.perf_counter()
    board, next_index = chess_tools.position(puzzle, state)
    moves = [m for m in state.get("moves") or [] if isinstance(m, str)]
    played = len(moves)
    left = next_index is None and moves != list(puzzle.get("solution") or [])
    system = build_system_prompt(puzzle, state, released)
    messages = build_messages(transcript, message)
    hide = redactor(puzzle, next_index, transcript, message, released)
    steps.append({"kind": "code", "ms": elapsed_ms(started),
                  "label": (_W["steps"]["boardFresh"] if not played else plural(_W["steps"]["board"], played))})

    cap = max(1, int(rule(cfg, "maxModelCallsPerTurn")))
    max_out = int(cfg["maxOutputTokens"])
    max_seconds = float(rule(cfg, "maxTurnSeconds"))
    max_tools, max_said = int(rule(cfg, "maxToolsPerCall")), int(rule(cfg, "maxSaidChars"))
    tools = chess_tools.definitions(int(rule(cfg, "maxLineMoves")))
    loop_started = time.perf_counter()
    used_in = used_out = model_calls = tool_calls = 0
    last_in = last_out = 0
    text = ""
    for call in range(cap):
        spent = time.perf_counter() - loop_started
        final = call == cap - 1 or spent >= max_seconds / 2
        with_tool_blocks = call > 0  # the API needs the definitions whenever earlier tool blocks are in the messages
        timeout = max(float(rule(cfg, "minCallSeconds")), max_seconds - spent)
        started = time.perf_counter()
        try:
            content, usage = deps.complete_tools(cfg["tier"], system, messages, max_out,
                                                 tools if (not final or with_tool_blocks) else [],
                                                 allow_tools=not final, timeout=timeout)
        except Exception as exc:
            # The calls already answered were spent; the session charges only their real usage.
            exc.practice_usage = {"inputTokens": used_in, "outputTokens": used_out}
            raise
        ms = elapsed_ms(started)
        usage = usage or {}
        call_in = int(usage.get("inputTokens", 0) or 0)
        call_out = int(usage.get("outputTokens", 0) or 0)
        used_in, used_out, model_calls = used_in + call_in, used_out + call_out, model_calls + 1
        last_in, last_out = call_in, call_out
        blocks = [b for b in content or [] if isinstance(b, dict)]
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
        uses = [] if final else [b for b in blocks if b.get("type") == "tool_use"]
        given = GIVEN_FIRST if call == 0 else (GIVEN_FINAL if final and with_tool_blocks else GIVEN_NEXT)
        model = {"inputTokens": call_in, "outputTokens": call_out}
        if not uses:
            if not text:
                failed = ValueError("empty reply")
                failed.practice_usage = {"inputTokens": used_in, "outputTokens": used_out}
                raise failed
            forced = final and call > 0 and call == cap - 1
            steps.append({"kind": "answer", "ms": ms, "given": given, "model": model,
                          "label": (_W["steps"]["forcedCalls"] if forced else
                                    _W["steps"]["forcedTime"] if final and call > 0 else
                                    _W["steps"]["answered"])})
            break
        step = {"kind": "model", "label": chess_tools.choice_label([str(u.get("name")) for u in uses]), "ms": ms,
                "given": given, "model": model}
        said = text[:max_said].strip()
        if said and not hide.reveals(said, []):
            step["said"] = said
        steps.append(step)
        messages.append({"role": "assistant", "content": [
            b for b in blocks if b.get("type") == "tool_use" or (b.get("type") == "text" and b.get("text", "").strip())]})
        results = []
        for n, use in enumerate(uses):
            if n >= max_tools:
                results.append({"type": "tool_result", "tool_use_id": use.get("id"), "is_error": True,
                                "content": _W["notRun"].format(n=max_tools)})
                continue
            observation, tool_step = _run_tool(str(use.get("name")), use.get("input"), board, next_index, left,
                                               puzzle, cfg, hide)
            tool_calls += 1
            steps.append(tool_step)
            results.append({"type": "tool_result", "tool_use_id": use.get("id"), "content": observation})
        messages.append({"role": "user", "content": results})
    return text, {"inputTokens": used_in, "outputTokens": used_out}, {
        "steps": steps, "modelCalls": model_calls, "toolCalls": tool_calls, "nextInputTokens": last_in + last_out}
