"""The command line: python -m practice replay | chess live | languages live.

replay needs no key and no network. The two live commands call the model and need the environment variable that
config/models.json names under anthropic.api_key_env. Every sentence printed comes from config/cli-wording.json.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from practice import apps as practice_apps
from practice import live, loop, money_format, replay
from practice import store as memory_store

ROOT = Path(__file__).resolve().parents[1]
WORDING = json.loads((ROOT / "config" / "cli-wording.json").read_text(encoding="utf-8"))
PERSON = "learner@example.test"  # the one person a command line run counts as; the store holds nothing after the run


class Pinned:
    """Hands the chess app the puzzle the command line asked for, in place of the app's own dealing."""

    def __init__(self, puzzle_id: str):
        self.puzzle_id = puzzle_id

    def choice(self, puzzles: list[dict]) -> dict:
        return next(p for p in puzzles if p["puzzleId"] == self.puzzle_id)


def print_trace(trace: dict, say=print) -> None:
    w = WORDING["trace"]
    say(w["heading"])
    for step in trace["steps"]:
        if isinstance(step.get("model"), dict):
            m = step["model"]
            say(w["model"].format(ms=step["ms"], inputTokens=m["inputTokens"], outputTokens=m["outputTokens"],
                                  cost=money_format.money(m["costUsd"]), label=step["label"]))
        elif step["kind"] == "tool":
            say(w["tool"].format(ms=step["ms"], tool=step["tool"], input=step["input"], output=step["output"]))
        else:
            say(w["code"].format(ms=step["ms"], label=step["label"]))
    t, s = trace["totals"], trace["session"]
    say(w["totals"].format(modelCalls=t["modelCalls"], toolCalls=t["toolCalls"], inputTokens=t["inputTokens"],
                           outputTokens=t["outputTokens"], cost=money_format.money(t["costUsd"]), ms=t["ms"]))
    say(w["session"].format(modelCalls=s["modelCalls"], inputTokens=s["inputTokens"], outputTokens=s["outputTokens"],
                            cost=money_format.money(s["costUsd"])))
    say(w["limitsHeading"])
    for line in trace["limits"]:
        say(w["limit"].format(line=line))


def _setup():
    config = loop.load_config()
    return config, practice_apps.available(config), memory_store.MemoryStore(), loop.LiveDeps()


def _need_key(models: dict) -> bool:
    name = models["anthropic"]["api_key_env"]
    if live.env_key(name):
        return True
    print(WORDING["noKey"].format(name=name))
    return False


def _body(response: dict) -> dict:
    return json.loads(response["body"])


def _refused(response: dict) -> bool:
    if response["statusCode"] == 200:
        return False
    body = _body(response)
    print(WORDING["refused"].format(reason=body.get("reason"), error=body.get("error")))
    if body.get("expected"):
        print(WORDING["languages"]["expected"].format(expected=body["expected"]))
    return True


def _ask(prompt: str) -> str | None:
    try:
        return input(prompt)
    except EOFError:
        return None


def chess_live(args: argparse.Namespace) -> int:
    if not _need_key(live.load_models()):
        return 1
    config, apps, store, deps = _setup()
    puzzles = apps["chess"].load_puzzles()
    if args.puzzle:
        if args.puzzle not in {p["puzzleId"] for p in puzzles}:
            print(WORDING["noPuzzle"].format(id=args.puzzle, ids=", ".join(p["puzzleId"] for p in puzzles)))
            return 1
        deps.rng = Pinned(args.puzzle)
    w = WORDING["chess"]
    started = loop.start(PERSON, {"app": "chess"}, store, deps, config, apps)
    if _refused(started):
        return 1
    begun = _body(started)
    puzzle = begun["puzzle"]
    print(w["puzzle"].format(id=puzzle["puzzleId"], rating=puzzle["rating"], fen=puzzle["fen"]))
    print(w["mentor"].format(text=begun["opening"]["text"]))
    question = args.question if args.question else _ask(w["askPrompt"])
    if not question or not question.strip():
        print(WORDING["noInput"])
        return 1
    state = {"fen": puzzle["fen"], "moves": []}
    answered = loop.turn(PERSON, {"sessionId": begun["sessionId"], "message": question, "state": state}, store, deps,
                         config, apps)
    if _refused(answered):
        return 1
    body = _body(answered)
    print(w["reply"])
    print(replay._wrap(body["reply"]["text"], "  "))
    print(w["left"].format(n=practice_apps.words(body["turnsLeft"])))
    print_trace(body["trace"])
    return 0


def languages_live(args: argparse.Namespace) -> int:
    if not _need_key(live.load_models()):
        return 1
    config, apps, store, deps = _setup()
    block = config["apps"]["languages"]
    if args.language not in block["languages"]:
        print(WORDING["noLanguage"].format(language=args.language, languages=", ".join(block["languages"])))
        return 1
    module = apps["languages"]
    kind = block["gradedKinds"][0]
    size = min(args.size or int(block["maxExercisesPerBlock"]), int(block["maxExercisesPerBlock"]))
    bank = module.bank_items(kind, args.language)
    chosen = random.Random(args.seed).sample(sorted(bank), min(size, len(bank)))
    w = WORDING["languages"]
    plan = {"blocks": [{"kind": kind, "size": len(chosen)}]}
    started = loop.start(PERSON, {"app": "languages", "language": args.language, "plan": plan}, store, deps, config, apps)
    if _refused(started):
        return 1
    session_id = _body(started)["sessionId"]
    print(w["plan"].format(size=len(chosen), kind=kind, language=module.language_name(args.language)))
    for n, item_id in enumerate(chosen, start=1):
        level, item = bank[item_id]
        print(w["exercise"].format(n=n, size=len(chosen), level=level, prompt=item["prompt"]))
        if item.get("translation"):
            print(w["translation"].format(translation=item["translation"]))
        answer = args.answer[n - 1] if args.answer and n <= len(args.answer) else _ask(w["answerPrompt"])
        if not answer or not answer.strip():
            print(WORDING["noInput"])
            return 1
        graded = loop.turn(PERSON, {"sessionId": session_id, "kind": kind, "itemId": item_id, "answer": answer}, store,
                           deps, config, apps)
        if _refused(graded):
            return 1
        body = _body(graded)
        card = body["feedback"]
        print(w["cardHeading"])
        for text in card["wentWell"]:
            print(w["went"].format(text=text))
        for c in card["corrections"]:
            print(w["correction"].format(**c))
        print(w["focus"].format(text=card["focusNext"]))
        if "score" in card:
            print(w["score"].format(score=card["score"]))
        print_trace(body["trace"])
    print(w["done"])
    return 0


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="python -m practice")
    sub = top.add_subparsers(dest="command", required=True)
    one = sub.add_parser("replay")
    one.add_argument("session", help="the recorded session: " + ", ".join(replay.session_names()))
    chess_cmd = sub.add_parser("chess")
    chess_cmd.add_argument("mode", choices=["live"])
    chess_cmd.add_argument("--puzzle", help="the id of the puzzle to use, one of the puzzle ids in data/chess_puzzles.json")
    chess_cmd.add_argument("--question", help="the question to ask the mentor")
    lang_cmd = sub.add_parser("languages")
    lang_cmd.add_argument("mode", choices=["live"])
    lang_cmd.add_argument("--language", default="es", help="the language id, as listed in config/practice.json")
    lang_cmd.add_argument("--size", type=int, help="the number of exercises in the block")
    lang_cmd.add_argument("--seed", type=int, help="a number that makes the choice of exercises repeatable")
    lang_cmd.add_argument("--answer", action="append", help="an answer to give in place of a typed one, once per exercise")
    return top


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "replay":
        return replay.replay(args.session)
    if args.command == "chess":
        return chess_live(args)
    return languages_live(args)


if __name__ == "__main__":
    sys.exit(main())
