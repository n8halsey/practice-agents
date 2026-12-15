"""The languages app's build your own practice: a person plans blocks of exercises, the loop counts the blocks against
the person's day, and the graded kinds are answered by one model call each.

The loop never trusts text sent by the caller. A graded answer names an exercise kind and an item id; the item's prompt and
its expected answers come from the exercise bank (data/languages/exercises), the rubric from data/languages/grading.json,
the language's English name from data/languages/registry.json, and the prompt text from
practice/languages_grade_prompt.py. Nothing here names a language, a kind or a limit: the languages, the kinds, which kinds are graded,
the block and exercise limits and the output ceiling all come from this app's block of config/practice.json, and every fixed
sentence from config/practice-wording.json.

A kind with a bank folder under exercises/ is offered for a language only when that language has a bank file in it; a kind
with no bank folder (it has no graded content to look up) is offered for every configured language.
"""
from __future__ import annotations

import importlib.util
import json
import re
import time
from pathlib import Path
from typing import Any

from practice.apps import WORDING, elapsed_ms

APP_ID = "languages"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_W = WORDING["languagesBuilder"]
GIVEN = _W["given"]
STEPS = _W["steps"]
KIND = re.compile(r"^[a-z][a-z-]{0,31}$")
ITEM_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
LANGUAGE_FILE = re.compile(r"^[a-z]{2,3}\.json$")


def _data_dirs() -> tuple[Path, ...]:
    """Where the language files are: data/languages."""
    return (ROOT / "data" / "languages",)


def _prompt_files() -> tuple[Path, ...]:
    return (HERE.parent / "languages_grade_prompt.py",)


def data_file(*parts: str) -> Path | None:
    for base in _data_dirs():
        path = base.joinpath(*parts)
        if path.is_file():
            return path
    return None


def _json(*parts: str) -> Any:
    path = data_file(*parts)
    if path is None:
        raise FileNotFoundError("/".join(parts))
    return json.loads(path.read_text(encoding="utf-8"))


_PROMPT: dict[str, Any] = {}


def prompt_module() -> Any:
    """practice/languages_grade_prompt.py, loaded by its path: the prompt builders and the card check, with the standard
    library only."""
    if "module" not in _PROMPT:
        for path in _prompt_files():
            if path.is_file():
                spec = importlib.util.spec_from_file_location("languages_grade_prompt", path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                _PROMPT["module"] = module
                break
        else:
            raise FileNotFoundError("languages_grade_prompt.py")
    return _PROMPT["module"]


# ---------------------------------------------------------------------------------------------
# The banks

_BANKS: dict[tuple[str, str], dict[str, tuple[str, dict]]] = {}


def has_bank_folder(kind: str) -> bool:
    return any((base / "exercises" / kind).is_dir() for base in _data_dirs())


def has_bank(kind: str, language: str) -> bool:
    return data_file("exercises", kind, f"{language}.json") is not None


def bank_items(kind: str, language: str) -> dict[str, tuple[str, dict]]:
    """{item id: (the CEFR level it sits under, the item)} of one kind's bank for one language; empty with no bank."""
    key = (kind, language)
    if key not in _BANKS:
        found: dict[str, tuple[str, dict]] = {}
        if KIND.match(kind) and LANGUAGE_FILE.match(f"{language}.json") and has_bank(kind, language):
            for level, items in (_json("exercises", kind, f"{language}.json").get("levels") or {}).items():
                for item in items or []:
                    if isinstance(item, dict) and isinstance(item.get("id"), str):
                        found.setdefault(item["id"], (str(level), item))
        _BANKS[key] = found
    return _BANKS[key]


def language_name(language: str) -> str | None:
    for row in _json("registry.json").get("languages") or []:
        if isinstance(row, dict) and row.get("id") == language and isinstance(row.get("englishName"), str):
            return row["englishName"]
    return None


def guidance_for(kind: str) -> dict:
    """The rubric slice sent with a graded answer, from grading.json."""
    grade = _json("grading.json")["grade"]
    row = grade["kinds"][kind]
    return {"label": row["label"], "tone": grade["tone"], "rules": grade["sharedRules"], "lookFor": row["lookFor"],
            "ignore": row["ignore"], "maxCorrections": row["maxCorrections"], "maxWentWell": grade["maxWentWell"],
            "scored": row["scored"], "scoreScale": row.get("scoreScale")}


def grade_limits() -> dict:
    return _json("grading.json")["grade"]["limits"]


# ---------------------------------------------------------------------------------------------
# What is offered

def kinds_by_language(block: dict) -> dict[str, list[str]]:
    """{language: the configured kinds that language has content for}, in the configuration's order."""
    out = {}
    for language in block["languages"]:
        out[language] = [k for k in block["kinds"] if has_bank(k, language) or not has_bank_folder(k)]
    return out


def offered(block: dict) -> dict:
    """The allowance's kind lists: the union over the offered languages, the graded kinds among them, and the per language
    lists when they differ from one language to the next."""
    by_language = kinds_by_language(block)
    union = [k for k in block["kinds"] if any(k in kinds for kinds in by_language.values())]
    graded = [k for k in block["gradedKinds"] if k in union]
    out = {"kinds": union, "gradedKinds": graded}
    if len({tuple(v) for v in by_language.values()}) > 1:
        out["kindsByLanguage"] = by_language
    return out


def plan_blocks(block: dict, language: str, plan: Any) -> list[dict]:
    """The plan's blocks as {kind, size}; ValueError when the plan has no blocks, a kind the language does not offer, or a
    size under one or over the most exercises a block holds."""
    rows = plan.get("blocks") if isinstance(plan, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("no blocks")
    allowed = kinds_by_language(block).get(language) or []
    biggest = int(block["maxExercisesPerBlock"])
    out = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("a block is not an object")
        kind, size = row.get("kind"), row.get("size")
        if not isinstance(kind, str) or kind not in allowed:
            raise ValueError("a kind that is not offered")
        if isinstance(size, bool) or not isinstance(size, int) or size < 1 or size > biggest:
            raise ValueError("a size outside the block's limits")
        out.append({"kind": kind, "size": size})
    return out


# ---------------------------------------------------------------------------------------------
# The registry interface (practice/apps/__init__.py)

def start(config: dict, deps: Any = None) -> dict:
    """The session's private context from a plan; no model call. `config` is the app's block plus `app`, `language` and `plan`
    (and `graded`, false when the budget is spent). ValueError for a plan or a language the app does not offer."""
    language = config.get("language")
    if not isinstance(language, str) or language not in (config.get("languages") or []):
        raise ValueError("language not offered")
    name = language_name(language)
    if not name:
        raise ValueError("language has no name")
    blocks = plan_blocks(config, language, config.get("plan"))
    return {"context": {"language": language, "languageName": name, "graded": bool(config.get("graded", True)),
                        "blocks": blocks}}


def prepare(context: dict, kind: Any, item_id: Any, answer: Any, block: dict) -> dict:
    """The graded turn's inputs from the bank, never from the page: the system prompt, the user message, the expected answer
    and the input size to reserve. ValueError when the kind is not graded or the item is not in the session language's bank."""
    if not isinstance(kind, str) or kind not in (block.get("gradedKinds") or []) or kind not in (block.get("kinds") or []):
        raise ValueError("kind is not graded")
    if not isinstance(item_id, str) or not ITEM_ID.match(item_id) or not isinstance(answer, str) or not answer.strip():
        raise ValueError("bad item or answer")
    language = str(context.get("language") or "")
    found = bank_items(kind, language).get(item_id)
    if found is None:
        raise ValueError("item is not in the bank")
    level, item = found
    limits = grade_limits()
    mod = prompt_module()
    expected = [str(a)[:int(limits["expectedItemMaxChars"])] for a in (item.get("answers") or []) if str(a).strip()]
    expected = expected[:int(limits["expectedMaxItems"])]
    if not expected:
        raise ValueError("item has no expected answer")
    system = mod.build_grade_system_prompt(kind=kind, language_name=str(context.get("languageName") or language),
                                           level=level, guidance=guidance_for(kind))
    user = mod.build_grade_user_message({"prompt": str(item.get("prompt") or "")[:int(limits["promptMaxChars"])],
                                         "expected": expected,
                                         "learnerText": answer.strip()[:int(limits["learnerTextMaxChars"])]})
    return {"system": system, "user": user, "expected": expected[0], "chars": len(system) + len(user),
            "guidance": guidance_for(kind)}


def reply(context: dict, transcript: list, message: str, state: dict | None, block: dict, deps: Any) -> tuple:
    """One graded answer: one model call, the card checked against the card shape. The card goes back as JSON text, which
    practice/loop.py returns as the `feedback` object. A reply that is not a valid card raises ValueError (the visitor is
    told to try again, and the turn and the reservation are given back)."""
    state = state or {}
    started = time.perf_counter()
    prepared = prepare(context, state.get("kind"), state.get("itemId"), message, block)
    prepared_ms = elapsed_ms(started)
    called = time.monotonic()
    text, usage = deps.complete(block["tier"], prepared["system"], [{"role": "user", "content": prepared["user"]}],
                                int(block["maxOutputTokens"]))
    latency = int((time.monotonic() - called) * 1000)
    mod = prompt_module()
    card = mod.validate_feedback(mod.parse_json_object(text), prepared["guidance"])
    if card is None:
        error = ValueError("invalid-card")
        error.practice_usage = {"inputTokens": int(usage["inputTokens"]), "outputTokens": int(usage["outputTokens"])}
        raise error
    run = {"steps": [{"kind": "code", "ms": prepared_ms, "label": STEPS["prepared"]},
                     {"kind": "answer", "label": STEPS["graded"], "ms": latency,
                      "model": {"inputTokens": int(usage["inputTokens"]), "outputTokens": int(usage["outputTokens"])}}],
           "modelCalls": 1, "toolCalls": 0}
    return json.dumps(card, ensure_ascii=False), usage, run
