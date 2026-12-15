"""Capped live practice sessions.

`start` opens a session of one app (the registry in practice/apps/) and `turn` runs one turn of it. The loop holds the
transcript; the caller never sends earlier turns. Every count and the dollar check happen here before any model call:

- start: the person's sessions of the app this UTC window, then the site's sessions of the app today, then the dollar
  budget not already spent. The first three refusals are 429 with reason person, site and budget.
- turn: the session's turn cap (429 turns), then the turn's worst case against the day's and the month's dollar budget
  (429 budget): for one call, the session's stored input size plus the message, plus maxOutputTokens, each at the
  tier's rate; for an app with a tool loop (its module's loop_shape, the chess mentor's maxModelCallsPerTurn), every
  call the loop may make at the loop's worst input (the tool definitions plus each round's model output and tool results
  on top of the first call's input) and maxOutputTokens each. The worst case is reserved before the first call and
  settled to the real cost from the summed real token usage after the last, so two requests can never both pass a limit.

Every answered turn returns its trace: the plain code steps, the model calls, the tool steps, measured
milliseconds, tokens and cost per call at the tier's rates, the turn's totals, the session's running totals, and the
limits that applied, rendered from config/practice.json. The trace is kept inside the session's transcript record;
the log records only counts, milliseconds, tokens and cost.

Each function returns a response dict, {"statusCode", "headers", "body"}, whose body is JSON. Refusals carry
`{"reason"}` (and a plain `error` sentence): 429 person | site | budget | turns, 400 bad-request, 409 busy (a turn of
the same session is still in flight), 503 unavailable (the model could not answer; the turn and the reservation are
given back). Every limit is read from config/practice.json and nowhere else. Nothing here logs a message, a reply or an
email.
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

from practice import apps as practice_apps
from practice import live
from practice import money_format
from practice import store as memory_store

HERE = Path(__file__).resolve().parent
CONFIG_FILES = practice_apps.SETTINGS_FILES
# Every limit below is read from the practice configuration's limits block, and every refusal sentence from the shared
# practice wording.
_LIMITS = practice_apps.SETTINGS["limits"]
_WORDING = practice_apps.WORDING["shared"]
MAX_MESSAGE = int(_LIMITS["maxMessageChars"])
MAX_MOVES = int(_LIMITS["maxMoves"])
SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
APP_ID = re.compile(r"^[a-z][a-z0-9-]{0,31}$")
LANGUAGE = re.compile(r"^[a-z]{2,3}$")
FEN = re.compile(r"^[A-Za-z0-9/ \-]{1,100}$")
UCI = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")
CHARS_PER_TOKEN = int(_LIMITS["charsPerToken"])  # a worst case estimate of the characters a token holds, any language
PROMPT_OVERHEAD_CHARS = int(_LIMITS["promptOverheadChars"])  # the system prompt around a stored context
MESSAGE_OVERHEAD_TOKENS = int(_LIMITS["messageOverheadTokens"])  # role markers and framing around a message
SORRY = dict(_WORDING["refusals"])


def provider_timeout(config: dict) -> float:
    """The seconds one model call may take: the configured timeout plus the margin, never over the cap."""
    seconds = float(config.get("timeout_seconds", _LIMITS["providerTimeoutSeconds"]))
    return min(float(_LIMITS["providerTimeoutCapSeconds"]), seconds + float(_LIMITS["providerTimeoutMarginSeconds"]))


def _response(status: int, body: dict) -> dict:
    return {"statusCode": status, "headers": {"content-type": "application/json", "cache-control": "no-store"},
            "body": json.dumps(body, ensure_ascii=False, default=str)}


def refusal(status: int, reason: str, text: str | None = None, **extra: Any) -> dict:
    return _response(status, {"reason": reason, "error": SORRY[text or reason], **extra})


# What limits a person, and over which UTC window the count restarts (the day boundary is the store's one _day()). An
# app names exactly one of these keys in config/practice.json; a monthly app is unchanged, a daily app counts per day.
PERSON_LIMITS = {"sessionsPerPersonPerMonth": "month", "exercisesPerPersonPerDay": "day", "blocksPerPersonPerDay": "day"}
# An app with this key is a build your own app (the languages app): the person's day counts the blocks of a
# plan, a session is that plan's blocks of at most this many exercises each, and a graded answer is its turn.
BUILDER_KEY = "maxExercisesPerBlock"


def is_builder(block: dict) -> bool:
    return BUILDER_KEY in block
# An app with this key limits the visitor's questions per person per UTC day across all of the day's exercises, and its
# own sessions carry no turn cap of their own below it.
QUESTIONS_KEY = "questionsPerPersonPerDay"


def person_limit(block: dict) -> tuple[int, str]:
    """(the most exercises a person may start in a window, the window "day" or "month") the app's block names."""
    for key, window in PERSON_LIMITS.items():
        if key in block:
            return int(block[key]), window
    raise ValueError("the app names no per person limit")


def question_limit(block: dict) -> int | None:
    """The questions a person may ask per UTC day, or None for an app limited by turns per session only."""
    return int(block[QUESTIONS_KEY]) if QUESTIONS_KEY in block else None


def turn_cap(block: dict) -> int:
    """The most turns one session takes: the app's own, or for a daily question app the day's questions (so the
    session never binds before the day's count does)."""
    asked = question_limit(block)
    if is_builder(block):  # a session's own cap is its plan's blocks times the exercises a block holds (start computes it)
        return int(block[BUILDER_KEY]) * person_limit(block)[0]
    return asked if asked is not None else int(block["maxTurnsPerSession"])


def _log(record: dict) -> None:
    print(json.dumps({"ts": int(time.time()), **record}, separators=(",", ":"), sort_keys=True, default=str),
          file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------------
# Configuration


def validate(config: Any) -> dict:
    """The configuration when it is well formed; ValueError otherwise."""
    if not isinstance(config, dict):
        raise ValueError("practice configuration is not an object")

    def number(value: Any, what: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"practice configuration {what} is not a positive number")
        return float(value)

    number(config.get("transcriptTtlHours"), "transcriptTtlHours")
    budget = config.get("budget")
    if not isinstance(budget, dict):
        raise ValueError("practice configuration has no budget")
    number(budget.get("dailyUsd"), "budget.dailyUsd")
    number(budget.get("monthlyUsd"), "budget.monthlyUsd")
    apps = config.get("apps")
    if not isinstance(apps, dict):
        raise ValueError("practice configuration has no apps")
    for app_id, block in apps.items():
        if not APP_ID.match(str(app_id)) or not isinstance(block, dict) or not isinstance(block.get("enabled"), bool):
            raise ValueError(f"practice configuration app {app_id} is not well formed")
        if not isinstance(block.get("tier"), str) or not block["tier"]:
            raise ValueError(f"practice configuration app {app_id} names no tier")
        named = [key for key in PERSON_LIMITS if key in block]
        if len(named) != 1:
            raise ValueError(f"practice configuration app {app_id} must name exactly one of {', '.join(PERSON_LIMITS)}")
        keys = ["siteSessionsPerDay", "maxOutputTokens", named[0]]
        keys.append(BUILDER_KEY if is_builder(block) else QUESTIONS_KEY if QUESTIONS_KEY in block else "maxTurnsPerSession")
        for key in keys:
            number(block.get(key), f"apps.{app_id}.{key}")
        if is_builder(block):
            if named[0] != "blocksPerPersonPerDay":
                raise ValueError(f"practice configuration app {app_id} counts blocks per person per day")
            for key in ("languages", "kinds", "gradedKinds", "translateAnswerModes"):
                rows = block.get(key)
                if not isinstance(rows, list) or not rows or not all(isinstance(r, str) and r for r in rows):
                    raise ValueError(f"practice configuration apps.{app_id}.{key} is not a list of names")
            if not set(block["gradedKinds"]) <= set(block["kinds"]) or block.get("whenBudgetSpent") not in ("ungraded", "refuse"):
                raise ValueError(f"practice configuration app {app_id} names graded kinds or a spent budget rule it lacks")
        for key in ("maxModelCallsPerTurn", "maxLineMoves", "maxTurnSeconds"):
            if key in block:
                number(block[key], f"apps.{app_id}.{key}")
    return config


def load_config(files: tuple[Path, ...] | None = None) -> dict:
    """The practice configuration: the file under config/, or the first of the files handed in.
    With no file there is no practice: every app reads as absent."""
    for path in files or CONFIG_FILES:
        if path.is_file():
            return validate(json.loads(path.read_text(encoding="utf-8")))
    return {"transcriptTtlHours": 1, "budget": {"dailyUsd": 1, "monthlyUsd": 1}, "apps": {}}


def micro(usd: float) -> int:
    """Whole millionths of a dollar, rounded up so a limit is never read as larger than it is."""
    return int(math.ceil(round(float(usd) * memory_store.MICRO, 6)))


# ---------------------------------------------------------------------------------------------
# The model: tier resolution, models and rates


# The one per-model capability map: config/model_capabilities.json.
CAPABILITY_FILES = (HERE.parent / "config" / "model_capabilities.json",)
_DATED = re.compile(r"-\d{8}$")
_BRACKET = re.compile(r"\[[^\]]*\]$")


def load_thinking_off(files: tuple[Path, ...] | None = None) -> dict[str, dict]:
    """The thinking_off rows of the capability map, keyed by canonical model id. A missing or malformed file raises:
    with no map a model that thinks by default could spend a reply's whole ceiling before any text."""
    for path in files or CAPABILITY_FILES:
        if path.is_file():
            rows = json.loads(path.read_text(encoding="utf-8")).get("thinking_off")
            if not isinstance(rows, dict) or not all(isinstance(v, dict) and isinstance(v.get("type"), str)
                                                     for v in rows.values()):
                raise ValueError(f"{path.name} has no valid thinking_off object")
            return rows
    raise FileNotFoundError("config/model_capabilities.json is not present")


def thinking_off_shape(rows: dict, model: str) -> dict | None:
    """The request value that turns thinking off for `model` (date suffix and bracket annotation stripped, exact match
    afterwards), or None when the map has no evidence-backed row for it."""
    shape = rows.get(_DATED.sub("", _BRACKET.sub("", (model or "").strip())))
    return dict(shape) if isinstance(shape, dict) else None


class LiveDeps:
    """`complete` and `rates` on config/models.json: a tier is one of its tiers by name, and `cheapest` is the first of its
    tier_order. The model id, the rates and the name of the key's environment variable come from that file only. The key
    is read at call time and never logged. Every call sends the model's thinking-off shape from the capability map
    (config/model_capabilities.json), so hidden reasoning never spends the reply's token ceiling; a reply with no text
    raises ProviderUnavailable naming its stop reason."""

    def __init__(self, config: dict | None = None, key_reader=None, http_post=None, thinking_off: dict | None = None):
        self.config = config or live.load_models()
        self.key_reader = key_reader or live.env_key
        self.http_post = http_post or live.urllib_post
        self.thinking_off = load_thinking_off() if thinking_off is None else thinking_off

    def _thinking(self, model: str) -> dict:
        """{"thinking": shape} to spread into a request body, or {} for a model the map holds no row for."""
        shape = thinking_off_shape(self.thinking_off, model)
        return {} if shape is None else {"thinking": shape}

    def _tier(self, tier: str) -> dict:
        name = self.config["tier_order"][0] if tier == "cheapest" else tier
        spec = self.config["tiers"].get(name)
        if not isinstance(spec, dict):
            raise ValueError("no such model tier")
        return spec

    def rates(self, tier: str) -> dict:
        """{"input", "output"} dollars per million tokens of the tier's model; ValueError when the file prices none."""
        price = (self.config.get("pricing_usd_per_million_tokens") or {}).get(self._tier(tier)["model"])
        if not price:
            raise ValueError("no price for the tier's model")
        return {"input": float(price["input"]), "output": float(price["output"])}

    def complete(self, tier: str, system: str, messages: list, max_tokens: int) -> tuple[str, dict]:
        spec = self._tier(tier)
        key = self.key_reader(self.config["anthropic"]["api_key_env"])
        if not key:
            raise live.ProviderUnavailable("key unavailable")
        body = {"model": spec["model"], "max_tokens": int(max_tokens), "system": system, "messages": messages,
                **self._thinking(spec["model"])}
        if spec.get("temperature", 0) is not None:
            body["temperature"] = spec.get("temperature", 0)
        timeout = provider_timeout(self.config)
        reply = self.http_post(self.config["anthropic"]["url"],
                               {"x-api-key": key, "anthropic-version": self.config["anthropic"]["api_version"]},
                               body, timeout)
        text = "".join(p.get("text", "") for p in reply.get("content", []) if p.get("type") == "text")
        usage = reply.get("usage") or {}
        counted = [usage.get(k) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")]
        if not text.strip():
            raise live.ProviderUnavailable(f"reply carried no text (stop_reason {reply.get('stop_reason')})")
        if not isinstance(usage.get("output_tokens"), int) or not isinstance(counted[0], int):
            raise live.ProviderUnavailable("reply carried no usage")
        return text, {"inputTokens": sum(n for n in counted if isinstance(n, int)),
                      "outputTokens": usage["output_tokens"]}


    def complete_tools(self, tier: str, system: str, messages: list, max_tokens: int, tools: list,
                       allow_tools: bool = True, timeout: float | None = None) -> tuple[list, dict]:
        """One call of a tool loop: the reply's text and tool_use content blocks and its usage. The key, the model, the
        tier, the timeout and the usage rules are complete()'s. `tools` are Anthropic tool definitions, sent whenever
        given (the API needs them while earlier tool blocks are in the messages); with allow_tools False the call may not
        use them (tool_choice none), so it must answer in text."""
        spec = self._tier(tier)
        key = self.key_reader(self.config["anthropic"]["api_key_env"])
        if not key:
            raise live.ProviderUnavailable("key unavailable")
        # The tier's thinking-off shape, as complete() sends it: a model that thinks by default can spend the reply's
        # whole token ceiling on thinking before any text or tool use, which ends in a reply with neither.
        body = {"model": spec["model"], "max_tokens": int(max_tokens), "system": system, "messages": messages,
                **self._thinking(spec["model"])}
        if tools:
            body["tools"] = tools
            if not allow_tools:
                body["tool_choice"] = {"type": "none"}
        if spec.get("temperature", 0) is not None:
            body["temperature"] = spec.get("temperature", 0)
        limit = provider_timeout(self.config)
        if timeout is not None:
            limit = min(limit, float(timeout))
        reply = self.http_post(self.config["anthropic"]["url"],
                               {"x-api-key": key, "anthropic-version": self.config["anthropic"]["api_version"]},
                               body, limit)
        content = [p for p in reply.get("content", []) if isinstance(p, dict) and p.get("type") in ("text", "tool_use")]
        has_text = any(p.get("type") == "text" and str(p.get("text", "")).strip() for p in content)
        has_tool = allow_tools and bool(tools) and any(p.get("type") == "tool_use" for p in content)
        usage = reply.get("usage") or {}
        counted = [usage.get(k) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")]
        if not isinstance(usage.get("output_tokens"), int) or not isinstance(counted[0], int) or not (has_text or has_tool):
            raise live.ProviderUnavailable(
                f"reply carried no text, no tool use or no usage (stop_reason {reply.get('stop_reason')})")
        return content, {"inputTokens": sum(n for n in counted if isinstance(n, int)),
                         "outputTokens": usage["output_tokens"]}


_LIVE: dict[str, LiveDeps] = {}


def live_deps() -> LiveDeps:
    if "deps" not in _LIVE:
        _LIVE["deps"] = LiveDeps()
    return _LIVE["deps"]


def cost_micro(rates: dict, input_tokens: int, output_tokens: int) -> int:
    """Millionths of a dollar for one call: `rates` are dollars per million tokens, so a token costs its rate in
    millionths of a dollar."""
    return int(math.ceil(input_tokens * float(rates["input"]) + output_tokens * float(rates["output"])))


def estimate_tokens(chars: int) -> int:
    return int(math.ceil(chars / CHARS_PER_TOKEN))


def worst_case_tokens(module: Any, block: dict, first_input: int) -> tuple[int, int]:
    """(input tokens, output tokens) the whole turn may use at most. One call for an app without a tool loop; for one
    with a loop, every call it may make at the loop's worst input: the first call's input, the tool definitions, and
    each earlier round's model output and tool results."""
    max_out = int(block["maxOutputTokens"])
    shape = module.loop_shape(block) if callable(getattr(module, "loop_shape", None)) else None
    calls = max(1, int(shape["calls"])) if shape else 1
    if calls == 1:
        return first_input, max_out
    per_call = first_input + int(shape["toolTokens"]) + (calls - 1) * (max_out + int(shape["roundTokens"]))
    return calls * per_call, calls * max_out


def usd(micro_usd: float) -> float:
    """Dollars to five decimals from millionths of a dollar."""
    return round(float(micro_usd) / memory_store.MICRO, 5)


def _dollars(value: float) -> str:
    """A dollar amount as the money configuration draws it (config/money-format.json)."""
    return money_format.money(value)


def limit_lines(config: dict, block: dict, cap: int | None = None) -> list[str]:
    """The limits that apply to a turn, in plain sentences, rendered from the practice configuration's values. `cap` is the
    session's own turn cap, given for a build your own app, whose cap depends on the blocks planned."""
    words, plural, said = practice_apps.words, practice_apps.plural, _WORDING["limits"]
    calls = int(block.get("maxModelCallsPerTurn", 1))
    lines = [said["oneModelCall"] if calls == 1 else said["modelCalls"].format(calls=words(calls))]
    if "maxLineMoves" in block:
        lines.append(said["lineMoves"].format(moves=words(int(block["maxLineMoves"]))))
    if "maxTurnSeconds" in block and calls > 1:
        lines.append(said["turnSeconds"].format(seconds=float(block["maxTurnSeconds"])))
    people, window = person_limit(block)
    asked = question_limit(block)
    if is_builder(block):
        lines += [plural(said["gradedAnswers"], int(cap if cap is not None else turn_cap(block))),
                  plural(said["blocks"], people, size=words(int(block[BUILDER_KEY])))]
    else:
        lines += [plural(said["turns"], int(block["maxTurnsPerSession"])) if asked is None
                  else plural(said["questions"], asked),
                  plural(said["sessions" if window == "month" else "exercises"], people)]
    lines += [said["budget"].format(daily=_dollars(config["budget"]["dailyUsd"]),
                                    monthly=_dollars(config["budget"]["monthlyUsd"])),
              said["outputTokens"].format(tokens=int(block["maxOutputTokens"]))]
    return lines


def _priced(steps: list, rates: dict) -> list[dict]:
    """The steps with each model call's cost from its real tokens and the tier's rates, five decimals."""
    out = []
    for step in steps:
        step = dict(step)
        if isinstance(step.get("model"), dict):
            m = step["model"]
            exact = int(m["inputTokens"]) * float(rates["input"]) + int(m["outputTokens"]) * float(rates["output"])
            step["model"] = {"inputTokens": int(m["inputTokens"]), "outputTokens": int(m["outputTokens"]),
                             "costUsd": usd(exact)}
        out.append(step)
    return out


def _earlier_totals(transcript: list) -> dict:
    """Model calls and tokens of the session's earlier turns, read from the traces stored in its transcript."""
    total = {"modelCalls": 0, "inputTokens": 0, "outputTokens": 0}
    for entry in transcript or []:
        if entry.get("role") != "coach" or not isinstance(entry.get("trace"), str):
            continue
        try:
            done = json.loads(entry["trace"]).get("totals") or {}
        except ValueError:
            continue
        for k in total:
            total[k] += int(done.get(k) or 0)
    return total


# ---------------------------------------------------------------------------------------------
# Requests


def _app_of(body: dict, config: dict, apps: dict) -> tuple[str, Any, dict] | None:
    app_id = body.get("app")
    if not isinstance(app_id, str) or not APP_ID.match(app_id) or app_id not in apps:
        return None
    return app_id, apps[app_id], config["apps"][app_id]


def _state(value: Any) -> tuple[bool, dict | None]:
    """(valid, the state), keeping only the fen, the moves and the solved flag a turn may carry."""
    if value is None:
        return True, None
    if not isinstance(value, dict):
        return False, None
    out: dict = {}
    if "fen" in value:
        if not isinstance(value["fen"], str) or not FEN.match(value["fen"]):
            return False, None
        out["fen"] = value["fen"]
    if "moves" in value:
        moves = value["moves"]
        if not isinstance(moves, list) or len(moves) > MAX_MOVES or not all(
                isinstance(m, str) and UCI.match(m) for m in moves):
            return False, None
        out["moves"] = moves
    if "solved" in value:
        if not isinstance(value["solved"], bool):
            return False, None
        out["solved"] = value["solved"]
    return True, out


def _budget_spent(store: memory_store.MemoryStore, config: dict) -> bool:
    day_spent, month_spent = store.practice_spent()
    return day_spent >= micro(config["budget"]["dailyUsd"]) or month_spent >= micro(config["budget"]["monthlyUsd"])


def allowance(email: str, body: dict, store: memory_store.MemoryStore, config: dict, apps: dict) -> dict:
    """The allowance of a build your own app: what the visitor may build today, read from the person's
    day count and the budget. It takes no count, makes no model call and starts no session."""
    found = _app_of(body, config, apps)
    if found is None or not is_builder(found[2]):
        return refusal(400, "bad-request")
    app_id, module, block = found
    people, window = person_limit(block)
    shown = module.offered(block)
    return _response(200, {
        "app": app_id, "languages": list(block["languages"]), "kinds": shown["kinds"], "gradedKinds": shown["gradedKinds"],
        "translateAnswerModes": list(block["translateAnswerModes"]), "graded": not _budget_spent(store, config),
        **({"kindsByLanguage": shown["kindsByLanguage"]} if "kindsByLanguage" in shown else {}),
        "limits": {"blocksPerDay": people, "blocksLeft": max(0, people - store.practice_person_count(email, app_id, window)),
                   "maxExercisesPerBlock": int(block[BUILDER_KEY]), "window": window,
                   "resetsAt": store.practice_window_resets_at(window)}})


def _start_builder(email: str, body: dict, store: memory_store.MemoryStore, deps: Any, config: dict, app_id: str,
                   module: Any, block: dict) -> dict:
    """The start of a build your own session: the plan is checked (400) before any count, the plan's blocks are taken from
    the person's day and one session from the site's day, and a spent budget starts the session ungraded (or refuses it when
    the configuration says so). The reply carries the limits and no opening."""
    language = body.get("language")
    if not isinstance(language, str) or not LANGUAGE.match(language):
        return refusal(400, "bad-request")
    try:
        begun = module.start({**block, "app": app_id, "language": language, "plan": body.get("plan")}, deps)
        context = begun["context"]
    except (ValueError, KeyError, TypeError, OSError):
        return refusal(400, "bad-request")
    people, window = person_limit(block)
    amount = len(context["blocks"])
    try:
        used = store.take_practice_session(email, app_id, people, int(block["siteSessionsPerDay"]), window, amount)
    except memory_store.PracticePerson as exc:
        return refusal(429, "person", "personBlocks", blocksLeft=max(0, exc.limit - exc.used), window=window,
                       resetsAt=store.practice_window_resets_at(window))
    except memory_store.PracticeSite:
        return refusal(429, "site", "siteFull")
    given_back = False
    try:
        if _budget_spent(store, config):
            if block.get("whenBudgetSpent") != "ungraded":
                store.give_back_practice_session(email, app_id, window, amount)
                given_back = True
                return refusal(429, "budget")
            context["graded"] = False
        cap = amount * int(block[BUILDER_KEY])
        session_id = store.new_practice_session(email, app_id, context, [], cap, 0, float(config["transcriptTtlHours"]))
    except Exception:
        if not given_back:
            try:
                store.give_back_practice_session(email, app_id, window, amount)
            except Exception:  # noqa: BLE001 - the failure being raised matters more than the give back
                pass
        raise
    _log({"event": "practice_start", "app": app_id, "language": language, "blocks": amount,
          "graded": context["graded"]})
    return _response(200, {"sessionId": session_id, "app": app_id, "graded": context["graded"],
                           "limits": {"blocksPerDay": people, "blocksLeft": max(0, people - used), "turnsLeft": cap,
                                      "maxExercisesPerBlock": int(block[BUILDER_KEY]), "window": window,
                                      "resetsAt": store.practice_window_resets_at(window)}})


def start(email: str, body: dict, store: memory_store.MemoryStore, deps: Any, config: dict, apps: dict) -> dict:
    found = _app_of(body, config, apps)
    if found is None:
        return refusal(400, "bad-request")
    app_id, module, block = found
    if is_builder(block):
        return _start_builder(email, body, store, deps, config, app_id, module, block)
    language = body.get("language")
    if language is not None and (not isinstance(language, str) or not LANGUAGE.match(language)):
        return refusal(400, "bad-request")
    allowed = block.get("languages")
    if allowed is not None and language is not None and language not in allowed:
        return refusal(400, "bad-request")
    app_config = {**block, "app": app_id, **({"language": language} if language else {})}
    day_cap, month_cap = micro(config["budget"]["dailyUsd"]), micro(config["budget"]["monthlyUsd"])
    people, window = person_limit(block)
    refused_text = "personDay" if window == "day" else None
    try:
        # The counts, before anything is built or any model could be called.
        used = store.take_practice_session(email, app_id, people, int(block["siteSessionsPerDay"]), window)
    except memory_store.PracticePerson as exc:
        return refusal(429, "person", refused_text, sessionsLeft=max(0, exc.limit - exc.used), window=window)
    except memory_store.PracticeSite:
        return refusal(429, "site")
    # Which of the person's puzzles this is: the app picks from the person's own order for the window, so the exercises
    # of one window never repeat while the source holds enough (chess_mentor.start).
    app_config["personOrder"] = {"seed": f"{email}|{app_id}|{store.practice_window_key(window)}", "index": used - 1}
    given_back = False
    try:
        day_spent, month_spent = store.practice_spent()
        if day_spent >= day_cap or month_spent >= month_cap:
            store.give_back_practice_session(email, app_id, window)
            given_back = True
            return refusal(429, "budget")
        try:
            begun = module.start(app_config, deps)
            context = begun.pop("context")
            opening = begun["opening"]
        except (ValueError, KeyError, TypeError):
            store.give_back_practice_session(email, app_id, window)
            given_back = True
            return refusal(400, "bad-request")
        cap = turn_cap(block)
        asked = question_limit(block)
        turns_left = cap if asked is None else max(0, asked - store.practice_questions_used(email, app_id))
        baseline = estimate_tokens(len(json.dumps(context, ensure_ascii=False)) + PROMPT_OVERHEAD_CHARS)
        session_id = store.new_practice_session(
            email, app_id, context, [{"role": "coach", "text": str(opening.get("text") or "")}], cap, baseline,
            float(config["transcriptTtlHours"]))
    except Exception:
        if not given_back:
            try:
                store.give_back_practice_session(email, app_id, window)
            except Exception:  # noqa: BLE001 - the failure being raised matters more than the give back
                pass
        raise
    _log({"event": "practice_start", "app": app_id, "language": language})
    return _response(200, {"sessionId": session_id, "app": app_id, **begun,
                           "limits": {"turnsLeft": turns_left, "sessionsLeft": max(0, people - used),
                                      "window": window}})


def turn(email: str, body: dict, store: memory_store.MemoryStore, deps: Any, config: dict, apps: dict) -> dict:
    checks_started = time.perf_counter()
    # A build your own app's graded answer is {sessionId, kind, itemId, answer}; every other app's turn is a message.
    answered = "answer" in body
    session_id, message = body.get("sessionId"), body.get("answer" if answered else "message")
    if not isinstance(session_id, str) or not SESSION_ID.match(session_id):
        return refusal(400, "bad-request")
    if not isinstance(message, str) or not message.strip() or len(message) > MAX_MESSAGE:
        return refusal(400, "bad-request")
    ok, state = _state(body.get("state"))
    if not ok:
        return refusal(400, "bad-request")
    session = store.practice_session(session_id)
    if session is None or session.get("email") != email:  # an absent, expired or another person's session
        return refusal(400, "bad-request")
    app_id = str(session.get("app") or "")
    if app_id not in apps or app_id not in config["apps"]:
        return refusal(400, "bad-request")
    module, block = apps[app_id], config["apps"][app_id]
    builder = is_builder(block)
    if builder != answered:
        return refusal(400, "bad-request")
    asked = question_limit(block)
    message = message.strip()
    prepared: dict = {}
    if builder:
        # The exercise, its expected answer and the prompt come from the bank by the item's own id, never from the page.
        state = {"kind": body.get("kind"), "itemId": body.get("itemId")}
        try:
            prepared = module.prepare(session.get("context") or {}, state["kind"], state["itemId"], message, block)
        except (ValueError, KeyError, TypeError, OSError):
            return refusal(400, "bad-request")
        if not (session.get("context") or {}).get("graded", True):  # started with the budget spent: show, never grade
            return refusal(429, "budget", "gradedOff", expected=prepared["expected"])
    # A daily question app has one count, the person's day of questions, and no cap of its own on a session: the turn
    # lock below only needs to take one more than the turns already used.
    cap = int(session.get("turns", 0)) + 1 if asked is not None else int(session.get("turnCap") or turn_cap(block))
    if int(session.get("turns", 0)) >= cap:
        return refusal(429, "turns", turnsLeft=0, done=True)
    try:
        rates = deps.rates(block["tier"])
    except Exception:  # noqa: BLE001 - no price, no call: the budget cannot be checked, so nothing is spent
        _log({"event": "practice_turn", "app": app_id, "outcome": "unpriced"})
        return refusal(503, "unavailable")
    day_cap, month_cap = micro(config["budget"]["dailyUsd"]), micro(config["budget"]["monthlyUsd"])
    try:
        store.take_practice_turn(session_id, cap)
    except memory_store.PracticeTurns:
        return refusal(409, "busy") if asked is not None else refusal(429, "turns", turnsLeft=0, done=True)
    except memory_store.PracticeBusy:
        return refusal(409, "busy")
    # The session as it is now that this turn holds its lock: an earlier turn may have finished since the first read.
    session = store.practice_session(session_id)
    if session is None:
        store.release_practice_turn(session_id)
        return refusal(400, "bad-request")
    # The person's day of questions, counted before any model call and given back whenever the mentor does not answer.
    questions_used = 0
    if asked is not None:
        try:
            questions_used = store.take_practice_question(email, app_id, asked)
        except memory_store.PracticeQuestions:
            store.release_practice_turn(session_id)
            return refusal(429, "questions", turnsLeft=0, done=False)
        except Exception:
            store.release_practice_turn(session_id)
            raise

    def unspend() -> None:
        store.release_practice_turn(session_id)
        if asked is not None:
            store.give_back_practice_question(email, app_id)

    if builder:  # the exact prompt this answer sends, measured, plus the framing around its messages
        first_in = estimate_tokens(prepared["chars"]) + MESSAGE_OVERHEAD_TOKENS
    else:
        first_in = int(session.get("inputTokens", 0)) + estimate_tokens(len(message)) + MESSAGE_OVERHEAD_TOKENS
    worst = cost_micro(rates, *worst_case_tokens(module, block, first_in))
    try:
        store.reserve_practice_budget(worst, day_cap, month_cap)
    except memory_store.PracticeBudget:
        unspend()
        return refusal(429, "budget", "gradedOff", expected=prepared["expected"]) if builder else refusal(429, "budget")
    except Exception:
        unspend()
        raise
    checks_ms = practice_apps.elapsed_ms(checks_started)
    transcript = list(session.get("transcript") or [])
    started = time.monotonic()
    try:
        out = module.reply(session.get("context") or {}, transcript, message, state, block, deps)
        text, usage = out[0], out[1]
        run = out[2] if len(out) > 2 and isinstance(out[2], dict) else {}
        used_in, used_out = int(usage["inputTokens"]), int(usage["outputTokens"])
        actual = cost_micro(rates, used_in, used_out)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("empty reply")
    except Exception as exc:  # noqa: BLE001 - the visitor is told to try again; logged by type only
        unspend()
        # Calls of a tool loop that were answered before the failure were spent: the app names their usage on the
        # exception, and only that real cost stays charged.
        spent = getattr(exc, "practice_usage", None) or {}
        store.settle_practice_budget(cost_micro(rates, int(spent.get("inputTokens", 0)),
                                                int(spent.get("outputTokens", 0))) - worst)
        # A provider failure names its cause in a fixed sentence (an HTTP status, a stop reason): never the visitor's
        # message or the reply, so it is safe to log.
        reason = str(exc) if type(exc).__name__ == "ProviderUnavailable" else None
        _log({"event": "practice_turn", "app": app_id, "outcome": "failed", "error_type": type(exc).__name__,
              **({"detail": reason} if reason else {})})
        return refusal(503, "unavailable")
    latency_ms = int((time.monotonic() - started) * 1000)
    # The real cost of every call replaces the worst case reserved for the turn.
    settle_started = time.perf_counter()
    store.settle_practice_budget(actual - worst)
    turns_used = int(session.get("turns", 0))  # this turn counted at the lock
    # What the visitor sees left: the session's turns, or for a daily question app the day's questions across exercises.
    turns_left = max(0, cap - turns_used) if asked is None else max(0, asked - questions_used)
    exercise_over = asked is None and turns_used >= cap
    model_calls = int(run.get("modelCalls", 1))
    tool_calls = int(run.get("toolCalls", 0))
    steps = [{"kind": "code", "ms": checks_ms,
              "label": _WORDING["steps"]["checked"]}]
    steps += _priced(run.get("steps") or [{"kind": "answer", "label": _WORDING["steps"]["answered"],
                                           "ms": latency_ms, "model": {"inputTokens": used_in,
                                                                       "outputTokens": used_out}}], rates)
    steps.append({"kind": "code", "ms": practice_apps.elapsed_ms(settle_started),
                  "label": _WORDING["steps"]["settled"]})
    earlier = _earlier_totals(transcript)
    trace = {
        "tier": block["tier"],
        "steps": steps,
        "totals": {"ms": sum(int(st.get("ms") or 0) for st in steps), "modelCalls": model_calls,
                   "toolCalls": tool_calls, "inputTokens": used_in, "outputTokens": used_out,
                   "costUsd": round(sum(st["model"]["costUsd"] for st in steps if isinstance(st.get("model"), dict)),
                                    5)},
        "session": {"modelCalls": earlier["modelCalls"] + model_calls,
                    "inputTokens": earlier["inputTokens"] + used_in, "outputTokens": earlier["outputTokens"] + used_out,
                    "costUsd": usd(int(session.get("costMicroUsd", 0)) + actual),
                    "turnsLeft": turns_left},
        "limits": limit_lines(config, block, cap),
    }
    transcript += [{"role": "visitor", "text": message},
                   {"role": "coach", "text": text, "trace": json.dumps(trace, ensure_ascii=False, separators=(",", ":"))}]
    store.finish_practice_turn(session_id, transcript, int(run.get("nextInputTokens", used_in + used_out)), actual)
    _log({"event": "practice_turn", "app": app_id, "outcome": "answered", "turns": turns_used,
          "model_calls": model_calls, "tool_calls": tool_calls, "input_tokens": used_in, "output_tokens": used_out,
          "micro_usd": actual, "latency_ms": latency_ms})
    if builder:  # the validated feedback card
        return _response(200, {"feedback": json.loads(text), "turnsLeft": turns_left, "done": exercise_over, "trace": trace})
    return _response(200, {"reply": {"text": text}, "turnsLeft": turns_left, "done": exercise_over, "trace": trace})
