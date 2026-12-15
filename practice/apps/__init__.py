"""The registry of practice apps.

One module per app sits in this folder, named for the app (languages_builder.py, chess_mentor.py). A module exposes:

- APP_ID: str, the app's id as a request names it ("languages", "chess").
- start(config, deps) -> dict: the start payload's `opening` plus `lesson` or `puzzle`, and a private `context` dict that
  is stored with the session and never sent to the person. `config` is the app's block of config/practice.json plus
  `app` and, when the request named one, `language`.
- reply(context, transcript, message, state, config, deps) -> (text, {"inputTokens", "outputTokens"}) or
  (text, usage, run), where `transcript` is the held list of {"role": "visitor" | "coach", "text"}, oldest first,
  usage sums every model call of the turn, and `run` is {"steps", "modelCalls", "toolCalls",
  "nextInputTokens"}: the trace steps in order, each `model` or `answer` step carrying the call's own
  {"inputTokens", "outputTokens"} (practice/loop.py prices them), and the next turn's first input size.
- optionally loop_shape(config) -> {"calls", "toolTokens", "roundTokens"} for an app that runs a tool loop: the most
  model calls a turn may make, the tokens its tool definitions add to a call, and the most tokens one round of tool
  results adds. practice/loop.py reserves the whole loop's worst case from it before the first call.

`discover` finds the modules by file name and refuses one that is missing any of the three, or that fails to import, so
an absent or broken module is simply not offered. `available` offers only the apps that are enabled in the practice
configuration and present.

Every rule and limit is read from the practice configuration (config/practice.json) and every fixed sentence a person
or a model reads from the practice wording (config/practice-wording.json); neither is written in code. SETTINGS and WORDING are those files as read at start,
empty when absent; an app module reads its own sections when it loads, so an app whose sections are missing fails to
load and is not offered.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SETTINGS_FILES = (ROOT / "config" / "practice.json",)
WORDING_FILES = (ROOT / "config" / "practice-wording.json",)


def _first(files: tuple[Path, ...]) -> dict:
    for path in files:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return {}


SETTINGS = _first(SETTINGS_FILES)
WORDING = _first(WORDING_FILES)


def plural(forms: dict, n: int | float, **values: Any) -> str:
    """The `one` or `other` sentence of a wording pair, filled with n in words and the other values."""
    return forms["one" if n == 1 else "other"].format(n=words(n), **values)
INTERFACE = ("APP_ID", "start", "reply")


def _load(path: Path):
    """The module at `path`; None when it cannot be imported or lacks the interface."""
    name = f"{__name__}.{path.stem}" if path.parent == HERE else f"practice_apps_extra.{path.stem}"
    if path.parent == HERE and name in sys.modules:
        module = sys.modules[name]
    else:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:  # noqa: BLE001 - a module that cannot load is not offered, and never breaks the others
            sys.modules.pop(name, None)
            return None
    app_id = getattr(module, "APP_ID", None)
    if not isinstance(app_id, str) or not app_id.strip():
        return None
    if not callable(getattr(module, "start", None)) or not callable(getattr(module, "reply", None)):
        return None
    return module


def discover(directory: Path | None = None) -> dict[str, Any]:
    """{app id: module} of every module in the folder that has the whole interface, found by file name; a file whose
    name starts with an underscore is never read."""
    found: dict[str, Any] = {}
    for path in sorted(Path(directory or HERE).glob("*.py")):
        if path.name.startswith("_"):
            continue
        module = _load(path)
        if module is not None and module.APP_ID not in found:
            found[module.APP_ID] = module
    return found


def available(config: dict, directory: Path | None = None) -> dict[str, Any]:
    """{app id: module} of the apps that are enabled in the practice configuration and present."""
    apps = (config or {}).get("apps") or {}
    return {app_id: module for app_id, module in discover(directory).items()
            if isinstance(apps.get(app_id), dict) and apps[app_id].get("enabled") is True}


def words(n: int | float) -> str:
    """A small whole number in words (zero to twenty, and thirty to ninety by tens), otherwise in digits."""
    if float(n) == int(n):
        n = int(n)
        shared = WORDING["shared"]
        if 0 <= n < len(shared["numberWords"]):
            return shared["numberWords"][n]
        if str(n) in shared["tensWords"]:
            return shared["tensWords"][str(n)]
    return f"{n:g}" if isinstance(n, float) else str(n)


def elapsed_ms(since: float) -> int:
    """Whole milliseconds measured from a time.perf_counter() reading."""
    return max(0, int(round((time.perf_counter() - since) * 1000)))


def chat_messages(transcript: list, message: str, opener: str | None = None) -> list[dict]:
    """The model's messages for a turn: the held transcript then the visitor's new message, as alternating user
    and assistant roles that begin with a user message (a coach opening comes first in a transcript, so a short opener
    stands in for the visitor's arrival), consecutive turns of one role joined."""
    out: list[dict] = []

    def add(role: str, text: str) -> None:
        if out and out[-1]["role"] == role:
            out[-1]["content"] += "\n" + text
        else:
            out.append({"role": role, "content": text})

    for turn in transcript or []:
        add("user" if turn.get("role") == "visitor" else "assistant", str(turn.get("text") or ""))
    add("user", message)
    if out[0]["role"] != "user":
        out.insert(0, {"role": "user", "content": opener or WORDING["shared"]["opener"]})
    return out
