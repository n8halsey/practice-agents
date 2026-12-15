"""Shared fixtures for the tests: a movable clock, a scripted fake in place of the model, and a base class that calls
the loop directly against an in-memory store. No test makes a network call or reads a key."""
from __future__ import annotations

import copy
import io
import json
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from practice import apps as practice_apps
from practice import loop
from practice.store import MemoryStore

ROOT = Path(__file__).resolve().parents[1]
EMAIL = "guest@example.test"
OTHER = "other@example.test"
REPO_CONFIG = loop.load_config((ROOT / "config" / "practice.json",))
RATES = {"input": 1.0, "output": 5.0}  # dollars per million tokens


class Clock:
    def __init__(self, at=1_800_000_000.0):
        self.at = at

    def __call__(self):
        return self.at


class FakeDeps:
    """The fake model: records every call, answers a fixed line, and prices at RATES."""

    def __init__(self, text="Muy bien. Ahora dígame cuántos quiere.", usage=(900, 40), fail=False):
        self.text, self.usage, self.fail, self.calls = text, usage, fail, []

    def rates(self, tier):
        return dict(RATES)

    def complete(self, tier, system, messages, max_tokens):
        self.calls.append({"tier": tier, "system": system, "messages": copy.deepcopy(messages), "max_tokens": max_tokens})
        if self.fail:
            raise RuntimeError("model down")
        return self.text, {"inputTokens": self.usage[0], "outputTokens": self.usage[1]}

    def complete_tools(self, tier, system, messages, max_tokens, tools, allow_tools=True, timeout=None):
        self.calls.append({"tier": tier})
        if self.fail:
            raise RuntimeError("model down")
        return [{"type": "text", "text": "Look for a check."}], {"inputTokens": self.usage[0],
                                                                   "outputTokens": self.usage[1]}


class Base(unittest.TestCase):
    """Calls the loop's start, turn and allowance with an in-memory store and a configuration copy."""

    def setUp(self):
        self.clock = Clock()
        self.store = MemoryStore(clock=self.clock)
        self.model = FakeDeps()
        self.config = copy.deepcopy(REPO_CONFIG)
        self.out = io.StringIO()

    def apps(self, config=None):
        return practice_apps.available(config or self.config)

    def _run(self, call, *args):
        with redirect_stderr(self.out):
            res = call(*args)
        return res["statusCode"], json.loads(res["body"])

    def start(self, body, email=EMAIL, config=None, model=None):
        config = config or self.config
        return self._run(loop.start, email, body, self.store, model or self.model, config, self.apps(config))

    def turn(self, body, email=EMAIL, config=None, model=None):
        config = config or self.config
        return self._run(loop.turn, email, body, self.store, model or self.model, config, self.apps(config))

    def allowance(self, body, email=EMAIL, config=None):
        config = config or self.config
        return self._run(loop.allowance, email, body, self.store, config, self.apps(config))

    def stored_session(self, session_id):
        return self.store.practice_session(session_id)

    def spent(self):
        return self.store.practice_spent()
