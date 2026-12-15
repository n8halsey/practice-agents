"""The one model call of the live commands: the Anthropic Messages API over plain HTTP.

The loop's LiveDeps (practice/loop.py) builds each request from config/models.json and sends it with urllib_post. The
key is read from the environment variable that file names under anthropic.api_key_env, at call time, and is never written
anywhere. Nothing in this module runs unless a live command is started.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

MODELS_FILE = Path(__file__).resolve().parents[1] / "config" / "models.json"


class ProviderUnavailable(Exception):
    """The model could not answer: no key, a failed request, or a reply the loop cannot use."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def load_models(path: Path = MODELS_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def env_key(name: str) -> str | None:
    """The key held in the named environment variable, or None when it is not set or is empty."""
    return (os.environ.get(name) or "").strip() or None


def urllib_post(url: str, headers: dict, body: dict, timeout: float) -> dict:
    """POST a JSON body and return the JSON reply; raises ProviderUnavailable on any failure."""
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST", headers={"content-type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        raise ProviderUnavailable(f"HTTP {exc.code}", status=exc.code) from None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise ProviderUnavailable(type(exc).__name__) from None
