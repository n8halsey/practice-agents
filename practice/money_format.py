"""The money formatter: every cost reads as a fraction of US dollars, set in one file.

The presentation rule lives in config/money-format.json and nowhere else. This module only applies what that file says,
so a change of presentation is an edit of the file and never of code. Every amount passed in is a number of US dollars.
"""
from __future__ import annotations

import json
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
FORMAT_FILES = (HERE.parent / "config" / "money-format.json",)


@lru_cache(maxsize=1)
def config() -> dict:
    """The money configuration."""
    for path in FORMAT_FILES:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError("config/money-format.json is not present")


def presentations() -> list[str]:
    """The names of the presentations the configuration defines."""
    return list(config()["presentations"])


def active() -> str:
    """The presentation the configuration makes active."""
    return config()["active"]


def _presentation(name: str) -> dict:
    found = config()["presentations"].get(name)
    if found is None:
        raise ValueError(f"money-format.json names no presentation {name!r}")
    return found


def _decimal(usd: Any) -> Decimal:
    return Decimal(repr(float(usd)))


def _plain(value: Decimal) -> str:
    """A decimal in plain digits with its trailing zeros dropped, 0.0100 as 0.01 and 3.000 as 3."""
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"


def _significant(value: Decimal, digits: int) -> Decimal:
    if value == 0:
        return Decimal(0)
    exponent = value.adjusted() - digits + 1
    return value.quantize(Decimal(1).scaleb(exponent), rounding=ROUND_HALF_UP)


def _sign(value: Decimal) -> str:
    return "-" if value < 0 else ""


def money_in(name: str, usd: Any) -> str:
    """One amount in US dollars, in the named presentation of the configuration."""
    p, symbol = _presentation(name), config()["currencySymbol"]
    value = _decimal(usd)
    if abs(value) >= 1:
        places = int(p["oneDollarOrMore"]["decimals"])
        rounded = abs(value).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
        return f"{_sign(value)}{symbol}{format(rounded, ',f')}"
    under = p["underOneDollar"]
    if "significantDigits" in under:
        rounded = abs(_significant(value, int(under["significantDigits"])))
        return f"{_sign(value) if rounded else ''}{symbol}{_plain(rounded)}"
    places = int(under["maxDecimals"])
    units = (value * Decimal(under["unitsPerDollar"])).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    word = under["unitSingular"] if abs(units) == 1 else under["unit"]
    return f"{_plain(units)} {word}"


def money(usd: Any) -> str:
    """One amount in US dollars, by the active presentation."""
    return money_in(active(), usd)


def money_thousands(usd: Any, name: str | None = None) -> str:
    """A round amount in thousands of dollars, 150000 as the symbol and 150k in every presentation that keeps the suffix."""
    t = _presentation(name or active())["thousands"]
    thousands = (_decimal(usd) / Decimal(t["divisor"])).quantize(Decimal(1), rounding=ROUND_HALF_UP)
    return f"{_sign(thousands)}{config()['currencySymbol']}{format(abs(thousands), ',f')}{t['suffix']}"
