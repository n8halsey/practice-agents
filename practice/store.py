"""An in-memory store for the practice loop.

It holds what the loop counts: questions and sessions per person, sessions per day for the whole site, the dollar budget
by day and by month, and the session records with their turn lock. Everything lives in the memory of one process and is
gone when the process ends. Each limit is checked and changed under one lock, so two threads can never both pass it.
The loop calls the methods below and nothing else.

The clock is injected (seconds since the epoch), so a test can move time. Days and months are UTC.
"""
from __future__ import annotations

import copy
import datetime as _dt
import json
import secrets
import threading
import time
from pathlib import Path

MICRO = 1_000_000  # dollars are held as whole millionths of a dollar
# A turn in flight holds its session this long at most, so a crashed call never strands it; the seconds are
# limits.turnLockSeconds in config/practice.json.
TURN_LOCK_S = int(json.loads((Path(__file__).resolve().parents[1] / "config" / "practice.json").read_text(
    encoding="utf-8"))["limits"]["turnLockSeconds"])


class PracticePerson(Exception):
    """The person started this window's sessions of the app already."""

    def __init__(self, used: int, limit: int):
        super().__init__("person limit")
        self.used, self.limit = used, limit


class PracticeQuestions(Exception):
    """The person asked the app's mentor the day's questions already (counted per person per UTC day)."""

    def __init__(self, used: int, limit: int):
        super().__init__("question limit")
        self.used, self.limit = used, limit


class PracticeSite(Exception):
    """The app's sessions across every person are at today's ceiling."""


class PracticeBudget(Exception):
    """The day's or the month's dollar budget cannot take the call's worst case."""


class PracticeTurns(Exception):
    """The session has used every turn it is allowed."""


class PracticeBusy(Exception):
    """A turn of the same session is still in flight."""


class MemoryStore:
    def __init__(self, clock=time.time):
        self.clock = clock
        self.counts: dict[tuple[str, str], int] = {}
        self.sessions: dict[str, dict] = {}
        self._lock = threading.RLock()

    # Time.

    def _now(self) -> _dt.datetime:
        return _dt.datetime.fromtimestamp(self.clock(), _dt.timezone.utc)

    def _iso(self, at: _dt.datetime | None = None) -> str:
        return (at or self._now()).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _day(self) -> str:
        return self._now().strftime("%Y-%m-%d")

    def _month(self) -> str:
        return self._now().strftime("%Y-%m")

    # Counters. Each one is a number under a pair of keys; a missing counter is zero.

    def _capped(self, pk: str, sk: str, cap: int, amount: int = 1) -> int | None:
        """Adds the amount (one by default) to a count while the whole amount fits under the cap; the new count, or None
        when it would pass the cap. An amount larger than the cap never fits, even on a count that does not exist yet."""
        if amount < 1 or amount > cap:
            return None
        with self._lock:
            now = self.counts.get((pk, sk), 0)
            if now + amount > cap:
                return None
            self.counts[(pk, sk)] = now + amount
            return now + amount

    def _uncount(self, pk: str, sk: str, amount: int = 1) -> None:
        """Takes the amount back, only when the count holds at least that much."""
        with self._lock:
            now = self.counts.get((pk, sk), 0)
            if now >= amount:
                self.counts[(pk, sk)] = now - amount

    def _count(self, pk: str, sk: str) -> int:
        with self._lock:
            return self.counts.get((pk, sk), 0)

    # Practice sessions. Every limit is one change under the lock, so two requests at once can never both pass it; the
    # dollar ceiling is reserved at a call's worst case before the call and settled to the real cost after it.

    def practice_window_resets_at(self, window: str) -> str:
        """When the person's count for this window starts again: the next UTC midnight for the day window
        ("2026-12-12T00:00:00Z"), the first of the next UTC month for the month window."""
        key = self.practice_window_key(window)
        if window == "day":
            nxt = _dt.date.fromisoformat(key) + _dt.timedelta(days=1)
        else:
            year, month = (int(p) for p in key.split("-"))
            nxt = _dt.date(year + (month == 12), month % 12 + 1, 1)
        return f"{nxt.isoformat()}T00:00:00Z"

    def practice_window_key(self, window: str) -> str:
        """The UTC period a person's practice count belongs to: the day ("2026-12-11") or the month ("2026-12"). The
        one place the day boundary of every practice limit is defined: _day() and _month(), in UTC."""
        if window == "day":
            return self._day()
        if window == "month":
            return self._month()
        raise ValueError(f"unknown practice window {window}")

    def practice_person_key(self, email: str, app: str, window: str = "month") -> tuple[str, str]:
        return f"PERSON#{email}", f"PRACTICE#{app}#{self.practice_window_key(window)}"

    def practice_person_count(self, email: str, app: str, window: str = "month") -> int:
        return self._count(*self.practice_person_key(email, app, window))

    def take_practice_session(self, email: str, app: str, person_limit: int, site_limit: int,
                              window: str = "month", amount: int = 1) -> int:
        """Counts one started session for the person in this UTC window (day or month, as the app's configuration
        names it) and for the site today, before the session exists; PracticePerson or PracticeSite when a limit is
        reached (and then nothing stays counted). The amount is how many the session uses of the person's limit (the
        blocks of a build your own plan); the site always counts one session. Returns the person's count after this."""
        with self._lock:
            pk, sk = self.practice_person_key(email, app, window)
            used = self._capped(pk, sk, person_limit, amount)
            if used is None:
                raise PracticePerson(self.practice_person_count(email, app, window), person_limit)
            if self._capped(f"DAY#{self._day()}", f"PRACTICE#{app}", site_limit) is None:
                self._uncount(pk, sk, amount)
                raise PracticeSite()
            return used

    def give_back_practice_session(self, email: str, app: str, window: str = "month", amount: int = 1) -> None:
        """Returns one counted session, and the amount it took of the person's limit (the session could not be created)."""
        with self._lock:
            self._uncount(*self.practice_person_key(email, app, window), amount)
            self._uncount(f"DAY#{self._day()}", f"PRACTICE#{app}")

    def practice_question_key(self, email: str, app: str) -> tuple[str, str]:
        return f"PERSON#{email}", f"PRACTICEQ#{app}#{self._day()}"

    def practice_questions_used(self, email: str, app: str) -> int:
        return self._count(*self.practice_question_key(email, app))

    def take_practice_question(self, email: str, app: str, limit: int) -> int:
        """Counts one question the person asks the app's mentor this UTC day, across every exercise of the day, before
        any model call; PracticeQuestions when the day's limit is used (and then nothing is counted). Returns the
        day's count after this one."""
        pk, sk = self.practice_question_key(email, app)
        used = self._capped(pk, sk, int(limit))
        if used is None:
            raise PracticeQuestions(self.practice_questions_used(email, app), int(limit))
        return used

    def give_back_practice_question(self, email: str, app: str) -> None:
        """Returns one counted question (the mentor did not answer it)."""
        self._uncount(*self.practice_question_key(email, app))

    def practice_spent(self) -> tuple[int, int]:
        """(millionths of a dollar spent today, this month) by the practice model calls."""
        return self._count(f"DAY#{self._day()}", "PRACTICEUSD"), self._count(f"MONTH#{self._month()}", "PRACTICEUSD")

    def _spend(self, pk: str, micro: int, cap: int | None) -> None:
        """Adds millionths of a dollar to one counter; with a cap, only while the counter plus this stays within it."""
        with self._lock:
            now = self.counts.get((pk, "PRACTICEUSD"), 0)
            if cap is not None and now + micro > cap:
                raise PracticeBudget()
            self.counts[(pk, "PRACTICEUSD")] = now + micro

    def reserve_practice_budget(self, micro: int, day_cap: int, month_cap: int) -> None:
        """Reserves a call's worst case against the day and the month; PracticeBudget when either would pass its
        ceiling (and then neither keeps the reservation)."""
        if micro > day_cap or micro > month_cap:
            raise PracticeBudget()
        with self._lock:
            day, month = f"DAY#{self._day()}", f"MONTH#{self._month()}"
            self._spend(day, micro, day_cap)
            try:
                self._spend(month, micro, month_cap)
            except PracticeBudget:
                self._spend(day, -micro, None)
                raise

    def settle_practice_budget(self, delta_micro: int) -> None:
        """Adds the difference between a call's real cost and the worst case reserved for it (usually negative)."""
        if delta_micro:
            with self._lock:
                self._spend(f"DAY#{self._day()}", delta_micro, None)
                self._spend(f"MONTH#{self._month()}", delta_micro, None)

    def new_practice_session(self, email: str, app: str, context: dict, transcript: list, turn_cap: int,
                             input_tokens: int, ttl_hours: float) -> str:
        """Stores a session with the transcript's time to live; its id is returned."""
        session_id = secrets.token_urlsafe(16)
        record = {"email": email, "app": app, "context": context, "transcript": transcript, "turns": 0,
                  "turnCap": int(turn_cap), "inputTokens": int(input_tokens), "costMicroUsd": 0,
                  "createdAt": self._iso(), "ttl": int(self.clock() + float(ttl_hours) * 3600)}
        with self._lock:
            self.sessions[session_id] = copy.deepcopy(record)
        return session_id

    def practice_session(self, session_id: str) -> dict | None:
        """A copy of the session, or None when it is absent or past its time to live."""
        with self._lock:
            got = self.sessions.get(session_id)
            if not got or int(got.get("ttl") or 0) <= int(self.clock()):
                return None
            return copy.deepcopy(got)

    def take_practice_turn(self, session_id: str, cap: int) -> int:
        """Counts one turn and takes the session's lock before any model call; PracticeTurns when the cap is used,
        PracticeBusy when another turn of the session is in flight. Returns the turns used, this one included."""
        with self._lock:
            got = self.sessions.get(session_id)
            if got is None:
                raise PracticeBusy()
            until = got.get("inFlightUntil")
            if got.get("turns", 0) < int(cap) and (until is None or until < int(self.clock())):
                got["turns"] = got.get("turns", 0) + 1
                got["inFlightUntil"] = int(self.clock()) + TURN_LOCK_S
                return got["turns"]
            if got.get("turns", 0) >= int(cap):
                raise PracticeTurns()
            raise PracticeBusy()

    def release_practice_turn(self, session_id: str) -> None:
        """Gives back a turn whose model call failed, and releases the lock."""
        with self._lock:
            got = self.sessions.get(session_id)
            if got is not None:
                got["turns"] = got.get("turns", 0) - 1
                got.pop("inFlightUntil", None)

    def finish_practice_turn(self, session_id: str, transcript: list, input_tokens: int, cost_micro: int) -> None:
        """Stores the transcript and the next call's input size, adds the call's real cost, releases the lock."""
        with self._lock:
            got = self.sessions.get(session_id)
            if got is not None:
                got["costMicroUsd"] = got.get("costMicroUsd", 0) + int(cost_micro)
                got["transcript"] = copy.deepcopy(transcript)
                got["inputTokens"] = int(input_tokens)
                got["lastTurnAt"] = self._iso()
                got.pop("inFlightUntil", None)
