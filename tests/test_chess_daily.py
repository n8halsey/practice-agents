"""The chess practice's two daily limits per person, exercises and questions to the mentor. Both numbers are read from
the configuration (the tests use numbers the repository file does not), they restart on the UTC day, a turn that fails
before the mentor answers is not charged, and one person's puzzles do not repeat in a day. The store is in memory, the
model is a scripted fake, and no network or model call is made."""
import copy
import unittest

from harness import EMAIL, OTHER, REPO_CONFIG, Base, FakeDeps
from test_agent_trace import text

from practice import live
from practice.apps import chess_mentor as cm


class FreshDeps(FakeDeps):
    """A fake with no scripted rng, so a start deals the person's own order, and an answer for every question."""

    def complete_tools(self, tier, system, messages, max_tokens, tools, allow_tools=True, timeout=None):
        self.calls.append({"tier": tier})
        if self.fail:
            raise live.ProviderUnavailable("HTTP 500")
        return [text("Look for a check.")], {"inputTokens": self.usage[0], "outputTokens": self.usage[1]}


class Daily(Base):
    EXERCISES, QUESTIONS = 4, 3

    def setUp(self):
        super().setUp()
        self.chess = copy.deepcopy(self.config)
        self.chess["apps"]["chess"].update(exercisesPerPersonPerDay=self.EXERCISES, questionsPerPersonPerDay=self.QUESTIONS)
        self.chess["transcriptTtlHours"] = 48  # an open exercise outlives the UTC midnight in the day boundary test
        self.deps = FreshDeps()

    def begin(self, email=EMAIL):
        return self.start({"app": "chess"}, email=email, config=self.chess, model=self.deps)

    def ask(self, sid, email=EMAIL, message="Where should I look?", deps=None):
        return self.turn({"sessionId": sid, "message": message}, email=email, config=self.chess,
                         model=deps or self.deps)

    def test_the_repository_file_names_both_daily_limits_and_no_monthly_or_per_session_one(self):
        chess = REPO_CONFIG["apps"]["chess"]
        self.assertIn("exercisesPerPersonPerDay", chess)
        self.assertIn("questionsPerPersonPerDay", chess)
        self.assertNotIn("sessionsPerPersonPerMonth", chess)
        self.assertNotIn("maxTurnsPerSession", chess)

    def test_the_start_reply_says_what_is_left_today_from_the_configuration(self):
        status, body = self.begin()
        self.assertEqual(status, 200, body)
        self.assertEqual(body["limits"], {"turnsLeft": self.QUESTIONS, "sessionsLeft": self.EXERCISES - 1, "window": "day"})

    def test_the_exercise_limit_is_read_from_the_configuration_and_refused_with_the_day_wording(self):
        for _ in range(self.EXERCISES):
            self.assertEqual(self.begin()[0], 200)
        status, out = self.begin()
        self.assertEqual((status, out["reason"], out["sessionsLeft"], out["window"]), (429, "person", 0, "day"))
        self.assertIn("today", out["error"])
        self.assertEqual(self.deps.calls, [])
        self.assertEqual(self.begin(OTHER)[0], 200)  # another person is not affected
        self.chess["apps"]["chess"]["exercisesPerPersonPerDay"] = self.EXERCISES + 1  # the number is the file's, not the code's
        self.assertEqual(self.begin()[0], 200)

    def test_the_question_limit_is_read_from_the_configuration_and_counts_across_exercises(self):
        sids = [self.begin()[1]["sessionId"] for _ in range(2)]
        for i in range(self.QUESTIONS):
            status, out = self.ask(sids[i % 2])
            self.assertEqual(status, 200, out)
            self.assertEqual(out["turnsLeft"], self.QUESTIONS - i - 1)
            self.assertFalse(out["done"])
        status, out = self.ask(sids[0])
        self.assertEqual((status, out["reason"], out["turnsLeft"], out["done"]), (429, "questions", 0, False))
        self.assertIn("today", out["error"])
        self.assertEqual(len(self.deps.calls), self.QUESTIONS)  # the refused question made no model call
        self.chess["apps"]["chess"]["questionsPerPersonPerDay"] = self.QUESTIONS + 1
        self.assertEqual(self.ask(sids[0])[0], 200)

    def test_a_new_exercise_after_the_questions_are_used_still_starts_and_reports_none_left(self):
        sid = self.begin()[1]["sessionId"]
        for _ in range(self.QUESTIONS):
            self.ask(sid)
        status, body = self.begin()
        self.assertEqual(status, 200, body)
        self.assertEqual(body["limits"]["turnsLeft"], 0)

    def test_the_question_count_is_per_person(self):
        sid = self.begin()[1]["sessionId"]
        other_sid = self.begin(OTHER)[1]["sessionId"]
        for _ in range(self.QUESTIONS):
            self.ask(sid)
        self.assertEqual(self.ask(sid)[1]["reason"], "questions")
        status, out = self.ask(other_sid, email=OTHER)
        self.assertEqual(status, 200, out)
        self.assertEqual(out["turnsLeft"], self.QUESTIONS - 1)

    def test_both_counts_restart_on_the_next_utc_day(self):
        sid = self.begin()[1]["sessionId"]
        for _ in range(self.QUESTIONS):
            self.ask(sid)
        for _ in range(self.EXERCISES - 1):
            self.begin()
        self.assertEqual(self.begin()[1]["reason"], "person")
        self.assertEqual(self.ask(sid)[1]["reason"], "questions")
        self.clock.at += 86400
        status, body = self.begin()
        self.assertEqual((status, body["limits"]), (200, {"turnsLeft": self.QUESTIONS, "sessionsLeft": self.EXERCISES - 1,
                                                          "window": "day"}))
        self.assertEqual(self.ask(sid)[0], 200)  # the same open exercise asks again

    def test_the_day_boundary_is_the_one_utc_day_key(self):
        self.assertEqual(self.store.practice_window_key("day"), self.store._day())
        with self.assertRaises(ValueError):
            self.store.practice_window_key("week")

    def test_a_provider_failure_does_not_charge_a_question(self):
        sid = self.begin()[1]["sessionId"]
        failing = FreshDeps(fail=True)
        for _ in range(self.QUESTIONS + 2):
            status, out = self.ask(sid, deps=failing)
            self.assertEqual((status, out["reason"]), (503, "unavailable"))
        self.assertEqual(self.store.practice_questions_used(EMAIL, "chess"), 0)
        status, out = self.ask(sid)
        self.assertEqual((status, out["turnsLeft"]), (200, self.QUESTIONS - 1))

    def test_a_refused_budget_does_not_charge_a_question(self):
        sid = self.begin()[1]["sessionId"]
        self.chess["budget"]["dailyUsd"] = 0.0001
        self.store.settle_practice_budget(200)
        status, out = self.ask(sid)
        self.assertEqual((status, out["reason"]), (429, "budget"))
        self.assertEqual(self.store.practice_questions_used(EMAIL, "chess"), 0)

    def test_board_moves_are_not_questions(self):
        sid = self.begin()[1]["sessionId"]
        status, out = self.turn({"sessionId": sid, "message": "Qg6+", "state": {"moves": []}}, config=self.chess,
                                model=self.deps)
        self.assertEqual(status, 200, out)
        self.assertEqual(self.store.practice_questions_used(EMAIL, "chess"), 1)  # only the asked question is counted

    def test_one_persons_puzzles_do_not_repeat_in_a_day_and_the_deal_differs_by_person(self):
        self.assertGreaterEqual(len(cm.load_puzzles()), self.EXERCISES)
        dealt = [self.begin()[1]["puzzle"]["puzzleId"] for _ in range(self.EXERCISES)]
        self.assertEqual(len(set(dealt)), self.EXERCISES)
        theirs = [self.begin(OTHER)[1]["puzzle"]["puzzleId"] for _ in range(self.EXERCISES)]
        self.assertEqual(len(set(theirs)), self.EXERCISES)
        self.assertNotEqual(dealt, theirs)

    def test_pick_puzzle_walks_a_per_person_order_without_repeats(self):
        puzzles = cm.load_puzzles()
        seen = [cm.pick_puzzle(puzzles, {"seed": "a|chess|2026-12-11", "index": i}, None)["puzzleId"] for i in range(len(puzzles))]
        self.assertEqual(sorted(seen), sorted(p["puzzleId"] for p in puzzles))
        again = [cm.pick_puzzle(puzzles, {"seed": "a|chess|2026-12-11", "index": i}, None)["puzzleId"] for i in range(len(puzzles))]
        self.assertEqual(seen, again)
        other = [cm.pick_puzzle(puzzles, {"seed": "b|chess|2026-12-11", "index": i}, None)["puzzleId"] for i in range(len(puzzles))]
        self.assertNotEqual(seen, other)
        self.assertEqual(sorted(other), sorted(seen))


if __name__ == "__main__":
    unittest.main()
