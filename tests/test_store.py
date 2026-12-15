"""The in-memory store: question and session counts and their give backs, the site's day, the budget reserve and settle,
and the turn lock. Each test moves the clock by hand."""
import threading
import unittest

from harness import EMAIL, OTHER, Clock

from practice.store import (MICRO, TURN_LOCK_S, MemoryStore, PracticeBudget, PracticeBusy, PracticePerson,
                            PracticeQuestions, PracticeSite, PracticeTurns)


class Base(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.store = MemoryStore(clock=self.clock)

    def session(self, **kw):
        values = {"email": EMAIL, "app": "chess", "context": {}, "transcript": [], "turn_cap": 3, "input_tokens": 10,
                  "ttl_hours": 24}
        values.update(kw)
        return self.store.new_practice_session(**values)


class Sessions(Base):
    def test_a_session_is_counted_for_the_person_and_the_site(self):
        self.assertEqual(self.store.take_practice_session(EMAIL, "chess", 2, 5, "day"), 1)
        self.assertEqual(self.store.take_practice_session(EMAIL, "chess", 2, 5, "day"), 2)
        self.assertEqual(self.store.practice_person_count(EMAIL, "chess", "day"), 2)
        with self.assertRaises(PracticePerson) as caught:
            self.store.take_practice_session(EMAIL, "chess", 2, 5, "day")
        self.assertEqual((caught.exception.used, caught.exception.limit), (2, 2))
        self.assertEqual(self.store.practice_person_count(EMAIL, "chess", "day"), 2)  # a refusal counts nothing

    def test_a_full_site_refuses_and_takes_the_persons_count_back(self):
        self.store.take_practice_session(EMAIL, "chess", 5, 1, "day")
        with self.assertRaises(PracticeSite):
            self.store.take_practice_session(OTHER, "chess", 5, 1, "day")
        self.assertEqual(self.store.practice_person_count(OTHER, "chess", "day"), 0)

    def test_giving_a_session_back_frees_the_person_and_the_site(self):
        self.store.take_practice_session(EMAIL, "chess", 1, 1, "day")
        self.store.give_back_practice_session(EMAIL, "chess", "day")
        self.assertEqual(self.store.practice_person_count(EMAIL, "chess", "day"), 0)
        self.assertEqual(self.store.take_practice_session(OTHER, "chess", 1, 1, "day"), 1)
        self.store.give_back_practice_session(EMAIL, "chess", "day")  # nothing left to give back: stays at zero
        self.assertEqual(self.store.practice_person_count(EMAIL, "chess", "day"), 0)

    def test_an_amount_takes_that_many_of_the_persons_limit_and_one_of_the_sites(self):
        self.assertEqual(self.store.take_practice_session(EMAIL, "languages", 2, 1, "day", 2), 2)
        with self.assertRaises(PracticePerson):
            self.store.take_practice_session(EMAIL, "languages", 2, 5, "day", 1)
        with self.assertRaises(PracticePerson):
            self.store.take_practice_session(OTHER, "languages", 2, 5, "day", 3)  # more than the limit never fits
        self.store.give_back_practice_session(EMAIL, "languages", "day", 2)
        self.assertEqual(self.store.practice_person_count(EMAIL, "languages", "day"), 0)

    def test_the_day_and_the_month_windows_restart_on_the_utc_boundary(self):
        self.store.take_practice_session(EMAIL, "chess", 1, 5, "day")
        self.store.take_practice_session(EMAIL, "other", 1, 5, "month")
        self.assertEqual(self.store.practice_window_key("day"), "2027-01-15")
        self.assertEqual(self.store.practice_window_resets_at("day"), "2027-01-16T00:00:00Z")
        self.assertEqual(self.store.practice_window_resets_at("month"), "2027-02-01T00:00:00Z")
        self.clock.at += 86400
        self.assertEqual(self.store.practice_person_count(EMAIL, "chess", "day"), 0)
        self.assertEqual(self.store.practice_person_count(EMAIL, "other", "month"), 1)
        self.clock.at += 20 * 86400
        self.assertEqual(self.store.practice_person_count(EMAIL, "other", "month"), 0)
        with self.assertRaises(ValueError):
            self.store.practice_window_key("week")

    def test_the_december_month_resets_in_january(self):
        self.clock.at = 1_797_500_000.0  # 2026-12-17
        self.assertEqual(self.store.practice_window_resets_at("month"), "2027-01-01T00:00:00Z")


class Questions(Base):
    def test_a_question_is_counted_before_the_call_and_given_back_when_it_fails(self):
        self.assertEqual(self.store.take_practice_question(EMAIL, "chess", 2), 1)
        self.assertEqual(self.store.take_practice_question(EMAIL, "chess", 2), 2)
        with self.assertRaises(PracticeQuestions) as caught:
            self.store.take_practice_question(EMAIL, "chess", 2)
        self.assertEqual((caught.exception.used, caught.exception.limit), (2, 2))
        self.store.give_back_practice_question(EMAIL, "chess")
        self.assertEqual(self.store.practice_questions_used(EMAIL, "chess"), 1)
        self.assertEqual(self.store.take_practice_question(EMAIL, "chess", 2), 2)

    def test_the_count_is_per_person_per_app_and_restarts_each_utc_day(self):
        self.store.take_practice_question(EMAIL, "chess", 1)
        self.assertEqual(self.store.practice_questions_used(OTHER, "chess"), 0)
        self.assertEqual(self.store.practice_questions_used(EMAIL, "languages"), 0)
        self.clock.at += 86400
        self.assertEqual(self.store.practice_questions_used(EMAIL, "chess"), 0)
        self.assertEqual(self.store.take_practice_question(EMAIL, "chess", 1), 1)

    def test_giving_back_never_goes_below_zero(self):
        self.store.give_back_practice_question(EMAIL, "chess")
        self.assertEqual(self.store.practice_questions_used(EMAIL, "chess"), 0)


class Budget(Base):
    def test_a_reservation_counts_against_the_day_and_the_month(self):
        self.store.reserve_practice_budget(600, 1000, 1000)
        self.assertEqual(self.store.practice_spent(), (600, 600))

    def test_two_reservations_cannot_both_pass_one_ceiling(self):
        self.store.reserve_practice_budget(600, 1000, 1000)
        with self.assertRaises(PracticeBudget):
            self.store.reserve_practice_budget(500, 1000, 1000)
        with self.assertRaises(PracticeBudget):
            self.store.reserve_practice_budget(1001, 1000, 5000)  # more than the whole day's ceiling
        self.assertEqual(self.store.practice_spent(), (600, 600))
        self.store.reserve_practice_budget(400, 1000, 1000)  # exactly the ceiling is allowed
        self.assertEqual(self.store.practice_spent(), (1000, 1000))

    def test_a_month_ceiling_that_refuses_leaves_no_day_reservation_behind(self):
        self.store.settle_practice_budget(900)
        with self.assertRaises(PracticeBudget):
            self.store.reserve_practice_budget(200, 5000, 1000)
        self.assertEqual(self.store.practice_spent(), (900, 900))

    def test_settling_replaces_the_worst_case_with_the_real_cost(self):
        self.store.reserve_practice_budget(5000, 100_000, 100_000)
        self.store.settle_practice_budget(1100 - 5000)
        self.assertEqual(self.store.practice_spent(), (1100, 1100))
        self.store.settle_practice_budget(0)
        self.assertEqual(self.store.practice_spent(), (1100, 1100))

    def test_a_failed_call_gives_the_whole_reservation_back(self):
        self.store.reserve_practice_budget(5000, 100_000, 100_000)
        self.store.settle_practice_budget(-5000)
        self.assertEqual(self.store.practice_spent(), (0, 0))

    def test_the_day_counter_restarts_and_the_month_counter_does_not(self):
        self.store.settle_practice_budget(700)
        self.clock.at += 86400
        self.assertEqual(self.store.practice_spent(), (0, 700))

    def test_dollars_are_held_as_millionths(self):
        self.assertEqual(MICRO, 1_000_000)

    def test_threads_cannot_both_take_the_last_of_a_ceiling(self):
        results = []

        def reserve():
            try:
                self.store.reserve_practice_budget(600, 1000, 1000)
                results.append("taken")
            except PracticeBudget:
                results.append("refused")

        threads = [threading.Thread(target=reserve) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(sorted(results), ["refused"] * 7 + ["taken"])
        self.assertEqual(self.store.practice_spent(), (600, 600))


class Lock(Base):
    def test_a_turn_takes_the_lock_and_counts_against_the_cap(self):
        sid = self.session()
        self.assertEqual(self.store.take_practice_turn(sid, 3), 1)
        self.assertEqual(self.store.practice_session(sid)["inFlightUntil"], int(self.clock.at) + TURN_LOCK_S)
        with self.assertRaises(PracticeBusy):
            self.store.take_practice_turn(sid, 3)
        self.assertEqual(self.store.practice_session(sid)["turns"], 1)

    def test_finishing_a_turn_stores_the_transcript_adds_the_cost_and_releases_the_lock(self):
        sid = self.session()
        self.store.take_practice_turn(sid, 3)
        self.store.finish_practice_turn(sid, [{"role": "coach", "text": "Hello."}], 321, 1100)
        got = self.store.practice_session(sid)
        self.assertEqual((got["turns"], got["inputTokens"], got["costMicroUsd"]), (1, 321, 1100))
        self.assertEqual(got["transcript"], [{"role": "coach", "text": "Hello."}])
        self.assertNotIn("inFlightUntil", got)
        self.assertEqual(self.store.take_practice_turn(sid, 3), 2)
        self.store.finish_practice_turn(sid, [], 330, 400)
        self.assertEqual(self.store.practice_session(sid)["costMicroUsd"], 1500)

    def test_releasing_a_turn_gives_it_back_and_frees_the_lock(self):
        sid = self.session()
        self.store.take_practice_turn(sid, 3)
        self.store.release_practice_turn(sid)
        got = self.store.practice_session(sid)
        self.assertEqual(got["turns"], 0)
        self.assertNotIn("inFlightUntil", got)
        self.assertEqual(self.store.take_practice_turn(sid, 3), 1)

    def test_the_cap_refuses_once_every_turn_is_used(self):
        sid = self.session()
        for expected in (1, 2):
            self.assertEqual(self.store.take_practice_turn(sid, 2), expected)
            self.store.finish_practice_turn(sid, [], 1, 0)
        with self.assertRaises(PracticeTurns):
            self.store.take_practice_turn(sid, 2)

    def test_a_lock_that_was_never_released_lapses_after_the_lock_time(self):
        sid = self.session()
        self.store.take_practice_turn(sid, 3)
        self.clock.at += TURN_LOCK_S - 1
        with self.assertRaises(PracticeBusy):
            self.store.take_practice_turn(sid, 3)
        self.clock.at += 2
        self.assertEqual(self.store.take_practice_turn(sid, 3), 2)

    def test_an_unknown_session_is_busy_and_releasing_it_does_nothing(self):
        with self.assertRaises(PracticeBusy):
            self.store.take_practice_turn("missing", 3)
        self.store.release_practice_turn("missing")
        self.store.finish_practice_turn("missing", [], 0, 0)

    def test_a_session_ends_at_its_time_to_live_and_is_read_as_a_copy(self):
        sid = self.session(ttl_hours=1)
        got = self.store.practice_session(sid)
        got["turns"] = 99
        self.assertEqual(self.store.practice_session(sid)["turns"], 0)
        self.clock.at += 3600
        self.assertIsNone(self.store.practice_session(sid))
        self.assertIsNone(self.store.practice_session("missing"))

    def test_each_session_has_its_own_id_and_holds_its_person_and_app(self):
        first, second = self.session(), self.session(email=OTHER, app="languages")
        self.assertNotEqual(first, second)
        self.assertEqual((self.store.practice_session(second)["email"], self.store.practice_session(second)["app"]),
                         (OTHER, "languages"))


if __name__ == "__main__":
    unittest.main()
