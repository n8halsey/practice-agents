"""The languages app's build your own practice through the loop: the allowance, the start that counts a plan's blocks
against the person's day, and the graded answer that grades one item from the packaged bank. The configuration is
config/practice.json, the banks and the rubric are the files in data/languages, the store is in memory, the model is a
scripted fake, and no network or model call is made."""
import copy
import json
import unittest

from harness import EMAIL, OTHER, REPO_CONFIG, Base, FakeDeps

from practice import loop
from practice.apps import languages_builder as lb

CARD = {"wentWell": ["You caught every word."], "corrections": [{"said": "hola", "better": "Hola", "why": "A greeting starts with a capital."}],
        "focusNext": "Listen for the endings.", "score": 88}
WRITE_ID = next(iter(lb.bank_items("listen-write", "es")))


def plan(*blocks):
    return {"blocks": [{"kind": kind, "size": size} for kind, size in blocks]}


class Builder(Base):
    def setUp(self):
        super().setUp()
        self.config = copy.deepcopy(REPO_CONFIG)
        self.model = FakeDeps(text=json.dumps(CARD), usage=(1500, 150))

    def allow(self, email=EMAIL, **body):
        return self.allowance({"app": "languages", **body}, email=email)

    def begin(self, blocks=((("listen-write", 5)),), language="es", email=EMAIL, config=None):
        return self.start({"app": "languages", "language": language, "plan": plan(*blocks)}, email=email, config=config)

    def grade(self, session_id, kind="listen-write", item_id=None, answer="Hola, buenos dias", model=None, email=EMAIL):
        body = {"sessionId": session_id, "kind": kind, "itemId": item_id or WRITE_ID, "answer": answer}
        return self.turn(body, email=email, model=model)

    def session_id(self, blocks=(("listen-write", 5),)):
        status, out = self.begin(blocks)
        self.assertEqual(status, 200, out)
        return out["sessionId"]


class Allowance(Builder):
    def test_the_allowance_takes_no_count_and_makes_no_call(self):
        status, out = self.allow()
        self.assertEqual(status, 200, out)
        self.assertEqual(self.store.practice_person_count(EMAIL, "languages", "day"), 0)
        self.assertEqual(self.model.calls, [])
        self.assertEqual(self.spent(), (0, 0))
        self.assertEqual([k for k in self.store.counts if k[1].startswith("PRACTICE#languages")], [])
        self.assertEqual(out["app"], "languages")
        self.assertEqual(out["languages"], ["es", "fr", "it"])
        self.assertEqual(out["kinds"], REPO_CONFIG["apps"]["languages"]["kinds"])
        self.assertEqual(out["gradedKinds"], ["listen-write"])
        self.assertEqual(out["translateAnswerModes"], ["select"])
        self.assertIs(out["graded"], True)
        self.assertNotIn("kindsByLanguage", out)  # every offered language has every configured kind, so nothing differs by language
        self.assertEqual(out["limits"], {"blocksPerDay": 2, "blocksLeft": 2, "maxExercisesPerBlock": 5, "window": "day",
                                         "resetsAt": "2027-01-16T00:00:00Z"})

    def test_the_allowance_lists_the_three_languages_in_configured_order_and_a_start_takes_each_one_of_them(self):
        self.assertEqual(REPO_CONFIG["apps"]["languages"]["languages"], ["es", "fr", "it"])
        status, out = self.allow()
        self.assertEqual((status, out["languages"]), (200, ["es", "fr", "it"]))
        config = copy.deepcopy(self.config)
        config["apps"]["languages"]["blocksPerPersonPerDay"] = len(out["languages"])
        for language in out["languages"]:
            body = {"app": "languages", "language": language, "plan": plan(("listen-choose", 1))}
            status, started = self.start(body, config=config)
            self.assertEqual(status, 200, (language, started))
        # One count of blocks across the languages, never one per language.
        self.assertEqual(self.store.practice_person_count(EMAIL, "languages", "day"), 3)
        for language in ("de", "zz", "ES"):
            body = {"app": "languages", "language": language, "plan": plan(("warmup", 1))}
            status, refused = self.start(body, email=OTHER, config=config)
            self.assertEqual((status, refused["reason"]), (400, "bad-request"), language)
        self.assertEqual(self.store.practice_person_count(OTHER, "languages", "day"), 0)

    def test_the_allowance_shows_the_blocks_left_and_a_spent_budget(self):
        self.session_id((("listen-write", 2), ("listen-write", 3)))
        status, out = self.allow()
        self.assertEqual(out["limits"]["blocksLeft"], 0)
        self.store.reserve_practice_budget(3_000_000, 3_000_000, 30_000_000)
        status, out = self.allow()
        self.assertEqual((status, out["graded"]), (200, False))

    def test_the_allowance_needs_a_builder_app(self):
        for body in ({"app": "chess"}, {"app": "poker"}, {}):
            self.assertEqual(self.allowance(body)[0], 400, body)

    def test_a_kind_without_a_bank_for_the_language_is_not_offered_and_a_difference_is_named(self):
        block = copy.deepcopy(REPO_CONFIG["apps"]["languages"])
        block["languages"] = ["es", "zz"]  # no bank folder holds a zz file
        shown = lb.offered(block)
        self.assertNotIn("listen-write", lb.kinds_by_language(block)["zz"])
        self.assertIn("warmup", lb.kinds_by_language(block)["zz"])  # a kind with no bank folder is offered for every language
        self.assertIn("listen-write", shown["kinds"])  # the union
        self.assertEqual(shown["kindsByLanguage"]["es"], block["kinds"])


class Start(Builder):
    def test_a_start_takes_the_plans_blocks_and_refuses_a_fourth_block_the_same_day(self):
        status, out = self.begin((("listen-write", 5), ("listen-write", 5)))
        self.assertEqual(status, 200, out)
        self.assertEqual(set(out), {"sessionId", "app", "graded", "limits"})
        self.assertEqual((out["app"], out["graded"]), ("languages", True))
        self.assertEqual(out["limits"], {"blocksPerDay": 2, "blocksLeft": 0, "turnsLeft": 10, "maxExercisesPerBlock": 5,
                                         "window": "day", "resetsAt": "2027-01-16T00:00:00Z"})
        self.assertEqual(self.store.practice_person_count(EMAIL, "languages", "day"), 2)
        status, out = self.begin((("warmup", 1),))  # a third block does not fit in the two a day
        self.assertEqual((status, out["reason"], out["window"], out["blocksLeft"], out["resetsAt"]),
                         (429, "person", "day", 0, "2027-01-16T00:00:00Z"))
        self.assertIn("come back", out["error"])
        self.assertEqual(self.store.practice_person_count(EMAIL, "languages", "day"), 2)  # a refusal counts nothing
        # Another person's day is their own.
        self.assertEqual(self.begin((("warmup", 1),), email=OTHER)[0], 200)

    def test_the_next_utc_day_starts_again(self):
        for _ in range(2):
            self.session_id((("listen-write", 1),))
        self.assertEqual(self.begin((("warmup", 1),))[0], 429)
        self.clock.at += 86400
        status, out = self.begin((("warmup", 1),))
        self.assertEqual((status, out["limits"]["blocksLeft"]), (200, 1))
        self.assertEqual(out["limits"]["resetsAt"], "2027-01-17T00:00:00Z")

    def test_the_sites_day_counts_one_session_and_refuses_when_full(self):
        config = copy.deepcopy(self.config)
        config["apps"]["languages"]["siteSessionsPerDay"] = 1
        body = {"app": "languages", "language": "es", "plan": plan(("listen-write", 2), ("warmup", 1))}
        status, out = self.start(body, config=config)
        self.assertEqual(status, 200, out)  # one session of three blocks takes one of the site's sessions
        status, out = self.start(body, email=OTHER, config=config)
        self.assertEqual((status, out["reason"]), (429, "site"))
        self.assertIn("full for today", out["error"])
        self.assertEqual(self.store.practice_person_count(OTHER, "languages", "day"), 0)  # the person's blocks went back

    def test_every_bad_request_is_a_400_and_counts_nothing(self):
        def raw(**body):
            return self.start({"app": "languages", **body})

        cases = [
            {"language": "es"},  # no plan
            {"language": "es", "plan": {"blocks": []}},  # no blocks
            {"language": "es", "plan": plan(("not-a-kind", 2))},  # an unknown kind
            {"language": "es", "plan": plan(("warmup", 0))},  # a size under one
            {"language": "es", "plan": plan(("warmup", 6))},  # a size over the most a block holds
            {"language": "es", "plan": {"blocks": [{"kind": "warmup", "size": True}]}},
            {"language": "es", "plan": {"blocks": [{"kind": "warmup", "size": "3"}]}},
            {"language": "de", "plan": plan(("warmup", 2))},  # a language the app does not offer
            {"plan": plan(("warmup", 2))},  # no language
            {"language": 5, "plan": plan(("warmup", 2))},
        ]
        for body in cases:
            status, out = raw(**body)
            self.assertEqual((status, out["reason"]), (400, "bad-request"), body)
        self.assertEqual(self.store.practice_person_count(EMAIL, "languages", "day"), 0)
        self.assertEqual([k for k in self.store.counts if k[1].startswith("PRACTICE#languages")], [])

    def test_a_spent_budget_starts_the_session_ungraded_and_a_turn_returns_the_expected_answer(self):
        self.store.reserve_practice_budget(3_000_000, 3_000_000, 30_000_000)
        status, out = self.begin()
        self.assertEqual((status, out["graded"]), (200, False), out)
        status, body = self.grade(out["sessionId"])
        self.assertEqual((status, body["reason"]), (429, "budget"))
        self.assertEqual(body["expected"], lb.bank_items("listen-write", "es")[WRITE_ID][1]["answers"][0])
        self.assertIn("Graded listening is off", body["error"])
        self.assertEqual(self.model.calls, [])
        self.assertEqual(self.spent(), (3_000_000, 3_000_000))  # nothing was reserved or spent by the turn


class Turn(Builder):
    def test_a_graded_answer_returns_the_validated_card_and_a_trace(self):
        sid = self.session_id((("listen-write", 5),))
        status, out = self.grade(sid)
        self.assertEqual(status, 200, out)
        self.assertEqual(set(out), {"feedback", "turnsLeft", "done", "trace"})
        self.assertEqual(out["feedback"], CARD)
        self.assertEqual((out["turnsLeft"], out["done"]), (4, False))
        steps = out["trace"]["steps"]
        self.assertEqual(len([s for s in steps if "model" in s]), 1)
        self.assertEqual(out["trace"]["tier"], "cheapest")
        self.assertEqual(out["trace"]["totals"]["modelCalls"], 1)
        self.assertEqual(len(self.model.calls), 1)
        call = self.model.calls[0]
        item = lb.bank_items("listen-write", "es")[WRITE_ID][1]
        self.assertEqual(call["max_tokens"], 600)
        self.assertIn(item["prompt"], call["messages"][0]["content"])  # the prompt and expected answer come from the bank
        self.assertIn(item["answers"][0], call["messages"][0]["content"])
        self.assertIn("Hola, buenos dias", call["messages"][0]["content"])
        self.assertIn("Spanish", call["system"])
        self.assertNotIn(call["system"][:60], json.dumps(out["trace"], ensure_ascii=False))
        real = int(1500 * 1.0 + 150 * 5.0)
        self.assertEqual(self.spent(), (real, real))

    def test_the_session_takes_blocks_times_exercises_graded_answers(self):
        sid = self.session_id((("listen-write", 5), ("listen-write", 2)))  # two blocks: ten graded answers
        for n in range(10):
            status, out = self.grade(sid)
            self.assertEqual(status, 200, out)
            self.assertEqual((out["turnsLeft"], out["done"]), (9 - n, n == 9))
        status, out = self.grade(sid)
        self.assertEqual((status, out["reason"], out["turnsLeft"], out["done"]), (429, "turns", 0, True))
        self.assertEqual(len(self.model.calls), 10)

    def test_a_kind_not_graded_an_item_not_in_the_bank_and_a_long_answer_are_refused(self):
        sid = self.session_id()
        for kind, item_id, answer in (("warmup", WRITE_ID, "Hola"), ("listen-choose", WRITE_ID, "Hola"),
                                      ("listen-write", "es-lw-nope-999", "Hola"),
                                      ("listen-write", WRITE_ID, "x" * 1001), ("listen-write", WRITE_ID, "   "),
                                      ("listen-write", 5, "Hola"), (5, WRITE_ID, "Hola")):
            status, out = self.grade(sid, kind=kind, item_id=item_id, answer=answer)
            self.assertEqual((status, out["reason"]), (400, "bad-request"), (kind, item_id))
        self.assertEqual(self.model.calls, [])
        self.assertEqual(self.spent(), (0, 0))
        # A message shaped turn does not fit a builder session, and an answer does not fit another app's.
        status, out = self.turn({"sessionId": sid, "message": "Hola"})
        self.assertEqual((status, out["reason"]), (400, "bad-request"))

    def test_another_persons_session_is_refused(self):
        sid = self.session_id()
        status, out = self.grade(sid, email=OTHER)
        self.assertEqual((status, out["reason"]), (400, "bad-request"))

    def test_the_reservation_per_graded_answer_is_at_most_six_thousandths_of_a_dollar(self):
        sid = self.session_id()
        reserved = []
        original = self.store.reserve_practice_budget

        def record(worst, day_cap, month_cap):
            reserved.append(worst)
            return original(worst, day_cap, month_cap)

        self.store.reserve_practice_budget = record
        status, out = self.grade(sid, answer="a" * 1000)  # the longest answer a person may send
        self.assertEqual(status, 200, out)
        self.assertEqual(len(reserved), 1)
        self.assertLessEqual(reserved[0], 6000)  # millionths of a dollar: 0.006 dollars
        self.assertGreater(reserved[0], 600 * 5)  # more than the output ceiling alone

    def test_a_reservation_the_budget_cannot_take_refuses_with_the_expected_answer_and_charges_nothing(self):
        sid = self.session_id()
        self.store.reserve_practice_budget(2_998_000, 3_000_000, 30_000_000)  # 2,000 left today, under one answer's worst case
        status, out = self.grade(sid)
        self.assertEqual((status, out["reason"]), (429, "budget"))
        self.assertEqual(out["expected"], lb.bank_items("listen-write", "es")[WRITE_ID][1]["answers"][0])
        self.assertEqual(self.model.calls, [])
        self.assertEqual(self.spent(), (2_998_000, 2_998_000))
        self.assertEqual(self.store.practice_session(sid)["turns"], 0)  # the turn was given back

    def test_a_reply_that_is_not_a_card_is_unavailable_and_the_turn_is_given_back(self):
        sid = self.session_id()
        status, out = self.grade(sid, model=FakeDeps(text="Muy bien.", usage=(1500, 20)))
        self.assertEqual((status, out["reason"]), (503, "unavailable"))
        self.assertEqual(self.store.practice_session(sid)["turns"], 0)
        spent = int(1500 * 1.0 + 20 * 5.0)  # the call was made, so its real cost stays charged
        self.assertEqual(self.spent(), (spent, spent))
        status, out = self.grade(sid)  # the person can answer again
        self.assertEqual(status, 200, out)
        self.assertEqual(out["turnsLeft"], 4)


class Configuration(unittest.TestCase):
    def test_the_repository_configuration_names_every_builder_value(self):
        block = REPO_CONFIG["apps"]["languages"]
        self.assertEqual((block["blocksPerPersonPerDay"], block["maxExercisesPerBlock"], block["maxOutputTokens"]), (2, 5, 600))
        self.assertEqual((block["gradedKinds"], block["translateAnswerModes"], block["whenBudgetSpent"], block["siteSessionsPerDay"]),
                         (["listen-write"], ["select"], "ungraded", 60))
        self.assertNotIn("maxTurnsPerSession", block)
        self.assertNotIn("sessionsPerPersonPerMonth", block)

    def test_a_builder_block_that_is_not_well_formed_is_refused(self):
        for change in ({"gradedKinds": ["listen-write", "nope"]}, {"kinds": []}, {"whenBudgetSpent": "maybe"},
                       {"maxExercisesPerBlock": 0}):
            config = copy.deepcopy(REPO_CONFIG)
            config["apps"]["languages"].update(change)
            with self.assertRaises(ValueError, msg=change):
                loop.validate(config)


if __name__ == "__main__":
    unittest.main()
