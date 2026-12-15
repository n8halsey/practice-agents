"""The capped practice loop end to end on the chess mentor and the languages app: the start refusals, a turn's
reservation and settlement, the lock, the give backs, the live deps and the configuration. The store is in memory, the
model is a fake, and no network or model call is made."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from harness import EMAIL, OTHER, REPO_CONFIG, ROOT, Base, FakeDeps

from practice import apps as practice_apps
from practice import live, loop

QUESTION = "Where should I look first?"


class Start(Base):
    def setUp(self):
        super().setUp()
        self.config["apps"]["chess"].update(exercisesPerPersonPerDay=3, questionsPerPersonPerDay=4)

    def begin(self, **kw):
        return self.start({"app": "chess"}, **kw)

    def test_start_returns_the_puzzle_and_makes_no_model_call(self):
        status, out = self.begin()
        self.assertEqual(status, 200, out)
        self.assertEqual(set(out), {"sessionId", "app", "opening", "puzzle", "limits"})
        self.assertEqual(out["app"], "chess")
        self.assertEqual(self.model.calls, [])
        self.assertEqual(self.spent(), (0, 0))
        self.assertEqual(self.stored_session(out["sessionId"])["transcript"][0]["role"], "coach")

    def test_an_unknown_app_a_disabled_app_and_bad_bodies_are_400_and_count_nothing(self):
        disabled = copy.deepcopy(self.config)
        disabled["apps"]["chess"]["enabled"] = False
        cases = [({"app": "poker"}, None), ({"app": "chess"}, disabled), ({"app": 7}, None), ({}, None),
                 ({"app": "languages", "language": "de", "plan": {"blocks": [{"kind": "warmup", "size": 1}]}}, None),
                 ({"app": "languages", "language": 5}, None), ({"app": "languages", "language": "../x"}, None)]
        for body, cfg in cases:
            status, out = self.start(body, config=cfg)
            self.assertEqual((status, out["reason"]), (400, "bad-request"), body)
        self.assertEqual(self.store.counts, {})
        self.assertEqual(self.model.calls, [])

    def test_an_app_whose_module_is_absent_is_not_offered(self):
        offered = practice_apps.available(self.config)
        self.assertEqual(sorted(offered), ["chess", "languages"])
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "chess_mentor.py").write_text("APP_ID = 'chess'\ndef start(config, deps):\n    return {}\n")
            Path(tmp, "ok_app.py").write_text(
                "APP_ID = 'ok'\ndef start(config, deps):\n    return {}\ndef reply(*a):\n    return '', {}\n")
            Path(tmp, "broken.py").write_text("raise RuntimeError('cannot load')\n")
            Path(tmp, "_private.py").write_text("APP_ID='p'\ndef start(c,d): pass\ndef reply(*a): pass\n")
            found = practice_apps.discover(Path(tmp))
            self.assertEqual(sorted(found), ["ok"])
            config = copy.deepcopy(self.config)
            config["apps"]["ok"] = dict(config["apps"]["chess"])
            self.assertEqual(sorted(practice_apps.available(config, Path(tmp))), ["ok"])
            config["apps"]["ok"]["enabled"] = False
            self.assertEqual(practice_apps.available(config, Path(tmp)), {})

    def test_the_person_limit_is_refused_before_anything_else(self):
        for _ in range(3):
            self.assertEqual(self.begin()[0], 200)
        status, out = self.begin()
        self.assertEqual((status, out["reason"]), (429, "person"))
        self.assertEqual(len([k for k in self.store.counts if k[1].startswith("PRACTICE#chess")]), 2)  # person, site
        self.assertEqual(self.begin(email=OTHER)[0], 200)  # another person is not affected

    def test_a_new_utc_day_starts_the_count_again(self):
        for _ in range(3):
            self.begin()
        self.assertEqual(self.begin()[0], 429)
        self.clock.at += 86400
        self.assertEqual(self.begin()[0], 200)

    def test_the_site_limit_is_refused_and_gives_the_person_count_back(self):
        self.config["apps"]["chess"]["siteSessionsPerDay"] = 1
        self.assertEqual(self.begin()[0], 200)
        status, out = self.begin(email=OTHER)
        self.assertEqual((status, out["reason"]), (429, "site"))
        self.assertEqual(self.store.practice_person_count(OTHER, "chess", "day"), 0)
        self.assertEqual(self.model.calls, [])
        self.clock.at += 86400  # the next UTC day
        self.assertEqual(self.begin(email=OTHER)[0], 200)

    def test_a_spent_budget_refuses_a_start(self):
        self.config["budget"]["dailyUsd"] = 0.0001
        self.store.settle_practice_budget(200)  # 200 millionths of a dollar already spent today
        status, out = self.begin()
        self.assertEqual((status, out["reason"]), (429, "budget"))
        self.assertEqual(self.store.practice_person_count(EMAIL, "chess", "day"), 0)  # the count was given back
        self.assertEqual(self.model.calls, [])


class Turn(Base):
    def setUp(self):
        super().setUp()
        self.config["apps"]["chess"].update(exercisesPerPersonPerDay=5, questionsPerPersonPerDay=4)

    def begin(self, **kw):
        status, body = self.start({"app": "chess"}, **kw)
        self.assertEqual(status, 200, body)
        return body["sessionId"]

    def ask(self, sid, message=QUESTION, email=EMAIL, **kw):
        return self.turn({"sessionId": sid, "message": message}, email=email, **kw)

    def test_a_round_trip_stores_the_transcript_with_its_time_to_live_and_the_real_cost(self):
        sid = self.begin()
        stored = self.stored_session(sid)
        self.assertEqual(stored["ttl"], int(self.clock.at) + 24 * 3600)
        status, out = self.ask(sid)
        self.assertEqual(status, 200, out)
        trace = out.pop("trace")
        self.assertEqual(out, {"reply": {"text": "Look for a check."}, "turnsLeft": 3, "done": False})
        self.assertEqual((trace["tier"], trace["totals"]["modelCalls"], trace["session"]["turnsLeft"]), ("standard", 1, 3))
        stored = self.stored_session(sid)
        self.assertEqual([t["role"] for t in stored["transcript"]], ["coach", "visitor", "coach"])
        self.assertEqual(json.loads(stored["transcript"][2]["trace"]), trace)
        self.assertEqual(stored["turns"], 1)
        self.assertNotIn("inFlightUntil", stored)
        actual = 900 + 40 * 5  # millionths of a dollar at the fake's rates
        self.assertEqual(stored["costMicroUsd"], actual)
        self.assertEqual(self.spent(), (actual, actual))  # the real cost, not the worst case reserved for the call

    def test_the_budget_check_refuses_a_call_that_could_cross_the_ceiling(self):
        reserved = []
        original = self.store.reserve_practice_budget

        def spy(micro, day_cap, month_cap):
            reserved.append(micro)
            return original(micro, day_cap, month_cap)

        self.store.reserve_practice_budget = spy
        sid = self.begin()
        self.assertEqual(self.ask(sid)[0], 200)
        worst = reserved[0]
        self.assertGreater(worst, 1100)
        self.store = type(self.store)(clock=self.clock)
        sid = self.begin()
        config = copy.deepcopy(self.config)
        config["budget"]["dailyUsd"] = (worst - 100) / 1e6  # a ceiling just under the worst case, the spend still 0
        model = FakeDeps()
        status, out = self.ask(sid, config=config, model=model)
        self.assertEqual((status, out["reason"]), (429, "budget"))
        self.assertEqual(model.calls, [])
        stored = self.stored_session(sid)
        self.assertEqual(stored["turns"], 0)  # the turn was given back
        self.assertNotIn("inFlightUntil", stored)
        self.assertEqual(self.store.practice_questions_used(EMAIL, "chess"), 0)
        self.assertEqual(self.spent(), (0, 0))
        config["budget"]["dailyUsd"] = (worst + 100) / 1e6  # just over it: the call is made
        self.assertEqual(self.ask(sid, config=config)[0], 200)

    def test_counters_already_near_the_ceiling_refuse_by_the_month_too(self):
        sid = self.begin()
        self.config["budget"]["monthlyUsd"] = 0.005
        self.store.settle_practice_budget(4000)  # 4000 of the 5000 millionths of a dollar the month may spend
        model = FakeDeps()
        status, out = self.ask(sid, model=model)
        self.assertEqual((status, out["reason"]), (429, "budget"))
        self.assertEqual(model.calls, [])
        self.assertEqual(self.spent(), (4000, 4000))  # neither counter kept a reservation

    def test_a_turn_of_a_session_in_flight_is_refused(self):
        sid = self.begin()
        self.store.take_practice_turn(sid, 4)  # another request holds the session
        model = FakeDeps()
        status, out = self.ask(sid, model=model)
        self.assertEqual((status, out["reason"]), (409, "busy"))
        self.assertEqual(model.calls, [])
        self.clock.at += 60  # the lock lapses by itself
        self.assertEqual(self.ask(sid)[0], 200)

    def test_another_persons_unknown_and_expired_sessions_are_400(self):
        sid = self.begin()
        for email, session_id in ((OTHER, sid), (EMAIL, "no-such-session-id"), (EMAIL, "")):
            status, out = self.ask(session_id, email=email)
            self.assertEqual((status, out["reason"]), (400, "bad-request"))
        self.clock.at += 25 * 3600
        status, out = self.ask(sid)
        self.assertEqual((status, out["reason"]), (400, "bad-request"))
        self.assertEqual(self.model.calls, [])

    def test_bad_messages_and_states_never_reach_the_model(self):
        sid = self.begin()
        for extra in ({"message": ""}, {"message": "   "}, {"message": "x" * 1001}, {"message": 5},
                      {"state": "e4"}, {"state": {"fen": "<script>"}}, {"state": {"moves": ["e2e4", "zz"]}},
                      {"state": {"solved": "yes"}}):
            body = {"sessionId": sid, "message": QUESTION, **extra}
            status, out = self.turn(body)
            self.assertEqual((status, out["reason"]), (400, "bad-request"), extra)
        self.assertEqual(self.model.calls, [])
        self.assertEqual(self.stored_session(sid)["turns"], 0)
        self.assertEqual(self.store.practice_questions_used(EMAIL, "chess"), 0)
        ok = self.turn({"sessionId": sid, "message": QUESTION, "state": {"moves": [], "solved": False}})
        self.assertEqual(ok[0], 200)

    def test_a_failed_model_call_gives_back_the_turn_the_question_and_the_reservation(self):
        sid = self.begin()
        model = FakeDeps(fail=True)
        status, out = self.ask(sid, model=model)
        self.assertEqual((status, out["reason"]), (503, "unavailable"))
        self.assertEqual(len(model.calls), 1)
        stored = self.stored_session(sid)
        self.assertEqual(stored["turns"], 0)
        self.assertNotIn("inFlightUntil", stored)
        self.assertEqual(self.store.practice_questions_used(EMAIL, "chess"), 0)
        self.assertEqual(self.spent(), (0, 0))
        self.assertEqual(len(stored["transcript"]), 1)

    def test_a_reply_with_no_text_is_the_unavailable_line_never_a_blank(self):
        # A model that spends its whole ceiling on hidden reasoning returns no text block and stop_reason max_tokens.
        # The live deps raise ProviderUnavailable, and the person reads the try again line, not a blank.
        def post(url, headers, body, timeout):
            return {"content": [{"type": "thinking", "thinking": ""}], "stop_reason": "max_tokens",
                    "usage": {"input_tokens": 900, "output_tokens": 300}}

        sid = self.begin()
        deps = loop.LiveDeps(live.load_models(), key_reader=lambda name: "test-key", http_post=post)
        status, out = self.ask(sid, model=deps)
        self.assertEqual((status, out["reason"]), (503, "unavailable"))
        self.assertEqual(out["error"], loop.SORRY["unavailable"])
        self.assertTrue(out["error"].strip())
        self.assertNotIn("reply", out)
        self.assertEqual(self.stored_session(sid)["turns"], 0)

    def test_a_malformed_configuration_offers_nothing_and_spends_nothing(self):
        status, out = self.start({"app": "chess"}, config={"apps": {}})  # no app is configured, so none is offered
        self.assertEqual((status, out["reason"]), (400, "bad-request"))
        for broken in ({"apps": {}}, {**REPO_CONFIG, "budget": {"dailyUsd": 0, "monthlyUsd": 1}},
                       {**REPO_CONFIG, "apps": {"chess": {"enabled": True}}}):
            with self.assertRaises(ValueError):
                loop.validate(broken)
        self.assertEqual(self.store.counts, {})

    def test_nothing_logged_carries_a_message_a_reply_or_an_email(self):
        sid = self.begin()
        self.ask(sid, "A distinctive question about the knight?")
        logged = self.out.getvalue()
        self.assertIn("practice_turn", logged)
        self.assertNotIn("distinctive", logged)
        self.assertNotIn("Look for a check.", logged)
        self.assertNotIn(EMAIL, logged)


class Live(unittest.TestCase):
    """The live deps: tiers, model ids and rates come from config/models.json only."""

    def setUp(self):
        self.sent = []

        def post(url, headers, body, timeout):
            self.sent.append((url, headers, body, timeout))
            return {"content": [{"type": "text", "text": "Hola."}], "usage": {"input_tokens": 120, "output_tokens": 9}}

        self.config = live.load_models()
        self.deps = loop.LiveDeps(self.config, key_reader=lambda name: "test-key", http_post=post)

    def test_cheapest_resolves_to_the_first_tier_and_its_price(self):
        model = self.config["tiers"][self.config["tier_order"][0]]["model"]
        price = self.config["pricing_usd_per_million_tokens"][model]
        self.assertEqual(self.deps.rates("cheapest"), {"input": price["input"], "output": price["output"]})
        self.assertEqual(self.deps.rates("standard")["input"],
                         self.config["pricing_usd_per_million_tokens"][self.config["tiers"]["standard"]["model"]]["input"])
        with self.assertRaises(ValueError):
            self.deps.rates("no-such-tier")

    def test_complete_calls_the_tiers_model_and_returns_the_real_usage(self):
        text, usage = self.deps.complete("cheapest", "system", [{"role": "user", "content": "hola"}], 300)
        self.assertEqual((text, usage), ("Hola.", {"inputTokens": 120, "outputTokens": 9}))
        url, headers, body, timeout = self.sent[0]
        self.assertEqual(url, self.config["anthropic"]["url"])
        self.assertEqual(body["model"], self.config["tiers"][self.config["tier_order"][0]]["model"])
        self.assertEqual((body["max_tokens"], body["system"]), (300, "system"))
        self.assertEqual(headers["x-api-key"], "test-key")
        self.assertEqual(headers["anthropic-version"], self.config["anthropic"]["api_version"])
        self.assertTrue(timeout <= 20)

    def test_every_call_sends_the_tiers_thinking_off_shape_from_the_one_capability_map(self):
        repo_map = ROOT / "config" / "model_capabilities.json"
        self.assertEqual(loop.CAPABILITY_FILES[-1], repo_map)
        rows = json.loads(repo_map.read_text(encoding="utf-8"))["thinking_off"]
        self.assertEqual(loop.load_thinking_off(), rows)
        for tier in self.config["tier_order"]:
            self.sent.clear()
            self.deps.complete(tier, "s", [{"role": "user", "content": "hola"}], 50)
            model = self.config["tiers"][tier]["model"]
            self.assertIn(model, rows, f"{tier} tier model {model} has no thinking_off row")
            self.assertEqual(self.sent[0][2]["thinking"], rows[model], tier)

    def test_a_model_with_no_row_gets_no_thinking_parameter_and_a_dated_id_matches_its_row(self):
        deps = loop.LiveDeps(self.config, key_reader=lambda name: "k", http_post=lambda *a: {},
                             thinking_off={"claude-a-1": {"type": "disabled"}})
        self.assertEqual(deps._thinking("claude-a-1-20260101"), {"thinking": {"type": "disabled"}})
        self.assertEqual(deps._thinking("claude-a-1[1m]"), {"thinking": {"type": "disabled"}})
        self.assertEqual(deps._thinking("claude-a"), {})
        with self.assertRaises(FileNotFoundError):
            loop.load_thinking_off((Path("/nonexistent/model_capabilities.json"),))

    def test_an_empty_reply_raises_provider_unavailable_naming_the_stop_reason(self):
        def post(url, headers, body, timeout):
            return {"content": [{"type": "thinking", "thinking": ""}], "stop_reason": "max_tokens",
                    "usage": {"input_tokens": 120, "output_tokens": 50}}

        deps = loop.LiveDeps(self.config, key_reader=lambda name: "test-key", http_post=post)
        with self.assertRaises(live.ProviderUnavailable) as caught:
            deps.complete("cheapest", "s", [{"role": "user", "content": "hola"}], 50)
        self.assertIn("max_tokens", str(caught.exception))
        self.assertIn("no text", str(caught.exception))

    def test_no_key_means_no_call(self):
        deps = loop.LiveDeps(self.config, key_reader=lambda name: None, http_post=lambda *a: 1 / 0)
        with self.assertRaises(live.ProviderUnavailable):
            deps.complete("cheapest", "s", [{"role": "user", "content": "x"}], 10)

    def test_the_key_comes_from_the_variable_the_models_file_names(self):
        asked = []
        deps = loop.LiveDeps(self.config, key_reader=lambda name: asked.append(name) or "k",
                             http_post=lambda *a: {"content": [{"type": "text", "text": "x"}],
                                                   "usage": {"input_tokens": 1, "output_tokens": 1}})
        deps.complete("cheapest", "s", [{"role": "user", "content": "x"}], 10)
        self.assertEqual(asked, [self.config["anthropic"]["api_key_env"]])
        self.assertEqual(self.config["anthropic"]["api_key_env"], "ANTHROPIC_API_KEY")


class Config(unittest.TestCase):
    def test_the_repository_configuration_is_valid_and_read_from_one_file(self):
        config = loop.load_config((ROOT / "config" / "practice.json",))
        self.assertEqual(config["apps"]["languages"]["tier"], "cheapest")
        self.assertEqual(sorted(config["apps"]), ["chess", "languages"])
        self.assertEqual(config["transcriptTtlHours"], 24)
        self.assertEqual(loop.micro(3.0), 3_000_000)

    def test_no_file_means_no_practice(self):
        config = loop.load_config((Path("/nonexistent/practice.json"),))
        self.assertEqual(practice_apps.available(config), {})


if __name__ == "__main__":
    unittest.main()
