"""The chess mentor's board tools in a capped loop and the agent trace on every practice reply. The store is in memory,
the model is a scripted fake, and no network or model call is made."""
import copy
import json
import math
import re
import unittest

import chess

from harness import EMAIL, RATES, REPO_CONFIG, Base, FakeDeps

from practice import live, loop
from practice.apps import chess_mentor as cm
from practice.chess_board import chess_tools as ct

PUZZLES = {p["puzzleId"]: p for p in cm.load_puzzles()}
FORK = PUZZLES["t7WVu"]  # White: Qg6+ Qg7 Qxe8+, a fork
MATE = PUZZLES["JB3h5"]  # Black: Qxh2+ Kf1 Qh1#, a mate in two
NUMBER_KEYS = {"ts", "turns", "model_calls", "tool_calls", "input_tokens", "output_tokens", "micro_usd", "latency_ms"}
LABEL_KEYS = {"event", "app", "outcome", "error_type", "language"}


def text(t):
    return {"type": "text", "text": t}


def use(n, name, **args):
    return {"type": "tool_use", "id": f"toolu_{n}", "name": name, "input": args}


class Pick:
    def __init__(self, puzzle):
        self.puzzle = puzzle

    def choice(self, seq):
        return self.puzzle


class ScriptedDeps(FakeDeps):
    """The fake model of a tool loop: each call takes the next scripted reply (content blocks, or a callable given
    allow_tools), and every call uses the same fixed tokens."""

    def __init__(self, script, puzzle=FORK, usage=(1000, 50)):
        super().__init__(usage=usage)
        self.script, self.rng, self.tool_calls = list(script), Pick(puzzle), []

    def complete_tools(self, tier, system, messages, max_tokens, tools, allow_tools=True, timeout=None):
        self.tool_calls.append({"tier": tier, "system": system, "messages": copy.deepcopy(messages),
                                "max_tokens": max_tokens, "tools": tools, "allow_tools": allow_tools})
        step = self.script.pop(0) if self.script else [text("Here is my answer.")]
        if isinstance(step, Exception):
            raise step
        content = step(allow_tools) if callable(step) else step
        return content, {"inputTokens": self.usage[0], "outputTokens": self.usage[1]}


class Tools(unittest.TestCase):
    """The three tools on two recorded puzzles."""

    def test_check_a_move_is_legal_in_san_and_uci_with_reasons(self):
        board, nxt = ct.position(FORK, {})
        self.assertEqual(nxt, 0)
        for move in ("Qg6+", "Qg6", "h6g6"):
            obs = ct.check_move(board, move)
            self.assertEqual(obs.text, "Legal: Qg6+, the queen from h6 to g6. It gives check.")
            self.assertEqual(obs.moves, ["h6g6"])
        self.assertEqual(ct.check_move(board, "e1e8").text, "Illegal: the rook on e1 cannot move to e8 in this position.")
        self.assertEqual(ct.check_move(board, "g8g7").text,
                         "Illegal: it is White to move, and the piece on g8 is Black's.")
        self.assertEqual(ct.check_move(board, "a3a4").text, "Illegal: there is no piece on a3.")
        self.assertIn("not a move written", ct.check_move(board, "banana").text)
        self.assertIn("It captures a pawn", ct.check_move(board, "Bxf5").text)

    def test_play_out_a_line_reports_the_position_and_the_facts(self):
        board, _ = ct.position(FORK, {})
        obs = ct.play_line(board, ["Qg6+", "Qg7", "Qxe8+"], 6)
        after = chess.Board(FORK["fen"])
        for uci in FORK["solution"]:
            after.push_uci(uci)
        self.assertIn(after.fen(), obs.text)
        self.assertIn("Black is in check.", obs.text)
        self.assertIn("Captures: Qxe8+ took a rook.", obs.text)
        self.assertIn("Material: White is ahead by 4.", obs.text)
        self.assertIn("Attacked and undefended: Black's bishop on c8", obs.text)
        self.assertEqual(obs.moves, FORK["solution"])
        board, _ = ct.position(MATE, {})
        obs = ct.play_line(board, MATE["solution"], 6)
        self.assertIn("It is checkmate, and Black wins.", obs.text)
        self.assertIn("Qxh2+ took a pawn", obs.text)
        stopped = ct.play_line(board, ["Qxh2+", "Kh1"], 6)
        self.assertIn("Move 2, Kh1, is illegal", stopped.text)
        self.assertIn("After 1 move,", stopped.text)
        self.assertIn("longer than 2 moves", ct.play_line(board, MATE["solution"], 2).text)

    def test_compare_with_the_solution_follows_the_moves_played(self):
        board, nxt = ct.position(MATE, {})
        self.assertEqual(ct.compare(board, "Qxh2+", MATE["solution"][nxt], False).matched, True)
        miss = ct.compare(board, "a6", MATE["solution"][nxt], False)
        self.assertEqual((miss.matched, miss.text), (False, "a6 does not match the solution's next move, which is Qxh2+."))
        board, nxt = ct.position(MATE, {"moves": MATE["solution"][:2]})
        self.assertEqual((nxt, ct.compare(board, "Qh1#", MATE["solution"][nxt], False).matched), (2, True))
        board, nxt = ct.position(MATE, {"moves": MATE["solution"]})
        self.assertIsNone(nxt)
        self.assertTrue(board.is_checkmate())
        board, nxt = ct.position(FORK, {"moves": FORK["solution"]})
        reply = next(iter(board.legal_moves)).uci()
        self.assertIsNone(nxt)
        self.assertEqual(ct.compare(board, reply, None, False).text,
                         "The solution line is complete, so there is no move left to compare with.")
        self.assertIn("left the solution line", ct.compare(board, reply, None, True).text)

    def test_every_observation_is_bounded(self):
        board, _ = ct.position(FORK, {})
        obs = ct.play_line(board, ["Qg6+", "Qg7", "Qxe8+", "Kh8", "Qxc8", "Qxg2+"], 6)
        self.assertLessEqual(len(obs.text), ct.MAX_OBSERVATION_CHARS)


class Loop(Base):
    def chess_config(self, **change):
        config = copy.deepcopy(REPO_CONFIG)
        config["apps"]["chess"].update(change)
        return config

    def begin_chess(self, deps, config, state=None):
        status, body = self.start({"app": "chess"}, config=config, model=deps)
        self.assertEqual(status, 200, body)
        return body["sessionId"]

    def ask(self, deps, config, sid, message, state=None):
        body = {"sessionId": sid, "message": message, **({"state": state} if state is not None else {})}
        return self.turn(body, config=config, model=deps)

    def test_scripted_replies_drive_the_loop_through_tools_to_an_answer(self):
        deps = ScriptedDeps([
            [text("I will check that move first."), use(1, ct.CHECK, move="Qg6+")],
            [use(2, ct.PLAY, moves=["Qg6+", "Qg7", "Qxe8+"])],
            [text("The queen check forces the block, and then the rook falls.")],
        ])
        config = self.chess_config()
        sid = self.begin_chess(deps, config)
        status, out = self.ask(deps, config, sid, "Is Qg6+ any good, and Qxe8+ after Qg7?")
        self.assertEqual(status, 200, out)
        self.assertEqual(out["reply"]["text"], "The queen check forces the block, and then the rook falls.")
        self.assertEqual(len(deps.tool_calls), 3)
        self.assertTrue(all(c["allow_tools"] for c in deps.tool_calls))
        self.assertEqual([t["name"] for t in deps.tool_calls[0]["tools"]], [ct.CHECK, ct.PLAY, ct.COMPARE])
        second = deps.tool_calls[1]["messages"]
        self.assertEqual(second[-2]["role"], "assistant")
        self.assertEqual(second[-1]["content"][0]["type"], "tool_result")
        self.assertEqual(second[-1]["content"][0]["content"], "Legal: Qg6+, the queen from h6 to g6. It gives check.")
        trace = out["trace"]
        kinds = [s["kind"] for s in trace["steps"]]
        self.assertEqual(kinds, ["code", "code", "code", "model", "tool", "model", "tool", "answer", "code"])
        self.assertEqual(trace["steps"][3]["said"], "I will check that move first.")
        self.assertEqual(trace["steps"][4]["tool"], "Check a move is legal")
        self.assertEqual(trace["steps"][6]["tool"], "Play out a line")
        self.assertIn("Captures: Qxe8+ took a rook.", trace["steps"][6]["output"])
        cost = round((1000 * RATES["input"] + 50 * RATES["output"]) / 1e6, 5)
        for step in trace["steps"]:
            self.assertIsInstance(step["ms"], int)
            if step["kind"] in ("model", "answer"):
                self.assertEqual(step["model"], {"inputTokens": 1000, "outputTokens": 50, "costUsd": cost})
                self.assertTrue(step["given"])
            else:
                self.assertNotIn("model", step)
        self.assertEqual(trace["totals"], {"ms": sum(s["ms"] for s in trace["steps"]), "modelCalls": 3, "toolCalls": 2,
                                           "inputTokens": 3000, "outputTokens": 150, "costUsd": round(3 * cost, 5)})
        self.assertEqual(trace["session"], {"modelCalls": 3, "inputTokens": 3000, "outputTokens": 150,
                                            "costUsd": round(3 * cost, 5),
                                            "turnsLeft": REPO_CONFIG["apps"]["chess"]["questionsPerPersonPerDay"] - 1})
        self.assertEqual(trace["tier"], "standard")
        # A second turn adds to the session's running totals, read from the stored record.
        _, again = self.ask(deps, config, sid, "Thanks, why does it work?")
        self.assertEqual(again["trace"]["session"]["modelCalls"], 4)
        self.assertEqual(again["trace"]["session"]["inputTokens"], 4000)
        self.assertEqual(again["trace"]["session"]["turnsLeft"], REPO_CONFIG["apps"]["chess"]["questionsPerPersonPerDay"] - 2)

    def test_the_cap_forces_a_final_answer_without_tools(self):
        greedy = lambda allow: ([use(9, ct.CHECK, move="Qg6")] if allow else [text("Here is what the tools showed.")])
        deps = ScriptedDeps([greedy] * 10)
        config = self.chess_config(maxModelCallsPerTurn=4)
        sid = self.begin_chess(deps, config)
        status, out = self.ask(deps, config, sid, "What should I think about?")
        self.assertEqual(status, 200, out)
        self.assertEqual(len(deps.tool_calls), 4)
        self.assertEqual([c["allow_tools"] for c in deps.tool_calls], [True, True, True, False])
        self.assertTrue(deps.tool_calls[3]["tools"])  # the definitions still go, so earlier tool blocks stay valid
        self.assertEqual(out["reply"]["text"], "Here is what the tools showed.")
        answer = out["trace"]["steps"][-2]
        self.assertEqual(answer["kind"], "answer")
        self.assertIn("limit of model calls", answer["label"])
        self.assertEqual(out["trace"]["totals"]["modelCalls"], 4)
        self.assertEqual(out["trace"]["totals"]["toolCalls"], 3)
        one = self.chess_config(maxModelCallsPerTurn=1)
        deps = ScriptedDeps([greedy])
        sid = self.begin_chess(deps, one)
        self.assertEqual(self.ask(deps, one, sid, "Hello")[0], 200)
        self.assertEqual((deps.tool_calls[0]["allow_tools"], deps.tool_calls[0]["tools"]), (False, []))

    def test_the_reservation_is_the_loop_worst_case_and_settlement_the_real_usage(self):
        deps = ScriptedDeps([[use(1, ct.CHECK, move="Qg6")], [text("An answer.")]])
        config = self.chess_config()
        sid = self.begin_chess(deps, config)
        reserved = []
        real_reserve = self.store.reserve_practice_budget

        def spy(micro, day_cap, month_cap):
            reserved.append((micro, len(deps.tool_calls)))
            return real_reserve(micro, day_cap, month_cap)

        self.store.reserve_practice_budget = spy
        message = "Where do I start?"
        first_in = int(self.stored_session(sid)["inputTokens"]) + math.ceil(len(message) / 2) + 50
        block = config["apps"]["chess"]
        shape = cm.loop_shape(block)
        calls, out_cap = int(block["maxModelCallsPerTurn"]), int(block["maxOutputTokens"])
        self.assertEqual(calls, 4)
        per_call = first_in + shape["toolTokens"] + (calls - 1) * (out_cap + shape["roundTokens"])
        worst = math.ceil(calls * per_call * RATES["input"] + calls * out_cap * RATES["output"])
        status, out = self.ask(deps, config, sid, message)
        self.assertEqual(status, 200, out)
        self.assertEqual(reserved, [(worst, 0)])  # the whole loop, reserved before the first call
        real = math.ceil(2000 * RATES["input"] + 100 * RATES["output"])
        self.assertEqual(self.spent(), (real, real))
        self.assertEqual(self.stored_session(sid)["costMicroUsd"], real)

    def test_the_budget_refuses_a_loop_before_the_first_call(self):
        deps = ScriptedDeps([[text("An answer.")]])
        config = self.chess_config()
        sid = self.begin_chess(deps, config)
        config["budget"]["dailyUsd"] = 0.01  # under the four call worst case, over one call's
        status, out = self.ask(deps, config, sid, "Hi")
        self.assertEqual((status, out["reason"]), (429, "budget"))
        self.assertEqual(deps.tool_calls, [])

    def test_a_failure_mid_loop_charges_only_the_calls_answered(self):
        deps = ScriptedDeps([[use(1, ct.CHECK, move="Qg6")], RuntimeError("model down")])
        config = self.chess_config()
        sid = self.begin_chess(deps, config)
        status, out = self.ask(deps, config, sid, "Hi")
        self.assertEqual((status, out["reason"]), (503, "unavailable"))
        one = math.ceil(1000 * RATES["input"] + 50 * RATES["output"])
        self.assertEqual(self.spent(), (one, one))
        self.assertEqual(self.stored_session(sid)["turns"], 0)

    def test_the_trace_never_carries_the_system_prompt(self):
        deps = ScriptedDeps([[text("Checking a line."), use(1, ct.PLAY, moves=["Qg6+", "Qg7"]),
                              use(2, ct.COMPARE, move="Qg6+")], [text("Good thinking about checks.")]])
        config = self.chess_config()
        sid = self.begin_chess(deps, config)
        _, out = self.ask(deps, config, sid, "Is Qg6+ the move?", state={"moves": [], "solved": False})
        shown = json.dumps(out["trace"], ensure_ascii=False)
        system = deps.tool_calls[0]["system"].replace(FORK["fen"], "\n")
        for start in range(0, len(system) - 24):
            window = system[start:start + 24]
            if "\n" not in window:
                self.assertNotIn(window, shown)
        for tool in deps.tool_calls[0]["tools"]:
            self.assertNotIn(tool["name"], shown)
            self.assertNotIn(tool["description"][:40], shown)
        for word in ("Anthropic", "claude", "chatbot", "\u2014"):
            self.assertNotIn(word, shown)

    def test_the_solution_stays_hidden_until_released_then_shows(self):
        script = lambda: [[text("Let me check Qg6+ for you."), use(1, ct.CHECK, move="Qg6+"),
                           use(2, ct.COMPARE, move="h6g6"), use(3, ct.PLAY, moves=["Qg6+", "Qg7", "Qxe8+"])],
                          [text("Think about checks that attack two things.")]]
        config = self.chess_config(exercisesPerPersonPerDay=9)
        deps = ScriptedDeps(script())
        sid = self.begin_chess(deps, config)
        _, out = self.ask(deps, config, sid, "Where should I look?")
        tools = [s for s in out["trace"]["steps"] if s["kind"] == "tool"]
        self.assertEqual(len(tools), 3)
        for step in tools:
            self.assertEqual(step["output"], cm.HIDDEN)
            self.assertEqual(step["input"], cm.HIDDEN_INPUT)
        self.assertNotIn("said", out["trace"]["steps"][3])
        shown = json.dumps(out["trace"])
        for secret in ("Qg6", "h6g6", "Qxe8", "g6e8", "Qg7"):
            self.assertNotIn(secret, shown)
        # The model still read the real observations.
        results = deps.tool_calls[1]["messages"][-1]["content"]
        self.assertIn("matches the solution's next move", results[1]["content"])
        # The learner's own move: the comparison shows whether it matches, never the solution's move.
        deps = ScriptedDeps([[use(1, ct.COMPARE, move="Qxh7+")], [text("Not quite.")]])
        sid = self.begin_chess(deps, config)
        _, out = self.ask(deps, config, sid, "Is Qxh7+ the answer?")
        step = [s for s in out["trace"]["steps"] if s["kind"] == "tool"][0]
        self.assertEqual(step["output"], "Qxh7+ does not match the solution's next move.")
        self.assertNotIn("Qg6", json.dumps(out["trace"]))
        # Released: solved, or asked for twice.
        deps = ScriptedDeps(script())
        sid = self.begin_chess(deps, config)
        _, out = self.ask(deps, config, sid, "Why did that work?",
                          state={"moves": FORK["solution"], "solved": True})
        tools = [s for s in out["trace"]["steps"] if s["kind"] == "tool"]
        self.assertTrue(all(s["output"] != cm.HIDDEN for s in tools))
        self.assertEqual(out["trace"]["steps"][3]["said"], "Let me check Qg6+ for you.")
        deps = ScriptedDeps([[text("Fine.")]] + script())
        sid = self.begin_chess(deps, config)
        self.ask(deps, config, sid, "Just tell me the answer")
        _, out = self.ask(deps, config, sid, "Please show me the solution")
        tools = [s for s in out["trace"]["steps"] if s["kind"] == "tool"]
        self.assertEqual(tools[0]["output"], "Legal: Qg6+, the queen from h6 to g6. It gives check.")
        self.assertEqual(tools[1]["output"], "Qg6+ matches the solution's next move.")
        self.assertIn("Captures: Qxe8+ took a rook.", tools[2]["output"])

    def test_limits_are_rendered_from_the_configuration(self):
        lines = loop.limit_lines(REPO_CONFIG, REPO_CONFIG["apps"]["chess"])
        self.assertEqual(lines, [
            "Each reply may use at most four model calls.",
            "A line the mentor plays out may run at most six moves.",
            "Tools stop once a reply has used half of its 24 seconds.",
            "Each person may ask five questions a day, across all of the day's exercises.",
            "Each person may start five exercises a day.",
            "The site spends at most $3.00 a day and $30.00 a month on practice.",
            "Each model call may write at most 400 tokens."])
        changed = copy.deepcopy(REPO_CONFIG)
        changed["apps"]["chess"].update(maxModelCallsPerTurn=3, questionsPerPersonPerDay=9, exercisesPerPersonPerDay=7)
        changed["budget"]["dailyUsd"] = 2.5
        lines = loop.limit_lines(changed, changed["apps"]["chess"])
        self.assertIn("Each reply may use at most three model calls.", lines)
        self.assertIn("Each person may ask nine questions a day, across all of the day's exercises.", lines)
        self.assertIn("Each person may start seven exercises a day.", lines)
        self.assertIn("The site spends at most $2.50 a day and $30.00 a month on practice.", lines)

    def test_log_lines_carry_no_text(self):
        deps = ScriptedDeps([[text("Checking."), use(1, ct.CHECK, move="Qg6+")], [text("A distinctive reply.")]])
        config = self.chess_config()
        sid = self.begin_chess(deps, config)
        self.ask(deps, config, sid, "A distinctive question?")
        lines = [json.loads(line) for line in self.out.getvalue().splitlines() if line.startswith("{")]
        turns = [r for r in lines if r.get("event") == "practice_turn"]
        self.assertEqual(len(turns), 1)
        record = turns[0]
        self.assertEqual((record["model_calls"], record["tool_calls"]), (2, 1))
        for key, value in record.items():
            if key in LABEL_KEYS:
                self.assertTrue(re.fullmatch(r"[a-z_-]*", str(value or "")), (key, value))
            else:
                self.assertIn(key, NUMBER_KEYS)
                self.assertIsInstance(value, int)
        logged = self.out.getvalue()
        for secret in ("distinctive", "Checking", "Qg6", "h6g6", FORK["fen"], "Plain code", "tool_use", EMAIL):
            self.assertNotIn(secret, logged)
        self.assertNotIn(deps.tool_calls[0]["system"][:40], logged)


class LiveTools(unittest.TestCase):
    """complete_tools on the models file: tools sent, tool_choice none on the final call, the usage rules."""

    def setUp(self):
        self.sent, self.reply = [], {}

        def post(url, headers, body, timeout):
            self.sent.append((body, timeout))
            return self.reply

        self.deps = loop.LiveDeps(live.load_models(), key_reader=lambda n: "test-key", http_post=post)
        self.tools = ct.definitions(6)

    def test_a_tool_use_reply_returns_its_blocks_and_usage(self):
        self.reply = {"content": [text("Checking."), use(1, ct.CHECK, move="e4")],
                      "usage": {"input_tokens": 300, "output_tokens": 20, "cache_read_input_tokens": 10}}
        content, usage = self.deps.complete_tools("standard", "s", [{"role": "user", "content": "x"}], 400, self.tools,
                                                  timeout=9)
        self.assertEqual([b["type"] for b in content], ["text", "tool_use"])
        self.assertEqual(usage, {"inputTokens": 310, "outputTokens": 20})
        body, timeout = self.sent[0]
        self.assertEqual(body["tools"], self.tools)
        self.assertNotIn("tool_choice", body)
        self.assertEqual(timeout, 9)

    def test_the_tool_call_sends_the_tiers_thinking_off_shape_from_the_capability_map(self):
        # Without it a thinking model spends the whole output ceiling on thinking and the reply carries no text or tool
        # use, which reached the person as "Practice is unavailable right now".
        rows = loop.load_thinking_off()
        model = live.load_models()["tiers"]["standard"]["model"]
        self.assertIn(model, rows)
        self.reply = {"content": [text("Done.")], "usage": {"input_tokens": 3, "output_tokens": 2}}
        self.deps.complete_tools("standard", "s", [{"role": "user", "content": "x"}], 400, self.tools)
        self.deps.complete_tools("standard", "s", [{"role": "user", "content": "x"}], 400, self.tools, allow_tools=False)
        for body, _ in self.sent:
            self.assertEqual(body["thinking"], rows[model])

    def test_the_final_call_switches_tools_off_and_must_answer_in_text(self):
        self.reply = {"content": [use(1, ct.CHECK, move="e4")], "usage": {"input_tokens": 3, "output_tokens": 2}}
        with self.assertRaises(live.ProviderUnavailable):
            self.deps.complete_tools("standard", "s", [{"role": "user", "content": "x"}], 400, self.tools,
                                     allow_tools=False)
        self.assertEqual(self.sent[0][0]["tool_choice"], {"type": "none"})
        self.reply = {"content": [text("Done.")], "usage": {"input_tokens": 3}}
        with self.assertRaises(live.ProviderUnavailable):
            self.deps.complete_tools("standard", "s", [{"role": "user", "content": "x"}], 400, [])
        self.assertNotIn("tools", self.sent[1][0])


if __name__ == "__main__":
    unittest.main()
