"""The chess mentor practice app: start payload, grounding, solution withholding, configured tier and ceiling.
A fake deps object stands in for the model: no network and no model call."""
import json
import unittest

from practice.apps import chess_mentor as cm

CONFIG = {"apps": {"chess": {"enabled": True, "tier": "standard-test", "maxTurnsPerSession": 6, "maxOutputTokens": 321}}}


class FakeDeps:
    def __init__(self):
        self.calls = []

    def complete_tools(self, tier, system, messages, max_tokens, tools, allow_tools=True, timeout=None):
        self.calls.append({"tier": tier, "system": system, "messages": messages, "max_tokens": max_tokens,
                           "tools": tools, "allow_tools": allow_tools})
        return [{"type": "text", "text": "A coaching reply."}], {"inputTokens": 100, "outputTokens": 12}


PUZZLE = {
    "puzzleId": "t1", "fen": "r2qk2r/pp2ppbp/3p2p1/2p5/4nP2/2P2RP1/PP1PN2P/R1BQ2K1 w kq - 1 12",
    "sideToMove": "w", "themes": ["fork"], "rating": 1257, "solution": ["d1a4", "d8d7", "a4e4"],
}
CONTEXT = {"puzzle": PUZZLE}
SOLUTION = " ".join(PUZZLE["solution"])


class Start(unittest.TestCase):
    def test_start_payload_shape(self):
        out = cm.start(CONFIG, FakeDeps())
        self.assertEqual(set(out), {"opening", "puzzle", "context"})
        p = out["puzzle"]
        self.assertEqual(set(p), {"puzzleId", "fen", "sideToMove", "themes", "rating", "solution"})
        self.assertIn(p["sideToMove"], ("w", "b"))
        self.assertIs(out["context"]["puzzle"], p)
        text = out["opening"]["text"]
        self.assertIn({"w": "White", "b": "Black"}[p["sideToMove"]], text)
        self.assertIn(cm.theme_hint(p), text)
        self.assertNotIn(p["solution"][0], text)

    def test_the_curated_file_is_24_public_domain_puzzles(self):
        doc = json.loads(cm.PUZZLES_FILE.read_text(encoding="utf-8"))
        self.assertIn("CC0", doc["header"]["license"])
        self.assertEqual(len(doc["puzzles"]), 24)
        for theme in ("fork", "pin", "skewer", "mateIn2"):
            self.assertEqual(sum(theme in p["themes"] for p in doc["puzzles"]), 6, theme)
        for p in doc["puzzles"]:
            self.assertTrue(1200 <= p["rating"] < 1900)
            self.assertIn(len(p["solution"]), (3, 5, 7))
            self.assertEqual(p["sideToMove"], p["fen"].split()[1])


class Reply(unittest.TestCase):
    def ask(self, message, transcript=None, state=None):
        deps = FakeDeps()
        text, usage, run = cm.reply(CONTEXT, transcript or [], message, state or {}, CONFIG, deps)
        self.assertEqual(run["modelCalls"], 1)
        return deps.calls[0], text, usage

    def test_grounding_has_the_position_the_solution_and_the_moves(self):
        call, text, usage = self.ask("Where do I start?", state={"moves": ["d1a4"]})
        self.assertIn(PUZZLE["fen"], call["system"])
        self.assertIn(SOLUTION, call["system"])
        self.assertIn("d1a4", call["system"].split("The visitor's moves so far")[1])
        self.assertIn("not solved yet", call["system"])
        self.assertEqual(text, "A coaching reply.")
        self.assertEqual(usage, {"inputTokens": 100, "outputTokens": 12})

    def test_the_prompt_carries_the_narrow_rules(self):
        call, _, _ = self.ask("Hi")
        for phrase in ("not a chess engine", "plans, patterns and principles", "decline", "personal information"):
            self.assertIn(phrase, call["system"])

    def test_solution_is_withheld_until_solved_or_asked_twice(self):
        call, _, _ = self.ask("Tell me the answer")
        self.assertIn("never volunteer it", call["system"])
        self.assertNotIn("may state the solution line plainly", call["system"])
        self.assertNotIn("may state the full solution", call["system"])

    def test_solved_releases_the_solution(self):
        call, _, _ = self.ask("Why did that work?", state={"solved": True, "moves": ["d1a4", "a4e4"]})
        self.assertIn("The puzzle is solved", call["system"])
        self.assertIn("may state the full solution line", call["system"])
        self.assertNotIn("never volunteer it", call["system"])

    def test_asking_twice_releases_the_solution(self):
        transcript = [
            {"role": "coach", "text": "Here is a puzzle."},
            {"role": "visitor", "text": "Just tell me the answer"},
            {"role": "coach", "text": "One more nudge first."},
            {"role": "visitor", "text": "Please show me the solution"},
        ]
        call, _, _ = self.ask("Please show me the solution", transcript=transcript)
        self.assertIn("asked for the answer twice", call["system"])
        self.assertNotIn("never volunteer it", call["system"])

    def test_messages_start_with_the_visitor_and_end_with_this_message(self):
        transcript = [{"role": "coach", "text": "Opening."}, {"role": "visitor", "text": "First"},
                      {"role": "coach", "text": "Nudge."}]
        call, _, _ = self.ask("Second", transcript=transcript)
        roles = [m["role"] for m in call["messages"]]
        self.assertEqual(roles, ["user", "assistant", "user"])
        self.assertEqual(call["messages"][-1]["content"], "Second")

    def test_tier_and_max_tokens_come_from_the_configuration(self):
        call, _, _ = self.ask("Hi")
        self.assertEqual(call["tier"], "standard-test")
        self.assertEqual(call["max_tokens"], 321)


if __name__ == "__main__":
    unittest.main()
