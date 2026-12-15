"""The three commands: replay needs no key and no network, the live commands stop with one sentence when the key is not
set, and with a key and a fake model they print the reply, the card and the trace. No test reaches the network."""
import contextlib
import io
import json
import os
import socket
import unittest
from unittest import mock

from harness import FakeDeps

from practice import cli, live, loop, replay
from practice import store as memory_store
from practice import apps as practice_apps

KEY_NAME = live.load_models()["anthropic"]["api_key_env"]
CARD = {"wentWell": ["You caught every word."],
        "corrections": [{"said": "hola", "better": "Hola", "why": "A greeting starts with a capital."}],
        "focusNext": "Listen for the endings.", "score": 88}


def run(*argv, env=None):
    """(exit code, printed text) of one command, with the key variable set or removed as the test says."""
    out = io.StringIO()
    environ = {k: v for k, v in os.environ.items() if k != KEY_NAME}
    environ.update(env or {})
    with mock.patch.dict(os.environ, environ, clear=True), contextlib.redirect_stdout(out), \
            contextlib.redirect_stderr(io.StringIO()):
        code = cli.main(list(argv))
    return code, out.getvalue()


class NoNetwork(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(socket, "socket", side_effect=AssertionError("a network call was attempted"))
        patcher.start()
        self.addCleanup(patcher.stop)


class Replay(NoNetwork):
    def test_the_chess_replay_recomputes_every_board_step_and_finds_each_equal(self):
        code, text = run("replay", "chess")
        self.assertEqual(code, 0)
        self.assertIn("9 of 9 recomputed values are equal to the recorded ones.", text)
        self.assertNotIn("NOT equal", text)
        self.assertIn("[plain code]", text)
        self.assertIn("[model call]", text)

    def test_the_languages_replay_says_plainly_that_nothing_can_be_recomputed(self):
        code, text = run("replay", "languages")
        self.assertEqual(code, 0)
        self.assertIn(cli.WORDING["replay"]["notRecomputed"], text)
        self.assertIn("recorded cost", text)

    def test_the_recorded_file_names_work_too_and_an_unknown_name_is_refused(self):
        self.assertEqual(run("replay", "chess-app")[0], 0)
        code, text = run("replay", "no-such-session")
        self.assertEqual(code, 1)
        self.assertIn("no-such-session", text)

    def test_a_changed_recording_is_reported_as_not_equal_and_exits_with_a_failure(self):
        session = replay.load("chess")
        for step in session["steps"]:
            for inner in (step.get("trace") or {}).get("steps") or []:
                if inner.get("kind") == "tool":
                    inner["output"] = inner["output"] + " (changed)"
        out = io.StringIO()
        with mock.patch.object(replay, "load", return_value=session), contextlib.redirect_stdout(out):
            code = replay.replay("chess")
        self.assertEqual(code, 2)
        self.assertIn("NOT equal", out.getvalue())
        self.assertNotIn("9 of 9", out.getvalue())


class NoKey(NoNetwork):
    def test_the_live_commands_stop_with_one_sentence_naming_the_variable(self):
        expected = cli.WORDING["noKey"].format(name="ANTHROPIC_API_KEY") + "\n"
        for argv in (("chess", "live"), ("languages", "live")):
            code, text = run(*argv)
            self.assertEqual((code, text), (1, expected), argv)
        code, text = run("chess", "live", env={KEY_NAME: "   "})
        self.assertEqual((code, text), (1, expected))


class FakeLanguages(FakeDeps):
    def __init__(self):
        super().__init__(text=json.dumps(CARD), usage=(1500, 150))


def fake_setup(deps):
    def setup():
        config = loop.load_config()
        return config, practice_apps.available(config), memory_store.MemoryStore(), deps
    return setup


class Live(NoNetwork):
    def test_chess_live_prints_the_puzzle_the_reply_and_the_trace(self):
        deps = FakeDeps()
        puzzle_id = practice_apps.available(loop.load_config())["chess"].load_puzzles()[3]["puzzleId"]
        with mock.patch.object(cli, "_setup", fake_setup(deps)):
            code, text = run("chess", "live", "--puzzle", puzzle_id, "--question", "Where should I look?",
                             env={KEY_NAME: "test-key"})
        self.assertEqual(code, 0, text)
        self.assertIn(f"Puzzle {puzzle_id},", text)
        self.assertIn("Look for a check.", text)
        self.assertIn("Trace of this turn:", text)
        self.assertIn("Limits that applied:", text)
        self.assertEqual(len(deps.calls), 1)

    def test_chess_live_refuses_a_puzzle_that_is_not_in_the_file(self):
        with mock.patch.object(cli, "_setup", fake_setup(FakeDeps())):
            code, text = run("chess", "live", "--puzzle", "nope", "--question", "Hi", env={KEY_NAME: "test-key"})
        self.assertEqual(code, 1)
        self.assertIn("There is no puzzle with the id nope.", text)

    def test_languages_live_grades_each_answer_with_one_model_call_and_prints_the_trace(self):
        deps = FakeLanguages()
        with mock.patch.object(cli, "_setup", fake_setup(deps)):
            code, text = run("languages", "live", "--language", "fr", "--size", "2", "--seed", "3",
                             "--answer", "Bonjour", "--answer", "Merci", env={KEY_NAME: "test-key"})
        self.assertEqual(code, 0, text)
        self.assertEqual(len(deps.calls), 2)
        self.assertEqual(text.count("Feedback:"), 2)
        self.assertEqual(text.count("Trace of this turn:"), 2)
        self.assertIn("Block finished.", text)

    def test_languages_live_never_builds_more_than_the_configured_block_size(self):
        deps = FakeLanguages()
        biggest = loop.load_config()["apps"]["languages"]["maxExercisesPerBlock"]
        with mock.patch.object(cli, "_setup", fake_setup(deps)):
            code, text = run("languages", "live", "--size", "99", "--seed", "1",
                             *sum((["--answer", "Hola"] for _ in range(biggest)), []), env={KEY_NAME: "test-key"})
        self.assertEqual(code, 0, text)
        self.assertEqual(len(deps.calls), biggest)

    def test_languages_live_refuses_a_language_that_is_not_configured(self):
        with mock.patch.object(cli, "_setup", fake_setup(FakeLanguages())):
            code, text = run("languages", "live", "--language", "de", env={KEY_NAME: "test-key"})
        self.assertEqual(code, 1)
        self.assertIn("de is not offered.", text)


if __name__ == "__main__":
    unittest.main()
