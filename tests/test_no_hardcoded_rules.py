"""No rule, limit, model name, wording or money format is written into the practice code.

The practice code is practice/loop.py, every module of practice/apps/ and of practice/chess_board/. Its rules and limits
live in config/practice.json, its person and model facing sentences in config/practice-wording.json, and model names
only in config/models.json; the code reads them. The check walks each file's syntax tree and fails, naming file and line, on:

- model: a model id or family name in any string.
- wording: a string of three or more words (counting the literal parts of an f-string), outside docstrings, exception
  messages, log records and regular expressions, which are not wording.
- money: a dollar sign before a figure, a format field, or a cents unit (how a cost is drawn is set in config/money-format.json,
  read by money_format.py).
- rule: a number written as a rule or a limit, which is a module level UPPER_CASE constant, the default of a `.get`,
  an argument of min() or max(), or a slice bound, other than zero and one.

Exemptions live in hardcode_allowlist.json beside this file, each entry with a reason; none may cover wording, a model
name or money. The self-test proves each rule fires on a small failing sample.
"""
from __future__ import annotations

import ast
import json
import os
import re
import unittest
from pathlib import Path

SERVICE = Path(__file__).resolve().parent.parent
ALLOWLIST = Path(__file__).resolve().parent / "hardcode_allowlist.json"
UNEXEMPTABLE = {"model", "wording", "money"}

MODEL = re.compile(r"\b(claude-[a-z0-9][a-z0-9.-]*|anthropic\.[a-z0-9.-]+|gpt-[a-z0-9.-]+|haiku|sonnet|opus|fable|"
                   r"llama-?\d[a-z0-9.-]*|qwen[a-z0-9.-]*|gemini-[a-z0-9.-]+|mistral-[a-z0-9.-]+|deepseek[a-z0-9.-]*)\b",
                   re.IGNORECASE)
MONEY = re.compile(r"\$(\d|\{)|\bcents?\b", re.IGNORECASE)
WORD = re.compile(r"[A-Za-z]")
NOT_WORDING_CALLS = {"_log", "print", "compile", "match", "search", "fullmatch", "sub", "findall", "finditer"}
RULE_CALLS = {"min", "max"}


def practice_files() -> list[Path]:
    return [SERVICE / "practice" / "loop.py", *sorted((SERVICE / "practice" / "apps").glob("*.py")),
            *sorted((SERVICE / "practice" / "chess_board").glob("*.py"))]


def _words(text: str) -> int:
    return sum(1 for token in text.split() if WORD.search(token))


def _call_name(node: ast.AST) -> str:
    func = getattr(node, "func", None)
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _is_number(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        node = node.operand
    return isinstance(node, ast.Constant) and type(node.value) in (int, float)


def _counts(node: ast.AST) -> bool:
    """A number other than zero and one, which reads as a chosen rule rather than an identity."""
    if isinstance(node, ast.UnaryOp):
        node = node.operand
    return _is_number(node) and node.value not in (0, 1)


def _numbers_only(node: ast.AST) -> bool:
    if _is_number(node):
        return _counts(node)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return bool(node.elts) and all(_is_number(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return bool(node.values) and all(_is_number(v) for v in node.values)
    return False


def scan(source: str, name: str = "<sample>") -> list[tuple[str, int, str, str]]:
    """Every finding of one file as (file, line, kind, text)."""
    tree = ast.parse(source)
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                docstrings.add(first.value)

    def exempt_context(node: ast.AST) -> bool:
        current = node
        while current in parents:
            parent = parents[current]
            if isinstance(parent, ast.Raise):
                return True
            if isinstance(parent, ast.Call) and _call_name(parent) in NOT_WORDING_CALLS:
                return True
            current = parent
        return False

    found: list[tuple[str, int, str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node in docstrings or isinstance(parents.get(node), ast.JoinedStr):
                continue
            text = node.value
        elif isinstance(node, ast.JoinedStr):
            text = "".join(v.value if isinstance(v, ast.Constant) and isinstance(v.value, str) else "{}"
                           for v in node.values)
        else:
            text = None
        if text is not None:
            if MODEL.search(text):
                found.append((name, node.lineno, "model", text))
            if exempt_context(node):
                continue
            if MONEY.search(text):
                found.append((name, node.lineno, "money", text))
            if _words(text) >= 3:
                found.append((name, node.lineno, "wording", text))
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(parents.get(node), ast.Module):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if node.value is not None and any(isinstance(t, ast.Name) and t.id.isupper() for t in targets) \
                    and _numbers_only(node.value):
                found.append((name, node.lineno, "rule", ast.unparse(node)))
        elif isinstance(node, ast.Call):
            if _call_name(node) == "get" and len(node.args) == 2 and _counts(node.args[1]):
                found.append((name, node.lineno, "rule", ast.unparse(node)))
            elif _call_name(node) in RULE_CALLS and isinstance(node.func, ast.Name):
                for arg in node.args:
                    if _counts(arg):
                        found.append((name, node.lineno, "rule", ast.unparse(node)))
        elif isinstance(node, ast.Slice):
            for bound in (node.lower, node.upper, node.step):
                if bound is not None and _counts(bound):
                    found.append((name, node.lineno, "rule", ast.unparse(node)))
    return found


def load_allowlist() -> list[dict]:
    return json.loads(ALLOWLIST.read_text(encoding="utf-8"))["entries"]


def allowed(finding: tuple[str, int, str, str], entries: list[dict]) -> bool:
    file, _line, kind, text = finding
    return any(e["file"] == file and e["kind"] == kind and e["text"] in text for e in entries)


class SelfTest(unittest.TestCase):
    def kinds(self, source: str) -> set[str]:
        return {kind for _f, _l, kind, _t in scan(source)}

    def test_a_model_name_fails(self):
        self.assertIn("model", self.kinds('TIER = "claude-haiku-5-5"\n'))
        self.assertIn("model", self.kinds('x = f"ask sonnet {y}"\n'))

    def test_wording_fails_and_log_records_do_not(self):
        self.assertIn("wording", self.kinds('label = "The model wrote the reply."\n'))
        self.assertIn("wording", self.kinds('label = f"Plain code set up {n} moves."\n'))
        self.assertEqual(self.kinds('_log({"event": "a b c d"})\nraise ValueError("it is not legal here")\n'), set())
        self.assertEqual(self.kinds('def f():\n    """A docstring of several words."""\n'), set())

    def test_money_fails(self):
        self.assertIn("money", self.kinds('x = f"${value:,.2f}"\n'))
        self.assertIn("money", self.kinds('x = "$3"\n'))
        self.assertIn("money", self.kinds('x = "1.5 cents"\n'))

    def test_a_rule_or_limit_fails(self):
        self.assertIn("rule", self.kinds("MAX_SAID_CHARS = 200\n"))
        self.assertIn("rule", self.kinds("VALUES = {1: 1, 2: 3}\n"))
        self.assertIn("rule", self.kinds('n = cfg.get("maxLineMoves", 6)\n'))
        self.assertIn("rule", self.kinds("t = max(4.0, left)\n"))
        self.assertIn("rule", self.kinds("moves = moves[:20]\n"))
        self.assertEqual(self.kinds('n = cfg.get("calls", 1)\nk = max(1, n)\nMAX = int(cfg["max"])\n'), set())


class NoHardcodedRules(unittest.TestCase):
    def test_the_allowlist_exempts_no_wording_model_or_money_and_every_entry_has_a_reason(self):
        for entry in load_allowlist():
            self.assertNotIn(entry["kind"], UNEXEMPTABLE, entry)
            self.assertTrue(str(entry.get("reason", "")).strip(), entry)

    def test_the_practice_code_reads_every_rule_and_sentence_from_configuration(self):
        entries = load_allowlist()
        findings = []
        for path in practice_files():
            rel = os.path.relpath(path, SERVICE).replace(os.sep, "/")
            findings += [f for f in scan(path.read_text(encoding="utf-8"), rel) if not allowed(f, entries)]
        self.assertEqual([], [f"{file}:{line} {kind}: {text}" for file, line, kind, text in findings])

    def test_every_allowlist_entry_still_matches_something(self):
        sources = {os.path.relpath(p, SERVICE).replace(os.sep, "/"): p.read_text(encoding="utf-8") for p in practice_files()}
        for entry in load_allowlist():
            hits = [f for f in scan(sources[entry["file"]], entry["file"]) if allowed(f, [entry])]
            self.assertTrue(hits, entry)


if __name__ == "__main__":
    unittest.main()
