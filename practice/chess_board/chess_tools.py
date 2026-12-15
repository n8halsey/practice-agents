"""The chess mentor's three board tools: plain code on the python-chess package, no model and no cost.

- Check a move is legal: one move in the current position, in SAN or UCI, is legal or illegal, with the reason in plain
  words and the move in SAN.
- Play out a line: a short list of moves from the current position, at most the configured length
  (apps.chess.maxLineMoves), gives the resulting position as FEN and plain facts: the side to move, check, the captures
  made, the material balance, and any piece the line attacked that is left undefended.
- Compare with the solution: one move compared with the puzzle's next solution move.

Each tool returns an Observation: the text the model reads, the moves it named in UCI (for the trace's redaction), and,
for a comparison, whether the move matched.

The chess mentor (practice/apps/chess_mentor.py) uses these tools. Their limits and sentences are read from the
practice configuration and wording, config/practice.json and config/practice-wording.json.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import chess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SETTINGS_FILES = (ROOT / "config" / "practice.json",)
WORDING_FILES = (ROOT / "config" / "practice-wording.json",)


def _first(files: tuple[Path, ...]) -> dict:
    for path in files:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"chess_tools: none of {[str(p) for p in files]} is present")


SETTINGS = _first(SETTINGS_FILES)
WORDING = _first(WORDING_FILES)

# Every limit is read from apps.chess of the practice configuration and every sentence from the chess tools' wording.
_S = SETTINGS["apps"]["chess"]
_W = WORDING["chess"]["tools"]
MAX_OBSERVATION_CHARS = int(_S["maxObservationChars"])  # every observation the model reads is at most this long
MAX_INPUT_CHARS = int(_S["maxShownInputChars"])  # a move as the model wrote it, shown in the trace at most this long
UCI_TEXT = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")
PIECE_VALUES = {t: int(_S["pieceValues"][chess.piece_name(t)]) for t in chess.PIECE_TYPES}
SIDE = {chess.WHITE: _W["sides"]["white"], chess.BLACK: _W["sides"]["black"]}

# The three tools: the name the model calls (never shown), the plain display name the trace shows, and the description
# the model reads.
CHECK, PLAY, COMPARE = "check_move", "play_line", "compare_with_solution"
KEYS = {CHECK: "check", PLAY: "play", COMPARE: "compare"}  # each tool's key in the wording file
DISPLAY = {name: _W["display"][key] for name, key in KEYS.items()}


@dataclass
class Observation:
    text: str
    moves: list[str] = field(default_factory=list)  # the moves the tool read, in UCI, in order
    matched: bool | None = None  # for a comparison: whether the move is the solution's next move


def definitions(max_line: int) -> list[dict]:
    """The Anthropic tool definitions of the three tools."""
    return [
        {"name": CHECK,
         "description": _W["descriptions"]["check"],
         "input_schema": {"type": "object", "properties": {"move": {"type": "string"}}, "required": ["move"]}},
        {"name": PLAY,
         "description": _W["descriptions"]["play"].format(max_line=max_line),
         "input_schema": {"type": "object", "properties": {"moves": {"type": "array", "items": {"type": "string"},
                                                                     "maxItems": int(max_line)}},
                          "required": ["moves"]}},
        {"name": COMPARE,
         "description": _W["descriptions"]["compare"],
         "input_schema": {"type": "object", "properties": {"move": {"type": "string"}}, "required": ["move"]}},
    ]


def _clip(text: str, limit: int = MAX_OBSERVATION_CHARS) -> str:
    more = _W["ellipsis"]
    return text if len(text) <= limit else text[: limit - len(more)].rstrip() + more


def shown_input(text) -> str:
    """A move or a line as the model wrote it, bounded for the trace."""
    return _clip(str(text or "").strip(), MAX_INPUT_CHARS)


def describe(board: chess.Board, move: chess.Move) -> str:
    """A legal move in plain words, before it is played: "Nd2, the knight from b1 to d2"."""
    piece = board.piece_at(move.from_square)
    name = chess.piece_name(piece.piece_type) if piece else _W["piece"]
    return _W["describe"].format(san=board.san(move), piece=name, origin=chess.square_name(move.from_square),
                                 target=chess.square_name(move.to_square))


def position(puzzle: dict, state: dict | None) -> tuple[chess.Board, int | None]:
    """The current position and the index of the solution's next move (None when the moves played have left the
    solution line or finished it). The moves played since the puzzle began are replayed from the puzzle's position; when
    they cannot be, the browser's position is used, and failing that the puzzle's own."""
    state = state or {}
    solution = list(puzzle.get("solution") or [])
    moves = [m for m in (state.get("moves") or []) if isinstance(m, str)]
    board = chess.Board(puzzle["fen"])
    replayed = True
    for uci in moves:
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            replayed = False
            break
        if not board.is_legal(move):
            replayed = False
            break
        board.push(move)
    if not replayed:
        board = chess.Board(puzzle["fen"])
        fen = state.get("fen")
        if isinstance(fen, str):
            try:
                board = chess.Board(fen)
            except ValueError:
                pass
        return board, None
    on_line = moves == solution[: len(moves)] and len(moves) < len(solution)
    return board, (len(moves) if on_line else None)


def solution_sans(puzzle: dict) -> list[str]:
    """The solution's moves in SAN, each in the position it is played in."""
    board, out = chess.Board(puzzle["fen"]), []
    for uci in puzzle.get("solution") or []:
        move = chess.Move.from_uci(uci)
        out.append(board.san(move))
        board.push(move)
    return out


def parse(board: chess.Board, text: str) -> chess.Move:
    """The legal move `text` names in `board`; ValueError with the reason in plain words otherwise."""
    raw = str(text or "").strip().rstrip("!?").strip()
    if not raw:
        raise ValueError(_W["parse"]["empty"])
    if UCI_TEXT.match(raw.lower()):
        move = chess.Move.from_uci(raw.lower())
        if board.is_legal(move):
            return move
        piece = board.piece_at(move.from_square)
        if piece is None:
            raise ValueError(_W["parse"]["noPiece"].format(square=chess.square_name(move.from_square)))
        if piece.color != board.turn:
            raise ValueError(_W["parse"]["wrongSide"].format(turn=SIDE[board.turn], square=chess.square_name(move.from_square),
                                                    owner=SIDE[piece.color]))
        if board.is_pseudo_legal(move):
            raise ValueError(_W["parse"]["inCheck"])
        raise ValueError(_W["parse"]["cannotMove"].format(piece=chess.piece_name(piece.piece_type),
                                                 origin=chess.square_name(move.from_square),
                                                 target=chess.square_name(move.to_square)))
    try:
        return board.parse_san(raw)
    except chess.AmbiguousMoveError:
        raise ValueError(_W["parse"]["ambiguous"]) from None
    except chess.IllegalMoveError:
        raise ValueError(_W["parse"]["noMatch"].format(turn=SIDE[board.turn])) from None
    except (chess.InvalidMoveError, ValueError):
        raise ValueError(_W["parse"]["notAMove"]) from None


def _material(board: chess.Board) -> int:
    """White's material minus Black's, in pawns."""
    total = 0
    for piece_type, value in PIECE_VALUES.items():
        total += value * (len(board.pieces(piece_type, chess.WHITE)) - len(board.pieces(piece_type, chess.BLACK)))
    return total


def _status(board: chess.Board) -> str:
    if board.is_checkmate():
        return _W["status"]["checkmate"].format(winner=SIDE[not board.turn])
    if board.is_stalemate():
        return _W["status"]["stalemate"]
    if board.is_check():
        return _W["status"]["check"].format(side=SIDE[board.turn])
    return ""


def check_move(board: chess.Board, text: str) -> Observation:
    try:
        move = parse(board, text)
    except ValueError as exc:
        return Observation(_clip(_W["check"]["illegal"].format(reason=exc)))
    facts = [_W["check"]["legal"].format(move=describe(board, move))]
    if board.is_check():
        facts.append(_W["check"]["answersCheck"])
    if board.is_capture(move):
        taken = board.piece_at(move.to_square) or chess.Piece(chess.PAWN, not board.turn)  # en passant
        facts.append(_W["check"]["captures"].format(piece=chess.piece_name(taken.piece_type)))
    after = board.copy(stack=False)
    after.push(move)
    if after.is_checkmate():
        facts.append(_W["check"]["givesMate"])
    elif after.is_stalemate():
        facts.append(_W["check"]["givesStalemate"])
    elif after.is_check():
        facts.append(_W["check"]["givesCheck"])
    return Observation(_clip(" ".join(facts)), [move.uci()])


def _left_undefended(board: chess.Board, movers: set[int]) -> list[str]:
    """Pieces attacked by a piece that moved in the line and defended by none of their own side."""
    out = []
    for square, piece in board.piece_map().items():
        if piece.piece_type == chess.KING:
            continue
        attackers = board.attackers(not piece.color, square) & chess.SquareSet(movers)
        if attackers and not board.attackers(piece.color, square):
            out.append(_W["undefended"].format(side=SIDE[piece.color], piece=chess.piece_name(piece.piece_type),
                                               square=chess.square_name(square)))
    return out


def play_line(board: chess.Board, moves, max_line: int) -> Observation:
    if not isinstance(moves, list) or not moves:
        return Observation(_W["line"]["none"])
    if len(moves) > max_line:
        return Observation(_W["line"]["tooLong"].format(max_line=max_line))
    work, played, captures, movers = board.copy(stack=False), [], [], set()
    stopped = ""
    for i, text in enumerate(moves, start=1):
        try:
            move = parse(work, text)
        except ValueError as exc:
            stopped = _W["line"]["illegal"].format(i=i, move=shown_input(text), reason=exc)
            break
        san = work.san(move)
        if work.is_capture(move):
            taken = work.piece_at(move.to_square) or chess.Piece(chess.PAWN, not work.turn)
            captures.append(_W["line"]["took"].format(san=san, piece=chess.piece_name(taken.piece_type)))
        movers.discard(move.from_square)
        movers.add(move.to_square)
        work.push(move)
        played.append(move)
    facts = []
    if stopped:
        facts.append(stopped)
    if played:
        after = _W["line"]["after"]["one" if len(played) == 1 else "other"]
        facts.append(after.format(n=len(played), fen=work.fen()))
    else:
        facts.append(_W["line"]["nothingPlayed"])
        return Observation(_clip(" ".join(facts)), [])
    status = _status(work)
    facts.append(status or _W["line"]["toMove"].format(side=SIDE[work.turn]))
    facts.append(_W["line"]["captures"].format(captures=_W["line"]["join"].join(captures) if captures else _W["line"]["noCaptures"]))
    balance = _material(work)
    facts.append(_W["line"]["level"] if balance == 0 else
                 _W["line"]["ahead"].format(side=SIDE[chess.WHITE] if balance > 0 else SIDE[chess.BLACK], n=abs(balance)))
    loose = _left_undefended(work, {sq for sq in movers if work.piece_at(sq)})
    if loose:
        facts.append(_W["line"]["loose"].format(pieces=_W["line"]["join"].join(loose)))
    return Observation(_clip(" ".join(facts)), [m.uci() for m in played])


def compare(board: chess.Board, text: str, next_solution: str | None, solution_left: bool) -> Observation:
    """`next_solution` is the solution's next move in UCI, or None; `solution_left` is True when the moves played have
    left the solution line (False when the line is finished)."""
    try:
        move = parse(board, text)
    except ValueError as exc:
        return Observation(_clip(_W["compare"]["illegal"].format(reason=exc)))
    if next_solution is None:
        why = _W["compare"]["leftLine"] if solution_left else _W["compare"]["complete"]
        return Observation(why, [move.uci()])
    expected = chess.Move.from_uci(next_solution)
    if move == expected:
        return Observation(_W["compare"]["matches"].format(san=board.san(move)), [move.uci()], True)
    return Observation(_W["compare"]["differs"].format(san=board.san(move), expected=board.san(expected)), [move.uci()], False)


# ---------------------------------------------------------------------------------------------------------------------
# One tool step of a mentor's capped tool loop: the redaction that keeps the solution hidden until it is released, the
# tool run itself and the model step's label.
# ---------------------------------------------------------------------------------------------------------------------

_C = WORDING["chess"]
HIDDEN = _C["hidden"]
HIDDEN_INPUT = _C["hiddenInput"]
TOOL_LABELS = {name: _C["toolLabels"][key] for name, key in KEYS.items()}
TOOL_CHOICES = {name: _C["toolChoices"][key] for name, key in KEYS.items()}


def _elapsed_ms(since: float) -> int:
    return max(0, int(round((time.perf_counter() - since) * 1000)))


def _norm(token: str) -> str:
    return token.strip().strip(".,;:!?()\"'").rstrip("+#!?").lower()


def _tokens(text: str) -> set[str]:
    return {_norm(t) for t in re.findall(r"[A-Za-z0-9=+#-]+", text or "") if _norm(t)}


class Redactor:
    """What the trace may show before the solution is released. `said` is everything the learner wrote
    (a move the learner named is never hidden from them)."""

    def __init__(self, puzzle: dict, next_index: int | None, said: str, released: bool):
        self.released = released
        self.mentioned = _tokens(said)
        solution = list(puzzle.get("solution") or [])
        try:
            sans = solution_sans(puzzle)
        except ValueError:
            sans = list(solution)
        start = next_index if next_index is not None else 0
        self.secret: set[str] = set()
        for uci, san in zip(solution[start:], sans[start:]):
            if uci.lower() not in self.mentioned and _norm(san) not in self.mentioned:
                self.secret |= {uci.lower(), _norm(san)}

    def own(self, board: chess.Board, uci: str) -> bool:
        """True when the learner named this move."""
        if uci.lower() in self.mentioned:
            return True
        try:
            return _norm(board.san(chess.Move.from_uci(uci))) in self.mentioned
        except ValueError:
            return False

    def reveals(self, text: str, moves: list[str]) -> bool:
        if self.released:
            return False
        return bool((_tokens(text) | {m.lower() for m in moves}) & self.secret)


def run_tool(name: str, args: dict, board: chess.Board, next_index: int | None, left: bool, puzzle: dict,
             max_line: int, redactor: Redactor) -> tuple[str, dict]:
    """(the observation the model reads, the trace step). `next_index` and `left` are position()'s and the caller's
    reading of the solution line; `puzzle` holds the solution, empty when there is none."""
    started = time.perf_counter()
    args = args if isinstance(args, dict) else {}
    shown_output = None
    if name == CHECK:
        raw = args.get("move")
        obs = check_move(board, raw)
        shown = describe(board, chess.Move.from_uci(obs.moves[0])) if obs.moves else shown_input(raw)
    elif name == PLAY:
        raw = args.get("moves")
        obs = play_line(board, raw, max_line)
        shown = shown_input(" ".join(str(m) for m in raw) if isinstance(raw, list) else raw)
    elif name == COMPARE:
        raw = args.get("move")
        solution = puzzle.get("solution") or []
        next_move = solution[next_index] if next_index is not None and next_index < len(solution) else None
        obs = compare(board, raw, next_move, left)
        shown = describe(board, chess.Move.from_uci(obs.moves[0])) if obs.moves else shown_input(raw)
        if obs.matched is not None and not redactor.released:
            if redactor.own(board, obs.moves[0]):
                san = board.san(chess.Move.from_uci(obs.moves[0]))
                shown_output = (_C["matches"] if obs.matched else _C["doesNotMatch"]).format(san=san)
            else:
                shown_output = HIDDEN
    else:
        obs, shown, raw = Observation(_W["noSuchTool"]), "", ""
    ms = _elapsed_ms(started)
    step = {"kind": "tool", "label": TOOL_LABELS.get(name, _C["toolLabels"]["unknown"]),
            "tool": DISPLAY.get(name, _W["display"]["unknown"]), "input": shown,
            "output": shown_output or obs.text, "ms": ms}
    if shown_output != HIDDEN and redactor.reveals(
            " ".join(str(m) for m in raw) if isinstance(raw, list) else str(raw or ""), obs.moves):
        step["input"], step["output"] = HIDDEN_INPUT, HIDDEN
    elif shown_output == HIDDEN:
        step["input"] = HIDDEN_INPUT
    return obs.text, step


def choice_label(names: list[str]) -> str:
    """The model step's label: the tools the model chose, in plain words."""
    chosen = []
    for n in names:
        phrase = TOOL_CHOICES.get(n, _C["toolChoices"]["unknown"])
        if phrase not in chosen:
            chosen.append(phrase)
    if len(chosen) > 1:
        chosen = [_C["choiceJoin"]["list"].join(chosen[:-1]) + _C["choiceJoin"]["last"] + chosen[-1]]
    return _C["choice"].format(choice=chosen[0])
