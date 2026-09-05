"""Focused regression tests for two bugs found in tools/analyze_rounds.py
after its first real run (see coordination/HANDOFFS.md ANA-001 correction
entry, 2026-09-05):

1. `--screen-nodes`/`--deep-nodes` were parsed but never threaded through to
   the actual engine calls -- `screen_game`/`deep_recheck` referenced the
   module-level SCREEN_NODES/DEEP_NODES constants directly, so the CLI flags
   had no effect on anything.
2. `move_number` was read via `board.fullmove_number` AFTER `board.push(move)`
   instead of before. python-chess only increments `fullmove_number` once
   Black's own move is pushed, so this was correct for a White move (no
   increment happens) but one too HIGH for every Black move -- confirmed
   against real data: round 25 ply 77 was stored as move 45 when the
   position's own FEN encodes fullmove 44.

Uses a fake engine (no real Stockfish process) so these run fast and without
an external binary dependency, matching this project's existing test-double
conventions (see tests/test_match_verified.py's stub agents).
"""
import tempfile
import unittest
from pathlib import Path

import chess
import chess.engine
import chess.pgn

from tools.analyze_rounds import deep_recheck, open_cache, screen_game

TEAM = "Test Team"


class FakeEngine:
    """Records every `nodes`/`root_moves` it was called with and returns a
    minimal, valid `analyse()`-shaped result (first legal move as the PV,
    fixed cp score) -- enough for screen_game/deep_recheck to run to
    completion without a real engine."""

    def __init__(self, score_cp=10):
        self.score_cp = score_cp
        self.calls = []

    def analyse(self, board, limit, **kwargs):
        self.calls.append({"nodes": limit.nodes, "root_moves": kwargs.get("root_moves")})
        legal = list(board.legal_moves)
        pv = [legal[0]] if legal else []
        score = chess.engine.PovScore(chess.engine.Cp(self.score_cp), board.turn)
        return {"score": score, "pv": pv, "depth": 1, "seldepth": 1, "nodes": limit.nodes}


def _standard_game(moves_san, white=TEAM, black="Opponent"):
    game = chess.pgn.Game()
    game.headers["White"] = white
    game.headers["Black"] = black
    board = game.board()
    node = game
    for san in moves_san:
        move = board.parse_san(san)
        node = node.add_variation(move)
        board.push(move)
    return game


def _single_move_game_from_fen(fen, white, black):
    game = chess.pgn.Game()
    game.setup(chess.Board(fen))
    game.headers["White"] = white
    game.headers["Black"] = black
    board = chess.Board(fen)
    move = next(iter(board.legal_moves))
    game.add_variation(move)
    return game


class BudgetThreadingTests(unittest.TestCase):
    """Regression test for bug 1: the CLI's node budgets must actually reach
    the engine, not silently fall back to the module-level defaults."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.con = open_cache(Path(self.tmp.name) / "cache.sqlite")
        self.engine = FakeEngine()

    def tearDown(self):
        self.con.close()
        self.tmp.cleanup()

    def test_screen_game_uses_the_caller_specified_screen_node_budget(self):
        game = _standard_game(["e4", "e5", "Nf3"])
        screen_game(self.engine, self.con, "fake-engine", game, TEAM, None, "test-round",
                    screen_nodes=12345)
        self.assertTrue(self.engine.calls, "engine.analyse was never called")
        bad = [c for c in self.engine.calls if c["nodes"] != 12345]
        self.assertFalse(bad, f"expected every screen call at 12345 nodes, found: {bad}")

    def test_deep_recheck_uses_the_caller_specified_deep_node_budget(self):
        game = _standard_game(["e4", "e5", "Nf3", "Nc6"])
        screen = screen_game(self.engine, self.con, "fake-engine", game, TEAM, None, "test-round",
                              screen_nodes=100)
        self.engine.calls.clear()
        deep_recheck(self.engine, self.con, "fake-engine", game, TEAM, None, screen, {1},
                     deep_nodes=98765)
        self.assertTrue(self.engine.calls, "engine.analyse was never called")
        bad = [c for c in self.engine.calls if c["nodes"] != 98765]
        self.assertFalse(bad, f"expected every deep-recheck call at 98765 nodes, found: {bad}")

    def test_screen_and_deep_budgets_are_independent(self):
        """A caller passing DIFFERENT screen vs. deep budgets must see each
        one used only in its own phase -- guards against a fix that threads
        one argument through to both call sites by accident."""
        game = _standard_game(["e4", "e5", "Nf3", "Nc6"])
        screen = screen_game(self.engine, self.con, "fake-engine", game, TEAM, None, "test-round",
                              screen_nodes=111)
        screen_call_nodes = {c["nodes"] for c in self.engine.calls}
        self.engine.calls.clear()
        deep_recheck(self.engine, self.con, "fake-engine", game, TEAM, None, screen, {1},
                     deep_nodes=222)
        deep_call_nodes = {c["nodes"] for c in self.engine.calls}
        self.assertEqual(screen_call_nodes, {111})
        self.assertEqual(deep_call_nodes, {222})


class MoveNumberingTests(unittest.TestCase):
    """Regression test for bug 2: move_number must reflect the position the
    move was actually played FROM, not board.fullmove_number read after
    push() (which silently overcounts every Black move by one)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.con = open_cache(Path(self.tmp.name) / "cache.sqlite")
        self.engine = FakeEngine()

    def tearDown(self):
        self.con.close()
        self.tmp.cleanup()

    def test_black_move_number_matches_the_position_it_was_played_from(self):
        # Same shape as the real round-25 ply-77 bug: Black to move at
        # fullmove 44. The original code stored 45 here.
        fen = "1q5k/2p3r1/2p2Q2/3pR1P1/p2P2br/P1P3N1/1P6/4R1K1 b - - 8 44"
        game = _single_move_game_from_fen(fen, white="Opponent", black=TEAM)
        screen = screen_game(self.engine, self.con, "fake-engine", game, TEAM, None, "test-round",
                              screen_nodes=100)
        self.assertEqual(len(screen["moves"]), 1)
        self.assertEqual(screen["moves"][0]["move_number"], 44,
                          "Black's move_number must equal the fullmove count already encoded "
                          "in the FEN it was played from (44), not 45")

    def test_white_move_number_is_unaffected_by_the_same_bug_shape(self):
        # White's move never triggers python-chess's fullmove_number
        # increment, so this direction was never actually wrong -- kept as
        # a regression guard against a fix that overcorrects and breaks it.
        fen = "6k1/8/8/8/8/8/8/R5K1 w - - 0 30"
        game = _single_move_game_from_fen(fen, white=TEAM, black="Opponent")
        screen = screen_game(self.engine, self.con, "fake-engine", game, TEAM, None, "test-round",
                              screen_nodes=100)
        self.assertEqual(len(screen["moves"]), 1)
        self.assertEqual(screen["moves"][0]["move_number"], 30)

    def test_move_number_sequence_across_a_multi_move_black_side_game(self):
        # our_color = Black throughout; verifies the fix holds ply-over-ply,
        # not just at a single isolated position.
        game = _standard_game(["e4", "e5", "Nf3", "Nc6", "Bb5", "a6"],
                               white="Opponent", black=TEAM)
        screen = screen_game(self.engine, self.con, "fake-engine", game, TEAM, None, "test-round",
                              screen_nodes=100)
        recorded = [m["move_number"] for m in screen["moves"]]
        self.assertEqual(recorded, [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
