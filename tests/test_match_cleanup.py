"""Checks that a failure while closing one engine never loses a match result.
"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chess

from tools.match_verified import Engine, play_game

LEGAL = "import chess\ndef get_move(fen, time_left_ms):\n return next(iter(chess.Board(fen).legal_moves)).uci()\n"


class CleanupWarningsWriteFailureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.a = self.root / "a.py"
        self.b = self.root / "b.py"
        self.a.write_text(LEGAL)
        self.b.write_text(LEGAL)

    def tearDown(self):
        self.temp.cleanup()

    def test_cleanup_warning_write_failure_keeps_the_result(self):
        # Force a real (already-handled) cleanup problem so cleanup_problems
        # is non-empty and the write is attempted, then make that write
        # itself fail as if by a full disk or permissions problem.
        orig_close = Engine.close

        def close_with_problem(self):
            orig_close(self)
            self.cleanup_problem = "synthetic cleanup problem for this test"

        orig_write_text = Path.write_text

        def failing_write_text(self, *a, **kw):
            if self.name == "cleanup_warnings.json":
                raise OSError("synthetic disk failure writing cleanup_warnings.json")
            return orig_write_text(self, *a, **kw)

        with patch.object(Engine, "close", close_with_problem), \
             patch.object(Path, "write_text", failing_write_text):
            record = play_game(self.a, self.b, chess.STARTING_FEN, self.root / "game",
                               time_ms=5000, inc_ms=500, max_plies=2, init_seconds=3)
        # A failed diagnostic write must not replace the finished game's result.
        self.assertIsNotNone(record)
        self.assertTrue((self.root / "game" / "result.json").exists())
        self.assertTrue((self.root / "game" / "game.pgn").exists())


if __name__ == "__main__":
    unittest.main()
