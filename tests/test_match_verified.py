"""Adversarial referee tests; no real engine compilation required."""
import json
import contextlib
import io
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

import chess
import chess.pgn

from tools.match_verified import Engine, EngineFailure, debit_clock, outcome, parser, play_game, run_match

LEGAL = "import chess\ndef get_move(fen, time_left_ms):\n return next(iter(chess.Board(fen).legal_moves)).uci()\n"


class VerifiedMatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.a = self.root / "a.py"
        self.b = self.root / "b.py"
        self.a.write_text(LEGAL)
        self.b.write_text(LEGAL)

    def tearDown(self):
        self.temp.cleanup()

    def game(self, **kwargs):
        options = dict(time_ms=1000, inc_ms=500, max_plies=2, init_seconds=3)
        options.update(kwargs)
        return play_game(self.a, self.b, chess.STARTING_FEN, self.root / "game", **options)

    def test_increment_cannot_rescue_expired_clock(self):
        for elapsed in (1000, 1200, 1499):
            with self.assertRaises(EngineFailure) as caught:
                debit_clock(1000, elapsed, 500)
            self.assertEqual(caught.exception.kind, "flag")
        self.assertEqual(debit_clock(1000, 999, 500), 501)

    def test_move_hang_is_killed(self):
        self.a.write_text("def get_move(fen, time_left_ms):\n while True: pass\n")
        start = time.monotonic()
        r = self.game(time_ms=80)
        self.assertEqual((r["result"], r["termination"]), ("0-1", "flag"))
        self.assertLess(time.monotonic() - start, 5)

    def test_init_hang_loses(self):
        self.a.write_text("while True: pass\n")
        r = self.game(init_seconds=.4)
        self.assertEqual((r["result"], r["termination"]), ("0-1", "init"))

    def test_both_init_failures_void(self):
        self.a.write_text("raise RuntimeError('init failure')\n")
        self.b.write_text("raise RuntimeError('init failure')\n")
        r = self.game()
        self.assertEqual((r["result"], r["termination"]), ("*", "void"))

    def test_crash_is_loss(self):
        self.a.write_text("def get_move(fen, time_left_ms):\n raise RuntimeError('boom')\n")
        r = self.game()
        self.assertEqual(r["termination"], "crash")
        self.assertIn("boom", r["moves"][0]["detail"])

    def test_native_exit_is_loss(self):
        self.a.write_text("import os\ndef get_move(fen, time_left_ms):\n os._exit(9)\n")
        self.assertEqual(self.game()["termination"], "crash")

    def test_illegal_move(self):
        self.a.write_text("def get_move(fen, time_left_ms): return 'e2e5'\n")
        r = self.game()
        self.assertEqual(r["termination"], "illegal")
        self.assertEqual(r["final_fen"], chess.STARTING_FEN)

    def test_non_string_move(self):
        self.a.write_text("def get_move(fen, time_left_ms): return None\n")
        self.assertEqual(self.game()["termination"], "malformed")

    def test_stdout_is_logged_and_pgn_has_clocks(self):
        self.a.write_text("print('import noise')\n" + LEGAL.replace(" return next", " print('move noise')\n return next"))
        r = self.game()
        self.assertEqual(r["termination"], "adjudication")
        self.assertEqual(len(r["moves"]), 2)
        text = (self.root / "game/white.stderr.log").read_text()
        self.assertIn("import noise", text)
        self.assertIn("move noise", text)
        with open(self.root / "game/game.pgn") as f:
            g = chess.pgn.read_game(f)
        self.assertEqual(len(list(g.mainline_moves())), 2)
        self.assertIsNotNone(g.next().clock())
        saved = json.loads((self.root / "game/result.json").read_text())
        self.assertEqual(saved, r)

    def test_late_checkmate_still_flags(self):
        self.a.write_text("import time\ndef get_move(fen, time_left_ms):\n time.sleep(.2)\n return 'a1a8'\n")
        fen = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"
        r = play_game(self.a, self.b, fen, self.root / "game", time_ms=50, inc_ms=500, init_seconds=3)
        self.assertEqual((r["result"], r["termination"]), ("0-1", "flag"))
        self.assertEqual(r["final_fen"], fen)

    def test_actual_threefold_not_prospective_claim(self):
        b = chess.Board()
        for move in ("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"):
            b.push_uci(move)
        self.assertTrue(b.can_claim_threefold_repetition())
        self.assertIsNone(outcome(b))
        b.push_uci("f6g8")
        self.assertEqual(outcome(b), "1/2-1/2")

    def test_default_rules(self):
        args = parser().parse_args(["a", "b", "--output-dir", "test"])
        self.assertEqual((args.time_ms, args.inc_ms, args.max_plies, args.init_seconds), (120000, 500, 300, 90))

    def test_state_persists_but_next_process_is_fresh(self):
        self.a.write_text("n=0\ndef get_move(fen, time_left_ms):\n global n\n n+=1\n return str(n)\n")
        for trial in range(2):
            e = Engine(self.a, self.root / f"{trial}.log", 3)
            try:
                self.assertEqual(e.move(chess.STARTING_FEN, 1000)[0], "1")
                self.assertEqual(e.move(chess.STARTING_FEN, 1000)[0], "2")
            finally:
                e.close()

    def test_background_thread_suspended(self):
        self.a.write_text("import threading,time\nn=0\ndef tick():\n global n\n while True:\n  n+=1\n  time.sleep(.005)\nthreading.Thread(target=tick,daemon=True).start()\ndef get_move(fen,time_left_ms): return str(n)\n")
        e = Engine(self.a, self.root / "ticks.log", 3)
        try:
            n1 = int(e.move(chess.STARTING_FEN, 1000)[0])
            time.sleep(.15)
            n2 = int(e.move(chess.STARTING_FEN, 1000)[0])
            self.assertLessEqual(n2-n1, 3)
        finally:
            e.close()

    def test_300_ply_adjudication_path(self):
        class FastEngine:
            init_ms = 0
            infra_warnings = []
            cleanup_problem = None
            def __init__(self, *args): pass
            def move(self, fen, clock):
                return next(iter(chess.Board(fen).legal_moves)).uci(), .1
            def close(self): pass
        # Disable early draw adjudication only to exercise the exact ply cap.
        with patch("tools.match_verified.Engine", FastEngine), patch("tools.match_verified.outcome", return_value=None):
            r = play_game(self.a, self.b, "7k/8/8/8/8/8/8/K7 w - - 0 1", self.root / "game")
        self.assertEqual(len(r["moves"]), 300)
        self.assertEqual(r["termination"], "adjudication")

    def test_resume_reuses_results_and_rejects_changed_source(self):
        args = parser().parse_args([str(self.a), str(self.b), "--output-dir", str(self.root / "run"),
                                    "--opening-count", "1", "--max-plies", "2", "--data-dir", ""])
        with contextlib.redirect_stdout(io.StringIO()):
            run_match(args)
            args.resume = True
            with patch("tools.match_verified.Engine", side_effect=AssertionError("must not replay completed games")):
                run_match(args)
            self.a.write_text(LEGAL + "# changed source\n")
            with self.assertRaisesRegex(ValueError, "manifest differs"):
                run_match(args)


class HarnessInfraFailureTests(unittest.TestCase):
    """HARNESS-002 desired-behavior regression tests for the two REV-002
    findings recorded in tests/test_match_verified_review.py (reviewer-owned,
    not modified here). Those adversarial tests demonstrated the BUGGY
    behavior and are now expected to fail against this fixed harness -- that
    is the correct outcome of a fix, not a regression; see
    coordination/HANDOFFS.md HARNESS-002 for the explicit note."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.a = self.root / "a.py"
        self.b = self.root / "b.py"
        self.a.write_text(LEGAL)
        self.b.write_text(LEGAL)

    def tearDown(self):
        self.temp.cleanup()

    def _play_with_flaky_pause(self, fail_on_call):
        orig_pause = Engine.pause
        calls = {"n": 0}

        def flaky_pause(self):
            calls["n"] += 1
            if calls["n"] == fail_on_call:
                raise EngineFailure("infra", "could not confirm worker suspension within 1s")
            return orig_pause(self)

        with patch.object(Engine, "pause", flaky_pause):
            return play_game(self.a, self.b, chess.STARTING_FEN, self.root / "game",
                              time_ms=5000, inc_ms=500, max_plies=2, init_seconds=3)

    def test_post_move_infra_pause_timeout_does_not_discard_the_move(self):
        # Calls 1-2 are the two engines' initial post-ready pause(); call 3
        # is White's post-move re-suspension -- the one under test.
        record = self._play_with_flaky_pause(fail_on_call=3)
        self.assertNotEqual(record.get("termination"), "crash")
        event = record["moves"][0]
        self.assertIn("move", event, "the agent's legal, on-time response must not be discarded")
        self.assertEqual(event.get("infra_warning"),
                          "could not confirm worker suspension within 1s")

    def test_init_time_infra_pause_timeout_is_not_an_init_loss(self):
        # Call 2 is the second engine's initial post-ready pause() -- the
        # agent already answered {"ready": True} successfully.
        record = self._play_with_flaky_pause(fail_on_call=2)
        self.assertNotIn(record.get("termination"), ("init", "void", "crash"))
        self.assertEqual(record["init"]["black"]["status"], "ready")
        self.assertEqual(record["init"]["black"]["infra_warnings"],
                          ["could not confirm worker suspension within 1s"])
        self.assertEqual(len(record["moves"]), 2, "the game must proceed normally")

    def test_one_engine_wait_timeout_does_not_leak_the_other_or_abort_the_game(self):
        orig_close = Engine.close
        orig_init = Engine.__init__
        closed = []
        inits = {"n": 0}

        def tracking_close(self):
            closed.append(self)
            return orig_close(self)

        def wait_raises_timeout(self, timeout=None):
            raise subprocess.TimeoutExpired(cmd="worker", timeout=timeout)

        def patched_init(self, *a, **kw):
            orig_init(self, *a, **kw)
            inits["n"] += 1
            if inits["n"] == 1:
                self.proc.wait = wait_raises_timeout.__get__(self.proc)

        try:
            with patch.object(Engine, "close", tracking_close), \
                 patch.object(Engine, "__init__", patched_init):
                record = play_game(self.a, self.b, chess.STARTING_FEN, self.root / "game",
                                    time_ms=5000, inc_ms=500, max_plies=2, init_seconds=3)
            self.assertEqual(len(closed), 2, "both engines' close() must be attempted")
            self.assertTrue((self.root / "game" / "result.json").exists())
            self.assertEqual(record, json.loads((self.root / "game" / "result.json").read_text()),
                              "play_game must still return its computed record, not raise")
            warnings = json.loads((self.root / "game" / "cleanup_warnings.json").read_text())
            self.assertTrue(any("did not exit within 5s" in w for w in warnings), warnings)
        finally:
            # The first engine's real proc.wait() was patched to always
            # raise, so subprocess's own bookkeeping (self.returncode) was
            # never updated even though the process was already SIGKILLed.
            # Popen.poll() reaps via os.waitpid AND sets self.returncode,
            # which is what Popen.__del__ actually checks -- a raw
            # os.waitpid() here would reap the zombie but leave returncode
            # None, so __del__ would still print a ResourceWarning
            # ("subprocess N is still running") later, attributed to an
            # unrelated test.
            for engine in closed:
                for _ in range(50):
                    if engine.proc.poll() is not None:
                        break
                    time.sleep(.01)


if __name__ == "__main__":
    unittest.main()
