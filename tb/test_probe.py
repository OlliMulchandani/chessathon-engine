"""
Verification for tb/probe.py.

Run:  .venv/bin/python3 tb/test_probe.py
Exit code 0 = all checks passed.

Three groups:
  1. THEORY   -- probe results must agree with textbook endgame theory.
  2. PLAYOUT  -- drive both sides with best_tb_move and confirm the games
                 actually end in checkmate inside the 50-move rule. This is the
                 real test of the move-selection ranking; a WDL/DTZ sign error
                 shows up here as a shuffle that never mates.
  3. DEFENSIVE-- best_tb_move must return None, never raise, for anything
                 outside coverage.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess

from tb.probe import best_tb_move, max_pieces, probe_wdl, tablebase_available

_failures = []
_checks = 0


def check(ok, label, detail=""):
    global _checks
    _checks += 1
    if ok:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}  {detail}")
        _failures.append(label)


# --------------------------------------------------------------------------
# 1. Theory spot-checks
# --------------------------------------------------------------------------

# (fen, expected_wdl_for_side_to_move, description)
THEORY = [
    # --- KPvK: the textbook king-in-front / pawn-in-front contrast ---
    ("3k4/8/3K4/3P4/8/8/8/8 w - - 0 1", 2,
     "KPvK white king on the 6th in front of its pawn = win"),
    # The classic Kd6/Pd7 vs Kd8 pair: whose move it is decides the game.
    ("3k4/3P4/3K4/8/8/8/8/8 w - - 0 1", 2,
     "KPvK pawn on the 7th, white to move = win (1.Kc6! sidesteps the stalemate)"),
    ("3k4/3P4/3K4/8/8/8/8/8 b - - 0 1", 0,
     "KPvK pawn on the 7th, black to move = stalemate, the classic drawing trap"),
    # Defender holds the direct opposition in front of the pawn: drawn either way.
    ("8/8/8/3k4/3P4/3K4/8/8 w - - 0 1", 0,
     "KPvK defender has the opposition in front of the pawn, attacker to move = draw"),
    ("8/8/8/3k4/3P4/3K4/8/8 b - - 0 1", 0,
     "KPvK defender has the opposition in front of the pawn, defender to move = draw"),
    ("8/8/8/8/8/1K6/1P6/7k w - - 0 1", 2,
     "KPvK king escorting, defender remote = win"),
    ("7k/8/8/8/8/8/6KP/8 w - - 0 1", 0,
     "KPvK rook pawn, defender already in the promotion corner = draw"),
    ("8/8/8/8/8/k7/P7/K7 w - - 0 1", 0,
     "KPvK a-pawn, defender in front of it = draw"),

    # --- KRvK: always a win for the rook side ---
    ("8/8/8/4k3/8/8/8/4K2R w - - 0 1", 2, "KRvK from the rook side = win"),
    ("8/8/8/4k3/8/8/8/4K2R b - - 0 1", -2, "KRvK from the bare-king side = loss"),
    ("7k/8/8/8/8/8/R7/6K1 w - - 0 1", 2, "KRvK, king in the corner = win"),

    # --- material that cannot force mate ---
    ("8/8/8/4k3/8/8/8/4K1N1 w - - 0 1", 0, "KNvK = draw"),
    ("8/8/8/4k3/8/8/8/4K1B1 w - - 0 1", 0, "KBvK = draw"),
    ("8/8/8/4k3/8/8/8/1N2K1N1 w - - 0 1", 0, "KNNvK = no forced mate, draw"),

    # --- material that can ---
    ("8/8/8/4k3/8/8/8/4K2Q w - - 0 1", 2, "KQvK = win"),
    ("8/8/8/4k3/8/8/8/2B1K1N1 w - - 0 1", 2, "KBNvK = win (bishop + knight mate)"),
]


def test_theory():
    print("\n[1] THEORY SPOT-CHECKS")
    for fen, expected, desc in THEORY:
        board = chess.Board(fen)
        wdl = probe_wdl(board)
        check(wdl == expected, desc, f"got wdl={wdl}, expected {expected} ({fen})")

    # KQvKR: normally winning but with known tricky/drawing setups. The brief
    # says not to hardcode an expectation here -- just confirm the probe runs
    # and returns something in range, and report the values.
    print("\n  KQvKR (reported, not asserted -- known tricky class):")
    for fen in [
        "8/8/8/4k3/8/8/8/r3K2Q w - - 0 1",
        "8/8/8/8/8/1k6/1r6/1K5Q w - - 0 1",
        "8/8/8/3k4/8/8/3r4/3K3Q b - - 0 1",
    ]:
        wdl = probe_wdl(chess.Board(fen))
        check(wdl in (-2, -1, 0, 1, 2), f"KQvKR probe returns a valid wdl  [{fen}]",
              f"got {wdl}")
        print(f"          wdl={wdl:+d}  {fen}")


# --------------------------------------------------------------------------
# 2. Play the tablebase against itself, all the way to mate
# --------------------------------------------------------------------------

PLAYOUTS = [
    ("8/8/8/4k3/8/8/8/4K2R w - - 0 1", chess.WHITE, "KRvK -> mate"),
    ("8/8/8/4k3/8/8/8/4K2Q w - - 0 1", chess.WHITE, "KQvK -> mate"),
    ("8/8/8/4k3/8/8/8/2B1K1N1 w - - 0 1", chess.WHITE, "KBNvK -> mate (the hard one)"),
    ("3k4/8/3K4/3P4/8/8/8/8 w - - 0 1", chess.WHITE, "KPvK -> promote, then mate"),
    ("8/8/8/8/8/1K6/1P6/7k w - - 0 1", chess.WHITE, "KPvK escort -> mate"),
    ("6k1/8/8/8/8/8/1r6/K6Q w - - 0 1", chess.WHITE, "KQvKR -> mate (queen converts)"),
]


def test_playouts():
    print("\n[2] SELF-PLAY TO MATE (validates move ranking)")
    for fen, winner, desc in PLAYOUTS:
        board = chess.Board(fen)
        start_wdl = probe_wdl(board)
        expect_win = (start_wdl == 2) == (board.turn == winner)

        plies = 0
        aborted = None
        max_clock = 0
        while not board.is_game_over(claim_draw=False) and plies < 400:
            mv = best_tb_move(board)
            if mv is None:
                aborted = f"best_tb_move returned None at ply {plies}: {board.fen()}"
                break
            if mv not in board.legal_moves:
                aborted = f"illegal move {mv} at ply {plies}: {board.fen()}"
                break
            board.push(mv)
            max_clock = max(max_clock, board.halfmove_clock)
            plies += 1

        if aborted:
            check(False, desc, aborted)
            continue

        if start_wdl == 2 or start_wdl == -2:
            # One side is winning: the game must actually finish in checkmate.
            ok = board.is_checkmate() and board.turn != winner
            check(ok, f"{desc}  ({plies} plies, max 50-move clock {max_clock})",
                  f"ended {board.result()} / {board.fen()}")
            check(max_clock < 100,
                  f"{desc}: never trips the 50-move rule",
                  f"clock reached {max_clock}")
        else:
            # Drawn start: the defender must hold it.
            check(not board.is_checkmate() or board.turn == winner,
                  f"{desc}  ({plies} plies)", f"ended {board.result()}")
        _ = expect_win


# --------------------------------------------------------------------------
# 3. Defensive behaviour -- must return None, must never raise
# --------------------------------------------------------------------------

DEFENSIVE = [
    (chess.STARTING_FEN, "opening position (32 pieces + castling rights)"),
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "6 pieces, all castling rights"),
    ("4k2r/8/8/8/8/8/8/4K3 b k - 0 1", "only 3 pieces BUT black may still castle"),
    ("4k3/8/8/8/8/8/8/R3K3 w Q - 0 1", "only 3 pieces BUT white may still castle"),
    ("8/8/8/4k3/8/4p3/4PP2/R3K3 w - - 0 1", "6 pieces (KRPPvKP), no castling: above coverage"),
    ("8/8/8/4k3/8/8/4P3/R2K2r1 w - - 0 1", "KRPvKR: 5 pieces but this class is not shipped"),
    ("8/8/8/2b1k3/8/8/4P3/R2K4 w - - 0 1", "KRPvKB: 5 pieces, class not shipped"),
]


def test_defensive():
    print("\n[3] DEFENSIVE -- must return None, never raise")
    for fen, desc in DEFENSIVE:
        board = chess.Board(fen)
        before = board.fen()
        try:
            mv = best_tb_move(board)
            raised = None
        except Exception as exc:  # noqa: BLE001 - that is exactly what we are testing
            mv, raised = "RAISED", exc
        check(raised is None, f"no exception: {desc}", repr(raised))
        check(mv is None, f"returns None: {desc}", f"got {mv!r}")
        check(board.fen() == before, f"board unmodified: {desc}")

    # A garbage / unreachable-but-legal position must also be safe.
    for fen in ["8/8/8/8/8/8/8/K6k w - - 0 1", "8/8/8/8/8/8/8/K6k b - - 0 1"]:
        board = chess.Board(fen)
        try:
            best_tb_move(board)
            check(True, f"no exception on bare KvK  [{fen}]")
        except Exception as exc:  # noqa: BLE001
            check(False, f"no exception on bare KvK  [{fen}]", repr(exc))

    # Board must survive a successful probe untouched too.
    board = chess.Board("8/8/8/4k3/8/8/8/4K2R w - - 0 1")
    before = board.fen()
    mv = best_tb_move(board)
    check(mv is not None, "covered position returns a move")
    check(board.fen() == before, "board unmodified after a successful probe")

    # Missing directory must degrade to None rather than exploding. Exercised
    # in a subprocess so it cannot poison this process's cached handle.
    import subprocess
    code = (
        "import os,sys;"
        "os.environ['AICHESSATHON_SYZYGY_PATH']='/nonexistent/syzygy';"
        f"sys.path.insert(0,{os.path.dirname(os.path.dirname(os.path.abspath(__file__)))!r});"
        "import chess;from tb.probe import best_tb_move;"
        "print(best_tb_move(chess.Board('8/8/8/4k3/8/8/8/4K2R w - - 0 1')))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    check(out.returncode == 0 and out.stdout.strip() == "None",
          "missing tablebase directory degrades to None",
          f"rc={out.returncode} out={out.stdout.strip()!r} err={out.stderr.strip()[:200]!r}")


# --------------------------------------------------------------------------
# 4. Regressions for bugs found during development
# --------------------------------------------------------------------------

def test_regressions():
    print("\n[4] REGRESSIONS")

    # Bug 1: coverage was derived from filenames, so a position whose material
    # key came back in the mirrored orientation (White is the WEAKER side --
    # "KvKP" on disk as "KPvK.rtbw") was reported as uncovered, silently
    # switching the tablebase off for roughly half of all positions.
    mirrored = [
        ("8/k7/8/8/8/8/1K4p1/8 w - - 0 2", "KvKP: White is the weaker side"),
        ("8/4K3/8/8/8/8/1B6/3k1q2 w - - 0 3", "KBvKQ: White is the weaker side"),
        ("7r/8/8/4k3/8/8/8/4K3 b - - 0 1", "KvKR: White is the weaker side"),
    ]
    for fen, desc in mirrored:
        board = chess.Board(fen)
        check(probe_wdl(board) is not None, f"mirrored key is probed: {desc}")
        check(best_tb_move(board) is not None, f"mirrored key yields a move: {desc}")

    # Both orientations of the same material must agree (one is the other with
    # colours flipped, so the side to move should see the same result).
    a = probe_wdl(chess.Board("8/8/8/4k3/8/8/8/4K2R w - - 0 1"))   # KRvK
    b = probe_wdl(chess.Board("4k2r/8/8/8/8/8/8/4K3 b - - 0 1"))   # KvKR mirrored
    check(a == b == 2, "both colour orientations of KRvK agree", f"{a} vs {b}")

    # Bug 2: a promotion in a 5-piece position lands in a material class we did
    # not ship (c8=Q in KBPPvK gives KQBPvK), so those children are unprobeable.
    #
    # Answering anyway whenever the best VISIBLE move is a win looks safe -- a
    # win cannot be beaten -- but it loses games. In KBPPvK the win requires
    # promoting, so every genuinely winning move is invisible and the best
    # visible one is a king shuffle: WDL 2 is preserved forever and the game is
    # drawn by the 75-move rule. These positions must decline and let the search
    # promote the pawn.
    # These are the exact positions the randomized stress run shuffled to a
    # 75-move draw before the rule was tightened.
    unconvertible = [
        ("1K6/1P3P1k/7B/8/8/8/8/8 w - - 0 1", "KBPPvK: winning plan is a promotion we cannot see"),
        ("8/4P1P1/5Nk1/8/5K2/8/8/8 w - - 0 1", "KNPPvK: ditto"),
        ("8/4P3/8/K7/8/Q7/P6k/8 w - - 0 1", "KQPPvK: ditto"),
        ("7k/4P2P/8/8/8/1K6/8/7R w - - 0 1", "KRPPvK: ditto"),
        ("8/2P5/6P1/2K4k/6p1/8/8/8 w - - 0 1", "KPPvKP with a pawn on the 7th"),
    ]
    for fen, desc in unconvertible:
        board = chess.Board(fen)
        mv = best_tb_move(board)
        check(mv is None, f"declines rather than returning an unconvertible win: {desc}",
              f"got {mv}")

    # The same classes must still work before a pawn reaches the 7th, which is
    # the overwhelming majority of the time -- otherwise the tables are dead
    # weight.
    still_useful = [
        ("8/8/8/2K3Pk/8/1P6/3B4/8 b - - 0 1", "KBPPvK with no promotion available"),
        ("8/8/8/2K5/4P3/1P6/5k2/8 w - - 0 1", "KPPvK, pawns far from promoting"),
        ("8/8/8/2K1P3/8/1k6/5p2/8 w - - 0 1", "KPPvKP, no pawn on the 7th"),
    ]
    for fen, desc in still_useful:
        board = chess.Board(fen)
        mv = best_tb_move(board)
        check(mv is not None, f"still answers when nothing can promote: {desc}", "got None")

    board = chess.Board("8/8/8/8/8/4k3/4p3/4K3 b - - 0 1")
    check(best_tb_move(board) is not None, "KvKP (mirrored, 3 pieces) is fully covered")


def main():
    print(f"tablebase available : {tablebase_available()}")
    print(f"max pieces covered  : {max_pieces()}")
    if not tablebase_available():
        print("\nFATAL: tables did not load; nothing else can be verified.")
        return 1

    test_theory()
    test_playouts()
    test_defensive()
    test_regressions()

    print(f"\n{'=' * 60}")
    if _failures:
        print(f"FAILED {len(_failures)}/{_checks} checks:")
        for f in _failures:
            print(f"  - {f}")
        return 1
    print(f"ALL {_checks} CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
