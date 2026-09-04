"""Correctness gate for the fastcore JIT search (tier 2).

Mirrors tests/test_agent.py for the candidate engine, and adds checks specific
to the JIT port:

  * gen_pseudo_tactical() must be EXACTLY the capture/promotion subset of the
    already-validated gen_pseudo() -- a new generator is a new chance to
    produce illegal moves, so it is pinned to the validated one rather than
    trusted on its own.
  * The search must leave the position array bit-for-bit unchanged (make/unmake
    balance across the whole search, including null moves).
  * Fuzz: hundreds of varied positions must each yield a legal move under a
    short clock.

Run:  python -m fastcore.test_engine
      python -m fastcore.test_engine --quick
"""

import argparse
import os
import random
import sys
import time

import numpy as np
import chess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastcore import agent_fastcore as A            # noqa: E402
from fastcore.bitboard import gen_legal, gen_pseudo, new_buffers, make_move, unmake_move, in_check  # noqa: E402
from fastcore.engine import gen_pseudo_tactical, evaluate, insufficient_material  # noqa: E402
from fastcore.fenio import from_fen, move_to_uci    # noqa: E402
from fastcore.tables import SIDE, MB_BASE, EMPTY, F_EP  # noqa: E402

FAILS = []


def check(cond, msg):
    if cond:
        print("  OK   %s" % msg)
    else:
        print("  FAIL %s" % msg)
        FAILS.append(msg)


# --------------------------------------------------------------------------

def test_tactical_generator_matches_full(n_positions=800):
    """gen_pseudo_tactical must equal the capture/promo subset of gen_pseudo."""
    print("\n[1] tactical generator pinned to the validated full generator")
    moves_a, undo = new_buffers()
    moves_b = np.zeros_like(moves_a)
    rng = random.Random(7)
    fens = _sample_positions(n_positions, rng)

    mismatches = 0
    for fen in fens:
        st = from_fen(fen)
        n_full = gen_pseudo(st, moves_a, 0)
        expected = set()
        for i in range(n_full):
            m = int(moves_a[0, i])
            to = (m >> 6) & 63
            promo = (m >> 12) & 7
            flag = (m >> 15) & 7
            is_cap = (flag == F_EP) or (int(st[MB_BASE + to]) != EMPTY)
            if is_cap or promo != 0:
                expected.add(m)
        n_tac = gen_pseudo_tactical(st, moves_b, 0)
        got = {int(moves_b[0, i]) for i in range(n_tac)}
        if got != expected:
            mismatches += 1
            if mismatches <= 3:
                print("    FEN %s" % fen)
                print("      only tactical: %s" % sorted(got - expected))
                print("      only full:     %s" % sorted(expected - got))
    check(mismatches == 0,
          "tactical == capture/promo subset over %d positions (%d mismatches)"
          % (len(fens), mismatches))


def _sample_positions(target, rng):
    seeds = [chess.Board()]
    for line in (["e2e4", "e7e5", "g1f3"], ["d2d4", "d7d5", "c2c4"],
                 ["e2e4", "c7c5", "g1f3", "d7d6"]):
        b = chess.Board()
        for u in line:
            b.push_uci(u)
        seeds.append(b)
    for f in ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
              "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
              "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
              "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2"):
        seeds.append(chess.Board(f))
    out = []
    seen = set()
    while len(out) < target:
        b = seeds[len(out) % len(seeds)].copy()
        for _ in range(rng.randint(1, 40)):
            if b.is_game_over():
                break
            mv = rng.choice(list(b.legal_moves))
            b.push(mv)
            f = b.fen()
            if f not in seen:
                seen.add(f)
                out.append(f)
            if len(out) >= target:
                break
    return out


def test_search_leaves_state_untouched():
    print("\n[2] search leaves the position array bit-for-bit unchanged")
    bad = 0
    for fen in ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
                "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2"):
        st = from_fen(fen)
        before = st.copy()
        A._reset_game_state()
        A._game_hashes.append(int(st[20]))
        hist_len = len(A._game_hashes)
        for i, h in enumerate(A._game_hashes):
            A._HIST[i] = np.uint64(h)
        from fastcore.engine import iterative_deepening
        # Third argument is now a NODE budget, not a wall-clock deadline.
        iterative_deepening(st, 6, 2_000_000,
                            A._MOVES, A._MSCORES, A._UNDO,
                            A._TT_KEY, A._TT_DEPTH, A._TT_FLAG, A._TT_VAL, A._TT_MOVE,
                            A._KILLERS, A._HISTORY, A._HIST, hist_len,
                            A._CTL, A._TCTL, A._OUT)
        if not np.array_equal(before, st):
            bad += 1
            diff = [j for j in range(len(st)) if before[j] != st[j]]
            print("    state drift on %s at indices %s" % (fen, diff))
    check(bad == 0, "make/unmake balance across full searches (incl. null moves)")


def test_edge_positions():
    print("\n[3] edge positions return a legal move")
    cases = [
        ("start position", chess.STARTING_FEN, 120_000),
        ("only move", "7k/8/8/8/8/8/6PP/6K1 w - - 0 1", 5_000),
        ("en passant available", "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", 5_000),
        ("promotion available", "8/P6k/8/8/8/8/7K/8 w - - 0 1", 5_000),
        ("insufficient material", "8/8/8/4k3/8/8/8/4K3 w - - 0 1", 5_000),
        ("low clock", chess.STARTING_FEN, 800),
        ("very low clock", chess.STARTING_FEN, 120),
        ("absurdly low clock", chess.STARTING_FEN, 5),
        ("in check, not mate", "rnbqkbnr/pppp1Bpp/8/4p3/4P3/8/PPPP1PPP/RNBQK1NR b KQkq - 0 2", 5_000),
        ("mate in 1 for us", "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", 5_000),
        ("castling both sides", "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1", 5_000),
        ("ep declared uncapturable", "4k3/8/8/8/8/8/8/4K3 w - e6 0 1", 2_000),
        ("single reply to check", "7k/8/8/8/8/8/5Q2/6K1 b - - 0 1", 2_000),
        ("black to move endgame", "8/8/4k3/8/8/4K3/4P3/8 b - - 0 1", 3_000),
    ]
    for label, fen, tl in cases:
        A._reset_game_state()
        board = chess.Board(fen)
        legal = {m.uci() for m in board.legal_moves}
        mv = A.get_move(fen, tl)
        if not legal:
            check(mv == "0000", "%s -> no legal moves, returned %s" % (label, mv))
        else:
            check(mv in legal, "%s -> %s" % (label, mv))


def test_mate_and_stalemate_detection():
    print("\n[4] mate / stalemate handling")
    A._reset_game_state()
    # mate in 1 available
    for fen, expect_mate in (
            ("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", True),
            ("6k1/5ppp/8/8/8/8/5PPP/1R4K1 w - - 0 1", True),
            ("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4", True)):
        A._reset_game_state()
        mv = A.get_move(fen, 3000)
        b = chess.Board(fen)
        m = chess.Move.from_uci(mv)
        ok = m in b.legal_moves
        b.push(m)
        check(ok and (b.is_checkmate() == expect_mate),
              "finds mate in 1 from %s -> %s (mate=%s)" % (fen[:28], mv, b.is_checkmate()))

    # already-terminal positions must not crash and must report no move
    for fen in ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",       # checkmate
                "7k/5Q2/8/8/8/8/8/6K1 b - - 0 1"):       # stalemate-ish
        b = chess.Board(fen)
        A._reset_game_state()
        mv = A.get_move(fen, 2000)
        if b.legal_moves.count() == 0:
            check(mv == "0000", "terminal position -> 0000 (%s)" % fen[:24])
        else:
            check(chess.Move.from_uci(mv) in b.legal_moves,
                  "non-terminal -> legal (%s)" % fen[:24])


def test_never_exceeds_clock():
    print("\n[5] never uses more wall time than the clock has")
    for tl in (50, 200, 500, 1500, 5000, 30_000):
        A._reset_game_state()
        t0 = time.monotonic()
        A.get_move(chess.STARTING_FEN, tl)
        used = (time.monotonic() - t0) * 1000
        check(used < tl, "clock=%dms used=%.0fms" % (tl, used))


def test_fuzz_legality(n=400, quick=False):
    print("\n[6] fuzz: every position yields a legal move")
    if quick:
        n = 120
    rng = random.Random(1234)
    fens = _sample_positions(n, rng)
    bad = 0
    A._reset_game_state()
    for i, fen in enumerate(fens):
        board = chess.Board(fen)
        legal = {m.uci() for m in board.legal_moves}
        if not legal:
            continue
        mv = A.get_move(fen, 300)
        if mv not in legal:
            bad += 1
            if bad <= 5:
                print("    ILLEGAL %s from %s" % (mv, fen))
        if i % 100 == 0:
            A._reset_game_state()
    check(bad == 0, "%d fuzz positions, %d illegal moves" % (len(fens), bad))


def test_self_play_full_game(time_left_ms=4000, max_plies=300):
    print("\n[7] full self-play game to conclusion")
    A._reset_game_state()
    board = chess.Board()
    wc = bc = time_left_ms
    ply = 0
    illegal = 0
    while not board.is_game_over(claim_draw=True) and ply < max_plies:
        clock = wc if board.turn == chess.WHITE else bc
        t0 = time.monotonic()
        mv_uci = A.get_move(board.fen(), int(clock))
        used = (time.monotonic() - t0) * 1000
        try:
            mv = chess.Move.from_uci(mv_uci)
        except Exception:
            illegal += 1
            break
        if mv not in board.legal_moves:
            illegal += 1
            print("    illegal %s at ply %d fen=%s" % (mv_uci, ply, board.fen()))
            break
        board.push(mv)
        if board.turn == chess.WHITE:
            bc = bc - used + 500
        else:
            wc = wc - used + 500
        if wc <= 0 or bc <= 0:
            print("    a side flagged at ply %d" % ply)
            illegal += 1
            break
        ply += 1
    check(illegal == 0, "self-play %d plies, result=%s, no illegal moves or flags"
          % (ply, board.result(claim_draw=True)))
    print("    final position:\n%s" % board)


def test_repetition_threshold():
    print("\n[8] repetition scores as a draw only at the true third occurrence")
    from fastcore.engine import negamax, INF
    # White up a queen and not in check, so insufficient-material and check
    # early-outs cannot explain a 0 score -- only the repetition logic can.
    #
    # The halfmove clock must be non-zero. count_reps() bounds its backward scan
    # by the halfmove clock, because positions before the last irreversible move
    # cannot possibly repeat. With "... - 0 1" the scan correctly sees only the
    # current position and no repetition is reachable -- an earlier version of
    # this test used that FEN and failed, which was the fixture being wrong
    # rather than the engine. This is also a (deliberate) improvement over
    # agent.py, whose dict-based counting is not halfmove-bounded at all.
    fen = "7k/8/8/8/8/8/3Q4/6K1 w - - 12 30"
    st = from_fen(fen)
    key = int(st[20])

    def run(occurrences):
        A._reset_game_state()
        st2 = from_fen(fen)
        for i in range(occurrences):
            A._HIST[i] = np.uint64(key)
        A._CTL[1] = 0            # C_STOP
        A._CTL[0] = 0            # C_NODES
        A._CTL[2] = 10_000_000   # C_MAXNODES -- ample for a depth-3 probe.
        # Must be set: the budget check is now `nodes >= ctl[C_MAXNODES]`, so
        # leaving it at 0 would abort the search on its very first node.
        return int(negamax(st2, 3, np.int32(-INF), np.int32(INF), 0, True,
                           A._MOVES, A._MSCORES, A._UNDO,
                           A._TT_KEY, A._TT_DEPTH, A._TT_FLAG, A._TT_VAL, A._TT_MOVE,
                           A._KILLERS, A._HISTORY, A._HIST, occurrences,
                           A._CTL, A._TCTL))

    s2 = run(2)
    s3 = run(3)
    check(s2 > 500, "second occurrence is NOT a draw (score %d)" % s2)
    check(s3 == 0, "third occurrence IS a draw (score %d)" % s3)


def test_insufficient_material_matches_python_chess(n=600):
    print("\n[9] insufficient_material agrees with python-chess")
    rng = random.Random(99)
    fens = _sample_positions(n, rng)
    extra = ["8/8/8/4k3/8/8/8/4K3 w - - 0 1", "8/8/8/4k3/8/5B2/8/4K3 w - - 0 1",
             "8/8/8/4k3/8/5N2/8/4K3 w - - 0 1", "8/8/5b2/4k3/8/5B2/8/4K3 w - - 0 1",
             "8/8/4b3/4k3/8/5B2/8/4K3 w - - 0 1", "8/8/8/4k3/8/5R2/8/4K3 w - - 0 1"]
    bad = []
    for fen in fens + extra:
        st = from_fen(fen)
        ours = bool(insufficient_material(st))
        theirs = chess.Board(fen).is_insufficient_material()
        if ours != theirs:
            bad.append((fen, ours, theirs))
    if bad[:3]:
        for f, o, t in bad[:3]:
            print("    %s ours=%s theirs=%s" % (f, o, t))
    check(len(bad) == 0, "%d positions, %d disagreements" % (len(fens) + len(extra), len(bad)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    test_tactical_generator_matches_full(300 if args.quick else 800)
    test_search_leaves_state_untouched()
    test_edge_positions()
    test_mate_and_stalemate_detection()
    test_never_exceeds_clock()
    test_insufficient_material_matches_python_chess(200 if args.quick else 600)
    test_fuzz_legality(quick=args.quick)
    test_self_play_full_game()
    test_repetition_threshold()

    print("\n" + "=" * 66)
    print("total %.1fs" % (time.time() - t0))
    if FAILS:
        print("FAILED (%d):" % len(FAILS))
        for f in FAILS:
            print("   %s" % f)
        return 1
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
