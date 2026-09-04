"""Speed comparison: fastcore (numba bitboards) vs python-chess.

Everything here is a like-for-like measurement of the *same workload* on both
backends. Read the caveat printed at the end before turning any of these
numbers into an Elo estimate -- perft measures move generation and
make/unmake only, which is not the whole of a search node.

Single-threaded throughout, to match the contest's 1-CPU-core sandbox.

Run:  python -m fastcore.bench
      python -m fastcore.bench --quick
"""

import argparse
import gc
import os
import sys
import time

import chess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastcore.bitboard import perft, gen_legal, make_move, unmake_move, new_buffers  # noqa: E402
from fastcore.fenio import from_fen  # noqa: E402

POSITIONS = [
    ("startpos", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
    ("kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
    ("midgame",  "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10"),
    ("endgame",  "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"),
    ("tactical", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8"),
]


def ref_perft(board, depth):
    if depth == 0:
        return 1
    if depth == 1:
        return board.legal_moves.count()
    total = 0
    for mv in board.legal_moves:
        board.push(mv)
        total += ref_perft(board, depth - 1)
        board.pop()
    return total


def ref_perft_full(board, depth):
    """As ref_perft but without the depth-1 count() shortcut, so it does the
    same push/pop work per leaf that fastcore's perft does. Fairer comparison."""
    if depth == 0:
        return 1
    total = 0
    for mv in board.legal_moves:
        board.push(mv)
        total += ref_perft_full(board, depth - 1)
        board.pop()
    return total


def timed(fn):
    gc.disable()
    t0 = time.perf_counter()
    r = fn()
    dt = time.perf_counter() - t0
    gc.enable()
    return r, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    fc_depth = 4 if args.quick else 5
    ref_depth = 3 if args.quick else 4

    moves, undo = new_buffers()

    print("=" * 78)
    print("JIT COMPILATION COST (paid once, at import time in the real agent)")
    print("=" * 78)
    # measure a cold-ish call; the module import above already triggered
    # eager compilation because every njit has an explicit signature.
    t0 = time.perf_counter()
    st = from_fen(POSITIONS[0][1])
    perft(st, moves, undo, 1, 0)
    print("  warm call after import: %.4fs" % (time.perf_counter() - t0))
    print("  NOTE: all njit functions carry explicit signatures, so compilation")
    print("        happens eagerly at `import fastcore.bitboard`. Measure that")
    print("        separately with:  python -X importtime -c 'import fastcore.bitboard'")
    print("        It must fit inside the contest's 60s init budget.")

    print()
    print("=" * 78)
    print("PERFT THROUGHPUT -- same position, same depth, both backends")
    print("=" * 78)
    print("%-10s %6s | %12s %9s %11s | %12s %9s %11s | %8s"
          % ("position", "depth", "fc nodes", "fc time", "fc nps",
             "pc nodes", "pc time", "pc nps", "speedup"))
    print("-" * 78)

    ratios = []
    tot_fc_nodes = tot_fc_time = 0.0
    tot_pc_nodes = tot_pc_time = 0.0

    for name, fen in POSITIONS:
        # fastcore
        st = from_fen(fen)
        n_fc, t_fc = timed(lambda: int(perft(st, moves, undo, fc_depth, 0)))
        # python-chess at a shallower depth (it is far too slow to match)
        board = chess.Board(fen)
        n_pc, t_pc = timed(lambda: ref_perft_full(board, ref_depth))

        nps_fc = n_fc / t_fc
        nps_pc = n_pc / t_pc
        ratio = nps_fc / nps_pc
        ratios.append(ratio)
        tot_fc_nodes += n_fc
        tot_fc_time += t_fc
        tot_pc_nodes += n_pc
        tot_pc_time += t_pc

        print("%-10s fc=%d pc=%d | %12d %8.3fs %11.0f | %12d %8.3fs %11.0f | %7.1fx"
              % (name, fc_depth, ref_depth, n_fc, t_fc, nps_fc,
                 n_pc, t_pc, nps_pc, ratio))

    agg_fc = tot_fc_nodes / tot_fc_time
    agg_pc = tot_pc_nodes / tot_pc_time
    print("-" * 78)
    print("aggregate: fastcore %.0f nodes/s   python-chess %.0f nodes/s   "
          "speedup %.1fx" % (agg_fc, agg_pc, agg_fc / agg_pc))
    print("per-position speedups: min %.1fx  max %.1fx  mean %.1fx"
          % (min(ratios), max(ratios), sum(ratios) / len(ratios)))

    print()
    print("=" * 78)
    print("MOVE GENERATION ONLY -- legal move list at a fixed position")
    print("=" * 78)
    reps = 20000 if args.quick else 100000
    for name, fen in POSITIONS[:3]:
        st = from_fen(fen)

        def fc_loop():
            c = 0
            for _ in range(reps):
                c += gen_legal(st, moves, undo, 0)
            return c

        board = chess.Board(fen)

        def pc_loop():
            c = 0
            for _ in range(reps):
                c += board.legal_moves.count()
            return c

        _, t_fc = timed(fc_loop)
        _, t_pc = timed(pc_loop)
        print("  %-10s fastcore %9.0f gen/s   python-chess %9.0f gen/s   %6.1fx"
              % (name, reps / t_fc, reps / t_pc, (reps / t_fc) / (reps / t_pc)))

    print()
    print("=" * 78)
    print("HOW TO READ THIS")
    print("=" * 78)
    print("""\
These numbers measure MOVE GENERATION + MAKE/UNMAKE, which is what perft
exercises. They are NOT an end-to-end search speedup.

A real search node also does: evaluation, transposition-table probe/store,
move ordering, and pruning bookkeeping. In the current agent.py those run in
pure Python. Porting move generation alone leaves all of that untouched, so
the end-to-end nodes/sec gain will be substantially SMALLER than the multiplier
above -- by Amdahl's law, bounded by whatever fraction of node cost is
currently move generation.

To get most of this multiplier into actual playing strength, evaluation and the
search loop itself have to move inside the jitted region too, so that a whole
subtree can be searched without returning to the interpreter. Treat the numbers
above as the ceiling that makes that work worth doing, not as a delivered Elo
gain.""")


if __name__ == "__main__":
    sys.exit(main())
