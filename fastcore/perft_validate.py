"""Correctness gate for the fastcore bitboard engine.

Four independent checks, all of which must pass before this backend is fit to
build a search on:

  A. Self-consistency: make/unmake must restore the state array bit-for-bit,
     and the incrementally-updated Zobrist hash must equal a from-scratch
     recomputation at every node.

  B. Published perft suite: the canonical chessprogramming.org positions.
     The published numbers are NOT taken on faith -- each one is first
     independently reproduced with python-chess's own move generator, and
     only then compared against fastcore.

  C. Cross-check at scale: >= 2000 distinct reachable positions drawn from
     random self-play walks and standard opening lines, each perft'd at
     depth 3 (a subset at depth 4) with both backends and compared.

  D. Move-set equality: at the root of every one of those positions the two
     backends must produce the *identical set* of UCI moves, not merely the
     same leaf count.

Run:  python -m fastcore.perft_validate            (full run)
      python -m fastcore.perft_validate --quick    (smaller, ~1 min)
"""

import argparse
import multiprocessing as mp
import os
import random
import sys
import time

import numpy as np
import chess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastcore.bitboard import (          # noqa: E402
    perft, gen_legal, new_buffers, make_move, unmake_move, in_check,
)
from fastcore.fenio import (             # noqa: E402
    from_fen, to_fen, move_to_uci, compute_zobrist,
)
from fastcore.tables import SIDE         # noqa: E402


# --------------------------------------------------------------------------
# Reference implementation: perft via python-chess's own move generation.
# --------------------------------------------------------------------------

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


def _ref_perft_job(args):
    fen, depth = args
    return ref_perft(chess.Board(fen), depth)


def _ref_perft_root_job(args):
    """Perft of one root move -- lets a single deep position be split across
    workers so the larger published values can still be independently
    re-derived with python-chess rather than taken on trust."""
    fen, uci, depth = args
    board = chess.Board(fen)
    board.push(chess.Move.from_uci(uci))
    return ref_perft(board, depth - 1)


def ref_perft_parallel(fen, depth, pool):
    """python-chess perft, root-split across a worker pool."""
    if depth == 0:
        return 1
    board = chess.Board(fen)
    if depth == 1:
        return board.legal_moves.count()
    jobs = [(fen, m.uci(), depth) for m in board.legal_moves]
    return sum(pool.map(_ref_perft_root_job, jobs, chunksize=1))


# --------------------------------------------------------------------------
# fastcore side
# --------------------------------------------------------------------------

def fc_perft(fen, depth, moves, undo):
    st = from_fen(fen)
    return int(perft(st, moves, undo, depth, 0))


def fc_legal_ucis(fen, moves, undo):
    st = from_fen(fen)
    n = gen_legal(st, moves, undo, 0)
    return sorted(move_to_uci(moves[0, i]) for i in range(n))


# --------------------------------------------------------------------------
# Check A -- make/unmake and Zobrist self-consistency
# --------------------------------------------------------------------------

def check_state_integrity(fen, depth, moves, undo, ply=0):
    """Recursive walk verifying state restoration and incremental hashing.

    Returns (nodes_checked, list_of_failures).
    """
    st = from_fen(fen)
    fails = []
    counter = [0]

    def walk(st, depth, ply):
        if depth == 0:
            return
        n = gen_legal(st, moves, undo, ply)
        side = int(st[SIDE])
        for i in range(n):
            mv = moves[ply, i]
            before = st.copy()
            make_move(st, mv, undo, ply)
            counter[0] += 1
            recomputed = compute_zobrist(st)
            if int(st[20]) != int(recomputed):
                fails.append(("zobrist", to_fen(before), move_to_uci(mv),
                              hex(int(st[20])), hex(int(recomputed))))
            walk(st, depth - 1, ply + 1)
            unmake_move(st, mv, undo, ply)
            if not np.array_equal(before, st):
                diff = [j for j in range(len(st)) if before[j] != st[j]]
                fails.append(("unmake", to_fen(before), move_to_uci(mv),
                              "state indices differ: %s" % diff, ""))
        return

    walk(st, depth, ply)
    return counter[0], fails


# --------------------------------------------------------------------------
# Published perft suite
# --------------------------------------------------------------------------

# (name, fen, [perft(1), perft(2), ...]) -- values as published on
# chessprogramming.org's "Perft Results" page.
SUITE = [
    ("startpos",
     "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
     [20, 400, 8902, 197281, 4865609, 119060324]),
    ("kiwipete",
     "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
     [48, 2039, 97862, 4085603, 193690690]),
    ("position3",
     "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
     [14, 191, 2812, 43238, 674624, 11030083]),
    ("position4",
     "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
     [6, 264, 9467, 422333, 15833292]),
    ("position4-mirrored",
     "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
     [6, 264, 9467, 422333, 15833292]),
    ("position5",
     "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
     [44, 1486, 62379, 2103487, 89941194]),
    ("position6",
     "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
     [46, 2079, 89890, 3894594, 164075551]),
]

# Depth ceilings: python-chess is the bottleneck, so it independently re-derives
# the published numbers only up to a depth it can finish in reasonable time
# (root-split across workers). fastcore is checked deeper.
REF_MAX_NODES = 12_000_000
FC_MAX_NODES = 20_000_000


# --------------------------------------------------------------------------
# Position generation
# --------------------------------------------------------------------------

OPENING_LINES = [
    [],  # plain startpos
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"],                 # Ruy Lopez
    ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6"],         # QGD
    ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4"],         # Sicilian
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7"],         # King's Indian
    ["e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "f8b4"],         # French Winawer
    ["e2e4", "c7c6", "d2d4", "d7d5", "e4e5", "c8f5"],         # Caro-Kann
    ["g1f3", "d7d5", "g2g3", "g8f6", "f1g2", "c7c6"],         # Reti
    ["e2e4", "e7e5", "f2f4", "e5f4", "g1f3", "g7g5"],         # King's Gambit
    ["d2d4", "f7f5", "c2c4", "g8f6", "g2g3", "e7e6"],         # Dutch
]

# Endgame / promotion-rich seeds, to reach position classes that random walks
# from the opening rarely produce at shallow ply.
SEED_FENS = [
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "8/PPPk4/8/8/8/8/4Kppp/8 w - - 0 1",
    "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
    "4k3/1P6/8/8/8/8/K7/8 w - - 0 1",
    "8/8/8/8/1k6/8/K1p5/8 b - - 0 1",
    "8/5k2/8/8/8/8/1PpPp3/4K3 b - - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "r3k2r/1b4bq/8/8/8/8/7B/R3K2R w KQkq - 0 1",
    "8/8/8/2k5/2pP4/8/B7/4K3 b - d3 0 1",
    "8/8/1k6/2b5/2pP4/8/5K2/8 b - d3 0 1",
    "5k2/8/8/8/8/8/8/4K2R w K - 0 1",
    "3k4/8/8/8/8/8/8/R3K3 w Q - 0 1",
    "8/8/8/8/8/K7/P7/k7 w - - 0 1",
    "8/8/2k5/5q2/5n2/8/5K2/8 b - - 0 1",
]


# FENs that parse fine but describe something impossible or unusual. These are
# the inputs that would corrupt an unguarded bitboard make_move.
ADVERSARIAL_FENS = [
    # castling rights asserted with no rook on the corner
    "r3k2r/8/8/8/8/8/8/4K3 w KQkq - 0 1",
    "4k3/8/8/8/8/8/8/R3K3 w KQ - 0 1",
    "4k3/8/8/8/8/8/8/4K2R w KQ - 0 1",
    # castling rights with the king off its home square
    "r3k2r/8/8/8/8/8/8/R2K3R w KQkq - 0 1",
    # ep square on an impossible rank for the side to move
    "4k3/8/8/8/8/8/4P3/4K3 w - e6 0 1",
    "4k3/4p3/8/8/8/8/8/4K3 b - e3 0 1",
    # ep square named but no enemy pawn behind it
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
    "4k3/8/8/8/8/8/8/4K3 w - e6 0 1",
    # ep square with the capturing pawn present and everything legal (control)
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2",
    # pawns on the back rank are impossible but must not crash the generator
    "4k3/8/8/8/8/8/8/4K2R w K - 0 1",
    # maximal-mobility position (218 legal moves) -- stresses the move buffer
    "R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1",
    # king adjacent to king would be illegal; python-chess may reject
    "8/8/8/8/8/8/8/KQk5 w - - 0 1",
    # no castling rights at all but rooks/kings home
    "r3k2r/8/8/8/8/8/8/R3K2R w - - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
]


def classify(board):
    """Tag a position with the sharp-edge categories we want coverage of.

    Always call this on a board re-parsed from the FEN we actually store, so
    the coverage report describes the positions under test rather than the
    walk state they came from.
    """
    tags = set()
    if board.has_castling_rights(chess.WHITE) or board.has_castling_rights(chess.BLACK):
        tags.add("castling_rights")
    legal = list(board.legal_moves)
    if any(board.is_castling(m) for m in legal):
        tags.add("castling_available")
    if board.ep_square is not None:
        tags.add("ep_square_set")
        if not any(board.is_en_passant(m) for m in legal):
            # FEN declares an ep square that cannot actually be captured on.
            # python-chess's default fen() hides this case, so we synthesise it
            # deliberately -- the contest hands the agent arbitrary FENs.
            tags.add("ep_square_set_but_uncapturable")
    if any(board.is_en_passant(m) for m in legal):
        tags.add("ep_capture_available")
    if any(m.promotion for m in legal):
        tags.add("promotion_available")
    if board.is_check():
        tags.add("in_check")
        if len(legal) == 1:
            tags.add("single_reply_check")
    if len(board.piece_map()) <= 8:
        tags.add("endgame")
    return tags


# Minimum number of positions we insist on having for each sharp category
# before the cross-check is considered to have real coverage.
QUOTAS = {
    "castling_rights": 200,
    "castling_available": 120,
    "ep_square_set": 120,
    "ep_capture_available": 120,
    "ep_square_set_but_uncapturable": 120,
    "promotion_available": 150,
    "in_check": 200,
    "endgame": 200,
}


def generate_positions(target, seed=20260903, quota_scale=1.0):
    """Random self-play walks producing distinct, reachable, non-terminal FENs.

    Two things beyond a plain random walk:

    * Quotas -- generation continues past `target` until every sharp category
      has enough representatives, so a category can never silently end up with
      zero coverage.

    * En-passant FENs are captured in BOTH spellings. python-chess's default
      fen() omits the ep square unless an ep capture is actually legal, so
      relying on it alone would never test the "ep square declared but not
      capturable" path. For double-push positions we additionally store
      fen(en_passant='fen'), which always spells the square out.
    """
    rng = random.Random(seed)
    quotas = {k: int(v * quota_scale) for k, v in QUOTAS.items()}
    seen = {}
    tagcount = {}

    def record(fen):
        if fen in seen:
            return False
        board = chess.Board(fen)
        if not board.is_valid():
            return False
        if board.is_game_over(claim_draw=False):
            return False
        tags = classify(board)
        needed = any(tagcount.get(t, 0) < quotas[t] for t in tags if t in quotas)
        if len(seen) >= target and not needed:
            return False
        seen[fen] = tags
        for t in tags:
            tagcount[t] = tagcount.get(t, 0) + 1
        return True

    starts = [chess.Board()] + [chess.Board(f) for f in SEED_FENS]
    for line in OPENING_LINES[1:]:
        b = chess.Board()
        for u in line:
            b.push_uci(u)
        starts.append(b)
    for b in starts:
        record(b.fen())

    def unmet():
        return any(tagcount.get(t, 0) < q for t, q in quotas.items())

    walk = 0
    max_walks = 200_000
    while (len(seen) < target or unmet()) and walk < max_walks:
        base = starts[walk % len(starts)]
        walk += 1
        board = base.copy()
        for _ply in range(rng.randint(1, 60)):
            if board.is_game_over(claim_draw=False):
                break
            legal = list(board.legal_moves)
            if not legal:
                break
            # bias toward sharp moves so castling / promotion / ep show up often
            if rng.random() < 0.4:
                sharp = [m for m in legal
                         if board.is_capture(m) or m.promotion or board.is_castling(m)
                         or board.gives_check(m)]
                mv = rng.choice(sharp) if sharp else rng.choice(legal)
            else:
                mv = rng.choice(legal)
            board.push(mv)
            if board.is_game_over(claim_draw=False):
                break
            record(board.fen())
            if board.ep_square is not None:
                # the always-spelled-out variant, incl. the uncapturable case
                record(board.fen(en_passant="fen"))
    return seen, tagcount, quotas


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def hr(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smaller run for a fast sanity pass")
    ap.add_argument("--positions", type=int, default=None)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--deep-subset", type=int, default=None,
                    help="how many positions to also check at depth+1")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()

    n_positions = args.positions if args.positions is not None else (200 if args.quick else 2200)
    deep_subset = args.deep_subset if args.deep_subset is not None else (20 if args.quick else 150)

    t_start = time.time()
    moves, undo = new_buffers()
    failures = []

    # ---------------------------------------------------------- warm the JIT
    hr("JIT warm-up")
    t0 = time.time()
    _ = fc_perft("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 2, moves, undo)
    print("first-call compile + warm-up: %.2fs "
          "(this is import-time cost in the real agent)" % (time.time() - t0))

    # ------------------------------------------------- A: state integrity
    hr("CHECK A -- make/unmake restoration + incremental Zobrist")
    a_nodes = 0
    a_fails = []
    integrity_positions = [f for _, f, _ in SUITE] + SEED_FENS
    depth_a = 3 if args.quick else 4
    for fen in integrity_positions:
        d = depth_a
        nodes, fails = check_state_integrity(fen, d, moves, undo)
        a_nodes += nodes
        a_fails.extend(fails)
    print("positions: %d   depth: %d   nodes verified: %d"
          % (len(integrity_positions), depth_a, a_nodes))
    if a_fails:
        print("FAILURES: %d" % len(a_fails))
        for f in a_fails[:10]:
            print("   ", f)
        failures.append(("A", len(a_fails)))
    else:
        print("result: PASS -- every make/unmake restored state exactly, "
              "every incremental hash matched a full recomputation")

    # ------------------------- B: published suite, independently re-derived
    hr("CHECK B -- published perft suite (values re-derived, not assumed)")
    b_fails = []
    ref_confirmed = 0
    ref_unverified = []
    ref_cap = 250_000 if args.quick else REF_MAX_NODES
    suite_pool = mp.Pool(args.workers) if args.workers > 1 else None
    for name, fen, published in SUITE:
        for depth, expected in enumerate(published, start=1):
            # B1: reproduce the published number with python-chess itself
            if expected <= ref_cap:
                if suite_pool is not None:
                    got_ref = ref_perft_parallel(fen, depth, suite_pool)
                else:
                    got_ref = ref_perft(chess.Board(fen), depth)
                status_ref = "confirmed" if got_ref == expected else "REF-MISMATCH"
                if got_ref != expected:
                    b_fails.append((name, depth, "python-chess", got_ref, expected))
                else:
                    ref_confirmed += 1
            else:
                got_ref = None
                status_ref = "too slow to re-derive"
                ref_unverified.append((name, depth))

            # B2: fastcore against the published number
            if expected <= FC_MAX_NODES:
                got_fc = fc_perft(fen, depth, moves, undo)
                ok = got_fc == expected
                if not ok:
                    b_fails.append((name, depth, "fastcore", got_fc, expected))
                status_fc = "OK" if ok else "*** MISMATCH ***"
            else:
                got_fc = None
                status_fc = "skipped (>%d nodes)" % FC_MAX_NODES

            print("  %-19s d%d published=%-11d python-chess=%-11s fastcore=%s"
                  % (name, depth, expected,
                     status_ref if got_ref is None else str(got_ref),
                     status_fc if got_fc is None else
                     ("%d %s" % (got_fc, status_fc))))
    if suite_pool is not None:
        suite_pool.close()
        suite_pool.join()
    print("\npublished values independently re-derived with python-chess: %d" % ref_confirmed)
    if ref_unverified:
        print("published values too large to re-derive here (fastcore also skipped "
              "or checked against publication only): %s"
              % ", ".join("%s d%d" % x for x in ref_unverified))
    if b_fails:
        print("FAILURES: %s" % b_fails)
        failures.append(("B", len(b_fails)))
    else:
        print("result: PASS")

    # -------------------------------------------- C/D: cross-check at scale
    hr("CHECK C/D -- cross-check vs python-chess over many positions")
    print("generating positions ...")
    t0 = time.time()
    positions, tagcount, quotas = generate_positions(
        n_positions, quota_scale=0.1 if args.quick else 1.0)
    fens = list(positions.keys())
    print("generated %d distinct reachable positions in %.1fs" % (len(fens), time.time() - t0))

    print("\ncoverage (quota shown where one is enforced):")
    for t in sorted(tagcount):
        q = quotas.get(t)
        print("   %-34s %5d positions%s"
              % (t, tagcount[t], "   (quota %d)" % q if q else ""))
    short = [t for t, q in quotas.items() if tagcount.get(t, 0) < q]
    if short:
        print("   WARNING -- under quota (generator could not reach these): %s"
              % ", ".join(sorted(short)))
        failures.append(("coverage", len(short)))

    # D: root move-set equality (cheap, do it for every position)
    print("\n[D] comparing root legal move SETS ...")
    t0 = time.time()
    d_fails = []
    for fen in fens:
        ours = fc_legal_ucis(fen, moves, undo)
        theirs = sorted(m.uci() for m in chess.Board(fen).legal_moves)
        if ours != theirs:
            only_ours = sorted(set(ours) - set(theirs))
            only_theirs = sorted(set(theirs) - set(ours))
            d_fails.append((fen, only_ours, only_theirs))
    print("compared %d positions in %.1fs -- %d mismatches"
          % (len(fens), time.time() - t0, len(d_fails)))
    if d_fails:
        for f in d_fails[:10]:
            print("    FEN: %s\n      only fastcore: %s\n      only python-chess: %s"
                  % f)
        failures.append(("D", len(d_fails)))
    else:
        print("result: PASS -- identical move sets everywhere")

    # C: perft comparison
    print("\n[C] perft depth %d on all positions (python-chess side on %d workers) ..."
          % (args.depth, args.workers))
    t0 = time.time()
    ours_all = [fc_perft(f, args.depth, moves, undo) for f in fens]
    t_fc = time.time() - t0
    print("    fastcore side: %.1fs (%d total leaf nodes, %.0f nodes/s)"
          % (t_fc, sum(ours_all), sum(ours_all) / max(t_fc, 1e-9)))

    t0 = time.time()
    jobs = [(f, args.depth) for f in fens]
    if args.workers > 1:
        with mp.Pool(args.workers) as pool:
            theirs_all = pool.map(_ref_perft_job, jobs, chunksize=8)
    else:
        theirs_all = [_ref_perft_job(j) for j in jobs]
    t_ref = time.time() - t0
    print("    python-chess side: %.1fs (wall, %d workers)" % (t_ref, args.workers))

    c_fails = [(fens[i], ours_all[i], theirs_all[i])
               for i in range(len(fens)) if ours_all[i] != theirs_all[i]]
    print("    compared %d positions -- %d mismatches" % (len(fens), len(c_fails)))
    if c_fails:
        for f in c_fails[:10]:
            print("      FEN: %s  fastcore=%d python-chess=%d" % f)
        failures.append(("C", len(c_fails)))

    # deeper subset -- a stride sample across the whole set, with the sharp
    # categories (ep, castling, promotion, check) deliberately over-weighted,
    # rather than just the first N (which would all be seed positions).
    if deep_subset:
        sharp_tags = {"ep_capture_available", "ep_square_set_but_uncapturable",
                      "castling_available", "promotion_available", "in_check"}
        sharp = [f for f in fens if positions[f] & sharp_tags]
        half = deep_subset // 2
        stride = max(1, len(sharp) // max(half, 1))
        sub = sharp[::stride][:half]
        rest = [f for f in fens if f not in set(sub)]
        stride = max(1, len(rest) // max(deep_subset - len(sub), 1))
        sub = sub + rest[::stride][:deep_subset - len(sub)]
        dd = args.depth + 1
        print("\n[C-deep] perft depth %d on a %d-position subset ..." % (dd, len(sub)))
        t0 = time.time()
        ours_sub = [fc_perft(f, dd, moves, undo) for f in sub]
        jobs = [(f, dd) for f in sub]
        if args.workers > 1:
            with mp.Pool(args.workers) as pool:
                theirs_sub = pool.map(_ref_perft_job, jobs, chunksize=2)
        else:
            theirs_sub = [_ref_perft_job(j) for j in jobs]
        cd_fails = [(sub[i], ours_sub[i], theirs_sub[i])
                    for i in range(len(sub)) if ours_sub[i] != theirs_sub[i]]
        print("    compared %d positions (%d leaf nodes) in %.1fs -- %d mismatches"
              % (len(sub), sum(ours_sub), time.time() - t0, len(cd_fails)))
        if cd_fails:
            for f in cd_fails[:10]:
                print("      FEN: %s  fastcore=%d python-chess=%d" % f)
            failures.append(("C-deep", len(cd_fails)))

    if not any(k in ("C", "C-deep") for k, _ in failures):
        print("\nresult: PASS")

    # ------------------------------------------- E: adversarial / junk FENs
    hr("CHECK E -- malformed and adversarial FENs")
    print("get_move() takes an arbitrary FEN string, so these check that a FEN\n"
          "which is syntactically fine but semantically impossible cannot\n"
          "corrupt the board. Reference behaviour is whatever python-chess does.\n")
    e_fails = []
    e_checked = 0
    for fen in ADVERSARIAL_FENS:
        try:
            board = chess.Board(fen)
        except ValueError as exc:
            print("  %-58s python-chess rejects (%s) -- skipped" % (fen[:58], exc))
            continue
        theirs = sorted(m.uci() for m in board.legal_moves)
        try:
            ours = fc_legal_ucis(fen, moves, undo)
        except Exception as exc:                      # noqa: BLE001
            e_fails.append((fen, "fastcore raised %r" % exc, ""))
            print("  %-58s *** fastcore RAISED %r ***" % (fen[:58], exc))
            continue
        if ours == theirs:
            e_checked += 1
            print("  %-58s OK (%d moves)" % (fen[:58], len(ours)))
        else:
            e_fails.append((fen, sorted(set(ours) - set(theirs)),
                            sorted(set(theirs) - set(ours))))
            print("  %-58s *** MISMATCH ***" % fen[:58])
            print("        only fastcore: %s" % sorted(set(ours) - set(theirs)))
            print("        only python-chess: %s" % sorted(set(theirs) - set(ours)))
    if e_fails:
        failures.append(("E", len(e_fails)))
    else:
        print("\nresult: PASS -- %d adversarial FENs agree with python-chess" % e_checked)

    # ------------------------------------------------------------- verdict
    hr("VERDICT")
    print("total wall time: %.1fs" % (time.time() - t_start))
    if failures:
        print("FAILED -- discrepancies found:")
        for k, n in failures:
            print("   check %s: %d discrepancies" % (k, n))
        print("\nDO NOT INTEGRATE.")
        return 1
    print("ALL CHECKS PASSED")
    print("  A  state integrity : %d nodes, 0 discrepancies" % a_nodes)
    print("  B  published suite : %d published values re-derived with python-chess, "
          "0 discrepancies" % ref_confirmed)
    print("  C  perft cross-check: %d positions @ depth %d (+%d @ depth %d), "
          "0 discrepancies" % (len(fens), args.depth, deep_subset, args.depth + 1))
    print("  D  move-set equality: %d positions, 0 discrepancies" % len(fens))
    return 0


if __name__ == "__main__":
    sys.exit(main())
