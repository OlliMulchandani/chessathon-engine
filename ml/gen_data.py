"""Generate search-labelled training positions with the existing classical engine.

Method
------
This is the data half of a "distil the search into a static evaluator" setup.
For every position we keep, the label is the score returned by
``agent.negamax`` at a fixed depth from that exact position.  The network
trained on these labels therefore learns an approximation of
"``agent.evaluate`` seen N plies deep", which is strictly more informed than
``agent.evaluate`` itself.  Putting it back at the leaves of the same alpha-beta
search is the classical "search + learned evaluator" idea, scaled down.

Positions come from three sources, all recorded in the ``source`` column:
  0  self-play games from the standard start position
  1  self-play games from a hardcoded set of well-known opening lines
  2  positions taken straight out of a small public collection of real
     grandmaster games (see ml/data/*.pgn), plus self-play games started from
     GM mid-game positions

Opening diversity is deliberate: fully deterministic self-play from one start
position produces a single narrow trajectory.  For the first
``OPENING_RANDOM_PLIES`` plies of each game we softmax-sample among the top few
moves of a shallow depth-3 root scan; after that the game is played with the
best move found by the labelling search itself, which costs nothing extra.

Storage
-------
Shards are ``.npz`` files under ``ml/data/`` holding FEN strings, not feature
vectors.  Recomputing features at training time is ~20 microseconds per
position, costs nothing, keeps the shards ~20x smaller, and -- the real reason
-- means the feature layout in ``ml/features.py`` can be changed and the model
retrained without regenerating a single label.  ``ml/train.py`` calls
``features.board_to_features`` on load.

Shard columns:
    fen       (N,) unicode   position, side to move included
    label     (N,) float32   negamax score at LABEL_DEPTH, side-to-move view,
                             clipped to +/- LABEL_CLIP centipawns
    game_id   (N,) int32     unique per generated game; train/val is split on
                             this so correlated positions from one game never
                             straddle the split
    source    (N,) int8      0/1/2 as above
    deep_fen    (M,) unicode  small subset re-labelled at DEEP_DEPTH ...
    deep_label  (M,) float32  ... used only as a label-quality diagnostic

Usage
-----
    .venv/bin/python ml/gen_data.py --minutes 45 --workers 8
"""

import argparse
import math
import os
import random
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
sys.path.insert(0, ROOT)

import chess          # noqa: E402
import chess.pgn      # noqa: E402
import chess.polyglot  # noqa: E402

# ---------------------------------------------------------------------------
# Tuning. LABEL_DEPTH was chosen from a measured throughput probe on this
# machine, not guessed -- see ml/REPORT.md. Single-core rates for this engine:
#   depth 3: 14.6 pos/s   depth 4: 4.6 pos/s
#   depth 5:  1.8 pos/s   depth 6: 1.0 pos/s   depth 8: 0.28 pos/s
# Depth 6 across 8 cores for 45 minutes yields only ~22k positions, which is
# far too few for a ~200k-parameter network. Depth 4 yields ~100k for the same
# wall clock. Since the consumer of this evaluation is itself a deep alpha-beta
# search that repairs shallow tactical error, quantity is the better trade at
# this scale. A 2.5% subset is re-labelled at depth 6 to measure what that
# trade actually cost.
# ---------------------------------------------------------------------------

LABEL_DEPTH = 4
DEEP_DEPTH = 6
DEEP_PROB = 0.025
LABEL_CLIP = 3000.0       # centipawn-equivalent; mate scores (~1e5) would
                          # otherwise dominate an MSE/Huber regression
OPENING_RANDOM_PLIES = 12
SOFTMAX_TEMP_CP = 90.0
MAX_GAME_PLIES = 160
SCAN_DEPTH = 2
TT_SOFT_CAP = 400_000     # clear between games; 8 workers must fit in RAM
FLUSH_EVERY = 4000

# A dozen well-known opening lines a few moves deep, plus the standard start.
OPENING_FENS = [
    chess.STARTING_FEN,
    # Ruy Lopez, main line
    "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    # Italian Game
    "r1bqkbnr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    # Sicilian Defence, open
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
    # Sicilian Najdorf
    "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6",
    # French Defence
    "rnbqkbnr/ppp2ppp/4p3/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 3",
    # Caro-Kann
    "rnbqkbnr/pp2pppp/2p5/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 3",
    # Queen's Gambit Declined
    "rnbqkbnr/ppp2ppp/4p3/3p4/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 0 3",
    # Slav Defence
    "rnbqkbnr/pp2pppp/2p5/3p4/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 0 3",
    # King's Indian Defence
    "rnbqkb1r/pppppp1p/5np1/8/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 0 3",
    # Nimzo-Indian
    "rnbqk2r/pppp1ppp/4pn2/8/1bPP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 3 4",
    # Grunfeld
    "rnbqkb1r/ppp1pp1p/5np1/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 4",
    # English Opening
    "rnbqkbnr/pppp1ppp/8/4p3/2P5/8/PP1PPPPP/RNBQKBNR w KQkq - 0 2",
    # Reti
    "rnbqkbnr/ppp1pppp/8/3p4/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 0 2",
    # Scandinavian
    "rnb1kbnr/ppp1pppp/8/q7/8/2N5/PPPPPPPP/R1BQKBNR w KQkq - 2 4",
]

SRC_START, SRC_BOOK, SRC_GM = 0, 1, 2


# ---------------------------------------------------------------------------
# GM game corpus (optional diversity bonus, never load-bearing)
# ---------------------------------------------------------------------------

def load_gm_positions(max_positions=4000):
    """Return FENs sampled from every PGN in ml/data/.

    Purely a diversity bonus. If no PGN is present, or parsing fails, we return
    an empty list and self-play carries the whole dataset.
    """
    fens = []
    try:
        pgns = sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".pgn"))
    except OSError:
        return fens
    for name in pgns:
        path = os.path.join(DATA_DIR, name)
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                while len(fens) < max_positions:
                    game = chess.pgn.read_game(fh)
                    if game is None:
                        break
                    board = game.board()
                    for ply, move in enumerate(game.mainline_moves()):
                        if move not in board.legal_moves:
                            break
                        board.push(move)
                        # Skip the book-y first few plies; take every 2nd ply
                        # to cut down on near-duplicate consecutive positions.
                        if ply >= 6 and ply % 2 == 0 and not board.is_game_over():
                            fens.append(board.fen())
        except Exception:
            continue
    return fens[:max_positions]


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def _label(agent, board, depth):
    """Score ``board`` at fixed ``depth``, clipped. Never mutates ``board``."""
    agent.deadline = time.monotonic() + 1e9   # disable the game-clock check
    score = agent.negamax(board.copy(), depth, -agent.INF, agent.INF, 0)
    return float(max(-LABEL_CLIP, min(LABEL_CLIP, score)))


def _best_move_from_tt(agent, board):
    """Recover the best move the labelling search just stored. None if unusable."""
    entry = agent.TT.get(chess.polyglot.zobrist_hash(board))
    if entry is None:
        return None
    move = entry[3]
    if move is not None and board.is_legal(move):
        return move
    return None


def _sample_opening_move(agent, board, rng):
    """Softmax-sample among the top 3-5 moves of a shallow full-window root scan."""
    agent.deadline = time.monotonic() + 1e9
    scored = []
    for move in board.legal_moves:
        board.push(move)
        try:
            score = -agent.negamax(board, SCAN_DEPTH - 1, -agent.INF, agent.INF, 1)
        finally:
            board.pop()
        scored.append((score, move))
    if not scored:
        return None
    scored.sort(key=lambda p: p[0], reverse=True)
    top = scored[:rng.randint(3, 5)]
    best = top[0][0]
    weights = [math.exp(max(-20.0, (s - best) / SOFTMAX_TEMP_CP)) for s, _ in top]
    total = sum(weights)
    r = rng.random() * total
    acc = 0.0
    for (_score, move), w in zip(top, weights):
        acc += w
        if r <= acc:
            return move
    return top[-1][1]


def worker(args):
    """One generation process. Returns (shard_path, n_positions, n_games)."""
    wid, seed, duration_s, gm_fens, tag = args

    sys.path.insert(0, ROOT)
    import agent                     # fresh module state per process
    sys.path.insert(0, HERE)
    import features

    rng = random.Random(seed)
    end_at = time.monotonic() + duration_s

    fens, labels, gids, sources = [], [], [], []
    deep_fens, deep_labels = [], []
    seen = set()
    n_fallback = 0   # times the TT gave us no usable move and we played randomly
    # Namespace game ids by run tag as well as worker id. Without the tag term
    # a second run reuses the first run's ids, silently merging unrelated games
    # into one group. That is conservative for a group-wise train/val split
    # (merged groups cannot leak train into val) but it corrupts the game count
    # and makes the split coarser than intended.
    tag_offset = sum(ord(c) for c in tag) % 997
    game_id = (tag_offset * 1000 + wid) * 1_000_000
    shard_index = 0
    written = []

    def flush(final=False):
        nonlocal shard_index, written
        if not fens:
            return
        path = os.path.join(DATA_DIR, f"shard_{tag}w{wid:02d}_{shard_index:03d}.npz")
        np.savez_compressed(
            path,
            fen=np.array(fens, dtype=np.str_),
            label=np.array(labels, dtype=np.float32),
            game_id=np.array(gids, dtype=np.int32),
            source=np.array(sources, dtype=np.int8),
            deep_fen=np.array(deep_fens, dtype=np.str_) if deep_fens else np.zeros(0, dtype=np.str_),
            deep_label=np.array(deep_labels, dtype=np.float32),
        )
        written.append((path, len(fens)))
        shard_index += 1

    total = 0
    n_games = 0

    while time.monotonic() < end_at:
        # ---- choose a start position -----------------------------------
        roll = rng.random()
        if gm_fens and roll < 0.20:
            start_fen, source = rng.choice(gm_fens), SRC_GM
        elif roll < 0.45:
            start_fen, source = chess.STARTING_FEN, SRC_START
        else:
            start_fen, source = rng.choice(OPENING_FENS), SRC_BOOK
            if start_fen == chess.STARTING_FEN:
                source = SRC_START

        try:
            board = chess.Board(start_fen)
        except ValueError:
            continue
        if board.is_game_over(claim_draw=False):
            continue

        game_id += 1
        n_games += 1
        if len(agent.TT) > TT_SOFT_CAP:
            agent.TT.clear()

        for ply in range(MAX_GAME_PLIES):
            if time.monotonic() >= end_at:
                break
            if board.is_game_over(claim_draw=False) or board.halfmove_clock >= 100:
                break

            key = chess.polyglot.zobrist_hash(board)
            fen = board.fen()

            # ---- label this position -----------------------------------
            label = _label(agent, board, LABEL_DEPTH)
            if key not in seen:
                seen.add(key)
                fens.append(fen)
                labels.append(label)
                gids.append(game_id)
                sources.append(source)
                total += 1
                if rng.random() < DEEP_PROB:
                    deep_fens.append(fen)
                    deep_labels.append(_label(agent, board, DEEP_DEPTH))

            if total and total % FLUSH_EVERY == 0 and len(fens) >= FLUSH_EVERY:
                flush()
                fens, labels, gids, sources = [], [], [], []
                deep_fens, deep_labels = [], []

            # ---- pick the move to play ---------------------------------
            if ply < OPENING_RANDOM_PLIES:
                move = _sample_opening_move(agent, board, rng)
            else:
                move = _best_move_from_tt(agent, board)
            if move is None:
                legal = list(board.legal_moves)
                if not legal:
                    break
                n_fallback += 1
                move = rng.choice(legal)
            board.push(move)

    flush(final=True)
    return written, total, n_games, n_fallback


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=45.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", type=str, default="",
                    help="filename tag so a second run cannot overwrite the first's shards")
    ap.add_argument("--seed-base", type=int, default=20260903)
    ap.add_argument("--smoke", action="store_true",
                    help="30-second single-worker run, for checking the pipeline")
    args = ap.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)

    gm_fens = load_gm_positions()
    print(f"GM corpus: {len(gm_fens)} positions from ml/data/*.pgn")

    if args.smoke:
        duration, n_workers = 30.0, 1
    else:
        duration, n_workers = args.minutes * 60.0, args.workers

    print(f"label depth {LABEL_DEPTH}, deep subset depth {DEEP_DEPTH} @ {DEEP_PROB:.1%}")
    print(f"running {n_workers} workers for {duration/60:.1f} minutes ...")

    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    tasks = [(w, args.seed_base + w * 7919, duration, gm_fens, args.tag)
             for w in range(n_workers)]

    t0 = time.monotonic()
    if n_workers == 1:
        results = [worker(tasks[0])]
    else:
        with ctx.Pool(n_workers) as pool:
            results = pool.map(worker, tasks)
    wall = time.monotonic() - t0

    total = sum(r[1] for r in results)
    games = sum(r[2] for r in results)
    fallbacks = sum(r[3] for r in results)
    shards = sum(len(r[0]) for r in results)
    print(f"\ndone in {wall/60:.1f} min")
    print(f"  positions : {total}")
    print(f"  games     : {games}")
    print(f"  shards    : {shards}")
    print(f"  random-move fallbacks: {fallbacks} "
          f"({fallbacks/max(total,1):.2%} of plies -- should be near zero)")
    print(f"  throughput: {total/wall:.1f} pos/sec aggregate "
          f"({total/wall/n_workers:.2f} per core)")


if __name__ == "__main__":
    main()
