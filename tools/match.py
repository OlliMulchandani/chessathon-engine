"""Head-to-head match runner for comparing two agent.py-shaped modules.

Loads each side as an independent module instance (own globals: TT, history
table, repetition memory) so state never leaks between sides or across
games, mirroring the contest's "one process per game" reality. Games run
from a handful of varied opening positions, alternating colors, under a
fast local time control (not the contest's 120s+0.5s -- that would make a
useful-sized match take hours). Enforces legality itself rather than
trusting the engines, since that enforcement is the whole point of a
pre-submission benchmark.

Usage:
    .venv/bin/python tools/match.py agent_classical_baseline.py agent.py \
        --games-per-opening 2 --time-ms 8000 --inc-ms 100
"""

import argparse
import importlib.util
import itertools
import sys
import time

import chess

OPENINGS = [
    chess.STARTING_FEN,
    # Ruy Lopez
    "r1bqkbnr/1ppp1ppp/p1n5/4p3/B3P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    # Sicilian, Open
    "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/8/PPP2PPP/RNBQKB1R b KQkq - 1 5",
    # Queen's Gambit Declined
    "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4",
    # English Opening
    "rnbqkbnr/pp1ppppp/8/2p5/2P5/8/PP1PPPPP/RNBQKBNR w KQkq - 0 2",
    # King's Indian setup
    "rnbqkb1r/pppp1ppp/5n2/4p3/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 2 3",
]

MATERIAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def load_module(path, alias):
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def material_adjudication(board):
    white = sum(MATERIAL[p.piece_type] for p in board.piece_map().values() if p.color == chess.WHITE)
    black = sum(MATERIAL[p.piece_type] for p in board.piece_map().values() if p.color == chess.BLACK)
    if white > black:
        return "1-0"
    if black > white:
        return "0-1"
    return "1/2-1/2"


def play_game(white_path, black_path, start_fen, time_ms, inc_ms, max_plies):
    white = load_module(white_path, f"white_{id(object())}")
    black = load_module(black_path, f"black_{id(object())}")
    board = chess.Board(start_fen)
    clocks = {chess.WHITE: time_ms, chess.BLACK: time_ms}
    moves = []

    while not board.is_game_over(claim_draw=True) and len(moves) < max_plies:
        mover = board.turn
        mod = white if mover == chess.WHITE else black
        clock = clocks[mover]
        t0 = time.monotonic()
        try:
            move_uci = mod.get_move(board.fen(), int(clock))
        except Exception as exc:
            return ("0-1" if mover == chess.WHITE else "1-0"), moves, f"crash: {exc!r}"
        elapsed_ms = (time.monotonic() - t0) * 1000

        try:
            move = chess.Move.from_uci(move_uci)
        except Exception:
            return ("0-1" if mover == chess.WHITE else "1-0"), moves, f"malformed move {move_uci!r}"
        if move not in board.legal_moves:
            return ("0-1" if mover == chess.WHITE else "1-0"), moves, f"illegal move {move_uci}"

        board.push(move)
        moves.append(move_uci)
        clocks[mover] = clock - elapsed_ms + inc_ms
        if clocks[mover] <= 0:
            return ("0-1" if mover == chess.WHITE else "1-0"), moves, "flag"

    if board.is_game_over(claim_draw=True):
        return board.result(claim_draw=True), moves, "normal"
    return material_adjudication(board), moves, "adjudicated (ply cap)"


def run_match(path_a, path_b, games_per_opening, time_ms, inc_ms, max_plies):
    score_a = 0.0
    total = 0
    rows = []
    for fen in OPENINGS:
        for game_idx in range(games_per_opening):
            a_is_white = game_idx % 2 == 0
            white_path, black_path = (path_a, path_b) if a_is_white else (path_b, path_a)
            result, moves, note = play_game(white_path, black_path, fen, time_ms, inc_ms, max_plies)
            total += 1
            if result == "1-0":
                score_a += 1.0 if a_is_white else 0.0
            elif result == "0-1":
                score_a += 0.0 if a_is_white else 1.0
            else:
                score_a += 0.5
            rows.append((fen[:24], "A" if a_is_white else "B", result, len(moves), note))
            print(f"[{len(rows):>3}/{len(OPENINGS) * games_per_opening}] "
                  f"white={'A' if a_is_white else 'B'} result={result:<8} plies={len(moves):<4} {note}  ({fen[:30]}...)")

    print(f"\nA ({path_a}) scored {score_a:.1f} / {total} against B ({path_b})  "
          f"({100 * score_a / total:.1f}%)")
    return score_a, total, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("agent_a")
    parser.add_argument("agent_b")
    parser.add_argument("--games-per-opening", type=int, default=2)
    parser.add_argument("--time-ms", type=int, default=8000)
    parser.add_argument("--inc-ms", type=int, default=100)
    parser.add_argument("--max-plies", type=int, default=200)
    args = parser.parse_args()

    run_match(args.agent_a, args.agent_b, args.games_per_opening, args.time_ms, args.inc_ms, args.max_plies)
