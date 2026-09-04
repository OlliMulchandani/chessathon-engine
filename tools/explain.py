"""Plain-English move explainer, for humans, not the contest.

Runs the real search on a position and prints, in order:
  1. A breakdown of the static evaluation into the terms a person would
     recognize (material, center/placement, mobility, pawn structure, king
     safety, bishop pair, rook files, tempo).
  2. The move actually chosen, and the runner-up candidates the search
     compared it against, each with its score.
  3. Why the chosen move was tried when it was (which move-ordering bucket
     it fell into), since that's the closest thing this engine has to a
     "first look at checks, then captures" human habit.

Usage:
    .venv/bin/python tools/explain.py "start"
    .venv/bin/python tools/explain.py "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 2 2" --time-ms 3000
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import chess
import agent


def describe_move_bucket(board, move, tt_move, killers, history_table):
    if tt_move is not None and move == tt_move:
        return "remembered from an earlier related search (transposition table)"
    if board.is_capture(move):
        victim = "en passant pawn" if board.is_en_passant(move) else chess.piece_name(board.piece_type_at(move.to_square))
        attacker = chess.piece_name(board.piece_type_at(move.from_square))
        return f"a capture ({attacker} takes {victim}) -- tried early, ranked by what it wins vs. what it risks"
    if move.promotion == chess.QUEEN:
        return "a queen promotion -- tried early, these are rarely bad"
    if move in killers:
        return "a 'killer move' -- a quiet move that worked well in a similar position at this same depth"
    score = history_table.get((board.turn, move.from_square, move.to_square), 0)
    if score > 0:
        return f"a quiet move ranked by its track record so far this game (history score {score})"
    return "a quiet move with no track record yet -- tried in whatever order the board generated it"


def explain_evaluation(board):
    phase = agent._game_phase(board)
    phase_frac = phase / agent.MAX_PHASE
    print(f"Game phase: {phase_frac * 100:.0f}% middlegame-like "
          f"({'lots of material still on' if phase_frac > 0.6 else 'heading into the endgame' if phase_frac < 0.35 else 'middlegame'})")
    print()

    def side_terms(color):
        material = 0
        placement = 0
        mobility = 0
        for pt in chess.PIECE_TYPES:
            for sq in board.pieces(pt, color):
                mg_val = agent.MG_VALUE[pt] + agent._pst_lookup(agent.MG_PST, pt, sq, color)
                eg_val = agent.EG_VALUE[pt] + agent._pst_lookup(agent.EG_PST, pt, sq, color)
                material += round((agent.MG_VALUE[pt] * phase_frac + agent.EG_VALUE[pt] * (1 - phase_frac)))
                placement += round((mg_val - agent.MG_VALUE[pt]) * phase_frac + (eg_val - agent.EG_VALUE[pt]) * (1 - phase_frac))
                if pt != chess.KING:
                    mobility += round(min(len(board.attacks(sq)), 8) * 2 * phase_frac)
        pawns = board.pieces_mask(chess.PAWN, color)
        enemy_pawns = board.pieces_mask(chess.PAWN, not color)
        structure = agent._pawn_structure_score(board, color, pawns, enemy_pawns) if pawns else 0
        king_safety = agent._king_safety_score(board, color, phase_frac)
        bishop_pair = 30 * phase_frac + 40 * (1 - phase_frac) if chess.popcount(board.pieces_mask(chess.BISHOP, color)) >= 2 else 0
        rook_files = 0
        for rook_sq in board.pieces(chess.ROOK, color):
            file = chess.square_file(rook_sq)
            if not (pawns & agent.FILE_MASKS[file]):
                bonus = 20 if (enemy_pawns & agent.FILE_MASKS[file]) else 30
                rook_files += bonus
        return dict(material=material, placement=placement, mobility=mobility,
                    structure=structure, king_safety=king_safety,
                    bishop_pair=round(bishop_pair), rook_files=rook_files)

    white = side_terms(chess.WHITE)
    black = side_terms(chess.BLACK)

    labels = [
        ("material", "Material (points for each piece on the board)"),
        ("placement", "Center control / piece placement"),
        ("mobility", "Active pieces (how many squares they attack)"),
        ("structure", "Pawn structure (doubled/isolated/passed)"),
        ("king_safety", "King safety (pawn shield, open files)"),
        ("bishop_pair", "Bishop pair bonus"),
        ("rook_files", "Rooks on open/semi-open files"),
    ]
    total = 0
    for key, label in labels:
        w, b = white[key], black[key]
        diff = w - b
        total += diff
        edge = "White" if diff > 0 else "Black" if diff < 0 else "even"
        print(f"  {label:<42} White {w:>5}  Black {b:>5}  ->  {edge} {abs(diff):+d}" if diff else
              f"  {label:<42} White {w:>5}  Black {b:>5}  ->  even")
    tempo = 8
    total += tempo if board.turn == chess.WHITE else -tempo
    print(f"  {'Tempo (small bonus to whoever moves next)':<42} {'':>5}  {'':>5}  ->  "
          f"{'White' if board.turn == chess.WHITE else 'Black'} +{tempo}")
    print()
    leader = "White" if total > 0 else "Black" if total < 0 else "Nobody"
    print(f"Net static evaluation: {leader} is ahead by about {abs(total)} centipawns "
          f"(roughly {abs(total) / 100:.2f} pawns worth of advantage)." if total else
          "Net static evaluation: dead even.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fen", nargs="?", default="start")
    parser.add_argument("--time-ms", type=int, default=3000)
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()

    board = chess.Board() if args.fen == "start" else chess.Board(args.fen)

    print(f"Position: {board.fen()}")
    print(f"To move: {'White' if board.turn == chess.WHITE else 'Black'}")
    print()
    explain_evaluation(board)
    print()

    agent.TT.clear()
    agent.history_table.clear()
    agent.persistent_history.clear()
    agent.search_counts.clear()

    root_key = agent.chess.polyglot.zobrist_hash(board)
    legal = list(board.legal_moves)
    killers_ply0 = agent.killer_moves[0]

    t0 = time.monotonic()
    agent.nodes = 0
    agent.deadline = t0 + args.time_ms / 1000.0
    best_move = legal[0]
    best_score = 0
    depth = 1
    last_depth_completed = 0
    root_scores = {}
    while depth <= agent.MAX_DEPTH:
        try:
            moves_ordered = agent.order_moves(board, list(board.legal_moves), best_move, 0, board.turn)
            scores_this_depth = {}
            alpha = -agent.INF
            for i, move in enumerate(moves_ordered):
                key = agent._push_search(board, move)
                try:
                    if i == 0:
                        score = -agent.negamax(board, depth - 1, -agent.INF, -alpha, 1)
                    else:
                        score = -agent.negamax(board, depth - 1, -alpha - 1, -alpha, 1)
                        if score > alpha:
                            score = -agent.negamax(board, depth - 1, -agent.INF, -alpha, 1)
                finally:
                    agent._pop_search(board, key)
                scores_this_depth[move] = score
                if score > alpha:
                    alpha = score
            best_move = max(scores_this_depth, key=scores_this_depth.get)
            best_score = scores_this_depth[best_move]
            root_scores = scores_this_depth
            last_depth_completed = depth
        except agent.TimeUp:
            break
        if time.monotonic() > agent.deadline:
            break
        depth += 1
    elapsed = time.monotonic() - t0

    print(f"Search: depth {last_depth_completed}, {agent.nodes:,} positions looked at, {elapsed:.2f}s")
    print()
    tt_move = None
    ranked = sorted(root_scores.items(), key=lambda kv: -kv[1])
    print(f"Top {min(args.top, len(ranked))} candidate moves considered:")
    for i, (move, score) in enumerate(ranked[:args.top]):
        marker = " <- chosen" if move == best_move else ""
        bucket = describe_move_bucket(board, move, tt_move, killers_ply0, agent.history_table)
        print(f"  {i+1}. {board.san(move):<8} score {score:>+6}{marker}")
        print(f"       ({bucket})")
    print()
    print(f"Chosen move: {board.san(best_move)} ({best_move.uci()})")


if __name__ == "__main__":
    main()
