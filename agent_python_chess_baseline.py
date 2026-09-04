"""AI Chessathon entry: alpha-beta search over python-chess with a hand-tuned eval.

Design notes live in README.md. Summary: iterative deepening negamax (PVS) with
a transposition table, null-move pruning, late-move reductions, check
extensions and a capture/promotion quiescence search. Everything is built on
top of python-chess for move generation so legality is never in question --
an illegal move loses the game outright, so correctness dominates every other
design choice here. The only state carried between calls is what the docs say
survives for the life of one game: the transposition table, history table and
the position-count map used for repetition avoidance.
"""

import os
import random
import sys
import time

_DEBUG = bool(os.environ.get("AGENT_DEBUG"))

import chess
import chess.polyglot
import chess.syzygy

sys.setrecursionlimit(10_000)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

INF = 10 ** 9
MATE_SCORE = 100_000
MAX_DEPTH = 64
NULL_MOVE_R = 2
TT_MAX_ENTRIES = 1_500_000  # ~200MB of dict entries; clear rather than risk the 2GB cap

MG_VALUE = {chess.PAWN: 82, chess.KNIGHT: 337, chess.BISHOP: 365,
            chess.ROOK: 477, chess.QUEEN: 1025, chess.KING: 0}
EG_VALUE = {chess.PAWN: 94, chess.KNIGHT: 281, chess.BISHOP: 297,
            chess.ROOK: 512, chess.QUEEN: 936, chess.KING: 0}
PHASE_WEIGHT = {chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 1,
                chess.ROOK: 2, chess.QUEEN: 4, chess.KING: 0}
MAX_PHASE = 24  # 4N + 4B + 4R + 2Q worth of weight at game start

TT_EXACT, TT_LOWER, TT_UPPER = 0, 1, 2


class TimeUp(Exception):
    pass


# ---------------------------------------------------------------------------
# Piece-square tables, generated from simple positional formulas rather than
# copied from a reference table -- easy to sanity-check, no transcription
# risk. Values are centipawns, indexed a1=0..h8=63 (chess.SQUARES order),
# always from White's point of view; Black looks up the vertically mirrored
# square.
# ---------------------------------------------------------------------------

def _center_distance(square):
    file, rank = chess.square_file(square), chess.square_rank(square)
    return abs(3.5 - file) + abs(3.5 - rank)


def _build_pst():
    mg = {pt: [0] * 64 for pt in chess.PIECE_TYPES}
    eg = {pt: [0] * 64 for pt in chess.PIECE_TYPES}
    for sq in chess.SQUARES:
        file, rank = chess.square_file(sq), chess.square_rank(sq)
        dist = _center_distance(sq)

        mg[chess.KNIGHT][sq] = round(24 - 6 * dist)
        eg[chess.KNIGHT][sq] = round(20 - 5 * dist)

        mg[chess.BISHOP][sq] = round(14 - 3 * dist)
        eg[chess.BISHOP][sq] = round(10 - 3 * dist)

        mg[chess.QUEEN][sq] = round(6 - 1.5 * dist)
        eg[chess.QUEEN][sq] = round(8 - 2 * dist)

        # Rooks: mild preference for central files, otherwise flat --
        # the open/semi-open-file bonus in evaluate() carries the real signal.
        mg[chess.ROOK][sq] = round(4 - abs(3.5 - file) * 2)
        eg[chess.ROOK][sq] = 0

        # Pawns: reward advancement and center files, from White's side
        # (rank 1 = rank index 0, so multiply by rank directly).
        center_file_bonus = 6 - abs(3.5 - file) * 2
        mg[chess.PAWN][sq] = round(rank * 5 + center_file_bonus)
        eg[chess.PAWN][sq] = round(rank * 10)

        # King: tucked in the corner during the middlegame, centralized
        # once material comes off.
        mg[chess.KING][sq] = round(-dist * 6 + (10 if rank == 0 else 0))
        eg[chess.KING][sq] = round(16 - 5 * dist)
    return mg, eg


MG_PST, EG_PST = _build_pst()


def _pst_lookup(table, piece_type, square, color):
    sq = square if color == chess.WHITE else chess.square_mirror(square)
    return table[piece_type][sq]


FILE_MASKS = [chess.BB_FILES[f] for f in range(8)]
ADJACENT_FILE_MASKS = [
    FILE_MASKS[max(f - 1, 0)] | FILE_MASKS[min(f + 1, 7)]
    for f in range(8)
]


# ---------------------------------------------------------------------------
# Game (process-lifetime) state
# ---------------------------------------------------------------------------

TT = {}
history_table = {}
persistent_history = {}   # zobrist hash -> number of times this exact position occurred
search_counts = {}        # zobrist hash -> occurrences along the current search path
killer_moves = [(None, None) for _ in range(MAX_DEPTH + 32)]

# Correction history: how far off the static eval tends to run for positions
# sharing a pawn structure, learned from the search's own results and used to
# de-bias the static eval wherever it's trusted directly (reverse futility
# and futility pruning). Widely adopted since 2023 (first shipped in Caissa,
# now standard in Stockfish) as a cheap way to teach a fast eval about
# patterns -- fortresses, blocked structures -- that only show up once you've
# actually searched a few plies deep. Indexed by the exact pawn bitboards
# rather than a reduced hash, so entries never collide.
CORR_HIST_SCALE = 256                    # grain: stored value / SCALE = eval-point correction
CORR_HIST_MAX = 100 * CORR_HIST_SCALE    # cap: correction never exceeds +-100 eval points
CORR_HIST_MAX_ENTRIES = 200_000
correction_history = {}

nodes = 0
deadline = 0.0


def _time_check():
    global nodes
    nodes += 1
    if nodes % 1024 == 0 and time.monotonic() > deadline:
        raise TimeUp


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _has_non_pawn_material(board, color):
    return bool((board.knights | board.bishops | board.rooks | board.queens)
                & board.occupied_co[color])


def _game_phase(board):
    phase = 0
    for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        phase += PHASE_WEIGHT[pt] * chess.popcount(board.pieces_mask(pt, chess.WHITE))
        phase += PHASE_WEIGHT[pt] * chess.popcount(board.pieces_mask(pt, chess.BLACK))
    return min(phase, MAX_PHASE)


def _pawn_structure_score(board, color, pawns_bb, enemy_pawns):
    score = 0
    for sq in chess.SquareSet(pawns_bb):
        file = chess.square_file(sq)
        rank = chess.square_rank(sq)

        if chess.popcount(pawns_bb & FILE_MASKS[file]) > 1:
            score -= 12  # doubled

        if not (pawns_bb & ADJACENT_FILE_MASKS[file]):
            score -= 10  # isolated

        ahead_ranks = range(rank + 1, 8) if color == chess.WHITE else range(0, rank)
        blockers = 0
        for f in (file - 1, file, file + 1):
            if 0 <= f <= 7:
                for r in ahead_ranks:
                    blockers |= chess.BB_SQUARES[chess.square(f, r)]
        if not (enemy_pawns & blockers):
            advance = rank if color == chess.WHITE else 7 - rank
            score += 8 + advance * 6  # passed pawn, bigger bonus the further it has run
    return score


def _king_safety_score(board, color, phase_frac):
    king_sq = board.king(color)
    if king_sq is None:
        return 0
    file = chess.square_file(king_sq)
    rank = chess.square_rank(king_sq)
    own_pawns = board.pieces_mask(chess.PAWN, color)

    shield = 0
    shield_rank = rank + 1 if color == chess.WHITE else rank - 1
    if 0 <= shield_rank <= 7:
        for f in (file - 1, file, file + 1):
            if 0 <= f <= 7 and own_pawns & chess.BB_SQUARES[chess.square(f, shield_rank)]:
                shield += 1
    score = shield * 10

    all_pawns = board.pieces_mask(chess.PAWN, chess.WHITE) | board.pieces_mask(chess.PAWN, chess.BLACK)
    if not (all_pawns & FILE_MASKS[file]):
        score -= 25  # king stuck on an open file

    return round(score * phase_frac)  # only matters while pieces are still on


def evaluate(board):
    if board.is_checkmate():
        return -MATE_SCORE
    if board.is_stalemate() or board.is_insufficient_material():
        return 0

    phase = _game_phase(board)
    phase_frac = phase / MAX_PHASE

    mg_score = 0
    eg_score = 0

    for color in (chess.WHITE, chess.BLACK):
        sign = 1 if color == chess.WHITE else -1
        for pt in chess.PIECE_TYPES:
            for sq in board.pieces(pt, color):
                mg_score += sign * (MG_VALUE[pt] + _pst_lookup(MG_PST, pt, sq, color))
                eg_score += sign * (EG_VALUE[pt] + _pst_lookup(EG_PST, pt, sq, color))
                mg_score += sign * min(len(board.attacks(sq)), 8) * (2 if pt != chess.KING else 0)

        pawns = board.pieces_mask(chess.PAWN, color)
        enemy_pawns = board.pieces_mask(chess.PAWN, not color)
        if pawns:
            structure = _pawn_structure_score(board, color, pawns, enemy_pawns)
            mg_score += sign * structure
            eg_score += sign * structure

        if chess.popcount(board.pieces_mask(chess.BISHOP, color)) >= 2:
            mg_score += sign * 30
            eg_score += sign * 40

        for rook_sq in board.pieces(chess.ROOK, color):
            file = chess.square_file(rook_sq)
            if not (pawns & FILE_MASKS[file]):
                bonus = 20 if (enemy_pawns & FILE_MASKS[file]) else 30
                mg_score += sign * bonus
                eg_score += sign * bonus

        mg_score += sign * _king_safety_score(board, color, phase_frac)

    score = mg_score * phase_frac + eg_score * (1 - phase_frac)
    score += 8 if board.turn == chess.WHITE else -8  # tempo

    return round(score) if board.turn == chess.WHITE else -round(score)


def _corr_key(board):
    # Pawn structure (exact bitboards, not a reduced hash, so this never
    # collides) plus side to move. Positions sharing a pawn skeleton tend to
    # share the same evaluation blind spots -- closed structures, fortresses,
    # opposite-colour-bishop drawishness -- which is exactly what correction
    # history is meant to catch.
    return (board.turn,
            board.pieces_mask(chess.PAWN, chess.WHITE),
            board.pieces_mask(chess.PAWN, chess.BLACK))


def _corrected_eval(board, raw_eval):
    return raw_eval + correction_history.get(_corr_key(board), 0) // CORR_HIST_SCALE


def _update_correction_history(board, depth, raw_eval, search_score):
    key = _corr_key(board)
    diff = (search_score - raw_eval) * CORR_HIST_SCALE
    bonus = max(-CORR_HIST_MAX, min(CORR_HIST_MAX, diff * depth // 8))
    old = correction_history.get(key, 0)
    # History-gravity update: pulls toward the new sample, harder when the
    # existing estimate and the new one disagree, self-limiting so a single
    # noisy result can't swing the entry outside CORR_HIST_MAX.
    updated = old + bonus - old * abs(bonus) // CORR_HIST_MAX
    correction_history[key] = max(-CORR_HIST_MAX, min(CORR_HIST_MAX, updated))
    if len(correction_history) > CORR_HIST_MAX_ENTRIES:
        correction_history.clear()


# ---------------------------------------------------------------------------
# Move ordering
# ---------------------------------------------------------------------------

def _victim_value(board, move):
    if board.is_en_passant(move):
        return MG_VALUE[chess.PAWN]
    victim = board.piece_type_at(move.to_square)
    return MG_VALUE[victim] if victim else 0


def order_moves(board, moves, tt_move, ply, color):
    killer_a, killer_b = killer_moves[ply] if ply < len(killer_moves) else (None, None)
    scored = []
    for move in moves:
        if tt_move is not None and move == tt_move:
            score = 1_000_000
        elif board.is_capture(move):
            attacker = board.piece_type_at(move.from_square)
            score = 100_000 + _victim_value(board, move) * 16 - MG_VALUE[attacker]
        elif move.promotion == chess.QUEEN:
            score = 95_000
        elif move == killer_a:
            score = 90_000
        elif move == killer_b:
            score = 89_000
        else:
            score = history_table.get((color, move.from_square, move.to_square), 0)
        scored.append((score, move))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [m for _, m in scored]


def _record_killer(move, ply):
    if ply >= len(killer_moves):
        return
    a, b = killer_moves[ply]
    if move != a:
        killer_moves[ply] = (move, a)


# ---------------------------------------------------------------------------
# Repetition / draw bookkeeping
# ---------------------------------------------------------------------------

def _occurrences(key):
    return persistent_history.get(key, 0) + search_counts.get(key, 0)


def _push_search(board, move):
    board.push(move)
    key = chess.polyglot.zobrist_hash(board)
    search_counts[key] = search_counts.get(key, 0) + 1
    return key


def _pop_search(board, key):
    count = search_counts.get(key, 0) - 1
    if count <= 0:
        search_counts.pop(key, None)
    else:
        search_counts[key] = count
    board.pop()


# ---------------------------------------------------------------------------
# Quiescence search
# ---------------------------------------------------------------------------

def quiescence(board, alpha, beta, ply):
    _time_check()

    stand_pat = evaluate(board)
    if stand_pat >= beta:
        return stand_pat
    best = stand_pat
    if alpha < stand_pat:
        alpha = stand_pat

    moves = list(board.generate_legal_captures())
    for move in board.legal_moves:
        if move.promotion == chess.QUEEN and not board.is_capture(move):
            moves.append(move)
    if not moves:
        return best

    moves.sort(key=lambda m: _victim_value(board, m) * 16 - MG_VALUE[board.piece_type_at(m.from_square)],
               reverse=True)

    for move in moves:
        # Delta pruning: skip captures that can't plausibly close the gap to alpha.
        gain = _victim_value(board, move) + (MG_VALUE[chess.QUEEN] if move.promotion else 0)
        if stand_pat + gain + 150 < alpha:
            continue

        key = _push_search(board, move)
        try:
            score = -quiescence(board, -beta, -alpha, ply + 1)
        finally:
            _pop_search(board, key)

        if score > best:
            best = score
        if score > alpha:
            alpha = score
        if alpha >= beta:
            break

    return best


# ---------------------------------------------------------------------------
# Main search
# ---------------------------------------------------------------------------

def negamax(board, depth, alpha, beta, ply, allow_null=True):
    _time_check()

    if board.halfmove_clock >= 100 or board.is_insufficient_material():
        return 0

    key = chess.polyglot.zobrist_hash(board)
    if _occurrences(key) >= 3:
        return 0

    if depth <= 0:
        return quiescence(board, alpha, beta, ply)

    orig_alpha = alpha
    entry = TT.get(key)
    tt_move = None
    if entry is not None:
        tt_move = entry[3]
        if entry[0] >= depth:
            e_flag, e_value = entry[1], entry[2]
            if e_flag == TT_EXACT:
                return e_value
            if e_flag == TT_LOWER:
                alpha = max(alpha, e_value)
            elif e_flag == TT_UPPER:
                beta = min(beta, e_value)
            if alpha >= beta:
                return e_value

    in_check = board.is_check()

    # Reverse futility pruning: if we're already comfortably above beta on the
    # static eval alone, a full search is very unlikely to change that at low
    # depth. Skipped near mate scores since evaluate() isn't a mate score.
    # static_eval is corrected by correction_history (see _corrected_eval);
    # raw_eval is kept separate since that's what the correction is measured
    # against once the search score for this node comes back.
    raw_eval = None
    static_eval = None
    if not in_check and abs(beta) < MATE_SCORE - 1000:
        raw_eval = evaluate(board)
        static_eval = _corrected_eval(board, raw_eval)
        if depth <= 3 and static_eval - 85 * depth >= beta:
            return static_eval - 85 * depth

    if (allow_null and not in_check and depth >= 3
            and _has_non_pawn_material(board, board.turn)):
        board.push(chess.Move.null())
        null_key = chess.polyglot.zobrist_hash(board)
        search_counts[null_key] = search_counts.get(null_key, 0) + 1
        try:
            score = -negamax(board, depth - 1 - NULL_MOVE_R, -beta, -beta + 1, ply + 1, allow_null=False)
        finally:
            c = search_counts.get(null_key, 0) - 1
            if c <= 0:
                search_counts.pop(null_key, None)
            else:
                search_counts[null_key] = c
            board.pop()
        if score >= beta:
            return score

    moves = order_moves(board, list(board.legal_moves), tt_move, ply, board.turn)
    if not moves:
        return -(MATE_SCORE - ply) if in_check else 0

    best_score = -INF
    best_move = None

    # Futility pruning: at shallow depth, a quiet move that can't plausibly
    # reach alpha even with a generous margin isn't worth a full recursive
    # search. Never applied to the first (best-ordered) move, so best_move
    # is always set from a fully-searched candidate.
    futile = not in_check and depth <= 2 and static_eval is not None and abs(alpha) < MATE_SCORE - 1000
    futility_margin = 120 * depth

    for i, move in enumerate(moves):
        is_capture = board.is_capture(move)
        gives_check = board.gives_check(move)
        extension = 1 if in_check else 0

        if (futile and i > 0 and not is_capture and move.promotion is None
                and not gives_check and static_eval + futility_margin <= alpha):
            continue

        reduction = 0
        if (depth >= 3 and i >= 3 and not is_capture and not in_check
                and move.promotion is None and not gives_check):
            reduction = 2 if i >= 8 else 1

        key_child = _push_search(board, move)
        try:
            new_depth = depth - 1 + extension - reduction
            if i == 0:
                score = -negamax(board, new_depth, -beta, -alpha, ply + 1)
            else:
                score = -negamax(board, new_depth, -alpha - 1, -alpha, ply + 1)
                if alpha < score < beta:
                    score = -negamax(board, depth - 1 + extension, -beta, -alpha, ply + 1)
        finally:
            _pop_search(board, key_child)

        if score > best_score:
            best_score, best_move = score, move
        if score > alpha:
            alpha = score
        if alpha >= beta:
            if not is_capture:
                _record_killer(move, ply)
                history_table[(board.turn, move.from_square, move.to_square)] = (
                    history_table.get((board.turn, move.from_square, move.to_square), 0) + depth * depth)
            break

    # Only quiet-best-move results teach correction history anything useful:
    # a capture's score is dominated by the material it wins or loses, which
    # has nothing to do with whether the *positional* static eval was biased.
    if raw_eval is not None and abs(best_score) < MATE_SCORE - 1000 and not board.is_capture(best_move):
        _update_correction_history(board, depth, raw_eval, best_score)

    if len(TT) > TT_MAX_ENTRIES:
        TT.clear()
    if best_score <= orig_alpha:
        flag = TT_UPPER
    elif best_score >= beta:
        flag = TT_LOWER
    else:
        flag = TT_EXACT
    TT[key] = (depth, flag, best_score, best_move)

    return best_score


# ---------------------------------------------------------------------------
# Root driver
# ---------------------------------------------------------------------------

def root_search(board, depth, prev_best, alpha, beta):
    moves = order_moves(board, list(board.legal_moves), prev_best, 0, board.turn)
    best_move = moves[0]
    best_score = -INF

    for i, move in enumerate(moves):
        key = _push_search(board, move)
        try:
            if i == 0:
                score = -negamax(board, depth - 1, -beta, -alpha, 1)
            else:
                score = -negamax(board, depth - 1, -alpha - 1, -alpha, 1)
                if alpha < score < beta:
                    score = -negamax(board, depth - 1, -beta, -alpha, 1)
        finally:
            _pop_search(board, key)

        if score > best_score:
            best_score, best_move = score, move
        if score > alpha:
            alpha = score

    return best_move, best_score


def _time_budget_ms(time_left_ms):
    increment_ms = 500
    budget = time_left_ms / 30 + increment_ms * 0.6
    budget = min(budget, time_left_ms * 0.30)
    if time_left_ms < 3000:
        budget = min(budget, max(20, time_left_ms * 0.08))
    budget = max(budget, 20)
    budget = min(budget, max(time_left_ms - 150, 20))  # always keep a safety margin
    return budget


def _search(board, time_left_ms):
    global deadline, nodes, search_counts, killer_moves

    root_key = chess.polyglot.zobrist_hash(board)
    persistent_history[root_key] = persistent_history.get(root_key, 0) + 1

    legal = list(board.legal_moves)
    if len(legal) == 1:
        return legal[0]

    search_counts = {}
    killer_moves[:] = [(None, None) for _ in range(len(killer_moves))]
    nodes = 0

    budget_s = _time_budget_ms(time_left_ms) / 1000.0
    start = time.monotonic()
    deadline = start + budget_s

    best_move = legal[0]
    best_score = 0
    depth = 1
    last_iter_time = 0.0

    while depth <= MAX_DEPTH:
        iter_start = time.monotonic()
        window = 50 if depth >= 3 else None
        alpha0, beta0 = (best_score - window, best_score + window) if window else (-INF, INF)
        try:
            move, score = root_search(board, depth, best_move, alpha0, beta0)
            if window and (score <= alpha0 or score >= beta0):
                move, score = root_search(board, depth, best_move, -INF, INF)
        except TimeUp:
            break

        best_move, best_score = move, score
        last_iter_time = time.monotonic() - iter_start

        if time.monotonic() + last_iter_time * 4 > deadline:
            break
        if abs(best_score) > MATE_SCORE - 1000:
            break
        depth += 1

    return best_move


# ---------------------------------------------------------------------------
# Syzygy tablebase probing
#
# The FEN alone never carries enough pieces to reach these tables mid-game
# except in the endgame, which is exactly where they matter: below the
# shipped piece count, the result is game-theoretically solved, and no
# search depth can improve on it. Coverage is the complete 3- and 4-piece
# sets plus a hand-picked subset of 5-piece classes -- see tb/REPORT.md for
# exactly which, and how this integration's three known bugs (silently
# skipping the mirrored material key, answering a "win" that actually
# requires an uncovered promotion, and reading is_zeroing after the push
# instead of before) were found and fixed.
# ---------------------------------------------------------------------------

_TB_CANDIDATE_DIRS = [
    os.path.dirname(os.path.abspath(__file__)),                              # flat zip layout (shipped)
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "tb", "syzygy"),  # local dev layout
]


def _resolve_syzygy_dir():
    override = os.environ.get("AICHESSATHON_SYZYGY_PATH")
    if override:
        return override
    for candidate in _TB_CANDIDATE_DIRS:
        try:
            if os.path.isdir(candidate) and any(f.endswith(".rtbw") for f in os.listdir(candidate)):
                return candidate
        except OSError:
            continue
    return _TB_CANDIDATE_DIRS[0]


SYZYGY_DIR = _resolve_syzygy_dir()
_TB_ABSOLUTE_MAX_PIECES = 5

_tb_loaded = False
_tb = None
_tb_covered = set()
_tb_max_pieces = 0


def _tb_load():
    global _tb_loaded, _tb, _tb_covered, _tb_max_pieces
    if _tb_loaded:
        return
    _tb_loaded = True  # set first: a failed load must not be retried per-probe
    if not os.path.isdir(SYZYGY_DIR):
        return
    try:
        tb = chess.syzygy.open_tablebase(SYZYGY_DIR)
    except Exception:
        return
    # Read coverage off the loaded object rather than filenames: python-chess
    # registers each table under both its key and its mirrored key ("KQvKB"
    # and "KBvKQ"), matching whichever calc_key() hands back depending on
    # which colour is the stronger side. Parsing filenames alone silently
    # misses the mirrored half and disables the tablebase whenever White
    # happens to be the weaker side.
    try:
        covered = set(tb.wdl)
    except Exception:
        covered = set()
    if not covered:
        try:
            tb.close()
        except Exception:
            pass
        return
    biggest = max(len(k) - k.count("v") for k in covered)
    _tb = tb
    _tb_covered = covered
    _tb_max_pieces = min(biggest, _TB_ABSOLUTE_MAX_PIECES)


def _tb_coverable(board):
    if _tb is None:
        return False
    if chess.popcount(board.occupied) > _tb_max_pieces:
        return False
    # Syzygy tables assume no castling rights remain.
    if board.has_castling_rights(chess.WHITE) or board.has_castling_rights(chess.BLACK):
        return False
    try:
        return chess.syzygy.calc_key(board) in _tb_covered
    except Exception:
        return False


def _tb_child_score(board, move):
    """Sort key for one root move, bigger is better for the side to move in
    `board`. (wdl, mate_now, zeroing_pref, progress_pref, dtz_pref) -- wdl is
    the only term correctness depends on; the rest only break ties between
    moves that already reach the same result.
    """
    # Must be read before the push: is_zeroing() inspects whatever position
    # the board is currently in, so after a push it reports on the wrong one.
    zeroing = board.is_zeroing(move)
    board.push(move)
    try:
        if board.is_checkmate():
            return (2, 1, 1, 1, 0)
        if board.is_stalemate() or board.is_insufficient_material():
            return (0, 0, 0, 0, 0)
        try:
            wdl = -_tb.probe_wdl(board)
        except Exception:
            return None
        repeating = board.is_repetition(2)
        if wdl > 0:
            zeroing_pref = 1 if zeroing else 0
            progress_pref = 0 if repeating else 1
        elif wdl < 0:
            zeroing_pref = 0 if zeroing else 1
            progress_pref = 1 if repeating else 0
        else:
            zeroing_pref = 0
            progress_pref = 1 if repeating else 0
        dtz_pref = 0
        try:
            child_dtz = _tb.probe_dtz(board)
        except Exception:
            child_dtz = None
        if child_dtz is not None:
            magnitude = abs(child_dtz)
            if wdl > 0:
                dtz_pref = -magnitude
            elif wdl < 0:
                dtz_pref = magnitude
        return (wdl, 0, zeroing_pref, progress_pref, dtz_pref)
    finally:
        board.pop()


def best_tb_move(board):
    """A game-theoretically optimal move under the shipped tables, or None to
    mean "fall back to normal search" (not an error). Never raises, never
    mutates `board`.
    """
    try:
        _tb_load()
        if _tb is None:
            return None
        if board.is_game_over(claim_draw=False):
            return None
        if not _tb_coverable(board):
            return None
        legal = list(board.legal_moves)
        if not legal:
            return None
        best_move = None
        best_key = None
        scored = 0
        for move in legal:
            key = _tb_child_score(board, move)
            if key is None:
                continue
            scored += 1
            if best_key is None or key > best_key:
                best_key, best_move = key, move
        if best_key is None:
            return None
        # A promotion can leave coverage (it changes the material class
        # rather than just shrinking it). If any legal move is unprobeable,
        # its true value is unknown and might be the only move that holds
        # the result -- answering anyway on the theory that "nothing beats a
        # visible win" is wrong when the actual win requires the invisible
        # promotion. Bail out and let search promote instead; it's good at
        # that, and coverage only lapses once a pawn reaches the 7th rank.
        if scored != len(legal):
            return None
        return best_move
    except Exception:
        return None


def get_move(fen: str, time_left_ms: int) -> str:
    try:
        board = chess.Board(fen)
        tb_move = best_tb_move(board)
        if tb_move is not None:
            return tb_move.uci()
        move = _search(board, time_left_ms)
        return move.uci()
    except Exception:
        if _DEBUG:
            raise
        try:
            board = chess.Board(fen)
            moves = list(board.legal_moves)
            if moves:
                return random.choice(moves).uci()
        except Exception:
            pass
        return "0000"
