"""Full search + evaluation for the fastcore bitboard core, entirely inside
numba's nopython region.

This is the second tier of the fastcore work. `bitboard.py` supplies validated
move generation; this module puts negamax/PVS, the transposition table, move
ordering, quiescence and evaluation on top of it -- all jitted, so a whole
subtree is searched without ever returning to the Python interpreter. That is
the only way to realise the ~87x movegen speedup as actual search throughput
(a movegen-only swap is capped near 2x by Amdahl).

Evaluation deliberately mirrors `agent.py` term-for-term (material, tapered
PSTs, mobility, pawn structure, king safety, bishop pair, rook files, tempo)
so a head-to-head match isolates the speed effect rather than conflating it
with an evaluation change. Intentional deviations are documented at evaluate().

Everything that would be a Python dict in agent.py is a flat numpy array here:
the TT is open-addressed over parallel arrays, killers are a uint32 table,
history is int32[2][64][64], and repetition detection scans a hash ring.
"""

import time

import numpy as np
import numba as nb
from numba import njit, objmode

from .tables import (
    WHITE, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING,
    BB_BASE, OCC_W, OCC_ALL, SIDE, EP_SQ, HALFMOVE, ZOBRIST, MB_BASE, EMPTY,
    KNIGHT_ATT, KING_ATT, PAWN_ATT, ZOB_SIDE, ZOB_EP_FILE,
    U_EP, U_HALFMOVE, U_ZOBRIST, F_EP, RANK_1, RANK_8,
    NOT_FILE_A, NOT_FILE_H,
)
from .bitboard import (
    lsb_index, popcount, sqbb, bishop_attacks, rook_attacks, queen_attacks,
    in_check, gen_pseudo, make_move, unmake_move,
    MAX_MOVES, MAX_PLY, JIT,
)

# ---------------------------------------------------------------- constants

INF = 1 << 30
MATE_SCORE = 100_000
MAX_DEPTH = 64
NULL_MOVE_R = 2

TT_EXACT, TT_LOWER, TT_UPPER = 0, 1, 2
TT_BITS = 22                       # 4.19M entries, ~80MB across the arrays
TT_SIZE = 1 << TT_BITS
TT_MASK = np.uint64(TT_SIZE - 1)

C_NODES = 0
C_STOP = 1
CTL_LEN = 8

HIST_LEN = MAX_PLY + 1024

_ZERO = np.uint64(0)
_ONE = np.uint64(1)

# --------------------------------------------------------------- evaluation
# Values and piece-square formulas copied term-for-term from agent.py, with
# piece indices remapped from python-chess's 1..6 to fastcore's 0..5.

MG_VALUE = np.array([82, 337, 365, 477, 1025, 0], dtype=np.int32)
EG_VALUE = np.array([94, 281, 297, 512, 936, 0], dtype=np.int32)
PHASE_W = np.array([0, 1, 1, 2, 4, 0], dtype=np.int32)
MAX_PHASE = 24


def _build_pst():
    mg = np.zeros((6, 64), dtype=np.int32)
    eg = np.zeros((6, 64), dtype=np.int32)
    for sq in range(64):
        file, rank = sq & 7, sq >> 3
        dist = abs(3.5 - file) + abs(3.5 - rank)
        mg[KNIGHT, sq] = round(24 - 6 * dist)
        eg[KNIGHT, sq] = round(20 - 5 * dist)
        mg[BISHOP, sq] = round(14 - 3 * dist)
        eg[BISHOP, sq] = round(10 - 3 * dist)
        mg[QUEEN, sq] = round(6 - 1.5 * dist)
        eg[QUEEN, sq] = round(8 - 2 * dist)
        mg[ROOK, sq] = round(4 - abs(3.5 - file) * 2)
        eg[ROOK, sq] = 0
        center_file_bonus = 6 - abs(3.5 - file) * 2
        mg[PAWN, sq] = round(rank * 5 + center_file_bonus)
        eg[PAWN, sq] = round(rank * 10)
        mg[KING, sq] = round(-dist * 6 + (10 if rank == 0 else 0))
        eg[KING, sq] = round(16 - 5 * dist)
    return mg, eg


MG_PST, EG_PST = _build_pst()

_fm = np.zeros(8, dtype=np.uint64)
for _f in range(8):
    _m = 0
    for _r in range(8):
        _m |= 1 << (_r * 8 + _f)
    _fm[_f] = _m
FILE_MASK = _fm

# NOTE: agent.py builds ADJACENT_FILE_MASKS as
#   FILE_MASKS[max(f-1,0)] | FILE_MASKS[min(f+1,7)]
# so for the a- and h-files the mask includes the pawn's OWN file, meaning an
# a-file or h-file pawn is never counted as isolated. That is a quirk in the
# current engine, replicated exactly here: the point of this port is to isolate
# the speed effect, not to change evaluation behaviour.
_afm = np.zeros(8, dtype=np.uint64)
for _f in range(8):
    _afm[_f] = _fm[max(_f - 1, 0)] | _fm[min(_f + 1, 7)]
ADJ_FILE_MASK = _afm

_pm = np.zeros((2, 64), dtype=np.uint64)
for _c in range(2):
    for _sq in range(64):
        _ff0, _rr0 = _sq & 7, _sq >> 3
        _acc = 0
        _rng = range(_rr0 + 1, 8) if _c == WHITE else range(0, _rr0)
        for _ff in (_ff0 - 1, _ff0, _ff0 + 1):
            if 0 <= _ff <= 7:
                for _rr in _rng:
                    _acc |= 1 << (_rr * 8 + _ff)
        _pm[_c, _sq] = _acc
PASSED_MASK = _pm

LIGHT_SQUARES = np.uint64(0x55AA55AA55AA55AA)


@njit(nb.int32(nb.uint64[:]), **JIT)
def game_phase(st):
    phase = 0
    for c in range(2):
        for pt in (KNIGHT, BISHOP, ROOK, QUEEN):
            phase += PHASE_W[pt] * popcount(st[BB_BASE + c * 6 + pt])
    if phase > MAX_PHASE:
        phase = MAX_PHASE
    return np.int32(phase)


@njit(nb.boolean(nb.uint64[:]), **JIT)
def insufficient_material(st):
    """Approximates python-chess: K/K, K+minor/K, K+B/K+B same colour."""
    if (st[BB_BASE + PAWN] | st[BB_BASE + 6 + PAWN]
            | st[BB_BASE + ROOK] | st[BB_BASE + 6 + ROOK]
            | st[BB_BASE + QUEEN] | st[BB_BASE + 6 + QUEEN]) != _ZERO:
        return False
    wn = popcount(st[BB_BASE + KNIGHT])
    wb = popcount(st[BB_BASE + BISHOP])
    bn = popcount(st[BB_BASE + 6 + KNIGHT])
    bb2 = popcount(st[BB_BASE + 6 + BISHOP])
    w = wn + wb
    b = bn + bb2
    if w == 0 and b == 0:
        return True
    if w <= 1 and b == 0:
        return True
    if b <= 1 and w == 0:
        return True
    if w == 1 and b == 1 and wb == 1 and bb2 == 1:
        wl = (st[BB_BASE + BISHOP] & LIGHT_SQUARES) != _ZERO
        bl = (st[BB_BASE + 6 + BISHOP] & LIGHT_SQUARES) != _ZERO
        return wl == bl
    return False


@njit(nb.boolean(nb.uint64[:], nb.int64), **JIT)
def has_non_pawn_material(st, color):
    base = BB_BASE + color * 6
    return (st[base + KNIGHT] | st[base + BISHOP]
            | st[base + ROOK] | st[base + QUEEN]) != _ZERO


@njit(nb.int32(nb.uint64[:], nb.int64, nb.uint64, nb.uint64), **JIT)
def pawn_structure(st, color, pawns, enemy_pawns):
    score = 0
    b = pawns
    while b:
        sq = lsb_index(b)
        b &= b - _ONE
        f = sq & 7
        r = sq >> 3
        if popcount(pawns & FILE_MASK[f]) > 1:
            score -= 12
        if (pawns & ADJ_FILE_MASK[f]) == _ZERO:
            score -= 10
        if (enemy_pawns & PASSED_MASK[color, sq]) == _ZERO:
            advance = r if color == WHITE else 7 - r
            score += 8 + advance * 6
    return np.int32(score)


@njit(nb.float64(nb.uint64[:], nb.int64, nb.float64), **JIT)
def king_safety(st, color, phase_frac):
    kbb = st[BB_BASE + color * 6 + KING]
    if kbb == _ZERO:
        return 0.0
    ksq = lsb_index(kbb)
    f = ksq & 7
    r = ksq >> 3
    own_pawns = st[BB_BASE + color * 6 + PAWN]
    shield = 0
    sr = r + 1 if color == WHITE else r - 1
    if 0 <= sr <= 7:
        for ff in range(f - 1, f + 2):
            if 0 <= ff <= 7:
                if own_pawns & sqbb(sr * 8 + ff):
                    shield += 1
    score = shield * 10
    all_pawns = st[BB_BASE + PAWN] | st[BB_BASE + 6 + PAWN]
    if (all_pawns & FILE_MASK[f]) == _ZERO:
        score -= 25
    return np.float64(score) * phase_frac


@njit(nb.int32(nb.uint64[:]), **JIT)
def evaluate(st):
    """Static evaluation from the side-to-move's point of view.

    Intentional deviation from agent.py's evaluate(): no is_checkmate() /
    is_stalemate() probe. agent.py pays a full legal-move generation on EVERY
    eval call so it can return -MATE_SCORE at mate. Here the search detects
    mate/stalemate at nodes with no legal moves (the standard arrangement), so
    quiescence does not pay movegen per leaf. This is a deliberate speed
    decision and is the main reason the two engines' scores can differ at
    terminal nodes.
    """
    phase = game_phase(st)
    phase_frac = np.float64(phase) / np.float64(MAX_PHASE)

    mg = 0.0
    eg = 0.0
    occ = st[OCC_ALL]

    for color in range(2):
        sign = 1.0 if color == WHITE else -1.0
        base = BB_BASE + color * 6

        for pt in range(6):
            b = st[base + pt]
            while b:
                sq = lsb_index(b)
                b &= b - _ONE
                psq = sq if color == WHITE else (sq ^ 56)
                mg += sign * (MG_VALUE[pt] + MG_PST[pt, psq])
                eg += sign * (EG_VALUE[pt] + EG_PST[pt, psq])
                if pt != KING:
                    if pt == PAWN:
                        att = PAWN_ATT[color, sq]
                    elif pt == KNIGHT:
                        att = KNIGHT_ATT[sq]
                    elif pt == BISHOP:
                        att = bishop_attacks(sq, occ)
                    elif pt == ROOK:
                        att = rook_attacks(sq, occ)
                    else:
                        att = queen_attacks(sq, occ)
                    m = popcount(att)
                    if m > 8:
                        m = 8
                    mg += sign * m * 2

        pawns = st[base + PAWN]
        enemy_pawns = st[BB_BASE + (1 - color) * 6 + PAWN]
        if pawns:
            s = np.float64(pawn_structure(st, color, pawns, enemy_pawns))
            mg += sign * s
            eg += sign * s

        if popcount(st[base + BISHOP]) >= 2:
            mg += sign * 30.0
            eg += sign * 40.0

        b = st[base + ROOK]
        while b:
            rsq = lsb_index(b)
            b &= b - _ONE
            f = rsq & 7
            if (pawns & FILE_MASK[f]) == _ZERO:
                bonus = 20.0 if (enemy_pawns & FILE_MASK[f]) else 30.0
                mg += sign * bonus
                eg += sign * bonus

        mg += sign * king_safety(st, color, phase_frac)

    score = mg * phase_frac + eg * (1.0 - phase_frac)
    white_to_move = np.int64(st[SIDE]) == WHITE
    score += 8.0 if white_to_move else -8.0
    r = np.int32(round(score))
    return r if white_to_move else np.int32(-r)


# ------------------------------------------------------------- null moves

@njit(nb.void(nb.uint64[:], nb.uint64[:, :], nb.int64), **JIT)
def make_null(st, undo, ply):
    undo[ply, U_EP] = st[EP_SQ]
    undo[ply, U_ZOBRIST] = st[ZOBRIST]
    undo[ply, U_HALFMOVE] = st[HALFMOVE]
    ep = np.int64(st[EP_SQ])
    if ep != 64:
        st[ZOBRIST] ^= ZOB_EP_FILE[ep & 7]
    st[EP_SQ] = np.uint64(64)
    st[SIDE] = np.uint64(1 - np.int64(st[SIDE]))
    st[ZOBRIST] ^= ZOB_SIDE
    st[HALFMOVE] = st[HALFMOVE] + _ONE


@njit(nb.void(nb.uint64[:], nb.uint64[:, :], nb.int64), **JIT)
def unmake_null(st, undo, ply):
    st[EP_SQ] = undo[ply, U_EP]
    st[ZOBRIST] = undo[ply, U_ZOBRIST]
    st[HALFMOVE] = undo[ply, U_HALFMOVE]
    st[SIDE] = np.uint64(1 - np.int64(st[SIDE]))


# ------------------------------------------------------ tactical move gen

@njit(nb.int64(nb.uint64[:], nb.uint32[:, :], nb.int64), **JIT)
def gen_pseudo_tactical(st, moves, ply):
    """Captures (incl. en passant) and ALL promotions.

    test_engine.py asserts this is exactly the subset of gen_pseudo() whose
    moves are captures or promotions, so it cannot silently diverge from the
    already-validated full generator.
    """
    n = 0
    side = np.int64(st[SIDE])
    them = 1 - side
    base = side * 6
    occ = st[OCC_ALL]
    opp = st[OCC_W + them]

    pawns = st[BB_BASE + base + PAWN]
    if side == WHITE:
        promo_rank = RANK_8
        push1 = (pawns << np.uint64(8)) & ~occ & promo_rank
        capL = (pawns << np.uint64(7)) & NOT_FILE_H & opp
        capR = (pawns << np.uint64(9)) & NOT_FILE_A & opp
        d1 = 8
        dL = 7
        dR = 9
    else:
        promo_rank = RANK_1
        push1 = (pawns >> np.uint64(8)) & ~occ & promo_rank
        capL = (pawns >> np.uint64(9)) & NOT_FILE_H & opp
        capR = (pawns >> np.uint64(7)) & NOT_FILE_A & opp
        d1 = -8
        dL = -9
        dR = -7

    b = push1
    while b:
        to = lsb_index(b)
        b &= b - _ONE
        frm = to - d1
        moves[ply, n] = np.uint32(frm | (to << 6) | (QUEEN << 12)); n += 1
        moves[ply, n] = np.uint32(frm | (to << 6) | (ROOK << 12)); n += 1
        moves[ply, n] = np.uint32(frm | (to << 6) | (BISHOP << 12)); n += 1
        moves[ply, n] = np.uint32(frm | (to << 6) | (KNIGHT << 12)); n += 1

    for which in range(2):
        b = capL if which == 0 else capR
        d = dL if which == 0 else dR
        while b:
            to = lsb_index(b)
            b &= b - _ONE
            frm = to - d
            if sqbb(to) & promo_rank:
                moves[ply, n] = np.uint32(frm | (to << 6) | (QUEEN << 12)); n += 1
                moves[ply, n] = np.uint32(frm | (to << 6) | (ROOK << 12)); n += 1
                moves[ply, n] = np.uint32(frm | (to << 6) | (BISHOP << 12)); n += 1
                moves[ply, n] = np.uint32(frm | (to << 6) | (KNIGHT << 12)); n += 1
            else:
                moves[ply, n] = np.uint32(frm | (to << 6)); n += 1

    ep = np.int64(st[EP_SQ])
    if ep != 64:
        ep_rank = ep >> 3
        if (ep_rank == 5) if side == WHITE else (ep_rank == 2):
            capsq = ep - 8 if side == WHITE else ep + 8
            if st[BB_BASE + them * 6 + PAWN] & sqbb(capsq):
                srcs = PAWN_ATT[them, ep] & pawns
                while srcs:
                    frm = lsb_index(srcs)
                    srcs &= srcs - _ONE
                    moves[ply, n] = np.uint32(frm | (ep << 6) | (F_EP << 15)); n += 1

    for pt in (KNIGHT, BISHOP, ROOK, QUEEN, KING):
        b = st[BB_BASE + base + pt]
        while b:
            frm = lsb_index(b)
            b &= b - _ONE
            if pt == KNIGHT:
                t = KNIGHT_ATT[frm]
            elif pt == BISHOP:
                t = bishop_attacks(frm, occ)
            elif pt == ROOK:
                t = rook_attacks(frm, occ)
            elif pt == QUEEN:
                t = queen_attacks(frm, occ)
            else:
                t = KING_ATT[frm]
            t &= opp
            while t:
                to = lsb_index(t)
                t &= t - _ONE
                moves[ply, n] = np.uint32(frm | (to << 6)); n += 1
    return n


# ---------------------------------------------------------------- TT access

@njit(nb.void(nb.uint64[:], nb.int16[:], nb.uint8[:], nb.int32[:], nb.uint32[:],
              nb.uint64, nb.int64, nb.int64, nb.int64, nb.uint32), **JIT)
def tt_store(tt_key, tt_depth, tt_flag, tt_val, tt_move, key, depth, flag, value, mv):
    idx = np.int64(key & TT_MASK)
    if tt_key[idx] == key and tt_depth[idx] > depth:
        if tt_move[idx] == 0 and mv != 0:
            tt_move[idx] = mv
        return
    tt_key[idx] = key
    tt_depth[idx] = np.int16(depth)
    tt_flag[idx] = np.uint8(flag)
    tt_val[idx] = np.int32(value)
    tt_move[idx] = mv


# ------------------------------------------------------------- repetition

@njit(nb.int64(nb.uint64[:], nb.int64, nb.uint64, nb.int64), **JIT)
def count_reps(hist, hist_len, key, halfmove):
    """Occurrences of `key` within the last `halfmove` positions (inclusive).

    Positions before the last irreversible move cannot repeat, so the scan is
    bounded by the halfmove clock rather than by the whole game.
    """
    n = 0
    lim = hist_len - 1 - halfmove
    if lim < 0:
        lim = 0
    i = hist_len - 1
    while i >= lim:
        if hist[i] == key:
            n += 1
        i -= 1
    return n


# ------------------------------------------------------------- time check

@njit(nb.boolean(nb.int64[:], nb.float64[:]), **JIT)
def time_up(ctl, tctl):
    ctl[C_NODES] += 1
    if (ctl[C_NODES] & 2047) == 0:
        with objmode(t='f8'):
            t = time.monotonic()
        if t > tctl[0]:
            ctl[C_STOP] = 1
    return ctl[C_STOP] != 0


# ------------------------------------------------------------- quiescence

@njit(nb.int32(nb.uint64[:], nb.int32, nb.int32, nb.int64,
               nb.uint32[:, :], nb.int32[:, :], nb.uint64[:, :],
               nb.int64[:], nb.float64[:]), **JIT)
def quiescence(st, alpha, beta, ply, moves, mscores, undo, ctl, tctl):
    if time_up(ctl, tctl):
        return 0
    if ply >= MAX_PLY - 4:
        return evaluate(st)

    stand_pat = evaluate(st)
    if stand_pat >= beta:
        return stand_pat
    best = stand_pat
    if alpha < stand_pat:
        alpha = stand_pat

    n = gen_pseudo_tactical(st, moves, ply)
    if n == 0:
        return best

    side = np.int64(st[SIDE])
    for i in range(n):
        m = np.int64(moves[ply, i])
        frm = m & 63
        to = (m >> 6) & 63
        promo = (m >> 12) & 7
        flag = (m >> 15) & 7
        if flag == F_EP:
            victim = np.int64(MG_VALUE[PAWN])
        else:
            tgt = np.int64(st[MB_BASE + to])
            victim = np.int64(MG_VALUE[tgt % 6]) if tgt != EMPTY else np.int64(0)
        attacker = np.int64(MG_VALUE[np.int64(st[MB_BASE + frm]) % 6])
        s = victim * 16 - attacker
        if promo == QUEEN:
            s += 800
        mscores[ply, i] = np.int32(s)

    for i in range(n):
        bi = i
        for j in range(i + 1, n):
            if mscores[ply, j] > mscores[ply, bi]:
                bi = j
        if bi != i:
            ts = mscores[ply, i]
            mscores[ply, i] = mscores[ply, bi]
            mscores[ply, bi] = ts
            tm = moves[ply, i]
            moves[ply, i] = moves[ply, bi]
            moves[ply, bi] = tm

        mv = moves[ply, i]
        m = np.int64(mv)
        to = (m >> 6) & 63
        promo = (m >> 12) & 7
        flag = (m >> 15) & 7

        tgt = np.int64(st[MB_BASE + to])
        is_cap = (flag == F_EP) or (tgt != EMPTY)
        # captures and queen promotions only, matching agent.py's quiescence
        if (not is_cap) and promo != QUEEN:
            continue

        if flag == F_EP:
            victim = np.int64(MG_VALUE[PAWN])
        else:
            victim = np.int64(MG_VALUE[tgt % 6]) if tgt != EMPTY else np.int64(0)
        gain = victim + (np.int64(MG_VALUE[QUEEN]) if promo != 0 else np.int64(0))
        if stand_pat + gain + 150 < alpha:
            continue

        make_move(st, mv, undo, ply)
        if in_check(st, side):
            unmake_move(st, mv, undo, ply)
            continue
        score = -quiescence(st, -beta, -alpha, ply + 1, moves, mscores, undo, ctl, tctl)
        unmake_move(st, mv, undo, ply)

        if ctl[C_STOP] != 0:
            return 0
        if score > best:
            best = score
        if score > alpha:
            alpha = score
        if alpha >= beta:
            break
    return best


# ------------------------------------------------------------------ negamax

@njit(nb.int32(nb.uint64[:], nb.int64, nb.int32, nb.int32, nb.int64, nb.boolean,
               nb.uint32[:, :], nb.int32[:, :], nb.uint64[:, :],
               nb.uint64[:], nb.int16[:], nb.uint8[:], nb.int32[:], nb.uint32[:],
               nb.uint32[:, :], nb.int32[:, :, :],
               nb.uint64[:], nb.int64, nb.int64[:], nb.float64[:]), **JIT)
def negamax(st, depth, alpha, beta, ply, allow_null,
            moves, mscores, undo, tt_key, tt_depth, tt_flag, tt_val, tt_move,
            killers, history, hist, hist_len, ctl, tctl):
    if time_up(ctl, tctl):
        return 0

    if np.int64(st[HALFMOVE]) >= 100 or insufficient_material(st):
        return 0

    key = st[ZOBRIST]
    if count_reps(hist, hist_len, key, np.int64(st[HALFMOVE])) >= 3:
        return 0

    if depth <= 0:
        return quiescence(st, alpha, beta, ply, moves, mscores, undo, ctl, tctl)

    if ply >= MAX_PLY - 8 or hist_len >= HIST_LEN - 4:
        return evaluate(st)

    orig_alpha = alpha
    idx = np.int64(key & TT_MASK)
    ttm = np.uint32(0)
    if tt_key[idx] == key:
        ttm = tt_move[idx]
        if tt_depth[idx] >= depth:
            f = tt_flag[idx]
            v = tt_val[idx]
            if f == TT_EXACT:
                return v
            elif f == TT_LOWER:
                if v > alpha:
                    alpha = v
            else:
                if v < beta:
                    beta = v
            if alpha >= beta:
                return v

    side = np.int64(st[SIDE])
    checked = in_check(st, side)

    static_eval = np.int32(0)
    have_static = False
    if not checked and abs(beta) < MATE_SCORE - 1000:
        static_eval = evaluate(st)
        have_static = True
        if depth <= 3 and static_eval - 85 * depth >= beta:
            return np.int32(static_eval - 85 * depth)

    if allow_null and not checked and depth >= 3 and has_non_pawn_material(st, side):
        make_null(st, undo, ply)
        hist[hist_len] = st[ZOBRIST]
        score = -negamax(st, depth - 1 - NULL_MOVE_R, -beta, np.int32(-beta + 1),
                         ply + 1, False, moves, mscores, undo,
                         tt_key, tt_depth, tt_flag, tt_val, tt_move,
                         killers, history, hist, hist_len + 1, ctl, tctl)
        unmake_null(st, undo, ply)
        if ctl[C_STOP] != 0:
            return 0
        if score >= beta:
            return score

    n = gen_pseudo(st, moves, ply)

    k0 = killers[ply, 0]
    k1 = killers[ply, 1]
    for i in range(n):
        mv = moves[ply, i]
        m = np.int64(mv)
        frm = m & 63
        to = (m >> 6) & 63
        promo = (m >> 12) & 7
        flag = (m >> 15) & 7
        tgt = np.int64(st[MB_BASE + to])
        is_cap = (flag == F_EP) or (tgt != EMPTY)
        if ttm != 0 and mv == ttm:
            s = np.int64(1_000_000)
        elif is_cap:
            victim = np.int64(MG_VALUE[PAWN]) if flag == F_EP else np.int64(MG_VALUE[tgt % 6])
            attacker = np.int64(MG_VALUE[np.int64(st[MB_BASE + frm]) % 6])
            s = 100_000 + victim * 16 - attacker
        elif promo == QUEEN:
            s = np.int64(95_000)
        elif mv == k0:
            s = np.int64(90_000)
        elif mv == k1:
            s = np.int64(89_000)
        else:
            s = np.int64(history[side, frm, to])
        mscores[ply, i] = np.int32(s)

    best_score = np.int32(-INF)
    best_move = np.uint32(0)
    legal = 0

    futile = (not checked) and depth <= 2 and have_static and abs(alpha) < MATE_SCORE - 1000
    futility_margin = 120 * depth

    for i in range(n):
        bi = i
        for j in range(i + 1, n):
            if mscores[ply, j] > mscores[ply, bi]:
                bi = j
        if bi != i:
            ts = mscores[ply, i]
            mscores[ply, i] = mscores[ply, bi]
            mscores[ply, bi] = ts
            tm = moves[ply, i]
            moves[ply, i] = moves[ply, bi]
            moves[ply, bi] = tm

        mv = moves[ply, i]
        m = np.int64(mv)
        frm = m & 63
        to = (m >> 6) & 63
        promo = (m >> 12) & 7
        flag = (m >> 15) & 7
        tgt = np.int64(st[MB_BASE + to])
        is_cap = (flag == F_EP) or (tgt != EMPTY)

        make_move(st, mv, undo, ply)
        if in_check(st, side):
            unmake_move(st, mv, undo, ply)
            continue
        legal += 1
        gives_check = in_check(st, 1 - side)

        if (futile and legal > 1 and not is_cap and promo == 0 and not gives_check
                and static_eval + futility_margin <= alpha):
            unmake_move(st, mv, undo, ply)
            continue

        extension = 1 if checked else 0
        reduction = 0
        if (depth >= 3 and legal > 3 and not is_cap and not checked
                and promo == 0 and not gives_check):
            reduction = 2 if legal > 8 else 1

        hist[hist_len] = st[ZOBRIST]
        new_depth = depth - 1 + extension - reduction
        if legal == 1:
            score = -negamax(st, new_depth, -beta, -alpha, ply + 1, True,
                             moves, mscores, undo,
                             tt_key, tt_depth, tt_flag, tt_val, tt_move,
                             killers, history, hist, hist_len + 1, ctl, tctl)
        else:
            score = -negamax(st, new_depth, np.int32(-alpha - 1), -alpha, ply + 1, True,
                             moves, mscores, undo,
                             tt_key, tt_depth, tt_flag, tt_val, tt_move,
                             killers, history, hist, hist_len + 1, ctl, tctl)
            if alpha < score < beta:
                score = -negamax(st, depth - 1 + extension, -beta, -alpha, ply + 1, True,
                                 moves, mscores, undo,
                                 tt_key, tt_depth, tt_flag, tt_val, tt_move,
                                 killers, history, hist, hist_len + 1, ctl, tctl)
        unmake_move(st, mv, undo, ply)

        if ctl[C_STOP] != 0:
            return 0

        if score > best_score:
            best_score = score
            best_move = mv
        if score > alpha:
            alpha = score
        if alpha >= beta:
            if not is_cap:
                if mv != killers[ply, 0]:
                    killers[ply, 1] = killers[ply, 0]
                    killers[ply, 0] = mv
                h = np.int64(history[side, frm, to]) + np.int64(depth * depth)
                if h > (1 << 28):
                    h = 1 << 28
                history[side, frm, to] = np.int32(h)
            break

    if legal == 0:
        return np.int32(-(MATE_SCORE - ply)) if checked else np.int32(0)

    if best_score <= orig_alpha:
        flag_out = TT_UPPER
    elif best_score >= beta:
        flag_out = TT_LOWER
    else:
        flag_out = TT_EXACT
    tt_store(tt_key, tt_depth, tt_flag, tt_val, tt_move,
             key, depth, flag_out, np.int64(best_score), best_move)
    return best_score


# --------------------------------------------------------------- root search

@njit(nb.int64(nb.uint64[:], nb.int64, nb.uint32, nb.int32, nb.int32,
               nb.uint32[:, :], nb.int32[:, :], nb.uint64[:, :],
               nb.uint64[:], nb.int16[:], nb.uint8[:], nb.int32[:], nb.uint32[:],
               nb.uint32[:, :], nb.int32[:, :, :],
               nb.uint64[:], nb.int64, nb.int64[:], nb.float64[:], nb.int64[:]), **JIT)
def root_search(st, depth, prev_best, alpha, beta,
                moves, mscores, undo, tt_key, tt_depth, tt_flag, tt_val, tt_move,
                killers, history, hist, hist_len, ctl, tctl, out):
    """Searches the root. Writes best move into out[0], score into out[1];
    returns the number of legal root moves."""
    n = gen_pseudo(st, moves, 0)
    side = np.int64(st[SIDE])

    for i in range(n):
        mv = moves[0, i]
        m = np.int64(mv)
        frm = m & 63
        to = (m >> 6) & 63
        promo = (m >> 12) & 7
        flag = (m >> 15) & 7
        tgt = np.int64(st[MB_BASE + to])
        is_cap = (flag == F_EP) or (tgt != EMPTY)
        if prev_best != 0 and mv == prev_best:
            s = np.int64(1_000_000)
        elif is_cap:
            victim = np.int64(MG_VALUE[PAWN]) if flag == F_EP else np.int64(MG_VALUE[tgt % 6])
            attacker = np.int64(MG_VALUE[np.int64(st[MB_BASE + frm]) % 6])
            s = 100_000 + victim * 16 - attacker
        elif promo == QUEEN:
            s = np.int64(95_000)
        else:
            s = np.int64(history[side, frm, to])
        mscores[0, i] = np.int32(s)

    best_score = np.int32(-INF)
    best_move = np.uint32(0)
    legal = 0

    for i in range(n):
        bi = i
        for j in range(i + 1, n):
            if mscores[0, j] > mscores[0, bi]:
                bi = j
        if bi != i:
            ts = mscores[0, i]
            mscores[0, i] = mscores[0, bi]
            mscores[0, bi] = ts
            tm = moves[0, i]
            moves[0, i] = moves[0, bi]
            moves[0, bi] = tm

        mv = moves[0, i]
        make_move(st, mv, undo, 0)
        if in_check(st, side):
            unmake_move(st, mv, undo, 0)
            continue
        legal += 1
        hist[hist_len] = st[ZOBRIST]

        if legal == 1:
            score = -negamax(st, depth - 1, -beta, -alpha, 1, True,
                             moves, mscores, undo,
                             tt_key, tt_depth, tt_flag, tt_val, tt_move,
                             killers, history, hist, hist_len + 1, ctl, tctl)
        else:
            score = -negamax(st, depth - 1, np.int32(-alpha - 1), -alpha, 1, True,
                             moves, mscores, undo,
                             tt_key, tt_depth, tt_flag, tt_val, tt_move,
                             killers, history, hist, hist_len + 1, ctl, tctl)
            if alpha < score < beta:
                score = -negamax(st, depth - 1, -beta, -alpha, 1, True,
                                 moves, mscores, undo,
                                 tt_key, tt_depth, tt_flag, tt_val, tt_move,
                                 killers, history, hist, hist_len + 1, ctl, tctl)
        unmake_move(st, mv, undo, 0)

        if ctl[C_STOP] != 0:
            break

        if legal == 1 or score > best_score:
            best_score = score
            best_move = mv
        if score > alpha:
            alpha = score

    out[0] = np.int64(best_move)
    out[1] = np.int64(best_score)
    return legal


# ------------------------------------------------- iterative deepening driver

@njit(nb.int64(nb.uint64[:], nb.int64, nb.float64,
               nb.uint32[:, :], nb.int32[:, :], nb.uint64[:, :],
               nb.uint64[:], nb.int16[:], nb.uint8[:], nb.int32[:], nb.uint32[:],
               nb.uint32[:, :], nb.int32[:, :, :],
               nb.uint64[:], nb.int64, nb.int64[:], nb.float64[:], nb.int64[:]), **JIT)
def iterative_deepening(st, max_depth, deadline,
                        moves, mscores, undo, tt_key, tt_depth, tt_flag, tt_val,
                        tt_move, killers, history, hist, hist_len, ctl, tctl, out):
    """Iterative deepening until the clock runs out. Returns the deepest depth
    completed; out[0] holds the best move, out[1] its score."""
    tctl[0] = deadline
    ctl[C_STOP] = 0
    ctl[C_NODES] = 0

    best_move = np.uint32(0)
    best_score = np.int32(0)
    completed = 0

    depth = 1
    while depth <= max_depth:
        with objmode(iter_start='f8'):
            iter_start = time.monotonic()

        if depth >= 3:
            a0 = np.int32(best_score - 50)
            b0 = np.int32(best_score + 50)
        else:
            a0 = np.int32(-INF)
            b0 = np.int32(INF)

        legal = root_search(st, depth, best_move, a0, b0,
                            moves, mscores, undo,
                            tt_key, tt_depth, tt_flag, tt_val, tt_move,
                            killers, history, hist, hist_len, ctl, tctl, out)
        if ctl[C_STOP] != 0:
            break
        mv = np.uint32(out[0])
        sc = np.int32(out[1])

        if depth >= 3 and (sc <= a0 or sc >= b0):
            legal = root_search(st, depth, mv, np.int32(-INF), np.int32(INF),
                                moves, mscores, undo,
                                tt_key, tt_depth, tt_flag, tt_val, tt_move,
                                killers, history, hist, hist_len, ctl, tctl, out)
            if ctl[C_STOP] != 0:
                break
            mv = np.uint32(out[0])
            sc = np.int32(out[1])

        if mv == 0:
            break
        best_move = mv
        best_score = sc
        completed = depth

        if legal <= 1:
            break

        with objmode(now='f8'):
            now = time.monotonic()
        if now + (now - iter_start) * 4.0 > deadline:
            break
        if abs(best_score) > MATE_SCORE - 1000:
            break
        depth += 1

    out[0] = np.int64(best_move)
    out[1] = np.int64(best_score)
    return completed


# ------------------------------------------------------------- allocation

def new_tt():
    return (np.zeros(TT_SIZE, dtype=np.uint64),
            np.full(TT_SIZE, -1, dtype=np.int16),
            np.zeros(TT_SIZE, dtype=np.uint8),
            np.zeros(TT_SIZE, dtype=np.int32),
            np.zeros(TT_SIZE, dtype=np.uint32))


def new_search_state():
    moves = np.zeros((MAX_PLY, MAX_MOVES), dtype=np.uint32)
    mscores = np.zeros((MAX_PLY, MAX_MOVES), dtype=np.int32)
    undo = np.zeros((MAX_PLY, 8), dtype=np.uint64)
    killers = np.zeros((MAX_PLY, 2), dtype=np.uint32)
    history = np.zeros((2, 64, 64), dtype=np.int32)
    hist = np.zeros(HIST_LEN, dtype=np.uint64)
    ctl = np.zeros(CTL_LEN, dtype=np.int64)
    tctl = np.zeros(4, dtype=np.float64)
    out = np.zeros(4, dtype=np.int64)
    return moves, mscores, undo, killers, history, hist, ctl, tctl, out
