"""Numba-JIT bitboard chess core: representation, legal move generation,
make/unmake, and perft.

Design notes (chosen for verifiability over raw peak speed):

* Sliding attacks use the *classical* method -- precomputed ray tables plus a
  bitscan to find the first blocker -- rather than magic bitboards. Fewer
  moving parts, and each direction is independently checkable.

* Move generation is pseudo-legal, followed by make / "is our king attacked?"
  / unmake. This is a little slower than pin-aware legal generation, but it
  makes the two classically bug-prone cases correct *by construction*:
  absolute pins, and the en-passant capture that exposes the king along a
  rank via a discovered check. Neither needs special-case code.

* Castling is the one place legality is checked up front (empty squares,
  king not currently in check, and the transit square not attacked). The
  destination square is covered by the generic post-make king test.

All state lives in a single uint64 array so the jitted functions take
primitive/array arguments only, as numba nopython mode requires.
"""

import numpy as np
from numba import njit
import numba as nb

from .tables import (
    WHITE, BLACK,
    PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NO_PIECE,
    BB_BASE, OCC_W, OCC_ALL, SIDE, CASTLING, EP_SQ,
    HALFMOVE, FULLMOVE, ZOBRIST, MB_BASE, EMPTY, STATE_LEN,
    CR_WK, CR_WQ, CR_BK, CR_BQ,
    F_NORMAL, F_DOUBLE, F_EP, F_CASTLE,
    U_CAPTURED, U_CASTLING, U_EP, U_HALFMOVE, U_ZOBRIST, UNDO_LEN,
    DEBRUIJN, DEBRUIJN_INDEX,
    KNIGHT_ATT, KING_ATT, PAWN_ATT, RAYS, CASTLE_MASK,
    ZOB_PIECE, ZOB_SIDE, ZOB_CASTLE, ZOB_EP_FILE,
    RANK_1, RANK_3, RANK_6, RANK_8,
    NOT_FILE_A, NOT_FILE_H,
)

# The most legal moves known in any legal chess position is 218. Pseudo-legal
# generation can exceed that (it also emits king moves into check), and there
# is no bounds check inside the jitted generator, so the buffer is sized with
# a large margin -- overflowing it would silently corrupt the next ply's moves.
# Cost is trivial: 384 * 4 bytes * 128 plies ~= 196 KB.
MAX_MOVES = 384
MAX_PLY = 128

_U = np.uint64
_ONE = np.uint64(1)
_ZERO = np.uint64(0)
_DEB = np.uint64(DEBRUIJN)

JIT = dict(cache=False, nogil=True, fastmath=False)


# --------------------------------------------------------------- bit helpers

@njit(nb.int64(nb.uint64), **JIT)
def lsb_index(bb):
    """Index of the least significant set bit. bb must be non-zero."""
    iso = bb & ((~bb) + _ONE)
    return np.int64(DEBRUIJN_INDEX[(iso * _DEB) >> np.uint64(58)])


@njit(nb.int64(nb.uint64), **JIT)
def msb_index(bb):
    """Index of the most significant set bit. bb must be non-zero."""
    x = bb
    x |= x >> np.uint64(1)
    x |= x >> np.uint64(2)
    x |= x >> np.uint64(4)
    x |= x >> np.uint64(8)
    x |= x >> np.uint64(16)
    x |= x >> np.uint64(32)
    iso = x ^ (x >> _ONE)          # isolates the top bit
    return np.int64(DEBRUIJN_INDEX[(iso * _DEB) >> np.uint64(58)])


@njit(nb.int64(nb.uint64), **JIT)
def popcount(bb):
    m1 = np.uint64(0x5555555555555555)
    m2 = np.uint64(0x3333333333333333)
    m4 = np.uint64(0x0F0F0F0F0F0F0F0F)
    v = bb - ((bb >> _ONE) & m1)
    v = (v & m2) + ((v >> np.uint64(2)) & m2)
    v = (v + (v >> np.uint64(4))) & m4
    return np.int64((v * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(nb.uint64(nb.int64), **JIT)
def sqbb(sq):
    return _ONE << np.uint64(sq)


# ----------------------------------------------------------- sliding attacks

@njit(nb.uint64(nb.int64, nb.uint64), **JIT)
def bishop_attacks(sq, occ):
    att = _ZERO
    # NE (dir 1) and NW (dir 7) run toward higher squares -> first blocker is lsb
    r = RAYS[1, sq]
    blk = r & occ
    att |= r if blk == _ZERO else (r ^ RAYS[1, lsb_index(blk)])
    r = RAYS[7, sq]
    blk = r & occ
    att |= r if blk == _ZERO else (r ^ RAYS[7, lsb_index(blk)])
    # SE (dir 3) and SW (dir 5) run toward lower squares -> first blocker is msb
    r = RAYS[3, sq]
    blk = r & occ
    att |= r if blk == _ZERO else (r ^ RAYS[3, msb_index(blk)])
    r = RAYS[5, sq]
    blk = r & occ
    att |= r if blk == _ZERO else (r ^ RAYS[5, msb_index(blk)])
    return att


@njit(nb.uint64(nb.int64, nb.uint64), **JIT)
def rook_attacks(sq, occ):
    att = _ZERO
    # N (0) and E (2) -> higher squares
    r = RAYS[0, sq]
    blk = r & occ
    att |= r if blk == _ZERO else (r ^ RAYS[0, lsb_index(blk)])
    r = RAYS[2, sq]
    blk = r & occ
    att |= r if blk == _ZERO else (r ^ RAYS[2, lsb_index(blk)])
    # S (4) and W (6) -> lower squares
    r = RAYS[4, sq]
    blk = r & occ
    att |= r if blk == _ZERO else (r ^ RAYS[4, msb_index(blk)])
    r = RAYS[6, sq]
    blk = r & occ
    att |= r if blk == _ZERO else (r ^ RAYS[6, msb_index(blk)])
    return att


@njit(nb.uint64(nb.int64, nb.uint64), **JIT)
def queen_attacks(sq, occ):
    return bishop_attacks(sq, occ) | rook_attacks(sq, occ)


# ------------------------------------------------------------ square attacks

@njit(nb.boolean(nb.uint64[:], nb.int64, nb.int64), **JIT)
def is_attacked(st, sq, by_color):
    """True if `sq` is attacked by any piece of `by_color`."""
    base = by_color * 6
    occ = st[OCC_ALL]

    # pawns: squares from which a `by_color` pawn attacks `sq` are exactly the
    # squares a pawn of the *other* colour standing on `sq` would attack.
    if PAWN_ATT[1 - by_color, sq] & st[BB_BASE + base + PAWN]:
        return True
    if KNIGHT_ATT[sq] & st[BB_BASE + base + KNIGHT]:
        return True
    if KING_ATT[sq] & st[BB_BASE + base + KING]:
        return True
    bq = st[BB_BASE + base + BISHOP] | st[BB_BASE + base + QUEEN]
    if bq and (bishop_attacks(sq, occ) & bq):
        return True
    rq = st[BB_BASE + base + ROOK] | st[BB_BASE + base + QUEEN]
    if rq and (rook_attacks(sq, occ) & rq):
        return True
    return False


@njit(nb.boolean(nb.uint64[:], nb.int64), **JIT)
def in_check(st, color):
    k = st[BB_BASE + color * 6 + KING]
    if k == _ZERO:
        return False
    return is_attacked(st, lsb_index(k), 1 - color)


# -------------------------------------------------------- piece manipulation

@njit(nb.void(nb.uint64[:], nb.int64, nb.int64), **JIT)
def add_piece(st, pc, sq):
    b = sqbb(sq)
    st[BB_BASE + pc] |= b
    st[OCC_W + pc // 6] |= b
    st[OCC_ALL] |= b
    st[MB_BASE + sq] = np.uint64(pc)
    st[ZOBRIST] ^= ZOB_PIECE[pc, sq]


@njit(nb.void(nb.uint64[:], nb.int64, nb.int64), **JIT)
def remove_piece(st, pc, sq):
    b = ~sqbb(sq)
    st[BB_BASE + pc] &= b
    st[OCC_W + pc // 6] &= b
    st[OCC_ALL] &= b
    st[MB_BASE + sq] = np.uint64(EMPTY)
    st[ZOBRIST] ^= ZOB_PIECE[pc, sq]


@njit(nb.void(nb.uint64[:], nb.int64, nb.int64, nb.int64), **JIT)
def move_piece(st, pc, frm, to):
    b = sqbb(frm) | sqbb(to)
    st[BB_BASE + pc] ^= b
    st[OCC_W + pc // 6] ^= b
    st[OCC_ALL] ^= b
    st[MB_BASE + frm] = np.uint64(EMPTY)
    st[MB_BASE + to] = np.uint64(pc)
    st[ZOBRIST] ^= ZOB_PIECE[pc, frm] ^ ZOB_PIECE[pc, to]


# ----------------------------------------------------------- move encoding

@njit(nb.uint32(nb.int64, nb.int64, nb.int64, nb.int64), **JIT)
def encode(frm, to, promo, flag):
    return np.uint32(frm | (to << 6) | (promo << 12) | (flag << 15))


def mv_from(mv):
    return int(mv) & 63


def mv_to(mv):
    return (int(mv) >> 6) & 63


def mv_promo(mv):
    return (int(mv) >> 12) & 7


def mv_flag(mv):
    return (int(mv) >> 15) & 7


# ------------------------------------------------------- move generation

@njit(nb.int64(nb.uint64[:], nb.uint32[:, :], nb.int64), **JIT)
def gen_pseudo(st, moves, ply):
    """Generate pseudo-legal moves into moves[ply]. Returns the count.

    'Pseudo-legal' here means: everything is legal except that the mover's
    king may be left in check. Castling is fully legality-checked in place.
    """
    n = 0
    side = np.int64(st[SIDE])
    them = 1 - side
    base = side * 6
    occ = st[OCC_ALL]
    own = st[OCC_W + side]
    opp = st[OCC_W + them]
    empty = ~occ

    # ------------------------------------------------------------- pawns
    pawns = st[BB_BASE + base + PAWN]
    if side == WHITE:
        push1 = (pawns << np.uint64(8)) & empty
        push2 = ((push1 & RANK_3) << np.uint64(8)) & empty
        capL = (pawns << np.uint64(7)) & NOT_FILE_H & opp   # NW
        capR = (pawns << np.uint64(9)) & NOT_FILE_A & opp   # NE
        promo_rank = RANK_8
        d1, d2, dL, dR = 8, 16, 7, 9
    else:
        push1 = (pawns >> np.uint64(8)) & empty
        push2 = ((push1 & RANK_6) >> np.uint64(8)) & empty
        capL = (pawns >> np.uint64(9)) & NOT_FILE_H & opp   # SW
        capR = (pawns >> np.uint64(7)) & NOT_FILE_A & opp   # SE
        promo_rank = RANK_1
        d1, d2, dL, dR = -8, -16, -9, -7

    b = push1
    while b:
        to = lsb_index(b)
        b &= b - _ONE
        frm = to - d1
        if sqbb(to) & promo_rank:
            moves[ply, n] = encode(frm, to, QUEEN, F_NORMAL); n += 1
            moves[ply, n] = encode(frm, to, ROOK, F_NORMAL); n += 1
            moves[ply, n] = encode(frm, to, BISHOP, F_NORMAL); n += 1
            moves[ply, n] = encode(frm, to, KNIGHT, F_NORMAL); n += 1
        else:
            moves[ply, n] = encode(frm, to, 0, F_NORMAL); n += 1

    b = push2
    while b:
        to = lsb_index(b)
        b &= b - _ONE
        moves[ply, n] = encode(to - d2, to, 0, F_DOUBLE); n += 1

    b = capL
    while b:
        to = lsb_index(b)
        b &= b - _ONE
        frm = to - dL
        if sqbb(to) & promo_rank:
            moves[ply, n] = encode(frm, to, QUEEN, F_NORMAL); n += 1
            moves[ply, n] = encode(frm, to, ROOK, F_NORMAL); n += 1
            moves[ply, n] = encode(frm, to, BISHOP, F_NORMAL); n += 1
            moves[ply, n] = encode(frm, to, KNIGHT, F_NORMAL); n += 1
        else:
            moves[ply, n] = encode(frm, to, 0, F_NORMAL); n += 1

    b = capR
    while b:
        to = lsb_index(b)
        b &= b - _ONE
        frm = to - dR
        if sqbb(to) & promo_rank:
            moves[ply, n] = encode(frm, to, QUEEN, F_NORMAL); n += 1
            moves[ply, n] = encode(frm, to, ROOK, F_NORMAL); n += 1
            moves[ply, n] = encode(frm, to, BISHOP, F_NORMAL); n += 1
            moves[ply, n] = encode(frm, to, KNIGHT, F_NORMAL); n += 1
        else:
            moves[ply, n] = encode(frm, to, 0, F_NORMAL); n += 1

    # en passant
    #
    # Guarded against malformed input. get_move() receives an arbitrary FEN
    # string, and a FEN can name an ep square that is geometrically impossible
    # (wrong rank) or that has no enemy pawn behind it. Without these two
    # checks make_move would happily XOR a pawn off an empty square and
    # silently corrupt the board -- which eventually surfaces as an illegal
    # move, i.e. an instant loss. python-chess ignores such ep squares too, so
    # guarding here also keeps the two backends in agreement on junk input.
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
                    moves[ply, n] = encode(frm, ep, 0, F_EP); n += 1

    # ----------------------------------------------------------- knights
    b = st[BB_BASE + base + KNIGHT]
    while b:
        frm = lsb_index(b)
        b &= b - _ONE
        t = KNIGHT_ATT[frm] & ~own
        while t:
            to = lsb_index(t)
            t &= t - _ONE
            moves[ply, n] = encode(frm, to, 0, F_NORMAL); n += 1

    # ----------------------------------------------------------- bishops
    b = st[BB_BASE + base + BISHOP]
    while b:
        frm = lsb_index(b)
        b &= b - _ONE
        t = bishop_attacks(frm, occ) & ~own
        while t:
            to = lsb_index(t)
            t &= t - _ONE
            moves[ply, n] = encode(frm, to, 0, F_NORMAL); n += 1

    # ------------------------------------------------------------- rooks
    b = st[BB_BASE + base + ROOK]
    while b:
        frm = lsb_index(b)
        b &= b - _ONE
        t = rook_attacks(frm, occ) & ~own
        while t:
            to = lsb_index(t)
            t &= t - _ONE
            moves[ply, n] = encode(frm, to, 0, F_NORMAL); n += 1

    # ------------------------------------------------------------ queens
    b = st[BB_BASE + base + QUEEN]
    while b:
        frm = lsb_index(b)
        b &= b - _ONE
        t = queen_attacks(frm, occ) & ~own
        while t:
            to = lsb_index(t)
            t &= t - _ONE
            moves[ply, n] = encode(frm, to, 0, F_NORMAL); n += 1

    # -------------------------------------------------------------- king
    kbb = st[BB_BASE + base + KING]
    if kbb:
        ksq = lsb_index(kbb)
        t = KING_ATT[ksq] & ~own
        while t:
            to = lsb_index(t)
            t &= t - _ONE
            moves[ply, n] = encode(ksq, to, 0, F_NORMAL); n += 1

        # ------------------------------------------------------ castling
        #
        # The `rooks & corner` test is the second malformed-FEN guard: a FEN
        # can assert castling rights with no rook on the corner square. Without
        # this, make_move would XOR a phantom rook onto the board. python-chess
        # derives rights from actual rook placement, so this also keeps the
        # backends in agreement.
        cr = np.int64(st[CASTLING])
        rooks = st[BB_BASE + base + ROOK]
        if side == WHITE:
            if ksq == 4 and not is_attacked(st, 4, BLACK):
                if ((cr & CR_WK) and (rooks & sqbb(7))
                        and (occ & (sqbb(5) | sqbb(6))) == _ZERO):
                    if not is_attacked(st, 5, BLACK):
                        moves[ply, n] = encode(4, 6, 0, F_CASTLE); n += 1
                if ((cr & CR_WQ) and (rooks & sqbb(0))
                        and (occ & (sqbb(1) | sqbb(2) | sqbb(3))) == _ZERO):
                    if not is_attacked(st, 3, BLACK):
                        moves[ply, n] = encode(4, 2, 0, F_CASTLE); n += 1
        else:
            if ksq == 60 and not is_attacked(st, 60, WHITE):
                if ((cr & CR_BK) and (rooks & sqbb(63))
                        and (occ & (sqbb(61) | sqbb(62))) == _ZERO):
                    if not is_attacked(st, 61, WHITE):
                        moves[ply, n] = encode(60, 62, 0, F_CASTLE); n += 1
                if ((cr & CR_BQ) and (rooks & sqbb(56))
                        and (occ & (sqbb(57) | sqbb(58) | sqbb(59))) == _ZERO):
                    if not is_attacked(st, 59, WHITE):
                        moves[ply, n] = encode(60, 58, 0, F_CASTLE); n += 1

    return n


# ------------------------------------------------------------ make / unmake

@njit(nb.void(nb.uint64[:], nb.uint32, nb.uint64[:, :], nb.int64), **JIT)
def make_move(st, mv, undo, ply):
    m = np.int64(mv)
    frm = m & 63
    to = (m >> 6) & 63
    promo = (m >> 12) & 7
    flag = (m >> 15) & 7

    side = np.int64(st[SIDE])
    them = 1 - side
    base = side * 6

    undo[ply, U_CASTLING] = st[CASTLING]
    undo[ply, U_EP] = st[EP_SQ]
    undo[ply, U_HALFMOVE] = st[HALFMOVE]
    undo[ply, U_ZOBRIST] = st[ZOBRIST]

    old_ep = np.int64(st[EP_SQ])
    if old_ep != 64:
        st[ZOBRIST] ^= ZOB_EP_FILE[old_ep & 7]
    st[ZOBRIST] ^= ZOB_CASTLE[np.int64(st[CASTLING])]

    pc = np.int64(st[MB_BASE + frm])
    ptype = pc - base

    captured = NO_PIECE
    if flag == F_EP:
        capsq = to - 8 if side == WHITE else to + 8
        remove_piece(st, them * 6 + PAWN, capsq)
        captured = PAWN
    else:
        tgt = np.int64(st[MB_BASE + to])
        if tgt != EMPTY:
            captured = tgt - them * 6
            remove_piece(st, tgt, to)

    move_piece(st, pc, frm, to)

    if promo != 0:
        remove_piece(st, pc, to)
        add_piece(st, base + promo, to)

    if flag == F_CASTLE:
        if to == 6:
            move_piece(st, base + ROOK, 7, 5)
        elif to == 2:
            move_piece(st, base + ROOK, 0, 3)
        elif to == 62:
            move_piece(st, base + ROOK, 63, 61)
        else:
            move_piece(st, base + ROOK, 56, 59)

    new_cr = np.int64(st[CASTLING]) & np.int64(CASTLE_MASK[frm]) & np.int64(CASTLE_MASK[to])
    st[CASTLING] = np.uint64(new_cr)
    st[ZOBRIST] ^= ZOB_CASTLE[new_cr]

    if flag == F_DOUBLE:
        new_ep = (frm + to) // 2
        st[EP_SQ] = np.uint64(new_ep)
        st[ZOBRIST] ^= ZOB_EP_FILE[new_ep & 7]
    else:
        st[EP_SQ] = np.uint64(64)

    if ptype == PAWN or captured != NO_PIECE:
        st[HALFMOVE] = _ZERO
    else:
        st[HALFMOVE] = st[HALFMOVE] + _ONE

    if side == BLACK:
        st[FULLMOVE] = st[FULLMOVE] + _ONE

    st[SIDE] = np.uint64(them)
    st[ZOBRIST] ^= ZOB_SIDE

    undo[ply, U_CAPTURED] = np.uint64(captured)


@njit(nb.void(nb.uint64[:], nb.uint32, nb.uint64[:, :], nb.int64), **JIT)
def unmake_move(st, mv, undo, ply):
    m = np.int64(mv)
    frm = m & 63
    to = (m >> 6) & 63
    promo = (m >> 12) & 7
    flag = (m >> 15) & 7

    side = 1 - np.int64(st[SIDE])       # the side that made the move
    them = 1 - side
    base = side * 6

    st[SIDE] = np.uint64(side)

    if promo != 0:
        remove_piece(st, base + promo, to)
        add_piece(st, base + PAWN, frm)
    else:
        pc = np.int64(st[MB_BASE + to])
        move_piece(st, pc, to, frm)

    captured = np.int64(undo[ply, U_CAPTURED])
    if flag == F_EP:
        capsq = to - 8 if side == WHITE else to + 8
        add_piece(st, them * 6 + PAWN, capsq)
    elif captured != NO_PIECE:
        add_piece(st, them * 6 + captured, to)

    if flag == F_CASTLE:
        if to == 6:
            move_piece(st, base + ROOK, 5, 7)
        elif to == 2:
            move_piece(st, base + ROOK, 3, 0)
        elif to == 62:
            move_piece(st, base + ROOK, 61, 63)
        else:
            move_piece(st, base + ROOK, 59, 56)

    st[CASTLING] = undo[ply, U_CASTLING]
    st[EP_SQ] = undo[ply, U_EP]
    st[HALFMOVE] = undo[ply, U_HALFMOVE]
    st[ZOBRIST] = undo[ply, U_ZOBRIST]

    if side == BLACK:
        st[FULLMOVE] = st[FULLMOVE] - _ONE


# ------------------------------------------------------- legal move filtering

@njit(nb.int64(nb.uint64[:], nb.uint32[:, :], nb.uint64[:, :], nb.int64), **JIT)
def gen_legal(st, moves, undo, ply):
    """Generate fully legal moves in place into moves[ply]; returns the count."""
    n = gen_pseudo(st, moves, ply)
    side = np.int64(st[SIDE])
    k = 0
    for i in range(n):
        mv = moves[ply, i]
        make_move(st, mv, undo, ply)
        ok = not in_check(st, side)
        unmake_move(st, mv, undo, ply)
        if ok:
            moves[ply, k] = mv
            k += 1
    return k


# ------------------------------------------------------------------- perft

@njit(nb.uint64(nb.uint64[:], nb.uint32[:, :], nb.uint64[:, :], nb.int64, nb.int64),
      **JIT)
def perft(st, moves, undo, depth, ply):
    if depth == 0:
        return np.uint64(1)
    n = gen_pseudo(st, moves, ply)
    side = np.int64(st[SIDE])
    total = np.uint64(0)
    for i in range(n):
        mv = moves[ply, i]
        make_move(st, mv, undo, ply)
        if not in_check(st, side):
            if depth == 1:
                total += np.uint64(1)
            else:
                total += perft(st, moves, undo, depth - 1, ply + 1)
        unmake_move(st, mv, undo, ply)
    return total


# --------------------------------------------------------------- scratch bufs

def new_buffers(max_ply=MAX_PLY):
    moves = np.zeros((max_ply, MAX_MOVES), dtype=np.uint32)
    undo = np.zeros((max_ply, UNDO_LEN), dtype=np.uint64)
    return moves, undo
