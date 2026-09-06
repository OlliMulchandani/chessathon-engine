"""AI Chessathon entry (fastcore build): numba-JIT bitboard engine.

Merged from the fastcore/ package (tables.py, bitboard.py, engine.py,
fenio.py, agent_fastcore.py) into one file, since the contest requires
agent.py to be self-contained at the zip root. Move generation and the
full search (eval, ordering, transposition table) run inside numba's
nopython region; only FEN I/O and the get_move entry point are plain
Python. See fastcore/REPORT.md in the dev repo for the full validation
history (perft suite, cross-checks against python-chess, strength match
results, and the eager-to-lazy compilation fix for the init budget).
"""

# ============================================================================
# tables.py
# ============================================================================
"""Precomputed lookup tables for the fastcore bitboard engine.

Everything here is built once at import time in plain Python and exposed as
module-level numpy arrays. Numba freezes module-level numpy arrays as
compile-time constants, so the jitted code in `bitboard.py` can read these
directly with no argument passing.

Square numbering matches python-chess exactly: a1=0, b1=1, ... h1=7, a2=8,
... h8=63.  file = sq & 7, rank = sq >> 3.
"""

import numpy as np

U64 = np.uint64
MASK64 = (1 << 64) - 1

# ---------------------------------------------------------------- constants

WHITE = 0
BLACK = 1

PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = 0, 1, 2, 3, 4, 5
NO_PIECE = 6

# indices into the state array
BB_BASE = 0          # 0..11  : piece bitboards, color*6 + piece
OCC_W = 12
OCC_B = 13
OCC_ALL = 14
SIDE = 15
CASTLING = 16        # bit0 WK, bit1 WQ, bit2 BK, bit3 BQ
EP_SQ = 17           # 64 == none
HALFMOVE = 18
FULLMOVE = 19
ZOBRIST = 20
MB_BASE = 21         # 21..84 : mailbox, piece code (color*6+piece) or 12 for empty
EMPTY = 12
STATE_LEN = 85

# castling right bits
CR_WK, CR_WQ, CR_BK, CR_BQ = 1, 2, 4, 8

# move flags
F_NORMAL = 0
F_DOUBLE = 1
F_EP = 2
F_CASTLE = 3

# undo record layout
U_CAPTURED = 0
U_CASTLING = 1
U_EP = 2
U_HALFMOVE = 3
U_ZOBRIST = 4
UNDO_LEN = 5

# ------------------------------------------------------------ bit utilities


def _bit(sq):
    return 1 << sq


DEBRUIJN = 0x03F79D71B4CB0A89

_deb_index = np.zeros(64, dtype=np.uint8)
for _i in range(64):
    _deb_index[((_bit(_i) * DEBRUIJN) & MASK64) >> 58] = _i
DEBRUIJN_INDEX = _deb_index

# ------------------------------------------------------------ leaper attacks

_knight = np.zeros(64, dtype=np.uint64)
_king = np.zeros(64, dtype=np.uint64)
_pawn = np.zeros((2, 64), dtype=np.uint64)

_KNIGHT_DELTAS = ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2))
_KING_DELTAS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))

for sq in range(64):
    f, r = sq & 7, sq >> 3
    kb = 0
    for df, dr in _KNIGHT_DELTAS:
        nf, nr = f + df, r + dr
        if 0 <= nf < 8 and 0 <= nr < 8:
            kb |= _bit(nr * 8 + nf)
    _knight[sq] = kb

    gb = 0
    for df, dr in _KING_DELTAS:
        nf, nr = f + df, r + dr
        if 0 <= nf < 8 and 0 <= nr < 8:
            gb |= _bit(nr * 8 + nf)
    _king[sq] = gb

    # squares a pawn of the given colour standing on `sq` attacks
    wb = 0
    for df in (-1, 1):
        nf, nr = f + df, r + 1
        if 0 <= nf < 8 and 0 <= nr < 8:
            wb |= _bit(nr * 8 + nf)
    _pawn[WHITE, sq] = wb

    bb_ = 0
    for df in (-1, 1):
        nf, nr = f + df, r - 1
        if 0 <= nf < 8 and 0 <= nr < 8:
            bb_ |= _bit(nr * 8 + nf)
    _pawn[BLACK, sq] = bb_

KNIGHT_ATT = _knight
KING_ATT = _king
PAWN_ATT = _pawn

# ------------------------------------------------------------- ray tables
# direction order: 0=N 1=NE 2=E 3=SE 4=S 5=SW 6=W 7=NW
# positive (increasing square index): N, NE, E, NW  -> 0, 1, 2, 7
# negative (decreasing square index): SE, S, SW, W  -> 3, 4, 5, 6

_DIRS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))

_rays = np.zeros((8, 64), dtype=np.uint64)
for d, (df, dr) in enumerate(_DIRS):
    for sq in range(64):
        f, r = sq & 7, sq >> 3
        acc = 0
        nf, nr = f + df, r + dr
        while 0 <= nf < 8 and 0 <= nr < 8:
            acc |= _bit(nr * 8 + nf)
            nf += df
            nr += dr
        _rays[d, sq] = acc

RAYS = _rays

BISHOP_DIRS = np.array([1, 3, 5, 7], dtype=np.int64)
ROOK_DIRS = np.array([0, 2, 4, 6], dtype=np.int64)
# True when the ray runs toward higher square indices
DIR_POSITIVE = np.array([1, 1, 1, 0, 0, 0, 0, 1], dtype=np.uint8)

# ------------------------------------------------------- castling helpers
# CASTLE_MASK[sq]: AND the castling rights with this whenever a piece moves
# from or to `sq`.  Clears the right associated with that king/rook square.
_cm = np.full(64, 0xF, dtype=np.uint64)
_cm[4] &= ~(CR_WK | CR_WQ) & 0xF     # e1 king
_cm[0] &= ~CR_WQ & 0xF               # a1 rook
_cm[7] &= ~CR_WK & 0xF               # h1 rook
_cm[60] &= ~(CR_BK | CR_BQ) & 0xF    # e8 king
_cm[56] &= ~CR_BQ & 0xF              # a8 rook
_cm[63] &= ~CR_BK & 0xF              # h8 rook
CASTLE_MASK = _cm

# ------------------------------------------------------------------ zobrist
_rng = np.random.RandomState(0x5EED)
ZOB_PIECE = _rng.randint(0, 1 << 63, size=(12, 64), dtype=np.int64).astype(np.uint64)
ZOB_SIDE = np.uint64(_rng.randint(0, 1 << 63, dtype=np.int64))
ZOB_CASTLE = _rng.randint(0, 1 << 63, size=16, dtype=np.int64).astype(np.uint64)
ZOB_EP_FILE = _rng.randint(0, 1 << 63, size=8, dtype=np.int64).astype(np.uint64)

# ------------------------------------------------------------------- masks
RANK_1 = np.uint64(0x00000000000000FF)
RANK_2 = np.uint64(0x000000000000FF00)
RANK_3 = np.uint64(0x0000000000FF0000)
RANK_4 = np.uint64(0x00000000FF000000)
RANK_5 = np.uint64(0x000000FF00000000)
RANK_6 = np.uint64(0x0000FF0000000000)
RANK_7 = np.uint64(0x00FF000000000000)
RANK_8 = np.uint64(0xFF00000000000000)

FILE_A = np.uint64(0x0101010101010101)
FILE_H = np.uint64(0x8080808080808080)
NOT_FILE_A = np.uint64((~0x0101010101010101) & MASK64)
NOT_FILE_H = np.uint64((~0x8080808080808080) & MASK64)
FULL = np.uint64(MASK64)


# ============================================================================
# bitboard.py
# ============================================================================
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

@njit(**JIT)
def lsb_index(bb):
    """Index of the least significant set bit. bb must be non-zero."""
    iso = bb & ((~bb) + _ONE)
    return np.int64(DEBRUIJN_INDEX[(iso * _DEB) >> np.uint64(58)])


@njit(**JIT)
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


@njit(**JIT)
def popcount(bb):
    m1 = np.uint64(0x5555555555555555)
    m2 = np.uint64(0x3333333333333333)
    m4 = np.uint64(0x0F0F0F0F0F0F0F0F)
    v = bb - ((bb >> _ONE) & m1)
    v = (v & m2) + ((v >> np.uint64(2)) & m2)
    v = (v + (v >> np.uint64(4))) & m4
    return np.int64((v * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(**JIT)
def sqbb(sq):
    return _ONE << np.uint64(sq)


# ----------------------------------------------------------- sliding attacks

@njit(**JIT)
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


@njit(**JIT)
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


@njit(**JIT)
def queen_attacks(sq, occ):
    return bishop_attacks(sq, occ) | rook_attacks(sq, occ)


# ------------------------------------------------------------ square attacks

@njit(**JIT)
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


@njit(**JIT)
def in_check(st, color):
    k = st[BB_BASE + color * 6 + KING]
    if k == _ZERO:
        return False
    return is_attacked(st, lsb_index(k), 1 - color)


# -------------------------------------------------------- piece manipulation

@njit(**JIT)
def add_piece(st, pc, sq):
    b = sqbb(sq)
    st[BB_BASE + pc] |= b
    st[OCC_W + pc // 6] |= b
    st[OCC_ALL] |= b
    st[MB_BASE + sq] = np.uint64(pc)
    st[ZOBRIST] ^= ZOB_PIECE[pc, sq]


@njit(**JIT)
def remove_piece(st, pc, sq):
    b = ~sqbb(sq)
    st[BB_BASE + pc] &= b
    st[OCC_W + pc // 6] &= b
    st[OCC_ALL] &= b
    st[MB_BASE + sq] = np.uint64(EMPTY)
    st[ZOBRIST] ^= ZOB_PIECE[pc, sq]


@njit(**JIT)
def move_piece(st, pc, frm, to):
    b = sqbb(frm) | sqbb(to)
    st[BB_BASE + pc] ^= b
    st[OCC_W + pc // 6] ^= b
    st[OCC_ALL] ^= b
    st[MB_BASE + frm] = np.uint64(EMPTY)
    st[MB_BASE + to] = np.uint64(pc)
    st[ZOBRIST] ^= ZOB_PIECE[pc, frm] ^ ZOB_PIECE[pc, to]


# ----------------------------------------------------------- move encoding

@njit(**JIT)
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

@njit(**JIT)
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

@njit(**JIT)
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


@njit(**JIT)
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

@njit(**JIT)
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

@njit(**JIT)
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


# ============================================================================
# engine.py
# ============================================================================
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
from numba import njit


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
C_MAXNODES = 2                     # node budget for this search (see time_up)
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


@njit(**JIT)
def game_phase(st):
    phase = 0
    for c in range(2):
        for pt in (KNIGHT, BISHOP, ROOK, QUEEN):
            phase += PHASE_W[pt] * popcount(st[BB_BASE + c * 6 + pt])
    if phase > MAX_PHASE:
        phase = MAX_PHASE
    return np.int32(phase)


@njit(**JIT)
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


@njit(**JIT)
def has_non_pawn_material(st, color):
    base = BB_BASE + color * 6
    return (st[base + KNIGHT] | st[base + BISHOP]
            | st[base + ROOK] | st[base + QUEEN]) != _ZERO


@njit(**JIT)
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


@njit(**JIT)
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


@njit(**JIT)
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

@njit(**JIT)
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


@njit(**JIT)
def unmake_null(st, undo, ply):
    st[EP_SQ] = undo[ply, U_EP]
    st[ZOBRIST] = undo[ply, U_ZOBRIST]
    st[HALFMOVE] = undo[ply, U_HALFMOVE]
    st[SIDE] = np.uint64(1 - np.int64(st[SIDE]))


# ------------------------------------------------------ tactical move gen

@njit(**JIT)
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

@njit(**JIT)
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

@njit(**JIT)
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


# ------------------------------------------------------------- budget check
#
# The search is bounded by a NODE budget, not by the wall clock. Nothing in
# the recursive search call graph (this function, quiescence, negamax,
# root_search, iterative_deepening) reads the clock, so no `objmode` block
# exists anywhere inside jitted code any more. Wall-clock timing happens
# exclusively in plain Python, in search_position(), which calibrates
# ctl[C_MAXNODES] from an observed nodes-per-second estimate before each
# search and measures the actual elapsed time afterwards.
#
# Rationale: `objmode` is numba's escape hatch for calling back into the
# interpreter from nopython code, and it was the one piece of interpreter
# coupling left in the hot path. A plain int64 comparison is both faster
# than the old every-2048-nodes clock read and free of that coupling.
#
# The name `time_up` and the (ctl, tctl) signature are kept deliberately:
# this is called from ~15 places in search code that is already validated
# by fastcore/perft_validate.py and fastcore/test_engine.py, and renaming
# or re-threading arguments through it would churn that code for no
# behavioural gain. `tctl` is now unused here and reserved.

@njit(**JIT)
def time_up(ctl, tctl):
    ctl[C_NODES] += 1
    if ctl[C_NODES] >= ctl[C_MAXNODES]:
        ctl[C_STOP] = 1
    return ctl[C_STOP] != 0


# ------------------------------------------------------------- quiescence

@njit(**JIT)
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

@njit(**JIT)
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

@njit(**JIT)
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

@njit(**JIT)
def iterative_deepening(st, max_depth, max_nodes,
                        moves, mscores, undo, tt_key, tt_depth, tt_flag, tt_val,
                        tt_move, killers, history, hist, hist_len, ctl, tctl, out):
    """Iterative deepening until the node budget runs out. Returns the deepest
    depth completed; out[0] holds the best move, out[1] its score.

    `max_nodes` replaces the old wall-clock `deadline` argument. The caller
    (search_position, plain Python) converts its wall-clock time budget into
    a node budget using a measured nodes-per-second estimate.
    """
    ctl[C_MAXNODES] = max_nodes
    ctl[C_STOP] = 0
    ctl[C_NODES] = 0

    best_move = np.uint32(0)
    best_score = np.int32(0)
    completed = 0

    depth = 1
    while depth <= max_depth:
        iter_start_nodes = ctl[C_NODES]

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

        # "Will the next depth finish?" -- the node-count analog of the old
        # wall-clock heuristic. Search trees grow by a fairly stable factor
        # between successive iterative-deepening iterations, so the nodes
        # this depth consumed predicts the next one. The 4.0 multiplier is
        # carried over unchanged from the wall-clock version so the stopping
        # behaviour stays as close as possible to the validated original.
        iter_nodes = ctl[C_NODES] - iter_start_nodes
        if ctl[C_NODES] + iter_nodes * 4 > max_nodes:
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


# ============================================================================
# fenio.py
# ============================================================================
"""FEN parsing / serialisation and UCI move formatting for the fastcore
bitboard state. Plain Python -- this runs once per root position, never in
the search hot loop, so there is nothing to gain from jitting it.
"""

import numpy as np


PIECE_CHARS = "PNBRQK"
CHAR_TO_PIECE = {c: i for i, c in enumerate(PIECE_CHARS)}

FILE_CHARS = "abcdefgh"


def square_name(sq):
    return FILE_CHARS[sq & 7] + str((sq >> 3) + 1)


def parse_square(name):
    return (int(name[1]) - 1) * 8 + FILE_CHARS.index(name[0])


def from_fen(fen):
    """Build a fresh state array from a FEN string."""
    st = np.zeros(STATE_LEN, dtype=np.uint64)
    for sq in range(64):
        st[MB_BASE + sq] = np.uint64(EMPTY)

    parts = fen.strip().split()
    if len(parts) < 4:
        raise ValueError("malformed FEN: %r" % fen)
    placement, active, castling, ep = parts[0], parts[1], parts[2], parts[3]
    halfmove = int(parts[4]) if len(parts) > 4 else 0
    fullmove = int(parts[5]) if len(parts) > 5 else 1

    rank = 7
    file = 0
    for ch in placement:
        if ch == '/':
            rank -= 1
            file = 0
        elif ch.isdigit():
            file += int(ch)
        else:
            color = WHITE if ch.isupper() else BLACK
            piece = CHAR_TO_PIECE[ch.upper()]
            pc = color * 6 + piece
            sq = rank * 8 + file
            b = np.uint64(1) << np.uint64(sq)
            st[BB_BASE + pc] |= b
            st[OCC_W + color] |= b
            st[OCC_ALL] |= b
            st[MB_BASE + sq] = np.uint64(pc)
            file += 1

    st[SIDE] = np.uint64(WHITE if active == 'w' else BLACK)

    cr = 0
    if 'K' in castling:
        cr |= CR_WK
    if 'Q' in castling:
        cr |= CR_WQ
    if 'k' in castling:
        cr |= CR_BK
    if 'q' in castling:
        cr |= CR_BQ
    st[CASTLING] = np.uint64(cr)

    st[EP_SQ] = np.uint64(64 if ep == '-' else parse_square(ep))
    st[HALFMOVE] = np.uint64(halfmove)
    st[FULLMOVE] = np.uint64(fullmove)
    st[ZOBRIST] = compute_zobrist(st)
    return st


def compute_zobrist(st):
    z = np.uint64(0)
    for pc in range(12):
        bb = int(st[BB_BASE + pc])
        while bb:
            sq = (bb & -bb).bit_length() - 1
            bb &= bb - 1
            z ^= ZOB_PIECE[pc, sq]
    if int(st[SIDE]) == BLACK:
        z ^= ZOB_SIDE
    z ^= ZOB_CASTLE[int(st[CASTLING])]
    ep = int(st[EP_SQ])
    if ep != 64:
        z ^= ZOB_EP_FILE[ep & 7]
    return z


def to_fen(st):
    rows = []
    for rank in range(7, -1, -1):
        row = ""
        empty = 0
        for file in range(8):
            pc = int(st[MB_BASE + rank * 8 + file])
            if pc == EMPTY:
                empty += 1
            else:
                if empty:
                    row += str(empty)
                    empty = 0
                ch = PIECE_CHARS[pc % 6]
                row += ch if pc < 6 else ch.lower()
        if empty:
            row += str(empty)
        rows.append(row)
    placement = "/".join(rows)
    active = 'w' if int(st[SIDE]) == WHITE else 'b'
    cr = int(st[CASTLING])
    castling = ""
    if cr & CR_WK:
        castling += 'K'
    if cr & CR_WQ:
        castling += 'Q'
    if cr & CR_BK:
        castling += 'k'
    if cr & CR_BQ:
        castling += 'q'
    if not castling:
        castling = '-'
    ep = int(st[EP_SQ])
    ep_s = '-' if ep == 64 else square_name(ep)
    return "%s %s %s %s %d %d" % (
        placement, active, castling, ep_s, int(st[HALFMOVE]), int(st[FULLMOVE]))


def move_to_uci(mv):
    m = int(mv)
    frm = m & 63
    to = (m >> 6) & 63
    promo = (m >> 12) & 7
    s = square_name(frm) + square_name(to)
    if promo:
        s += PIECE_CHARS[promo].lower()
    return s


# ============================================================================
# agent_fastcore.py (contest entry point)
# ============================================================================
"""Contest-shaped shim around the fastcore JIT engine.

Exposes `get_move(fen, time_left_ms) -> uci` so this candidate can be dropped
into `tools/match.py` opposite the current `agent.py`.

Per-game state (TT, history heuristic, killers, repetition memory) lives in this
module's globals, so `tools/match.py`'s per-game module reload gives each game a
clean slate -- while `fastcore.engine` itself is imported once per process and
keeps its compiled code, so the JIT cost is paid once rather than per game.

NOTE ON COMPILATION (updated -- was eager, now lazy): every `@njit` in
`bitboard.py`/`engine.py` used to carry an explicit type signature, which forces
numba to compile the whole call graph at import time (~8-26s measured on the dev
machine, highly variable run to run). That put the entire compile cost inside the
contest's hard 60s init budget, with no room for a slower sandbox core to run
long and fail to start at all -- an unrecoverable "init" loss regardless of how
strong the engine is once running.

The signatures were removed so compilation happens lazily, on each function's
first real call instead. Import is now ~0.15-0.3s. The same compile cost still
happens -- it just lands inside the *first* `get_move`, which draws from the
much more forgiving 120,000ms match clock rather than the 60,000ms init budget.
Measured: first call ~26s (compile cascade + a shallow search), second call
~1.5s (everything already compiled). The one real cost is a shallower first
move, since its own time budget gets eaten by compilation before real search
time -- a small, one-time strength cost far preferable to the failure mode it
replaces. See REPORT.md for the full before/after measurement.
"""

import os
import random
import time

import numpy as np


_DEBUG = bool(os.environ.get("AGENT_DEBUG"))

# ------------------------------------------------------- per-game state
_TT_KEY, _TT_DEPTH, _TT_FLAG, _TT_VAL, _TT_MOVE = new_tt()
(_MOVES, _MSCORES, _UNDO, _KILLERS, _HISTORY,
 _HIST, _CTL, _TCTL, _OUT) = new_search_state()

# zobrist hashes of every root position seen this game, in order
_game_hashes = []

# scratch buffers for the legal-move fallback path
_FB_MOVES, _FB_UNDO = new_buffers()


# ============================================================================
# Syzygy endgame tablebases
#
# A tablebase hit is game-theoretically perfect: it preserves a win, preserves
# a draw, or maximises resistance in a lost position, under the 50-move rule
# (DTZ50''). No search depth can improve on it, so a hit short-circuits the
# search entirely rather than feeding into it.
#
# This is a flattened copy of tb/probe.py, which is the validated
# implementation and stays the reference (tb/REPORT.md documents the coverage,
# the verification, and the three bugs found while building it). It is copied
# rather than imported because the submission zip is a single flat directory:
# agent.py and the .rtbw/.rtbz files sit side by side at the root, with no
# tb/ package to import from. The probing logic below is unchanged from
# tb/probe.py; only the table-directory lookup differs, since it now has two
# layouts to cope with (see _tb_resolve_dir).
#
# Three bugs from the original build, all preserved as fixed here -- each one
# is a silent wrong answer if reintroduced:
#
#   1. Coverage is read off the loaded object (set(tb.wdl)), NOT parsed from
#      filenames. python-chess registers each table under both its key and its
#      mirrored key; calc_key() returns whichever orientation the position
#      actually has, so filename parsing silently skips every position where
#      White is the weaker side -- including every position right after the
#      opponent promotes.
#   2. If ANY legal move is unprobeable we decline the position outright,
#      rather than answering with the best move we can see. Promotions change
#      the material class and can leave coverage, so in e.g. KBPPvK the moves
#      that actually win are invisible and the best visible "win" is a king
#      shuffle that holds WDL 2 forever and draws by the 75-move rule.
#   3. is_zeroing() is evaluated BEFORE the push, not after. After a push it
#      inspects the wrong position and returns True for nearly every move,
#      which neuters the tiebreak that stops the engine shuffling its king in
#      won pawn endings until it draws by repetition.
#
# Everything here is defensive by construction: no missing file, unreadable
# table, malformed FEN, or unexpected library behaviour can raise out of
# _tb_move_uci(). Missing tables simply mean every probe returns None and the
# agent plays its normal search, exactly as it did before this existed.
# ============================================================================

# Hard ceiling: 6-piece tables are never shipped, so anything above this is
# rejected without touching the filesystem -- or even importing chess.
_TB_ABSOLUTE_MAX_PIECES = 5

_tb_loaded = False
_tb = None
_tb_chess = None            # the `chess` module, imported lazily on first probe
_tb_covered = set()         # material keys actually on disk, e.g. "KRvKP"
_tb_max_pieces = 0


def _tb_resolve_dir():
    """Locate the .rtbw/.rtbz files.

    Two layouts have to work. In the submission zip everything is flattened to
    the root, so the tables sit in the same directory as this file. In this
    repo they live in tb/syzygy/. Probe for an actual .rtbw file rather than
    just a directory, so an empty or wrong directory falls through to the next
    candidate instead of loading nothing and reporting success.
    """
    override = os.environ.get("AICHESSATHON_SYZYGY_PATH")
    if override:
        return override
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        here,                                   # flat zip layout (shipped)
        os.path.join(here, "tb", "syzygy"),     # dev layout in this repo
    ]
    for candidate in candidates:
        try:
            if os.path.isdir(candidate) and any(
                    f.endswith(".rtbw") for f in os.listdir(candidate)):
                return candidate
        except OSError:
            continue
    return candidates[0]


def _tb_load():
    """Open the tablebase once per process. Any failure means 'no tablebase'."""
    global _tb_loaded, _tb, _tb_chess, _tb_covered, _tb_max_pieces
    if _tb_loaded:
        return
    _tb_loaded = True  # set first: a failed load must not be retried per-probe
    try:
        import chess
        import chess.syzygy
    except Exception:
        return
    _tb_chess = chess

    tb_dir = _tb_resolve_dir()
    if not os.path.isdir(tb_dir):
        return
    try:
        tb = chess.syzygy.open_tablebase(tb_dir)
    except Exception:
        return

    # Coverage off the loaded object, never off filenames -- see bug 1 above.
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

    # "KRvKP" -> 5 pieces; the 'v' is just the side separator.
    biggest = max(len(k) - k.count("v") for k in covered)

    _tb = tb
    _tb_covered = covered
    _tb_max_pieces = min(biggest, _TB_ABSOLUTE_MAX_PIECES)


def _tb_fen_piece_count(fen):
    """Piece count read straight off the FEN placement field.

    This is the gate that keeps tablebase support free during normal play: a
    middlegame position is rejected by a short string scan, without building a
    chess.Board, without importing python-chess, and without opening a single
    table file. Digits and '/' are skipped; every letter is a piece.
    """
    placement = fen.split(" ", 1)[0]
    n = 0
    for ch in placement:
        if ch.isalpha():
            n += 1
    return n


def _tb_coverable(board):
    """Cheap pre-checks: can this position possibly be in our tables?"""
    if _tb is None:
        return False
    chess = _tb_chess
    if chess.popcount(board.occupied) > _tb_max_pieces:
        return False
    # Syzygy tables are built assuming no castling rights remain. python-chess
    # returns nonsense (or raises) if asked about a position that has them.
    if board.has_castling_rights(chess.WHITE) or board.has_castling_rights(chess.BLACK):
        return False
    try:
        return chess.syzygy.calc_key(board) in _tb_covered
    except Exception:
        return False


def _tb_child_score(board, move):
    """Rank one root move; bigger is better, from the mover's point of view.

    Key layout: (wdl, mate_now, zeroing_pref, progress_pref, dtz_pref).

    Only `wdl` matters for correctness -- it is the game-theoretic result this
    move keeps. Every later term breaks ties between moves that reach the SAME
    result, so no tiebreak can cost a win or a draw. `mate_now` takes an
    available checkmate ahead of a tidier conversion. `zeroing_pref` prefers a
    capture or pawn move when winning (it banks progress against the 50-move
    counter and is the only way a pawn ending ever terminates) and avoids one
    when losing. `progress_pref` avoids repetition when winning. `dtz_pref`
    converts fast when winning and drags it out when losing.

    Returns None if the child is unprobeable, which the caller treats as
    "decline the whole position".
    """
    # Must be computed BEFORE the push -- see bug 3 above.
    zeroing = board.is_zeroing(move)

    board.push(move)
    try:
        if board.is_checkmate():
            return (2, 1, 1, 1, 0)
        # Stalemate / insufficient material / other immediate draws.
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
            # From the opponent's point of view; the magnitude is the ply
            # distance to the next forced zeroing move.
            magnitude = abs(child_dtz)
            if wdl > 0:
                dtz_pref = -magnitude      # winning: shorter is better
            elif wdl < 0:
                dtz_pref = magnitude       # losing: longer is better

        return (wdl, 0, zeroing_pref, progress_pref, dtz_pref)
    finally:
        board.pop()


def _tb_best_move(board):
    """A game-theoretically optimal move for `board`, or None.

    None means "no tablebase help here, fall back to search" -- it is not an
    error signal. Never raises; never leaves `board` mutated.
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
                best_key = key
                best_move = move

        if best_key is None:
            return None
        # Every legal move must have been probeable, or we say nothing at all
        # -- see bug 2 above. Coverage lapses only when a pawn reaches the 7th,
        # and search promotes perfectly well.
        if scored != len(legal):
            return None
        return best_move
    except Exception:
        return None


def _tb_move_uci(fen):
    """Tablebase move for `fen` as UCI, or None. Never raises.

    None is the overwhelmingly common answer and costs a string scan.
    """
    try:
        if _tb_fen_piece_count(fen) > _TB_ABSOLUTE_MAX_PIECES:
            return None
        _tb_load()
        if _tb is None:
            return None
        move = _tb_best_move(_tb_chess.Board(fen))
        if move is None:
            return None
        return move.uci()
    except Exception:
        return None


def _tb_record_position(fen):
    """Keep the repetition history contiguous across tablebase moves.

    search_position() appends every root position it sees to _game_hashes; a
    tablebase hit skips that call, which would leave a hole in the history the
    search relies on if it later takes over again (the tablebase declines once
    a pawn reaches the 7th). Best-effort only: failing to record a hash must
    never cost us the move we already have in hand.
    """
    try:
        st = from_fen(fen)
        _game_hashes.append(int(st[ZOBRIST]))
        if len(_game_hashes) > 900:
            del _game_hashes[:len(_game_hashes) - 900]
    except Exception:
        pass


def _time_budget_ms(time_left_ms):
    """Was copied verbatim from the old python-chess engine's formula
    (time_left/30), which searched ~150-190x fewer nodes/sec. Live games
    showed the symptom directly: 40-60+ seconds of a 120s clock still
    unused at game end, averaging 1.8-2.8s/move -- the search was
    finishing and stopping well short of what the clock could afford,
    on an engine that can now afford to look much further per second.
    Retuned to actually spend the budget this engine can afford: a
    smaller divisor (more baseline time), a higher percent-of-remaining
    ceiling (since flagging risk per move is far lower at this speed),
    and more of the increment banked in. Low-clock panic mode unchanged.

    IMPL-004 time-allocation candidate: adds ONE conservative change on top
    of the unchanged formula above -- a "healthy-clock bonus" that raises
    the budget further when there is a lot of clock in the bank, motivated
    directly by a real-game replay measurement (round 42, replayed through
    this same base formula): wall time spent per move was consistently only
    40-80% of the budget this function already granted, throughout the
    entire game, not just early on -- the iterative-deepening depth-completion
    heuristic (see iterative_deepening's "will next depth finish" check)
    routinely stops one full depth short of the budget ceiling rather than
    using it up, so raising the ceiling mainly gives it permission to
    attempt that next depth when there's room, not a blind license to spend.

    The bonus:
      - Is ZERO at and below HEALTHY_FLOOR_MS, which sits far above the
        panic-mode threshold (20s vs. 3s) so the two mechanisms never
        interact or create a cliff at the panic boundary.
      - Ramps in LINEARLY (no step) from HEALTHY_FLOOR_MS to HEALTHY_FULL_MS,
        so a move that happens to cross the floor never sees a sudden jump.
      - Is capped at BONUS_CAP (35%) over the already-computed budget, at
        any clock level -- "increase conservatively," not "multiply every
        move's budget blindly."
      - Is applied BEFORE every existing hard safety clamp is re-applied
        verbatim below, so it can never itself violate any of them: the
        45%-of-remaining ceiling, the low-clock panic branch, the floor, and
        the "never claim more than time_left_ms - 150ms" hard stop all still
        bind exactly as they did before this function existed. This is
        deliberate defense in depth -- even a bug in the bonus math above
        cannot let it escape what already bounded the unmodified formula.
    """
    increment_ms = 500
    budget = time_left_ms / 18 + increment_ms * 0.8
    budget = min(budget, time_left_ms * 0.45)
    if time_left_ms < 3000:
        budget = min(budget, max(20, time_left_ms * 0.08))
    budget = max(budget, 20)
    budget = min(budget, max(time_left_ms - 150, 20))

    HEALTHY_FLOOR_MS = 20_000.0
    HEALTHY_FULL_MS = 90_000.0
    BONUS_CAP = 0.35
    if time_left_ms > HEALTHY_FLOOR_MS:
        ramp = min(1.0, (time_left_ms - HEALTHY_FLOOR_MS) / (HEALTHY_FULL_MS - HEALTHY_FLOOR_MS))
        budget *= (1.0 + BONUS_CAP * ramp)

    # Re-apply every existing hard clamp, unchanged and in the same order,
    # so the bonus above is always subordinate to them -- never the other
    # way around.
    budget = min(budget, time_left_ms * 0.45)
    if time_left_ms < 3000:
        budget = min(budget, max(20, time_left_ms * 0.08))
    budget = max(budget, 20)
    budget = min(budget, max(time_left_ms - 150, 20))
    return budget


# ------------------------------------------------- node-budget calibration
#
# The jitted search is bounded by a NODE budget, never by the wall clock --
# see the long comment at engine.time_up(). All wall-clock reasoning lives
# here, in plain Python, where time.monotonic() is free of any numba
# coupling.
#
# The conversion from "seconds I may spend" to "nodes I may search" needs a
# nodes-per-second estimate, and getting that estimate wrong in the
# optimistic direction is the dangerous failure mode: a budget that is too
# small merely returns a slightly shallower move, while a budget that is too
# large overruns the clock and flags the game. So the estimate is
# deliberately pessimistic in three separate ways:
#
#   1. It uses the MINIMUM of the last _NPS_WINDOW measurements, not the
#      mean. Nodes-per-second varies substantially with position type
#      (quiescence-heavy tactical positions burn far more time per node than
#      quiet endgames), and one lucky fast measurement must not license an
#      over-long search on the next, harder position.
#   2. That minimum is scaled by _NPS_SAFETY (< 1).
#   3. Before any measurement exists it falls back to _NPS_COLD, which is
#      roughly an order of magnitude below the rate this engine actually
#      achieves on current hardware.
#
# Cold start / JIT compilation: the first search of a process pays numba's
# lazy compile cascade (measured 14-26s) inside its elapsed time. Its
# apparent nodes-per-second is therefore wildly unrepresentative -- roughly
# 30x too low -- and must not be extrapolated forward, or the engine would
# spend the rest of the game convinced it is 30x slower than it is. That
# first measurement is discarded outright (_searches_done gate below). This
# is also why the node budget is a strict improvement over the old
# wall-clock deadline for move 1: compilation used to consume the entire
# wall-clock budget before real search began, so move 1 completed depth 1
# on ~46 nodes and returned an essentially unevaluated move. A node budget
# is immune to time spent compiling -- move 1 now gets its full node
# allotment, at the cost of some extra wall time, which the first move's
# 120,000ms clock share absorbs comfortably.

_NPS_COLD = 250_000.0          # conservative pre-measurement assumption
_NPS_SAFETY = 0.80             # extra margin on top of "minimum of window"
_NPS_WINDOW = 8                # measurements retained
_MIN_NODES = 8_000             # floor, so a tiny budget still yields a real move
#                              (8k nodes reliably completes depth 3-4; at the
#                              pessimistic cold estimate that is ~32ms, which
#                              still fits inside the 20ms-floor budget's clock
#                              on the tightest panic-mode setting)
_MAX_NODES = 2_000_000_000     # absolute ceiling, guards against overflow
_SAMPLE_MIN_NODES = 20_000     # below this a measurement is timing noise
_SAMPLE_MIN_SECONDS = 0.01
_OVERRUN_FACTOR = 1.5          # elapsed > budget * this is reported

_nps_samples = []              # recent measured nodes/second, newest last
_searches_done = 0             # iterative_deepening calls made this process
_last_overrun = None           # (elapsed_s, budget_s) of the last overrun


def _estimated_nps():
    """Conservative nodes-per-second estimate for budget calibration."""
    if not _nps_samples:
        return _NPS_COLD
    return min(_nps_samples) * _NPS_SAFETY


def _node_budget(budget_s):
    nodes = int(_estimated_nps() * budget_s)
    if nodes < _MIN_NODES:
        nodes = _MIN_NODES
    elif nodes > _MAX_NODES:
        nodes = _MAX_NODES
    return nodes


def _record_nps(nodes, elapsed_s):
    """Fold one completed search into the nodes-per-second history.

    Skips the first search of the process (contaminated by JIT compilation)
    and any measurement too small to time accurately.
    """
    global _searches_done
    _searches_done += 1
    if _searches_done <= 1:
        return
    if nodes < _SAMPLE_MIN_NODES or elapsed_s < _SAMPLE_MIN_SECONDS:
        return
    _nps_samples.append(nodes / elapsed_s)
    if len(_nps_samples) > _NPS_WINDOW:
        del _nps_samples[:len(_nps_samples) - _NPS_WINDOW]


def _reset_game_state():
    """Clear per-game tables. Called when the position history suggests a new
    game has started (e.g. the harness reused the process)."""
    global _game_hashes, _last_overrun
    _game_hashes = []
    _TT_KEY.fill(0)
    _TT_DEPTH.fill(-1)
    _TT_MOVE.fill(0)
    _HISTORY.fill(0)
    _KILLERS.fill(0)
    _last_overrun = None
    # The nodes-per-second history is deliberately NOT cleared: it measures
    # this machine, not this game, and throwing it away would send the next
    # game's first move back to the pessimistic cold-start estimate for no
    # reason. _searches_done is likewise left alone, so a reused process does
    # not re-discard a measurement as "compilation" when compilation is long
    # since done.


def search_position(fen, time_left_ms, max_depth=MAX_DEPTH):
    """Core path: returns (uci, score, depth_completed, nodes)."""
    global _last_overrun
    st = from_fen(fen)

    # Fast exit when there is only one legal move -- no point spending clock.
    n_legal = gen_legal(st, _FB_MOVES, _FB_UNDO, 0)
    if n_legal == 0:
        return None, 0, 0, 0
    if n_legal == 1:
        return move_to_uci(_FB_MOVES[0, 0]), 0, 0, 0

    _game_hashes.append(int(st[20]))
    # keep the repetition ring bounded
    if len(_game_hashes) > 900:
        del _game_hashes[:len(_game_hashes) - 900]

    hist_len = len(_game_hashes)
    for i, h in enumerate(_game_hashes):
        _HIST[i] = np.uint64(h)

    _KILLERS.fill(0)

    budget_s = _time_budget_ms(time_left_ms) / 1000.0
    max_nodes = _node_budget(budget_s)

    t0 = time.monotonic()
    depth_done = iterative_deepening(
        st, max_depth, max_nodes,
        _MOVES, _MSCORES, _UNDO,
        _TT_KEY, _TT_DEPTH, _TT_FLAG, _TT_VAL, _TT_MOVE,
        _KILLERS, _HISTORY, _HIST, hist_len, _CTL, _TCTL, _OUT)
    elapsed_s = time.monotonic() - t0

    mv = np.uint32(_OUT[0])
    score = int(_OUT[1])
    nodes = int(_CTL[C_NODES])

    # Safety net, in plain Python where it is trivial: did this search
    # actually respect the wall-clock budget it was calibrated for? A node
    # budget cannot be violated, but a bad nodes-per-second estimate can
    # still turn a correct node budget into too much wall time. Recording
    # the real rate below makes the next call self-correcting; this branch
    # exists so an overrun is visible rather than silent.
    if elapsed_s > budget_s * _OVERRUN_FACTOR:
        _last_overrun = (elapsed_s, budget_s)
        if _DEBUG:
            print("WARN search overran: %.3fs used vs %.3fs budget "
                  "(%d nodes, budget %d, nps est %.0f)"
                  % (elapsed_s, budget_s, nodes, max_nodes, _estimated_nps()))

    _record_nps(nodes, elapsed_s)
    if mv == 0:
        # No depth completed even a single fully-searched root move (e.g. an
        # extremely tight remaining clock, or unexpected per-call overhead).
        # Falling back to _FB_MOVES[0, 0] here would return a completely
        # unevaluated move -- this is the exact mechanism that hung a queen
        # for free in a live round: negamax discards a move's score and
        # returns without recording anything when it's interrupted mid-search,
        # so if that happens on the very first move at the very first depth,
        # there is no evaluated move to fall back to at all.
        #
        # A bare static eval isn't enough to fix this: evaluate() only scores
        # material as it stands *before* the opponent's reply, so it cannot
        # see that a piece is about to be captured -- exactly the blind spot
        # that let the queen hang in the first place. Instead, run one
        # guaranteed-cheap *real* search (depth 2, so it sees the opponent's
        # best reply) using the same validated root_search/negamax, on its
        # own short deadline independent of the one that just ran out. Any
        # jitted function this touches is already compiled by this point
        # (compilation happens whole, before a function's first call even
        # starts running its own logic -- it cannot itself be interrupted by
        # our time checks), so this runs at full native speed regardless of
        # why the primary search came up empty.
        # Node-budgeted like the primary search, on its own fresh allowance
        # independent of the one that just ran out.
        fallback_s = min(max(time_left_ms / 1000.0 * 0.5, 0.05), 1.0)
        _CTL[C_STOP] = 0
        _CTL[C_NODES] = 0
        _CTL[C_MAXNODES] = _node_budget(fallback_s)
        root_search(st, 2, np.uint32(0), np.int32(-INF), np.int32(INF),
                     _MOVES, _MSCORES, _UNDO,
                     _TT_KEY, _TT_DEPTH, _TT_FLAG, _TT_VAL, _TT_MOVE,
                     _KILLERS, _HISTORY, _HIST, hist_len, _CTL, _TCTL, _OUT)
        mv2 = np.uint32(_OUT[0])
        if mv2 != 0:
            return move_to_uci(mv2), int(_OUT[1]), 0, int(_CTL[0])
        return move_to_uci(_FB_MOVES[0, 0]), score, depth_done, nodes
    return move_to_uci(mv), score, depth_done, nodes


def get_move(fen: str, time_left_ms: int) -> str:
    # Tablebase fast path, checked first: a hit is provably optimal, so there
    # is nothing for the search to add. This is purely additive -- it never
    # raises, and every fallback below is untouched and still reachable. A
    # miss (the normal case, and every position with more than five pieces)
    # costs a scan of the FEN placement field.
    tb_uci = _tb_move_uci(fen)
    if tb_uci is not None:
        _tb_record_position(fen)
        return tb_uci

    try:
        uci, _score, _depth, _nodes = search_position(fen, time_left_ms)
        if uci is None:
            return "0000"
        return uci
    except Exception:
        if _DEBUG:
            raise
        # Crash safety, mirroring agent.py: never return garbage if we can
        # produce any legal move at all.
        try:
            st = from_fen(fen)
            n = gen_legal(st, _FB_MOVES, _FB_UNDO, 0)
            if n:
                return move_to_uci(_FB_MOVES[0, random.randrange(n)])
        except Exception:
            pass
        return "0000"


# ============================================================================
# CANDIDATE ONLY -- eager JIT warm-up at import time
#
# Not present in the shipped agent.py. Motivation: round 15's live log shows
# the lazy-compile design working as intended (init used 1% of the 90s
# budget) but paying the ~15-40s compile cost out of the 120s MATCH clock
# instead -- move 1 alone used 42.1s of it. The init budget has ~89s of
# unused headroom in that same log. Moving the compile cost there instead
# frees that ~40s for the first REAL move to search at full depth rather
# than a compile-contaminated shallow one.
#
# Isolation, by construction rather than by cleanup: this calls
# iterative_deepening() directly (bypassing search_position/get_move
# entirely) with its OWN freshly-allocated scratch buffers from new_tt() /
# new_search_state() -- never the shared module-level _TT_KEY/_MOVES/etc.
# Numba's lazy dispatch specializes on argument TYPES (dtype, ndim, memory
# layout), not on the identity of a specific array, so compiling against
# these throwaway buffers produces the exact same compiled code the shared
# buffers will use -- there is no separate compilation to pay for later.
# Because it never touches the shared buffers, _game_hashes, or the
# NPS-calibration state (_nps_samples/_searches_done/_last_overrun), there is
# nothing to reset afterward: nothing shared was ever written.
#
# Bounded on purpose: a small max_depth/max_nodes is enough to compile every
# function in the call graph, because numba compiles a function's entire
# body for a given type signature in one shot -- it does not matter that a
# tiny search only actually executes a subset of that body's branches at
# runtime, every branch still gets compiled. The wall-clock cost of this
# call is therefore almost entirely the one-time compile cost, not the
# (deliberately tiny) search itself.
#
# Must never prevent the module from loading or corrupt anything if it goes
# wrong for any reason (unexpected numba behavior on a different platform,
# for instance) -- caught broadly, and deliberately silent on success or
# failure so it never writes to stdout (which the real contest runner
# repurposes for the wire protocol).
# ============================================================================

def _eager_warmup():
    try:
        warm_st = from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        warm_tt = new_tt()
        warm_ss = new_search_state()
        (w_moves, w_mscores, w_undo, w_killers, w_history,
         w_hist, w_ctl, w_tctl, w_out) = warm_ss
        w_ctl[C_MAXNODES] = 2000
        iterative_deepening(
            warm_st, 3, 2000,
            w_moves, w_mscores, w_undo,
            warm_tt[0], warm_tt[1], warm_tt[2], warm_tt[3], warm_tt[4],
            w_killers, w_history, w_hist, 0, w_ctl, w_tctl, w_out)
    except Exception:
        pass


_eager_warmup()
