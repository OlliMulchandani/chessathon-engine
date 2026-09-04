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
