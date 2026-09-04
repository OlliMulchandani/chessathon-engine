"""FEN parsing / serialisation and UCI move formatting for the fastcore
bitboard state. Plain Python -- this runs once per root position, never in
the search hot loop, so there is nothing to gain from jitting it.
"""

import numpy as np

from .tables import (
    WHITE, BLACK, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING,
    BB_BASE, OCC_W, OCC_B, OCC_ALL, SIDE, CASTLING, EP_SQ,
    HALFMOVE, FULLMOVE, ZOBRIST, MB_BASE, EMPTY, STATE_LEN,
    CR_WK, CR_WQ, CR_BK, CR_BQ, F_CASTLE, F_EP, F_DOUBLE,
    ZOB_PIECE, ZOB_SIDE, ZOB_CASTLE, ZOB_EP_FILE,
)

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
