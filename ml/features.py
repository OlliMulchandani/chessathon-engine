"""Canonical feature extraction for the learned chess evaluation function.

THIS FILE IS THE SINGLE SOURCE OF TRUTH for the feature layout used to train
the value network in ``ml/train.py``.  A byte-for-byte equivalent copy lives in
``ml/shipping_features.py`` for pasting into the self-contained ``agent.py``;
``ml/test_features_parity.py`` asserts the two produce identical vectors.

--------------------------------------------------------------------------
Output: ``np.ndarray``, dtype ``float32``, shape ``(776,)``
--------------------------------------------------------------------------

Everything is encoded from the point of view of the SIDE TO MOVE ("us" /
"them"), never from White's point of view.  When it is Black's turn the board
is mirrored vertically (``square ^ 56``, i.e. ``chess.square_mirror``) and the
colours are swapped.  This makes the representation colour-symmetric, so the
network sees one canonical orientation instead of having to learn the
White/Black symmetry from data.  The invariant is

    board_to_features(b) == board_to_features(b.mirror())

for every legal position ``b`` (``chess.Board.mirror`` performs exactly the
same vertical flip + colour swap, including castling rights), except for the
raw "white to move" flag at index 768, which by definition differs.  The test
suite checks the invariant on the other 775 dimensions.

Index map
---------

    [  0 : 384)  OUR pieces.  6 planes of 64 squares, one-hot occupancy.
                 plane order: PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING
                 (i.e. ``chess.PIECE_TYPES`` order, piece_type - 1)
                 offset = (piece_type - 1) * 64 + csq
    [384 : 768)  THEIR pieces.  Same 6 planes, same square order.
                 offset = 384 + (piece_type - 1) * 64 + csq

                 ``csq`` is the canonical square index:
                     csq = square           if board.turn == chess.WHITE
                     csq = square ^ 56      if board.turn == chess.BLACK
                 Square 0 is a1 and square 63 is h8 in ``chess.SQUARES``
                 order, so ``^ 56`` flips the rank and keeps the file.

    768          1.0 if White is to move, else 0.0.  (Raw, NOT canonicalised;
                 kept so the network can express any residual first-player
                 asymmetry.  Carries little signal by construction.)
    769          1.0 if the side to move may castle kingside, else 0.0
    770          1.0 if the side to move may castle queenside, else 0.0
    771          1.0 if the side NOT to move may castle kingside, else 0.0
    772          1.0 if the side NOT to move may castle queenside, else 0.0
    773          halfmove clock / 100.0, clipped to [0, 1]  (fifty-move rule)
    774          material balance: (our_material - their_material) / 39.0
    775          material total:   (our_material + their_material) / 78.0
                 Material uses the classic scale
                 P=1, N=3, B=3, R=5, Q=9, K=0; 39 is one side's full
                 starting material, 78 is both sides'.  Index 775 doubles as a
                 cheap game-phase signal.

Dimensions 774 and 775 are redundant with the occupancy planes but are cheap
and give a small network a direct path to the dominant term of any chess
evaluation, which measurably speeds up convergence.

The en-passant square is deliberately NOT encoded: it is relevant for a single
ply, the search resolves it tactically, and leaving it out keeps the vector
free of a feature that is zero in >99% of positions.
"""

import chess
import numpy as np

FEATURE_DIM = 776

# Classic material scale used for the two scalar material features.
_MATERIAL = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}
_MAX_SIDE_MATERIAL = 39.0  # 8*1 + 2*3 + 2*3 + 2*5 + 9


def board_to_features(board: chess.Board) -> np.ndarray:
    """Encode ``board`` as a fixed 776-dim float32 vector (see module docstring)."""
    out = np.zeros(FEATURE_DIM, dtype=np.float32)

    us = board.turn
    flip = 0 if us == chess.WHITE else 56

    our_material = 0
    their_material = 0

    for square, piece in board.piece_map().items():
        base = 0 if piece.color == us else 384
        out[base + (piece.piece_type - 1) * 64 + (square ^ flip)] = 1.0
        value = _MATERIAL[piece.piece_type]
        if piece.color == us:
            our_material += value
        else:
            their_material += value

    out[768] = 1.0 if us == chess.WHITE else 0.0
    out[769] = 1.0 if board.has_kingside_castling_rights(us) else 0.0
    out[770] = 1.0 if board.has_queenside_castling_rights(us) else 0.0
    out[771] = 1.0 if board.has_kingside_castling_rights(not us) else 0.0
    out[772] = 1.0 if board.has_queenside_castling_rights(not us) else 0.0

    hmc = board.halfmove_clock
    out[773] = (hmc / 100.0) if hmc < 100 else 1.0

    out[774] = (our_material - their_material) / _MAX_SIDE_MATERIAL
    out[775] = (our_material + their_material) / (2.0 * _MAX_SIDE_MATERIAL)

    return out
