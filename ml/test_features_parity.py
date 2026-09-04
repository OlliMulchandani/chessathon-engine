"""Golden-equivalence test: ml/features.py vs ml/shipping_features.py.

The training features and the features the submitted agent computes at
inference MUST be identical bit for bit.  They live in two files (the shipped
agent.py has to be self-contained), so copy-paste drift is a real risk and
would silently corrupt every evaluation without raising an error.  This test is
the guard.

Run:  .venv/bin/python ml/test_features_parity.py
 or:  .venv/bin/python -m pytest ml/test_features_parity.py
"""

import os
import random
import sys

import chess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import features as train_features            # noqa: E402  (source of truth)
import shipping_features as ship_features    # noqa: E402  (hand copy)

N_POSITIONS = 200

_OPENING_FENS = [
    chess.STARTING_FEN,
    "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",   # Ruy Lopez
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",      # Sicilian
    "rnbqkbnr/ppp1pppp/8/3p4/2PP4/8/PP2PPPP/RNBQKBNR b KQkq c3 0 2",       # Queen's Gambit
    "8/8/4k3/8/8/4K3/4P3/8 w - - 0 1",                                     # bare endgame
    "4k2r/8/8/8/8/8/8/R3K3 w Qk - 0 1",                                    # odd castling rights
]


def random_positions(n, seed=1234):
    """Walk random legal games and collect ``n`` distinct legal positions."""
    rng = random.Random(seed)
    seen = set()
    out = []
    while len(out) < n:
        board = chess.Board(rng.choice(_OPENING_FENS))
        for _ in range(rng.randint(0, 60)):
            if board.is_game_over(claim_draw=False):
                break
            board.push(rng.choice(list(board.legal_moves)))
            fen = board.fen()
            if fen in seen:
                continue
            seen.add(fen)
            out.append(board.copy())
            if len(out) >= n:
                break
    return out[:n]


def test_parity_train_vs_shipping():
    """The two implementations must agree exactly on every position."""
    boards = random_positions(N_POSITIONS)
    assert len(boards) == N_POSITIONS
    for board in boards:
        a = train_features.board_to_features(board)
        b = ship_features.board_to_features(board)
        assert a.dtype == np.float32 and b.dtype == np.float32, "dtype must be float32"
        assert a.shape == (train_features.FEATURE_DIM,), a.shape
        assert b.shape == (ship_features.NN_FEATURE_DIM,), b.shape
        assert np.array_equal(a, b), f"feature mismatch on {board.fen()}"


def test_colour_mirror_invariance():
    """Canonicalisation claim: mirroring the board changes nothing but dim 768.

    ``chess.Board.mirror`` flips ranks and swaps colours (castling rights
    included), which is exactly the transform board_to_features undoes.
    """
    for board in random_positions(N_POSITIONS, seed=99):
        a = train_features.board_to_features(board)
        b = train_features.board_to_features(board.mirror())
        assert np.array_equal(np.delete(a, 768), np.delete(b, 768)), (
            f"mirror invariance broken on {board.fen()}")


def test_start_position_layout():
    """Spot-check a few indices against the documented layout."""
    f = train_features.board_to_features(chess.Board())
    assert f.shape == (776,)
    # White to move, so "us" = White. e2 (square 12) holds a white pawn.
    assert f[0 * 64 + chess.E2] == 1.0
    # Their king (black) is on e8.
    assert f[384 + (chess.KING - 1) * 64 + chess.E8] == 1.0
    assert f[768] == 1.0                      # white to move
    assert f[769] == f[770] == f[771] == f[772] == 1.0   # all castling rights
    assert f[773] == 0.0                      # halfmove clock 0
    assert f[774] == 0.0                      # equal material
    assert abs(f[775] - 1.0) < 1e-6           # full material on the board
    assert f.sum() == 32 + 1 + 4 + 0 + 0 + 1  # 32 pieces + stm + 4 castling + total

    # Same position with Black to move: the "our pieces" half must now hold the
    # black pieces, mirrored onto White's squares.
    board = chess.Board()
    board.turn = chess.BLACK
    g = train_features.board_to_features(board)
    assert g[0 * 64 + chess.E2] == 1.0        # black e7 pawn mirrors to e2
    assert g[768] == 0.0


EDGE_FENS = [
    # bare kings
    "8/8/4k3/8/8/4K3/8/8 w - - 0 1",
    "8/8/4k3/8/8/4K3/8/8 b - - 0 1",
    # en passant available (deliberately NOT encoded -- must still agree)
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    # promotion imminent, both colours
    "8/P6k/8/8/8/8/6Kp/8 w - - 0 1",
    "8/P6k/8/8/8/8/6Kp/8 b - - 0 1",
    # many promoted queens on one side
    "QQQQQQQQ/QQQQQQQQ/8/8/8/8/6k1/6K1 w - - 0 1",
    "QQQQQQQQ/QQQQQQQQ/8/8/8/8/6k1/6K1 b - - 0 1",
    # partial castling rights only
    "r3k2r/8/8/8/8/8/8/R3K2R w Kq - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R b Qk - 0 1",
    # no castling rights at all, dense middlegame
    "r2q1rk1/pp2ppbp/2np1np1/2p5/2P1P3/2NP1N2/PP2BPPP/R1BQ1RK1 w - - 4 9",
    "r2q1rk1/pp2ppbp/2np1np1/2p5/2P1P3/2NP1N2/PP2BPPP/R1BQ1RK1 b - - 4 9",
    # side to move in check
    "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",
    # maximum halfmove clock
    "8/8/4k3/8/8/4K3/8/8 w - - 99 120",
]


def test_edge_case_positions():
    """Hand-picked positions that a random walk is unlikely to reach.

    The shipping copy walks raw bitboards while ml/features.py walks
    ``board.piece_map()`` -- genuinely different code, so the corners matter.
    """
    for fen in EDGE_FENS:
        board = chess.Board(fen)
        a = train_features.board_to_features(board)
        b = ship_features.board_to_features(board)
        assert np.array_equal(a, b), f"feature mismatch on edge case {fen}"
        assert a.sum() > 0, fen
        # mirror invariance must survive the corners too
        m = train_features.board_to_features(board.mirror())
        assert np.array_equal(np.delete(a, 768), np.delete(m, 768)), fen


def test_halfmove_clock_clipping():
    board = chess.Board("8/8/4k3/8/8/4K3/8/8 w - - 250 300")
    f = train_features.board_to_features(board)
    assert f[773] == 1.0
    assert np.array_equal(f, ship_features.board_to_features(board))


def main():
    tests = [
        test_parity_train_vs_shipping,
        test_colour_mirror_invariance,
        test_start_position_layout,
        test_edge_case_positions,
        test_halfmove_clock_clipping,
    ]
    for test in tests:
        test()
        print(f"PASS  {test.__name__}")
    print(f"\nAll {len(tests)} feature tests passed "
          f"({N_POSITIONS} random positions per parity test).")


if __name__ == "__main__":
    main()
