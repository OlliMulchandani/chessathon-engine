"""Sanity + self-play harness for agent.py. Not part of the submission zip.

Run with: .venv/bin/python tests/test_agent.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import chess
import agent


def reset_agent_state():
    agent.TT.clear()
    agent.history_table.clear()
    agent.persistent_history.clear()
    agent.search_counts.clear()


def check_legal_move_returned(fen, time_left_ms, label):
    board = chess.Board(fen)
    legal = {m.uci() for m in board.legal_moves}
    move_uci = agent.get_move(fen, time_left_ms)
    assert move_uci in legal, f"[{label}] illegal move {move_uci} for fen {fen}, legal={legal}"
    print(f"OK  {label}: {move_uci}")


def test_edge_positions():
    reset_agent_state()
    cases = [
        ("start position", chess.STARTING_FEN, 120_000),
        ("only move", "7k/8/8/8/8/8/6PP/6K1 w - - 0 1", 5_000),  # forced-ish, still multiple legal moves, sanity
        ("en passant available", "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", 5_000),
        ("promotion available", "8/P6k/8/8/8/8/7K/8 w - - 0 1", 5_000),
        ("insufficient material", "8/8/8/4k3/8/8/8/4K3 w - - 0 1", 5_000),
        ("low clock", chess.STARTING_FEN, 800),
        ("very low clock", chess.STARTING_FEN, 120),
        ("in check, not mate", "rnbqkbnr/pppp1Bpp/8/4p3/4P3/8/PPPP1PPP/RNBQK1NR b KQkq - 0 2", 5_000),
        ("mate in 1 for us", "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", 5_000),
    ]
    for label, fen, tl in cases:
        check_legal_move_returned(fen, tl, label)


def test_never_exceeds_time_budget():
    reset_agent_state()
    board_fen = chess.STARTING_FEN
    for tl in (500, 1500, 5000, 30_000):
        start = time.monotonic()
        move = agent.get_move(board_fen, tl)
        elapsed_ms = (time.monotonic() - start) * 1000
        print(f"time_left={tl}ms -> thought for {elapsed_ms:.0f}ms, move={move}")
        assert elapsed_ms < tl, f"used more wall time ({elapsed_ms:.0f}ms) than the clock had ({tl}ms)"


def test_self_play_short_game(max_plies=40, time_left_ms=3000):
    reset_agent_state()
    board = chess.Board()
    white_clock = time_left_ms
    black_clock = time_left_ms
    for ply in range(max_plies):
        if board.is_game_over():
            break
        clock = white_clock if board.turn == chess.WHITE else black_clock
        start = time.monotonic()
        move_uci = agent.get_move(board.fen(), clock)
        elapsed_ms = (time.monotonic() - start) * 1000
        move = chess.Move.from_uci(move_uci)
        assert move in board.legal_moves, f"illegal move {move_uci} at ply {ply}, fen={board.fen()}"
        board.push(move)
        if board.turn == chess.WHITE:
            black_clock = black_clock - elapsed_ms + 500
        else:
            white_clock = white_clock - elapsed_ms + 500
        assert white_clock > 0 and black_clock > 0, "a side would have flagged"
    print(f"self-play OK, {board.fullmove_number} full moves, result-ish: {board.result(claim_draw=True)}")
    print(board)


def test_repetition_draw_threshold_is_exact():
    # The FEN alone carries no game history, so `persistent_history` is the only
    # place a real prior occurrence is recorded. Confirm the draw score fires
    # exactly at a true third occurrence, not a second -- a position that has
    # happened twice before is not yet a repetition draw, and scoring it as
    # one would make the engine needlessly give up equal material or duck a
    # perfectly legal transposition while winning.
    reset_agent_state()
    # White up a queen and not in check: insufficient-material and check-based
    # early-outs can't explain a 0 score here, only the repetition logic can.
    board = chess.Board("7k/8/8/8/8/8/3Q4/6K1 w - - 0 1")
    key = agent.chess.polyglot.zobrist_hash(board)

    agent.deadline = time.monotonic() + 5
    agent.persistent_history[key] = 2
    score_second_occurrence = agent.negamax(board.copy(), 2, -agent.INF, agent.INF, 0)
    assert score_second_occurrence > 500, (
        f"a real second occurrence must not be scored as a draw (got {score_second_occurrence})")
    agent.persistent_history[key] = 3
    score_third_occurrence = agent.negamax(board.copy(), 2, -agent.INF, agent.INF, 0)
    assert score_third_occurrence == 0, "a true third occurrence must score as a draw"
    print("OK  repetition threshold fires at the true third occurrence, not the second")


def test_tablebase_integration():
    # These guard the inlined copy in agent.py against drifting from the
    # independently-tested tb/probe.py reference -- see tb/REPORT.md for how
    # each of these was found as a real bug during that testing.
    reset_agent_state()
    agent._tb_load()
    if agent._tb is None:
        print("SKIP tablebase tests: no syzygy tables found at", agent.SYZYGY_DIR)
        return

    # KRvK is always winning; the tablebase should answer instantly (no search).
    board = chess.Board("7k/8/8/8/8/8/R7/6K1 w - - 0 1")
    t0 = time.time()
    move_uci = agent.get_move(board.fen(), 5000)
    elapsed_ms = (time.time() - t0) * 1000
    assert chess.Move.from_uci(move_uci) in board.legal_moves
    assert elapsed_ms < 200, f"tablebase lookup should be near-instant, took {elapsed_ms:.0f}ms"
    print(f"OK  KRvK answered from tablebase in {elapsed_ms:.1f}ms: {move_uci}")

    # Mirrored material key: White is the weaker side (KvKR, not KRvK). This
    # was the first of the three bugs found -- coverage derived from filenames
    # alone silently missed this orientation.
    board = chess.Board("7k/8/8/8/8/8/r7/6K1 w - - 0 1")
    mv = agent.best_tb_move(board)
    assert mv is not None, "mirrored material key (White is the weaker side) must still be covered"
    print(f"OK  mirrored key (White weaker side) answered: {mv.uci()}")

    # A position one move from checkmate should find it immediately.
    # (Verified programmatically first: f6d8 and f6g7 both mate here -- an
    # earlier hand-picked "obvious mate" fixture turned out to hang the rook
    # to a king capture instead, which is exactly the kind of manual-FEN
    # mistake worth not repeating.)
    board = chess.Board("6k1/8/5QK1/8/8/8/8/8 w - - 0 1")
    mv = agent.best_tb_move(board)
    assert mv is not None
    board.push(mv)
    assert board.is_checkmate(), f"expected an immediate mate, got {mv.uci()}"
    print(f"OK  finds an available tablebase mate: {mv.uci()}")

    # Full self-play KRvK must actually convert, not shuffle into a draw.
    reset_agent_state()
    board = chess.Board("7k/8/8/8/8/8/R7/6K1 w - - 0 1")
    for ply in range(80):
        if board.is_game_over(claim_draw=True):
            break
        mv = chess.Move.from_uci(agent.get_move(board.fen(), 5000))
        assert mv in board.legal_moves
        board.push(mv)
    assert board.is_checkmate(), f"KRvK self-play should end in mate, got {board.result(claim_draw=True)}"
    print(f"OK  KRvK self-play converts to mate in {ply} plies via tablebase")

    # Castling rights still present must never be probed, even with few pieces
    # (Syzygy tables assume castling rights are gone).
    board = chess.Board("4k2r/8/8/8/8/8/8/4K2R w Kk - 0 1")
    assert agent.best_tb_move(board) is None, "must not probe a position with castling rights"
    print("OK  declines to probe a position with castling rights")


def test_repetition_awareness():
    reset_agent_state()
    # Force a position where shuffling a king back and forth repeats;
    # engine should not crash and should eventually break away if losing is avoidable.
    board = chess.Board("7k/8/8/8/8/8/6Q1/6K1 w - - 0 1")  # white up a queen, must not repeat into a draw
    seen_moves = []
    for _ in range(8):
        move_uci = agent.get_move(board.fen(), 5000)
        move = chess.Move.from_uci(move_uci)
        assert move in board.legal_moves
        board.push(move)
        seen_moves.append(move_uci)
        if board.is_game_over():
            break
    print("repetition-awareness moves:", seen_moves, "game_over:", board.is_game_over())


if __name__ == "__main__":
    test_edge_positions()
    test_never_exceeds_time_budget()
    test_repetition_draw_threshold_is_exact()
    test_tablebase_integration()
    test_repetition_awareness()
    test_self_play_short_game()
    print("\nALL TESTS PASSED")
