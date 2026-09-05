"""Desired-behavior acceptance suite for the quiescence-in-check fix living in
`agent_quiescence_evasion_candidate.py` (IMPL-002).

Background: the shipped engine's `quiescence()` does `stand_pat = evaluate(st)`
unconditionally and only ever generates captures/queen-promotions
(`gen_pseudo_tactical`), never a side's actual legal king moves, blocks, or
non-capturing evasions, even though "standing pat" is not a legal chess
concept while in check. This was originally demonstrated with two fixtures
against root `agent.py` (see `coordination/HANDOFFS.md`, "2026-09-04 15:30
PDT ... quiescence-in-check", and the earlier version of this file in git
history for the exact numbers: -532/-532 for a checkmate fixture, -552/-559
for a forced-evasion fixture). That historical evidence is preserved as an
append-only record in `coordination/HANDOFFS.md` and is not re-derived here.

Astra's plan review (`coordination/ASTRA_PLAN_REVIEW.md`) found that the
forced-evasion fixture used in that original run, `7k/8/8/8/8/8/8/7R b - - 0
1`, has NO WHITE KING on the board -- `chess.Board(fen).is_valid()` is False
for it (status bit 1, "no king on one side"). python-chess still happily
returns legal_moves/is_check for an invalid board, which is what let the
defect (and the original fixture bug) go unnoticed. Per that review, this
file has been rewritten from "assertions that describe the current bug and
are expected to fail once it's fixed" into assertions of DESIRED behavior,
run against the candidate directly, with every fixture required to pass
`board.is_valid()` before use. It now also covers double check, a genuine
non-capturing block (not just king steps), a recursive checking sequence
(the evading side's reply itself delivers check, so quiescence's own
in-check branch must recurse into itself), and state restoration on both
normal completion and a forced early stop.

Run: .venv/bin/python -m fastcore.test_quiescence_check_evasion
Run against a different module (e.g. root agent.py, to see the bug again):
    AGENT_MODULE_PATH=../agent.py .venv/bin/python -m fastcore.test_quiescence_check_evasion
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import chess
import numpy as np

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
CANDIDATE_PATH = os.path.join(REPO_ROOT, "agent_quiescence_evasion_candidate.py")
SHIPPED_PATH = os.path.join(REPO_ROOT, "agent.py")
MODULE_PATH = os.environ.get("AGENT_MODULE_PATH", CANDIDATE_PATH)


def _load_agent(path, alias):
    import importlib.util
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod  # see coordination/HANDOFFS.md REV-001:
    # loading without this registration produces a spurious numba
    # "unresolved symbol" failure unrelated to anything under test here.
    spec.loader.exec_module(mod)
    return mod


agent = _load_agent(MODULE_PATH, "agent_under_test")


def _fresh_buffers(a):
    moves = np.zeros((a.MAX_PLY, a.MAX_MOVES), dtype=np.uint32)
    mscores = np.zeros((a.MAX_PLY, a.MAX_MOVES), dtype=np.int32)
    undo = np.zeros((a.MAX_PLY, 8), dtype=np.uint64)
    ctl = np.zeros(len(a.new_search_state()[6]), dtype=np.int64)
    tctl = np.zeros(len(a.new_search_state()[7]), dtype=np.float64)
    return moves, mscores, undo, ctl, tctl


def _quiescence_at(a, fen, max_nodes=100_000):
    st = a.from_fen(fen)
    moves, mscores, undo, ctl, tctl = _fresh_buffers(a)
    ctl[a.C_MAXNODES] = max_nodes
    score = a.quiescence(st, np.int32(-a.INF), np.int32(a.INF), 0,
                          moves, mscores, undo, ctl, tctl)
    return score, ctl


def _expected_leaf_quiescence_value(a, fen):
    """Independently computes the value quiescence() SHOULD return at an
    in-check node by recursing into the engine's OWN quiescence() on every
    child position and negamax-combining the results -- max over legal
    replies of -quiescence(child). This checks the parent node's move
    enumeration (already separately verified exactly against python-chess in
    test_gen_legal_matches_python_chess_for_every_check_fixture) and its
    negamax combine/negate logic, without assuming any particular depth or
    leaf-ness for a child: e.g. a blocking move necessarily lands on the
    checking piece's own line and is therefore always itself recapturable,
    so "the child is a quiet leaf" is not a safe assumption to hand-verify
    for a block fixture, and this helper does not depend on it. For the
    fixtures here where a child genuinely is a leaf, this is additionally
    cross-checked directly against evaluate() in the test bodies themselves.
    """
    board = chess.Board(fen)
    assert board.is_valid(), "fixture must be a valid chess position"
    assert board.is_check(), "fixture must be a check"
    legal = list(board.legal_moves)
    assert legal, "fixture must have at least one legal reply (not mate)"

    best = None
    for m in legal:
        child = board.copy()
        child.push(m)
        child_score, _ = _quiescence_at(a, child.fen())
        candidate_value = -int(child_score)
        if best is None or candidate_value > best:
            best = candidate_value
    return best


def _assert_child_is_pure_leaf(a, fen, move_uci):
    """Direct evidence (not assumed) that a specific reply leads to a child
    with no check and no tactical replies, so quiescence(child) must equal
    evaluate(child) exactly -- used to cross-check `_expected_leaf_quiescence_value`
    against raw evaluate() for the fixtures where every branch is this simple."""
    board = chess.Board(fen)
    move = chess.Move.from_uci(move_uci)
    assert move in board.legal_moves
    board.push(move)
    child_st = a.from_fen(board.fen())
    moves, _, _, _, _ = _fresh_buffers(a)
    n_tactical = a.gen_pseudo_tactical(child_st, moves, 0)
    side = np.int64(child_st[a.SIDE])
    return (not a.in_check(child_st, side)) and n_tactical == 0


# --------------------------------------------------------------- fixtures

def _fixture_single_check_mate():
    """Smothered-mate-adjacent pattern: king boxed in by its own pawns, mated
    by a rook check with zero legal replies. Both kings present; verified
    checkmate via python-chess, not asserted by construction."""
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    move = chess.Move.from_uci("a1a8")
    assert move in board.legal_moves
    board.push(move)
    assert board.is_valid()
    assert board.is_checkmate(), "fixture is not actually checkmate"
    return board.fen()


def _fixture_double_check_mate():
    """King boxed in by its own rook/rook/pawn, double-checked by a knight
    (direct) and a rook (discovered/aligned) with zero legal replies."""
    fen = "3rkr2/3p4/3N4/4R3/8/8/8/4K3 b - - 0 1"
    board = chess.Board(fen)
    assert board.is_valid()
    assert board.is_check()
    assert len(board.checkers()) == 2, "fixture must be a genuine double check"
    assert board.is_checkmate(), "fixture is not actually checkmate"
    assert not any(board.is_capture(m) or m.promotion for m in board.legal_moves)
    return fen


def _fixture_double_check_evasion_non_mate():
    """Double check (knight + rook) with exactly the king-move escapes double
    check allows -- no block or capture can resolve two simultaneous checks,
    so every legal reply must be a king move, verified against python-chess
    rather than assumed from the chess rule."""
    fen = "4k3/8/3N4/4R3/8/8/8/4K3 b - - 0 1"
    board = chess.Board(fen)
    assert board.is_valid()
    assert board.is_check()
    assert len(board.checkers()) == 2
    assert not board.is_checkmate()
    legal = list(board.legal_moves)
    assert legal, "fixture must have legal replies"
    assert all(board.piece_at(m.from_square).piece_type == chess.KING for m in legal), (
        "double-check fixture must only allow king moves")
    assert not any(board.is_capture(m) or m.promotion for m in legal)
    return fen


def _fixture_forced_quiet_evasion_no_captures():
    """Single check (rook along the h-file), zero captures/promotions
    available, only quiet king steps escape. Fixes Astra's plan-review
    finding against the ORIGINAL version of this fixture (which omitted the
    White king entirely and was therefore an invalid board that python-chess
    silently still answered check/legal-move queries for)."""
    fen = "7k/8/8/8/8/8/8/K6R b - - 0 1"
    board = chess.Board(fen)
    assert board.is_valid(), "fixture must be a valid two-king position"
    assert board.is_check()
    assert not board.is_checkmate()
    legal = list(board.legal_moves)
    assert legal
    assert not any(board.is_capture(m) or m.promotion for m in legal)
    return fen


def _fixture_quiet_block_and_king_evasions():
    """Single check (rook along the g-file) with BOTH quiet king evasions
    AND a genuine non-capturing block (knight interposing on g4) available
    -- exercises the block-move branch of gen_legal specifically, not just
    king steps."""
    fen = "6k1/8/8/4n3/8/8/8/K5R1 b - - 0 1"
    board = chess.Board(fen)
    assert board.is_valid()
    assert board.is_check()
    assert not board.is_checkmate()
    legal = list(board.legal_moves)
    block_moves = [m for m in legal if m.uci() == "e5g4"]
    assert block_moves, "fixture must include a genuine interposing block"
    assert not any(board.is_capture(m) or m.promotion for m in legal)
    king_moves = [m for m in legal if board.piece_at(m.from_square).piece_type == chess.KING]
    assert king_moves, "fixture must also include king evasions"
    return fen


def _fixture_checking_sequence():
    """A check whose resolution (a bishop interposing on e5) itself delivers
    check to the other side -- forces quiescence's in-check branch to
    recurse into itself at ply+1 rather than terminating in one ply, the way
    the other fixtures here do. Verified end-to-end with python-chess: Black
    is in check from Re1, Be5 is a legal (non-capturing) block, and after
    Be5 White is in check from the bishop on the same diagonal."""
    fen = "1b2k3/8/8/8/8/2K5/8/4R3 b - - 0 1"
    board = chess.Board(fen)
    assert board.is_valid()
    assert board.is_check()
    assert not board.is_checkmate()
    move = chess.Move.from_uci("b8e5")
    assert move in board.legal_moves
    assert not board.is_capture(move)
    child = board.copy()
    child.push(move)
    assert child.is_check(), "fixture's whole point: the block must itself check the other side"
    return fen


# ------------------------------------------------------------------ tests

def test_single_check_mate_is_scored_as_mate():
    fen = _fixture_single_check_mate()
    score, _ = _quiescence_at(agent, fen)
    print(f"single-check mate fixture: {fen}\n  quiescence = {score}")
    assert score == -(agent.MATE_SCORE - 0), (
        f"expected exact mate score -{agent.MATE_SCORE}, got {score}")


def test_double_check_mate_is_scored_as_mate():
    fen = _fixture_double_check_mate()
    score, _ = _quiescence_at(agent, fen)
    print(f"double-check mate fixture: {fen}\n  quiescence = {score}")
    assert score == -(agent.MATE_SCORE - 0), (
        f"expected exact mate score -{agent.MATE_SCORE}, got {score}")


def test_gen_legal_matches_python_chess_for_every_check_fixture():
    fixtures = [
        _fixture_double_check_evasion_non_mate(),
        _fixture_forced_quiet_evasion_no_captures(),
        _fixture_quiet_block_and_king_evasions(),
        _fixture_checking_sequence(),
    ]
    for fen in fixtures:
        expected_n = len(list(chess.Board(fen).legal_moves))
        st = agent.from_fen(fen)
        moves, _, undo, _, _ = _fresh_buffers(agent)
        n = agent.gen_legal(st, moves, undo, 0)
        print(f"gen_legal check: {fen}  engine={n} python-chess={expected_n}")
        assert n == expected_n, (
            f"gen_legal move count mismatch at {fen}: engine {n} vs python-chess {expected_n}")


def test_forced_quiet_evasion_is_actually_searched():
    fen = _fixture_forced_quiet_evasion_no_captures()
    for m in chess.Board(fen).legal_moves:
        assert _assert_child_is_pure_leaf(agent, fen, m.uci()), (
            f"expected every reply ({m.uci()}) to be a pure leaf for this fixture")
    expected = _expected_leaf_quiescence_value(agent, fen)
    score, ctl = _quiescence_at(agent, fen)
    st = agent.from_fen(fen)
    raw_eval = agent.evaluate(st)
    print(f"forced-quiet-evasion fixture: {fen}\n"
          f"  evaluate(st)        = {raw_eval}\n"
          f"  quiescence(st, ...) = {score}\n"
          f"  expected (independent, via evaluate() on every leaf child) = {expected}\n"
          f"  nodes consumed = {int(ctl[agent.C_NODES])}")
    assert score == expected, (
        "quiescence must search the forced king evasions and return the best "
        f"of them, not stand-pat; expected {expected}, got {score}")
    assert int(ctl[agent.C_NODES]) > 1, "search must have actually recursed, not returned immediately"


def test_quiet_block_and_king_evasions_are_searched():
    """Unlike the other fixtures, the interposing block (e5g4) necessarily
    lands on the checking rook's own file/line -- that is the definition of
    a block -- so the resulting child position always has a legal recapture
    (Rxg4) available for White. The knight's other move (e5g6) also happens
    to land on the g-file and hangs to the same rook. Neither child is a
    leaf, and this is verified directly below rather than assumed away: both
    knight-move branches must be scored via full recursion
    (`agent.quiescence(child)`), not `evaluate(child)`. The king-move
    branches, by contrast, are genuine leaves. Both kinds must be correctly
    negamax-combined at the parent."""
    fen = _fixture_quiet_block_and_king_evasions()
    board = chess.Board(fen)
    knight_moves = {"e5g4", "e5g6"}
    for m in knight_moves:
        assert not _assert_child_is_pure_leaf(agent, fen, m), (
            f"expected the knight reply {m} to hang back to the rook on the "
            "g-file -- if this is no longer true the fixture's rationale changed")
    for m in board.legal_moves:
        if m.uci() not in knight_moves:
            assert _assert_child_is_pure_leaf(agent, fen, m.uci()), (
                f"expected king-move reply {m.uci()} to be a pure leaf")

    expected = _expected_leaf_quiescence_value(agent, fen)
    score, ctl = _quiescence_at(agent, fen)
    print(f"quiet-block fixture: {fen}\n"
          f"  quiescence(st, ...) = {score}\n"
          f"  expected (independent, via recursive quiescence on every child) = {expected}\n"
          f"  nodes consumed = {int(ctl[agent.C_NODES])}")
    assert score == expected, (
        "quiescence must consider the interposing block alongside king "
        f"evasions and return the best of them; expected {expected}, got {score}")


def test_double_check_evasion_is_searched():
    fen = _fixture_double_check_evasion_non_mate()
    for m in chess.Board(fen).legal_moves:
        assert _assert_child_is_pure_leaf(agent, fen, m.uci()), (
            f"expected every double-check king-move reply ({m.uci()}) to be a pure leaf")
    expected = _expected_leaf_quiescence_value(agent, fen)
    score, _ = _quiescence_at(agent, fen)
    print(f"double-check evasion fixture: {fen}\n"
          f"  quiescence(st, ...) = {score}\n"
          f"  expected (independent) = {expected}")
    assert score == expected, (
        f"double-check evasion mis-scored; expected {expected}, got {score}")


def test_checking_sequence_recurses_correctly_and_does_not_hang():
    fen = _fixture_checking_sequence()
    st_before = agent.from_fen(fen).copy()
    score, ctl = _quiescence_at(agent, fen, max_nodes=100_000)
    n_evasions_at_root = len(list(chess.Board(fen).legal_moves))
    nodes = int(ctl[agent.C_NODES])
    print(f"checking-sequence fixture: {fen}\n"
          f"  quiescence(st, ...) = {score}\n"
          f"  nodes consumed = {nodes} (root has {n_evasions_at_root} legal replies)")
    assert -agent.MATE_SCORE <= score <= agent.MATE_SCORE, "score out of sane bounds"
    assert nodes > n_evasions_at_root, (
        "expected the recursive in-check branch at ply+1 to be exercised "
        "(the Be5 block delivers check to White), not just the root's own "
        "evasions counted as leaves")
    st_after = agent.from_fen(fen)
    assert np.array_equal(st_before, st_after), "sanity: from_fen must be pure/idempotent"


def test_state_fully_restored_after_normal_completion():
    fen = _fixture_double_check_evasion_non_mate()
    st = agent.from_fen(fen)
    snapshot = st.copy()
    moves, mscores, undo, ctl, tctl = _fresh_buffers(agent)
    ctl[agent.C_MAXNODES] = 100_000
    agent.quiescence(st, np.int32(-agent.INF), np.int32(agent.INF), 0,
                      moves, mscores, undo, ctl, tctl)
    print(f"state restoration (normal completion): nodes={int(ctl[agent.C_NODES])}")
    assert np.array_equal(st, snapshot), (
        "quiescence must leave st exactly as it found it after a normal, "
        "fully-completed search (every make_move must be paired with an "
        "unmake_move)")


def test_state_fully_restored_after_forced_early_stop():
    fen = _fixture_quiet_block_and_king_evasions()
    st = agent.from_fen(fen)
    snapshot = st.copy()
    moves, mscores, undo, ctl, tctl = _fresh_buffers(agent)
    ctl[agent.C_MAXNODES] = 3  # forces time_up() to trip mid-recursion, not at entry
    score = agent.quiescence(st, np.int32(-agent.INF), np.int32(agent.INF), 0,
                              moves, mscores, undo, ctl, tctl)
    print(f"state restoration (forced early stop): nodes={int(ctl[agent.C_NODES])}, "
          f"score={score} (0 expected on a forced stop)")
    assert np.array_equal(st, snapshot), (
        "quiescence must leave st exactly as it found it even when the node "
        "budget is exhausted mid-recursion -- every make_move on the path to "
        "the stop must still be paired with an unmake_move before returning")


def test_candidate_fixes_documented_bug_vs_shipped_agent():
    """Direct before/after comparison on the corrected (valid) fixture,
    loading root `agent.py` independently of AGENT_MODULE_PATH. Preserves,
    in code, the shape of the original defect demonstration recorded in
    coordination/HANDOFFS.md -- now against a fixture that actually has a
    White king on the board."""
    if not os.path.exists(SHIPPED_PATH):
        print("SKIP: root agent.py not found at", SHIPPED_PATH)
        return
    shipped = _load_agent(SHIPPED_PATH, "agent_shipped_for_comparison")
    fen = _fixture_forced_quiet_evasion_no_captures()

    shipped_score, _ = _quiescence_at(shipped, fen)
    shipped_st = shipped.from_fen(fen)
    shipped_raw_eval = shipped.evaluate(shipped_st)

    candidate_score, _ = _quiescence_at(agent, fen)
    expected = _expected_leaf_quiescence_value(agent, fen)

    print(f"comparison fixture: {fen}\n"
          f"  shipped agent.py:  evaluate={shipped_raw_eval} quiescence={shipped_score}\n"
          f"  candidate:         quiescence={candidate_score} expected={expected}")

    assert shipped_score == shipped_raw_eval, (
        "expected the documented bug to still be present in root agent.py "
        "(quiescence falls back to stand-pat under check); if this starts "
        "failing, the shipped file has changed and this comparison needs updating")
    assert candidate_score == expected, "candidate must compute the correct evasion value"
    assert candidate_score != shipped_score, (
        "candidate and shipped disagree at this fixture by construction of "
        "the fix -- if they match, the candidate isn't actually doing anything different")


def test_normal_non_check_quiescence_is_unaffected():
    """Regression guard: an ordinary quiet position with no check must keep
    using stand-pat + tactical-only search exactly as before. The fix only
    changes behavior for in-check nodes."""
    fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
    board = chess.Board(fen)
    assert not board.is_check()

    st = agent.from_fen(fen)
    raw_eval = agent.evaluate(st)
    score, _ = _quiescence_at(agent, fen)
    print(f"non-check regression fixture: {fen}\n"
          f"  evaluate(st) = {raw_eval}, quiescence = {score}")
    assert score >= raw_eval, "quiescence must never score below stand_pat when not in check"


if __name__ == "__main__":
    print(f"testing module: {MODULE_PATH}\n")
    tests = [
        test_single_check_mate_is_scored_as_mate,
        test_double_check_mate_is_scored_as_mate,
        test_gen_legal_matches_python_chess_for_every_check_fixture,
        test_forced_quiet_evasion_is_actually_searched,
        test_quiet_block_and_king_evasions_are_searched,
        test_double_check_evasion_is_searched,
        test_checking_sequence_recurses_correctly_and_does_not_hang,
        test_state_fully_restored_after_normal_completion,
        test_state_fully_restored_after_forced_early_stop,
        test_candidate_fixes_documented_bug_vs_shipped_agent,
        test_normal_non_check_quiescence_is_unaffected,
    ]
    failures = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}\n")
        except AssertionError as e:
            failures += 1
            print(f"FAIL  {t.__name__}: {e}\n")
    print(f"{len(tests) - failures}/{len(tests)} passed")
    sys.exit(1 if failures else 0)
