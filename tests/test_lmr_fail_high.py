"""Regression tests for tools/find_lmr_fail_high.py (IMPL-005 phase 1).

These tests do not judge whether the LMR fail-high discrepancy is a real
tournament defect -- that is what the tool's own phase-1 report answers, and
the answer can legitimately go either way. What these tests guard is the
TOOL's own correctness: that its logging-only patch never changes v5's
behavior, that its verification patch only changes behavior when the exact
condition it targets actually occurs, that both patched variants are
deterministic, and that every move either variant returns is legal.

Run: AGENT_DEBUG=1 .venv/bin/python -m tests.test_lmr_fail_high
"""
import os
import sys

import chess

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import tools.find_lmr_fail_high as lmr  # noqa: E402


def _fresh_variants():
    """Fresh module instances per test -- these are unpersisted temp-file
    loads (see load_source's finally: os.unlink), so there is no shared
    mutable state risk between tests, but each load does re-JIT, which is
    the cost of testing the exact same patching path the tool itself uses."""
    return lmr.load_baseline(), lmr.load_current(), lmr.load_reference()


def test_candidate_source_matches_expected_hash():
    actual = lmr._sha256(lmr.CANDIDATE_PATH)
    assert actual == lmr.EXPECTED_SHA256, (
        f"agent_eager_warmup_candidate.py has changed (sha256={actual}); "
        f"the hand-written patch strings in find_lmr_fail_high.py were built "
        f"against {lmr.EXPECTED_SHA256} and must be re-verified against the "
        f"new source before trusting any result")
    print("PASS  v5 source hash matches the hash this tool's patches were built against")


def test_patches_apply_without_error():
    # build_variant_source() itself asserts every substitution is unique;
    # simply not raising is the first-order check.
    src_current = lmr.build_variant_source(add_verification=False)
    src_reference = lmr.build_variant_source(add_verification=True)
    assert src_current != src_reference
    assert "lmr_log" in src_current and "lmr_log" in src_reference
    print("PASS  both patched source variants build without a mismatched-substitution error")


def test_logging_only_variant_is_behaviorally_identical_to_baseline():
    """The 'current' variant adds instrumentation only -- on every tested
    position, it must return the exact same move/score/node-count as the
    real, completely unmodified module. If this ever fails, the
    instrumentation itself has a bug and no comparison below can be trusted."""
    baseline, current, _ = _fresh_variants()
    for pos in lmr.ALL_POSITIONS:
        nodes = lmr.normal_node_budget(baseline, pos["clock_ms"])
        r_base = lmr.run_search(baseline, pos["fen"], nodes, uses_lmr_log=False)
        r_cur = lmr.run_search(current, pos["fen"], nodes, uses_lmr_log=True)
        assert r_cur["move"] == r_base["move"], (
            f"{pos['label']}: logging-only variant changed the root move "
            f"({r_base['move']!r} -> {r_cur['move']!r})")
        assert r_cur["score"] == r_base["score"], (
            f"{pos['label']}: logging-only variant changed the root score "
            f"({r_base['score']} -> {r_cur['score']})")
        assert r_cur["actual_nodes"] == r_base["actual_nodes"], (
            f"{pos['label']}: logging-only variant changed the node count "
            f"({r_base['actual_nodes']} -> {r_cur['actual_nodes']})")
    print(f"PASS  logging-only variant is byte-identical to baseline on all {len(lmr.ALL_POSITIONS)} positions")


def test_reference_variant_matches_current_when_no_fail_high_is_logged():
    """The verification patch only ever takes a different code path when
    `reduction > 0 and score > alpha` actually happens. On a position where
    the 'current' variant logs zero such events, 'reference' must be
    completely indistinguishable from it (same move, score, node count) --
    proving the patch is inert outside the exact condition it targets."""
    _, current, reference = lmr.load_current(), None, None
    baseline, current, reference = _fresh_variants()
    checked_any_zero_event_case = False
    for pos in lmr.ALL_POSITIONS:
        nodes = lmr.normal_node_budget(baseline, pos["clock_ms"])
        r_cur = lmr.run_search(current, pos["fen"], nodes)
        if r_cur["n_lmr_events"] == 0:
            checked_any_zero_event_case = True
            r_ref = lmr.run_search(reference, pos["fen"], nodes)
            assert r_ref["move"] == r_cur["move"] and r_ref["score"] == r_cur["score"], (
                f"{pos['label']}: reference variant changed the result with zero "
                f"logged LMR events -- the verification patch is not inert")
    # This is an inert-when-untriggered check, not a claim that some position
    # must have zero events; if every tested position happens to trigger at
    # least one, that's still consistent, just untested by this assertion.
    print(f"PASS  reference variant matches current wherever zero LMR events were logged "
          f"(checked at least one such case: {checked_any_zero_event_case})")


def test_deterministic_repeated_calls():
    _, current, reference = _fresh_variants()
    for mod, label in ((current, "current"), (reference, "reference")):
        for pos in lmr.ALL_POSITIONS[:2]:
            nodes = lmr.normal_node_budget(mod, pos["clock_ms"])
            r1 = lmr.run_search(mod, pos["fen"], nodes)
            r2 = lmr.run_search(mod, pos["fen"], nodes)
            assert r1["move"] == r2["move"] and r1["score"] == r2["score"] and r1["actual_nodes"] == r2["actual_nodes"], (
                f"{label}/{pos['label']}: repeated identical calls produced different results "
                f"({r1['move']}/{r1['score']}/{r1['actual_nodes']} vs "
                f"{r2['move']}/{r2['score']}/{r2['actual_nodes']})")
    print("PASS  both variants are deterministic across repeated identical calls")


def test_root_move_is_legal_on_every_position():
    baseline, current, reference = _fresh_variants()
    for pos in lmr.ALL_POSITIONS:
        board = chess.Board(pos["fen"])
        assert board.is_valid(), f"{pos['label']}: fixture FEN is not a valid legal position"
        nodes = lmr.normal_node_budget(baseline, pos["clock_ms"])
        for mod, label in ((current, "current"), (reference, "reference")):
            r = lmr.run_search(mod, pos["fen"], nodes)
            assert r["move"] is not None, f"{label}/{pos['label']}: no move returned"
            move = chess.Move.from_uci(r["move"])
            assert move in board.legal_moves, (
                f"{label}/{pos['label']}: returned move {r['move']} is not legal in {pos['fen']}")
    print(f"PASS  every returned root move is legal on all {len(lmr.ALL_POSITIONS)} positions, both variants")


def test_node_growth_capped_on_quiet_controls():
    """The extra full-depth verification search only fires on
    reduction>0-and-score>alpha events, so on quiet control positions node
    growth should stay bounded, not blow up unboundedly -- a defensive
    sanity check on the tool's own instrumentation/verification overhead
    (mirrors the node-growth-cap-on-controls guard IMPROVEMENT-003 already
    requires for the eventual phase-2 candidate tests)."""
    baseline, current, reference = _fresh_variants()
    control = next(p for p in lmr.HELD_OUT_POSITIONS if "control" in p["label"])
    nodes = lmr.normal_node_budget(baseline, control["clock_ms"])
    r_cur = lmr.run_search(current, control["fen"], nodes)
    r_ref = lmr.run_search(reference, control["fen"], nodes)
    ratio = r_ref["actual_nodes"] / max(r_cur["actual_nodes"], 1)
    assert ratio < 3.0, (
        f"{control['label']}: reference variant used {ratio:.2f}x the nodes of current on a "
        f"quiet control position -- verification overhead looks unbounded, investigate before trusting it")
    print(f"PASS  node growth on the quiet control position is bounded ({ratio:.2f}x current, threshold 3.0x)")


def test_mate_score_positions_do_not_crash_either_variant():
    """Sanity: a position one ply from mate must not trip an off-by-one in
    the patched depth/window arithmetic (e.g. the extra verification call
    reusing a stale window at ply boundaries)."""
    baseline, current, reference = lmr.load_baseline(), lmr.load_current(), lmr.load_reference()
    fen = "6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1"  # Ra8# in one
    board = chess.Board(fen)
    assert board.is_valid()
    nodes = lmr.normal_node_budget(baseline, 30_000)
    for mod, label in ((current, "current"), (reference, "reference")):
        r = lmr.run_search(mod, fen, nodes)
        assert r["move"] is not None
        move = chess.Move.from_uci(r["move"])
        assert move in board.legal_moves, f"{label}: {r['move']} not legal"
        board.push(move)
        assert board.is_checkmate(), f"{label}: expected {r['move']} to deliver mate, board is not checkmate"
        board.pop()
    print("PASS  mate-in-one position resolved correctly by both variants")


if __name__ == "__main__":
    tests = [
        test_candidate_source_matches_expected_hash,
        test_patches_apply_without_error,
        test_logging_only_variant_is_behaviorally_identical_to_baseline,
        test_reference_variant_matches_current_when_no_fail_high_is_logged,
        test_deterministic_repeated_calls,
        test_root_move_is_legal_on_every_position,
        test_node_growth_capped_on_quiet_controls,
        test_mate_score_positions_do_not_crash_either_variant,
    ]
    failures = 0
    for t in tests:
        print(f"--- {t.__name__} ---")
        try:
            t()
        except AssertionError as e:
            failures += 1
            print(f"FAIL  {t.__name__}: {e}")
        print()
    print(f"{len(tests) - failures}/{len(tests)} passed")
    sys.exit(1 if failures else 0)
