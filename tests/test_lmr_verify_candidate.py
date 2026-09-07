"""Focused tests for agent_lmr_verify_candidate.py (IMPL-005 phase 2).

The candidate's only change vs. agent_eager_warmup_candidate.py ("v5") is
inside negamax()'s late-move-reduction/PVS block: whenever a reduced,
null-window search returns `score > alpha` (which includes a fail-high
against beta), one extra full-depth null-window re-search now runs first to
confirm the result before it can be trusted -- see the candidate's own
docstring, and coordination/HANDOFFS.md's 2026-09-07 "phase 1: REPRODUCED"
entry, for the full rationale and phase-1 evidence this responds to.

These tests do not attempt to prove the change improves playing strength --
that needs a real match, explicitly out of scope for this task (see
IMPROVEMENT-003.md: "No strength match ... is authorized in this task").
They confirm the change is narrow, correct, safe, and behaviorally inert
outside the exact condition it targets.

Run: AGENT_DEBUG=1 .venv/bin/python -m tests.test_lmr_verify_candidate
"""
import importlib.util
import os
import sys

import chess
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import tools.find_lmr_fail_high as lmr_tool  # noqa: E402 -- reuses its position corpus + node-budget helper

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
CANDIDATE_PATH = os.path.join(REPO_ROOT, "agent_lmr_verify_candidate.py")
BASELINE_PATH = os.path.join(REPO_ROOT, "agent_eager_warmup_candidate.py")


def _load(path, alias):
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def run_direct(mod, fen, max_nodes):
    """Fresh scratch state, isolated-FEN search -- same pattern as
    tools/bench_time_allocation.py and tools/find_lmr_fail_high.py."""
    st = mod.from_fen(fen)
    moves, mscores, undo, killers, history, hist, ctl, tctl, out = mod.new_search_state()
    tt_key, tt_depth, tt_flag, tt_val, tt_move = mod.new_tt()
    depth = mod.iterative_deepening(st, mod.MAX_DEPTH, max_nodes,
                                     moves, mscores, undo,
                                     tt_key, tt_depth, tt_flag, tt_val, tt_move,
                                     killers, history, hist, 0, ctl, tctl, out)
    return {
        "move": mod.move_to_uci(np.uint32(out[0])) if out[0] else None,
        "score": int(out[1]),
        "nodes": int(ctl[mod.C_NODES]),
        "depth": int(depth),
        "st": st,
    }


def test_diff_against_v5_is_exactly_the_documented_narrow_block():
    """Regression guard: if this file is ever hand-edited beyond the one
    intended block, this test fails loudly instead of silently shipping an
    unreviewed search change. Confirms by literal substitution -- replacing
    the candidate's added verification block with nothing (and stripping its
    docstring addition) reproduces v5's source byte-for-byte."""
    baseline_src = open(BASELINE_PATH).read()
    candidate_src = open(CANDIDATE_PATH).read()

    docstring_addition = '''
IMPL-005 (coordination/IMPROVEMENT-003.md) reduced-search fail-high
verification candidate. Copied byte-for-byte from
agent_eager_warmup_candidate.py ("v5"), with exactly one narrow change in
negamax()'s late-move-reduction/PVS block: previously, a reduced-depth
null-window search that returned `score >= beta` was accepted directly as a
cutoff (killer/history update, break) with no full-depth confirmation --
only the `alpha < score < beta` case triggered a full-depth re-search. Now,
whenever `reduction > 0 and score > alpha` (which includes the score>=beta
case), one extra full-depth null-window re-search runs first to confirm the
reduced result actually holds at full depth, before falling through to the
existing full-window PVS re-search logic. This directly targets the
discrepancy phase 1 reproduced on 7 of 8 tested positions (see
`ai chessathon results/improvement-003/lmr-fail-high-phase1/results.json`
and the 2026-09-07 HANDOFFS.md entries) -- root move/score changed once this
verification was added, on all 5 tournament-critical positions and 2 of 3
held-out positions. No other pruning, evaluation, timing, quiescence, TT, or
history-table code is touched; the eager warmup is unmodified. See
`tests/test_lmr_verify_candidate.py` for focused coverage.
'''
    verification_block = """            if reduction > 0 and score > alpha:
                # IMPL-005: a reduced null-window search that beat alpha --
                # including a fail-high against beta -- is not yet trustworthy;
                # the reduction may have hidden a refutation. Re-verify once at
                # full depth (still the same null window) before deciding
                # whether this is a real improvement or a cutoff.
                score = -negamax(st, depth - 1 + extension, np.int32(-alpha - 1), -alpha, ply + 1, True,
                                 moves, mscores, undo,
                                 tt_key, tt_depth, tt_flag, tt_val, tt_move,
                                 killers, history, hist, hist_len + 1, ctl, tctl)
"""
    reverted = candidate_src.replace(docstring_addition, "", 1)
    assert reverted != candidate_src, "expected docstring addition not found verbatim in candidate"
    reverted = reverted.replace(verification_block, "", 1)
    assert reverted != candidate_src, "expected verification block not found verbatim in candidate"
    assert reverted == baseline_src, "candidate differs from v5 by more than the documented docstring + verification block"
    print("PASS  candidate differs from v5 by exactly the documented docstring addition and verification block")


def test_candidate_matches_reference_variant_on_the_full_phase1_corpus():
    """The candidate implements the same rule as find_lmr_fail_high.py's
    'reference' patched variant (reduction>0 and score>alpha triggers a
    full-depth null-window re-search first). They should therefore produce
    IDENTICAL root move/score/node-count on every phase-1 corpus position --
    this is the direct correctness link between the reproducer's evidence
    and the actual shipped-candidate logic."""
    candidate = _load(CANDIDATE_PATH, "lmr_candidate_under_test")
    baseline = lmr_tool.load_baseline()
    reference = lmr_tool.load_reference()
    mismatches = []
    for pos in lmr_tool.ALL_POSITIONS:
        nodes = lmr_tool.normal_node_budget(baseline, pos["clock_ms"])
        r_cand = run_direct(candidate, pos["fen"], nodes)
        r_ref = lmr_tool.run_search(reference, pos["fen"], nodes)
        if r_cand["move"] != r_ref["move"] or r_cand["score"] != r_ref["score"] or r_cand["nodes"] != r_ref["actual_nodes"]:
            mismatches.append((pos["label"], r_cand, r_ref))
    assert not mismatches, f"candidate disagreed with the phase-1 reference variant on: {mismatches}"
    print(f"PASS  candidate matches the phase-1 'reference' variant exactly on all {len(lmr_tool.ALL_POSITIONS)} corpus positions")


def test_no_reduction_case_is_byte_identical_to_v5():
    """Where reduction never triggers anywhere in the searched tree, the
    candidate's new branch is never taken and it must match v5 exactly.

    A KR-vs-K endgame has few legal moves at the ROOT, but v5's LMR gate
    (`depth >= 3 and legal > 3`) applies at every node, and deeper nodes in
    the tree can have more mobility than the root -- so "few root moves"
    alone does not guarantee zero reductions once the search goes deep
    enough. Rather than assume that, this test uses find_lmr_fail_high.py's
    own event-logging instrumentation to first CONFIRM empirically that a
    given (fen, node-budget) pair produces zero logged LMR events under the
    unmodified engine, then checks the candidate against v5 only at budgets
    with that empirical guarantee (measured directly: budgets up to 3,000
    nodes stay at iterative-deepening depth <= 3 and log zero events on this
    fixture; 5,000+ reaches depth 4 and starts triggering reductions)."""
    candidate = _load(CANDIDATE_PATH, "lmr_candidate_no_reduction")
    baseline = _load(BASELINE_PATH, "lmr_baseline_no_reduction")
    logged_baseline = lmr_tool.load_current()  # v5 + logging only, no behavior change
    fen = "4k3/8/8/8/8/8/8/R3K3 w - - 0 1"  # KR vs K
    assert chess.Board(fen).is_valid()
    for nodes in (200, 1000, 3000):
        events = lmr_tool.run_search(logged_baseline, fen, nodes)["n_lmr_events"]
        assert events == 0, (
            f"nodes={nodes}: expected zero LMR events at this budget on this fixture "
            f"(found {events}) -- this budget no longer proves the no-reduction case, "
            f"pick a smaller one and re-verify empirically")
        r_cand = run_direct(candidate, fen, nodes)
        r_base = run_direct(baseline, fen, nodes)
        assert r_cand["move"] == r_base["move"] and r_cand["score"] == r_base["score"] and r_cand["nodes"] == r_base["nodes"], (
            f"nodes={nodes}: candidate diverged from v5 despite zero logged LMR events "
            f"(candidate={r_cand['move']}/{r_cand['score']}/{r_cand['nodes']}, "
            f"base={r_base['move']}/{r_base['score']}/{r_base['nodes']})")
    print("PASS  candidate is byte-identical to v5 at node budgets empirically confirmed to trigger zero LMR events")


def test_mate_in_one_resolves_correctly():
    candidate = _load(CANDIDATE_PATH, "lmr_candidate_mate")
    fen = "6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1"  # Ra8# in one
    board = chess.Board(fen)
    assert board.is_valid()
    r = run_direct(candidate, fen, 50_000)
    assert r["move"] is not None
    move = chess.Move.from_uci(r["move"])
    assert move in board.legal_moves
    board.push(move)
    assert board.is_checkmate(), f"expected {r['move']} to deliver mate, got score={r['score']}"
    print("PASS  candidate finds and correctly reports a mate-in-one")


def test_bound_semantics_are_unaffected_by_a_warm_transposition_table():
    """Re-searching the same position with a WARM (already-populated) TT
    must still return a legal, non-empty move and not corrupt the TT's own
    bound flags -- exercised indirectly by running the same position twice
    while reusing the same tt_key/tt_depth/tt_flag/tt_val/tt_move buffers."""
    candidate = _load(CANDIDATE_PATH, "lmr_candidate_warm_tt")
    fen = "r1bqk2r/1p2pp1p/2np2pB/1QpNb3/p1P1P3/3P2PP/PP3PB1/R4RK1 b kq - 1 14"
    board = chess.Board(fen)
    assert board.is_valid()
    st = candidate.from_fen(fen)
    moves, mscores, undo, killers, history, hist, ctl, tctl, out = candidate.new_search_state()
    tt_key, tt_depth, tt_flag, tt_val, tt_move = candidate.new_tt()
    for _ in range(2):
        depth = candidate.iterative_deepening(st, candidate.MAX_DEPTH, 400_000,
                                               moves, mscores, undo,
                                               tt_key, tt_depth, tt_flag, tt_val, tt_move,
                                               killers, history, hist, 0, ctl, tctl, out)
        assert out[0] != 0, "search returned no move on a warm-TT re-search"
        move = chess.Move.from_uci(candidate.move_to_uci(np.uint32(out[0])))
        assert move in board.legal_moves
    print("PASS  a warm/pre-populated transposition table does not break the search")


def test_abort_state_is_fully_restored_after_a_forced_node_cutoff():
    """A tiny node budget forces iterative_deepening to abort mid-tree
    (ctl[C_STOP] set inside a deep recursive call). Every negamax call --
    including the new verification re-search -- shares the same
    make_move/unmake_move(ply) pairing as before this change, so aborting
    partway through the new branch must still leave the root state array
    exactly as it was before the search started."""
    candidate = _load(CANDIDATE_PATH, "lmr_candidate_abort")
    fen = "r1bqk2r/1p2pp1p/2np2pB/1QpNb3/p1P1P3/3P2PP/PP3PB1/R4RK1 b kq - 1 14"
    st_before = candidate.from_fen(fen)
    st_snapshot = st_before.copy()
    moves, mscores, undo, killers, history, hist, ctl, tctl, out = candidate.new_search_state()
    tt_key, tt_depth, tt_flag, tt_val, tt_move = candidate.new_tt()
    candidate.iterative_deepening(st_before, candidate.MAX_DEPTH, 40,  # forces an early abort
                                   moves, mscores, undo,
                                   tt_key, tt_depth, tt_flag, tt_val, tt_move,
                                   killers, history, hist, 0, ctl, tctl, out)
    assert np.array_equal(st_before, st_snapshot), "board state was not fully restored after an aborted search"
    print("PASS  a forced node-budget abort mid-search still fully restores board state")


def test_deterministic_repeated_calls():
    candidate = _load(CANDIDATE_PATH, "lmr_candidate_determinism")
    for pos in lmr_tool.TOURNAMENT_POSITIONS[:2]:
        nodes = lmr_tool.normal_node_budget(candidate, pos["clock_ms"])
        r1 = run_direct(candidate, pos["fen"], nodes)
        r2 = run_direct(candidate, pos["fen"], nodes)
        assert r1["move"] == r2["move"] and r1["score"] == r2["score"] and r1["nodes"] == r2["nodes"], (
            f"{pos['label']}: repeated identical calls diverged")
    print("PASS  candidate is deterministic across repeated identical calls")


def test_root_move_is_legal_on_every_corpus_position():
    candidate = _load(CANDIDATE_PATH, "lmr_candidate_legality")
    for pos in lmr_tool.ALL_POSITIONS:
        board = chess.Board(pos["fen"])
        nodes = lmr_tool.normal_node_budget(candidate, pos["clock_ms"])
        r = run_direct(candidate, pos["fen"], nodes)
        assert r["move"] is not None
        move = chess.Move.from_uci(r["move"])
        assert move in board.legal_moves, f"{pos['label']}: {r['move']} illegal in {pos['fen']}"
    print(f"PASS  candidate's root move is legal on all {len(lmr_tool.ALL_POSITIONS)} corpus positions")


def test_node_growth_capped_on_the_quiet_control():
    candidate = _load(CANDIDATE_PATH, "lmr_candidate_node_growth")
    baseline = _load(BASELINE_PATH, "lmr_baseline_node_growth")
    control = next(p for p in lmr_tool.HELD_OUT_POSITIONS if "control" in p["label"])
    nodes = lmr_tool.normal_node_budget(baseline, control["clock_ms"])
    r_cand = run_direct(candidate, control["fen"], nodes)
    r_base = run_direct(baseline, control["fen"], nodes)
    ratio = r_cand["nodes"] / max(r_base["nodes"], 1)
    assert ratio < 3.0, f"candidate used {ratio:.2f}x v5's nodes on the quiet control position (threshold 3.0x)"
    print(f"PASS  node growth on the quiet control position is bounded ({ratio:.2f}x v5, threshold 3.0x)")


if __name__ == "__main__":
    tests = [
        test_diff_against_v5_is_exactly_the_documented_narrow_block,
        test_candidate_matches_reference_variant_on_the_full_phase1_corpus,
        test_no_reduction_case_is_byte_identical_to_v5,
        test_mate_in_one_resolves_correctly,
        test_bound_semantics_are_unaffected_by_a_warm_transposition_table,
        test_abort_state_is_fully_restored_after_a_forced_node_cutoff,
        test_deterministic_repeated_calls,
        test_root_move_is_legal_on_every_corpus_position,
        test_node_growth_capped_on_the_quiet_control,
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
