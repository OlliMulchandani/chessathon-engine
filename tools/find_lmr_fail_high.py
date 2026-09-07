"""IMPL-005 phase 1 -- reduced-search (LMR) fail-high reproducer.

Scope (coordination/IMPROVEMENT-003.md, IMPL-005): exact v5
(`agent_eager_warmup_candidate.py`) applies a late-move reduction (LMR) to
quiet, non-check, non-capture, non-promotion moves once `legal > 3`, then
tries a null-window search at the REDUCED depth. If that reduced result
lands strictly inside (alpha, beta) the code already re-searches at full
depth with the full window (standard PVS). But if the reduced null-window
search returns `score >= beta`, the current code accepts that value
directly as a cutoff -- killer/history update and `break` -- with no
full-depth verification at all. That is a textbook LMR pitfall: a reduction
missed a refutation the full-depth search would have found, and the shipped
code has no safety net for it.

This module never edits `agent_eager_warmup_candidate.py` (v5). It only
*reads* that file's source text, and builds two temporary, in-memory-only
patched copies (never written into the repo as named files) that are
otherwise byte-identical to v5:

  - "current"   -- adds instrumentation only. Every time a reduced,
                   null-window search returns a score > alpha, log
                   (ply, depth, reduction, alpha, beta, reduced_score, move,
                   fail_high_vs_beta). Search behavior is UNCHANGED.
  - "reference" -- same instrumentation, PLUS: whenever `reduction > 0 and
                   score > alpha`, re-search once at full depth (still the
                   same null window) before deciding whether to do the
                   existing full-window PVS re-search. This is the
                   "conservative reference" IMPROVEMENT-003 asks for: it
                   verifies any reduced result above alpha at full depth
                   before allowing a cutoff. No other pruning, evaluation,
                   timing, quiescence, TT, or history-table code is touched.

Everything runs through the module's own `iterative_deepening()` on isolated
FENs with fresh TT/history/killers (same pattern as tools/bench_time_allocation.py
-- NOT a live-game replay). Node budgets are derived from a realistic clock
via `_time_budget_ms`/`_node_budget`, the same conversion the real engine
uses, so "current" and "reference" always run under an IDENTICAL node-budget
CAP (`ctl[C_MAXNODES]`); "reference" typically consumes more of that budget's
worth of wall time per node visited because of the extra verification calls,
and that consumption is reported explicitly as `node_delta`.

This tool proves or falsifies a discrepancy. It does not build a fix. Per
IMPROVEMENT-003, an isolated v5-derived candidate is only justified once a
reproducible root-level difference is demonstrated here.

Usage:
    .venv/bin/python tools/find_lmr_fail_high.py
"""
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
CANDIDATE_PATH = REPO_ROOT / "agent_eager_warmup_candidate.py"

# Guards against silently testing a different build than the one
# IMPROVEMENT-003 describes (also the hash recorded throughout HANDOFFS.md
# as the frozen "v5" source).
EXPECTED_SHA256 = "c6a4efc926f8217f081360f3f1bda9a3e8d8f442cada9f4b0e2067d9f7580bb8"

EVIDENCE_DIR = REPO_ROOT / "ai chessathon results" / "improvement-003" / "lmr-fail-high-phase1"

LMR_LOG_CAP = 65536
# Columns: ply, depth, reduction, alpha, beta, reduced_score, move(raw uint32
# packed as int64), fail_high_vs_beta(0/1), verified_score(sentinel if the
# "current" variant, which never verifies).
LMR_LOG_COLS = 9
NOT_VERIFIED = -999_999


# --------------------------------------------------------------------- patch

def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _patch_once(src, old, new, label):
    count = src.count(old)
    assert count == 1, (
        f"expected exactly one occurrence of {label!r} in {CANDIDATE_PATH.name}, "
        f"found {count} -- source has drifted from the hash this tool was built "
        f"against ({EXPECTED_SHA256}); re-verify the patch before trusting results")
    return src.replace(old, new, 1)


NEGAMAX_SIG_OLD = """def negamax(st, depth, alpha, beta, ply, allow_null,
            moves, mscores, undo, tt_key, tt_depth, tt_flag, tt_val, tt_move,
            killers, history, hist, hist_len, ctl, tctl):"""
NEGAMAX_SIG_NEW = """def negamax(st, depth, alpha, beta, ply, allow_null,
            moves, mscores, undo, tt_key, tt_depth, tt_flag, tt_val, tt_move,
            killers, history, hist, hist_len, ctl, tctl, lmr_log, lmr_ptr):"""

NULLMOVE_CALL_OLD = """        score = -negamax(st, depth - 1 - NULL_MOVE_R, -beta, np.int32(-beta + 1),
                         ply + 1, False, moves, mscores, undo,
                         tt_key, tt_depth, tt_flag, tt_val, tt_move,
                         killers, history, hist, hist_len + 1, ctl, tctl)"""
NULLMOVE_CALL_NEW = """        score = -negamax(st, depth - 1 - NULL_MOVE_R, -beta, np.int32(-beta + 1),
                         ply + 1, False, moves, mscores, undo,
                         tt_key, tt_depth, tt_flag, tt_val, tt_move,
                         killers, history, hist, hist_len + 1, ctl, tctl, lmr_log, lmr_ptr)"""

MOVE_LOOP_OLD = """        hist[hist_len] = st[ZOBRIST]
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
        unmake_move(st, mv, undo, ply)"""

_LOG_BLOCK = """            if reduction > 0 and score > alpha:
                wptr = lmr_ptr[0]
                if wptr < lmr_log.shape[0]:
                    lmr_log[wptr, 0] = np.int64(ply)
                    lmr_log[wptr, 1] = np.int64(depth)
                    lmr_log[wptr, 2] = np.int64(reduction)
                    lmr_log[wptr, 3] = np.int64(alpha)
                    lmr_log[wptr, 4] = np.int64(beta)
                    lmr_log[wptr, 5] = np.int64(score)
                    lmr_log[wptr, 6] = np.int64(mv)
                    lmr_log[wptr, 7] = np.int64(1) if score >= beta else np.int64(0)
                    lmr_log[wptr, 8] = np.int64({verified_col})
                    lmr_ptr[0] = wptr + 1
{verify_call}"""

MOVE_LOOP_NEW_TEMPLATE = """        hist[hist_len] = st[ZOBRIST]
        new_depth = depth - 1 + extension - reduction
        if legal == 1:
            score = -negamax(st, new_depth, -beta, -alpha, ply + 1, True,
                             moves, mscores, undo,
                             tt_key, tt_depth, tt_flag, tt_val, tt_move,
                             killers, history, hist, hist_len + 1, ctl, tctl, lmr_log, lmr_ptr)
        else:
            score = -negamax(st, new_depth, np.int32(-alpha - 1), -alpha, ply + 1, True,
                             moves, mscores, undo,
                             tt_key, tt_depth, tt_flag, tt_val, tt_move,
                             killers, history, hist, hist_len + 1, ctl, tctl, lmr_log, lmr_ptr)
{log_block}
            if alpha < score < beta:
                score = -negamax(st, depth - 1 + extension, -beta, -alpha, ply + 1, True,
                                 moves, mscores, undo,
                                 tt_key, tt_depth, tt_flag, tt_val, tt_move,
                                 killers, history, hist, hist_len + 1, ctl, tctl, lmr_log, lmr_ptr)
        unmake_move(st, mv, undo, ply)"""

VERIFY_CALL_TEMPLATE = """                score = -negamax(st, depth - 1 + extension, np.int32(-alpha - 1), -alpha, ply + 1, True,
                                 moves, mscores, undo,
                                 tt_key, tt_depth, tt_flag, tt_val, tt_move,
                                 killers, history, hist, hist_len + 1, ctl, tctl, lmr_log, lmr_ptr)
                if wptr < lmr_log.shape[0]:
                    lmr_log[wptr, 8] = np.int64(score)"""

ROOT_SIG_OLD = """def root_search(st, depth, prev_best, alpha, beta,
                moves, mscores, undo, tt_key, tt_depth, tt_flag, tt_val, tt_move,
                killers, history, hist, hist_len, ctl, tctl, out):"""
ROOT_SIG_NEW = """def root_search(st, depth, prev_best, alpha, beta,
                moves, mscores, undo, tt_key, tt_depth, tt_flag, tt_val, tt_move,
                killers, history, hist, hist_len, ctl, tctl, out, lmr_log, lmr_ptr):"""

ROOT_CALL1_OLD = """        if legal == 1:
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
                                 killers, history, hist, hist_len + 1, ctl, tctl)"""
ROOT_CALL1_NEW = """        if legal == 1:
            score = -negamax(st, depth - 1, -beta, -alpha, 1, True,
                             moves, mscores, undo,
                             tt_key, tt_depth, tt_flag, tt_val, tt_move,
                             killers, history, hist, hist_len + 1, ctl, tctl, lmr_log, lmr_ptr)
        else:
            score = -negamax(st, depth - 1, np.int32(-alpha - 1), -alpha, 1, True,
                             moves, mscores, undo,
                             tt_key, tt_depth, tt_flag, tt_val, tt_move,
                             killers, history, hist, hist_len + 1, ctl, tctl, lmr_log, lmr_ptr)
            if alpha < score < beta:
                score = -negamax(st, depth - 1, -beta, -alpha, 1, True,
                                 moves, mscores, undo,
                                 tt_key, tt_depth, tt_flag, tt_val, tt_move,
                                 killers, history, hist, hist_len + 1, ctl, tctl, lmr_log, lmr_ptr)"""

ID_SIG_OLD = """def iterative_deepening(st, max_depth, max_nodes,
                        moves, mscores, undo, tt_key, tt_depth, tt_flag, tt_val,
                        tt_move, killers, history, hist, hist_len, ctl, tctl, out):"""
ID_SIG_NEW = """def iterative_deepening(st, max_depth, max_nodes,
                        moves, mscores, undo, tt_key, tt_depth, tt_flag, tt_val,
                        tt_move, killers, history, hist, hist_len, ctl, tctl, out,
                        lmr_log, lmr_ptr):"""

ID_CALL1_OLD = """        legal = root_search(st, depth, best_move, a0, b0,
                            moves, mscores, undo,
                            tt_key, tt_depth, tt_flag, tt_val, tt_move,
                            killers, history, hist, hist_len, ctl, tctl, out)"""
ID_CALL1_NEW = """        legal = root_search(st, depth, best_move, a0, b0,
                            moves, mscores, undo,
                            tt_key, tt_depth, tt_flag, tt_val, tt_move,
                            killers, history, hist, hist_len, ctl, tctl, out, lmr_log, lmr_ptr)"""

ID_CALL2_OLD = """            legal = root_search(st, depth, mv, np.int32(-INF), np.int32(INF),
                                moves, mscores, undo,
                                tt_key, tt_depth, tt_flag, tt_val, tt_move,
                                killers, history, hist, hist_len, ctl, tctl, out)"""
ID_CALL2_NEW = """            legal = root_search(st, depth, mv, np.int32(-INF), np.int32(INF),
                                moves, mscores, undo,
                                tt_key, tt_depth, tt_flag, tt_val, tt_move,
                                killers, history, hist, hist_len, ctl, tctl, out, lmr_log, lmr_ptr)"""


def build_variant_source(add_verification):
    """Returns v5's source text with logging (and, if add_verification,
    the extra full-depth verification re-search) spliced in. Every
    substitution is asserted unique against the live file text first, so a
    future edit to v5 makes this loudly fail instead of silently testing
    stale logic."""
    src = CANDIDATE_PATH.read_text()

    log_block = _LOG_BLOCK.format(
        verified_col=NOT_VERIFIED,
        verify_call="",
    )
    if add_verification:
        log_block = _LOG_BLOCK.format(verified_col=NOT_VERIFIED, verify_call=VERIFY_CALL_TEMPLATE)
        # verified_col placeholder gets overwritten at runtime by
        # VERIFY_CALL_TEMPLATE's own write to column 8; NOT_VERIFIED here is
        # just the pre-verification default in case the shape guard trips.

    move_loop_new = MOVE_LOOP_NEW_TEMPLATE.format(log_block=log_block)

    src = _patch_once(src, NEGAMAX_SIG_OLD, NEGAMAX_SIG_NEW, "negamax signature")
    src = _patch_once(src, NULLMOVE_CALL_OLD, NULLMOVE_CALL_NEW, "null-move recursive call")
    src = _patch_once(src, MOVE_LOOP_OLD, move_loop_new, "negamax move-loop LMR/PVS block")
    src = _patch_once(src, ROOT_SIG_OLD, ROOT_SIG_NEW, "root_search signature")
    src = _patch_once(src, ROOT_CALL1_OLD, ROOT_CALL1_NEW, "root_search's negamax calls")
    src = _patch_once(src, ID_SIG_OLD, ID_SIG_NEW, "iterative_deepening signature")
    src = _patch_once(src, ID_CALL1_OLD, ID_CALL1_NEW, "iterative_deepening's first root_search call")
    src = _patch_once(src, ID_CALL2_OLD, ID_CALL2_NEW, "iterative_deepening's aspiration-retry root_search call")
    return src


def load_source(src, alias):
    """Writes patched source to a throwaway temp file only for the duration
    of the import (never a persisted, named repo file) and loads it as a
    module. Mirrors the loader pattern already validated in this project
    (tests/test_time_allocation.py, tools/bench_time_allocation.py)."""
    fd, path = tempfile.mkstemp(suffix=".py", prefix=f"{alias}_")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(src)
        spec = importlib.util.spec_from_file_location(alias, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[alias] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        os.unlink(path)


def load_baseline():
    """The real, completely unmodified v5 module -- used to confirm the
    'current' (logging-only) patched variant is behaviorally identical to
    the shipped file, not just intended to be."""
    spec = importlib.util.spec_from_file_location("agent_v5_unmodified", CANDIDATE_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["agent_v5_unmodified"] = mod
    spec.loader.exec_module(mod)
    return mod


def load_current():
    return load_source(build_variant_source(add_verification=False), "agent_lmr_current")


def load_reference():
    return load_source(build_variant_source(add_verification=True), "agent_lmr_reference")


# ---------------------------------------------------------------- searching

def new_lmr_log():
    return np.zeros((LMR_LOG_CAP, LMR_LOG_COLS), dtype=np.int64), np.zeros(1, dtype=np.int64)


def normal_node_budget(mod, clock_ms):
    budget_s = mod._time_budget_ms(clock_ms) / 1000.0
    return int(mod._node_budget(budget_s))


def run_search(mod, fen, max_nodes, uses_lmr_log=True):
    st = mod.from_fen(fen)
    moves, mscores, undo, killers, history, hist, ctl, tctl, out = mod.new_search_state()
    tt_key, tt_depth, tt_flag, tt_val, tt_move = mod.new_tt()
    t0 = time.monotonic()
    if uses_lmr_log:
        lmr_log, lmr_ptr = new_lmr_log()
        depth = mod.iterative_deepening(st, mod.MAX_DEPTH, max_nodes,
                                         moves, mscores, undo,
                                         tt_key, tt_depth, tt_flag, tt_val, tt_move,
                                         killers, history, hist, 0, ctl, tctl, out,
                                         lmr_log, lmr_ptr)
    else:
        lmr_log, lmr_ptr = None, np.zeros(1, dtype=np.int64)
        depth = mod.iterative_deepening(st, mod.MAX_DEPTH, max_nodes,
                                         moves, mscores, undo,
                                         tt_key, tt_depth, tt_flag, tt_val, tt_move,
                                         killers, history, hist, 0, ctl, tctl, out)
    wall_s = time.monotonic() - t0
    n_events = int(lmr_ptr[0])
    events = []
    if lmr_log is not None:
        for i in range(min(n_events, LMR_LOG_CAP)):
            row = lmr_log[i]
            move_uci = mod.move_to_uci(np.uint32(row[6])) if row[6] else None
            events.append({
                "ply": int(row[0]),
                "depth": int(row[1]),
                "reduction": int(row[2]),
                "alpha": int(row[3]),
                "beta": int(row[4]),
                "reduced_score": int(row[5]),
                "move": move_uci,
                "fail_high_vs_beta": bool(row[7]),
                "verified_score": None if int(row[8]) == NOT_VERIFIED else int(row[8]),
            })
    return {
        "requested_nodes": int(max_nodes),
        "actual_nodes": int(ctl[mod.C_NODES]),
        "depth": int(depth),
        "move": mod.move_to_uci(np.uint32(out[0])) if out[0] else None,
        "score": int(out[1]),
        "wall_s": round(wall_s, 3),
        "n_lmr_events": n_events,
        "n_lmr_events_truncated": n_events > LMR_LOG_CAP,
        "n_fail_high_vs_beta": sum(1 for e in events if e["fail_high_vs_beta"]),
        "n_overturned_on_verify": sum(
            1 for e in events
            if e["verified_score"] is not None and e["fail_high_vs_beta"] and e["verified_score"] < e["alpha"] + 1
        ),
        "events_sample": events[:10],
    }


# --------------------------------------------------------------- positions

# Tournament-critical: the five v5 losses named in coordination/IMPROVEMENT-003.md's
# "V5 artifacts located" amendment (rounds 42/44/46/54/56, all checkmates,
# project-local `downloaded files/`). For each, the earliest deep-recheck-
# confirmed mistake at or above a disclosed 100cp threshold was selected via
# the existing `tools/analyze_rounds.py`, scoped to just these five PGN/log
# pairs (see `ai chessathon results/improvement-003/lmr-corpus-rounds-42-44-46-54-56/`),
# explicitly excluding zero-loss "matches_engine_top_choice" moves and the
# forced "already_lost_by_force" mate-tail moves that follow once the game is
# hopeless -- not a full all-moves report, per instruction. FEN/clock/cp_loss
# below are copied verbatim from that run's confirmed_mistakes.json.
TOURNAMENT_POSITIONS = [
    {"label": "r42_ply7_Ke2", "fen": "r2q1rk1/pp1bppbp/2np2p1/2p5/P3P1n1/2NPBNP1/1PPQ1PBP/R3K2R w KQ - 5 10",
     "clock_ms": 118254, "note": "round 42 vs Hephaestus, move 10 Ke2, confirmed cp_loss=119 (deep-recheck, 2M nodes)"},
    {"label": "r44_ply14_Qf3", "fen": "1r1qkb1r/pQ1n1ppb/4pn1p/7P/2PN4/6N1/PP1B1PP1/R3KB1R w KQk - 1 14",
     "clock_ms": 110367, "note": "round 44 vs TheROOK, move 14 Qf3, confirmed cp_loss=207"},
    {"label": "r46_ply23_c5", "fen": "3qk2r/4npb1/Q1pp2p1/p3p3/4P1bp/2N1B1P1/PPP2P1P/R3R1K1 b k - 1 18",
     "clock_ms": 104366, "note": "round 46 vs Kirkification, move 18...c5, confirmed cp_loss=170"},
    {"label": "r54_ply8_h4", "fen": "r1bqkb1r/4nppp/p2p4/1p1Pp3/8/N4P2/PPP3PP/R1BQKB1R w KQkq - 1 11",
     "clock_ms": 115278, "note": "round 54 vs Zagreus 5.0, move 11 h4, confirmed cp_loss=213"},
    {"label": "r56_ply45_Re4", "fen": "2rk4/1p4p1/2b2pB1/3pr2p/1p6/nPn1BN2/P4PPP/R3R1K1 b - - 5 28",
     "clock_ms": 87435, "note": "round 56 vs The big horse, move 28...Re4, confirmed cp_loss=121"},
]

# Held-out: not drawn from this project's game history at all, to check
# whether any LMR fail-high finding is a general search-code property
# rather than an artifact specific to the tournament-critical corpus (the
# overfitting risk REV-007 is explicitly asked to check). Includes one quiet
# opening position (low branching, used for the cheap instrumentation-parity
# and node-growth-cap sanity checks) alongside two wide-branching tactical
# stress positions.
HELD_OUT_POSITIONS = [
    {"label": "control_startpos", "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
     "clock_ms": 60000, "note": "standard starting position -- quiet, used as the sanity-check control"},
    {"label": "kiwipete", "fen": "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
     "clock_ms": 60000, "note": "classic perft/tactics stress position, wide branching"},
    {"label": "cpw_position3", "fen": "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
     "clock_ms": 60000, "note": "classic CPW perft test position 3, sparse but tactical endgame"},
]

ALL_POSITIONS = TOURNAMENT_POSITIONS + HELD_OUT_POSITIONS


def main():
    actual_sha = _sha256(CANDIDATE_PATH)
    print(f"{CANDIDATE_PATH.name}: sha256={actual_sha}")
    if actual_sha != EXPECTED_SHA256:
        print(f"WARNING: expected {EXPECTED_SHA256}; source has changed since this tool "
              f"was written against it. Proceeding, but treat any result as unverified "
              f"until the patch text above is re-checked against the new source.")

    print("\nbuilding patched variants (temp files only, never written into the repo)...")
    baseline = load_baseline()
    current = load_current()
    reference = load_reference()

    # Behavior-preservation check: on one quiet position, "current"
    # (logging-only) must match the real unmodified module exactly. If this
    # ever fails, the instrumentation itself has a bug and nothing below can
    # be trusted.
    check_pos = next(p for p in HELD_OUT_POSITIONS if p["label"] == "control_startpos")
    check_nodes = normal_node_budget(baseline, check_pos["clock_ms"])
    r_base = run_search(baseline, check_pos["fen"], check_nodes, uses_lmr_log=False)
    r_cur = run_search(current, check_pos["fen"], check_nodes, uses_lmr_log=True)
    parity_ok = (r_base["move"] == r_cur["move"] and r_base["score"] == r_cur["score"]
                 and r_base["actual_nodes"] == r_cur["actual_nodes"])
    print(f"\ninstrumentation parity check ({check_pos['label']}): "
          f"baseline move={r_base['move']} score={r_base['score']} nodes={r_base['actual_nodes']} | "
          f"instrumented move={r_cur['move']} score={r_cur['score']} nodes={r_cur['actual_nodes']} "
          f"-> {'OK, identical' if parity_ok else 'MISMATCH -- instrumentation changed behavior, STOP'}")
    if not parity_ok:
        print("Aborting: the logging-only patch must not change search behavior.")
        return 1

    results = {
        "candidate_sha256": actual_sha,
        "expected_sha256": EXPECTED_SHA256,
        "instrumentation_parity_ok": parity_ok,
        "positions": [],
    }

    any_fail_high = False
    any_root_diff = False

    for pos in ALL_POSITIONS:
        nodes = normal_node_budget(baseline, pos["clock_ms"])
        r_cur = run_search(current, pos["fen"], nodes)
        r_ref = run_search(reference, pos["fen"], nodes)
        root_differs = (r_cur["move"] != r_ref["move"]) or (r_cur["score"] != r_ref["score"])
        node_delta = r_ref["actual_nodes"] - r_cur["actual_nodes"]

        if r_cur["n_fail_high_vs_beta"] > 0:
            any_fail_high = True
        if root_differs:
            any_root_diff = True

        print(f"\n{pos['label']} -- {pos['note']}")
        print(f"  node budget: {nodes:,}")
        print(f"  current  : move={r_cur['move']:<6} score={r_cur['score']:>6} "
              f"nodes={r_cur['actual_nodes']:>10,} depth={r_cur['depth']:>2} "
              f"lmr_events={r_cur['n_lmr_events']:>4} fail_high_vs_beta={r_cur['n_fail_high_vs_beta']:>4} "
              f"wall={r_cur['wall_s']:.3f}s")
        print(f"  reference: move={r_ref['move']:<6} score={r_ref['score']:>6} "
              f"nodes={r_ref['actual_nodes']:>10,} depth={r_ref['depth']:>2} "
              f"lmr_events={r_ref['n_lmr_events']:>4} overturned_on_verify={r_ref['n_overturned_on_verify']:>4} "
              f"wall={r_ref['wall_s']:.3f}s")
        print(f"  node_delta(ref-cur)={node_delta:+,}  root_result_differs={root_differs}")

        results["positions"].append({
            "label": pos["label"], "fen": pos["fen"], "note": pos["note"],
            "node_budget": nodes,
            "current": r_cur, "reference": r_ref,
            "node_delta": node_delta, "root_result_differs": root_differs,
        })

    # Reproducibility: rerun one position twice per variant, confirm exact
    # match. Direct iterative_deepening calls are node-budgeted only
    # (time_up() never reads a wall clock -- see agent_eager_warmup_candidate.py),
    # so this should be deterministic.
    repro_pos = TOURNAMENT_POSITIONS[0]
    repro_nodes = normal_node_budget(baseline, repro_pos["clock_ms"])
    a1 = run_search(current, repro_pos["fen"], repro_nodes)
    a2 = run_search(current, repro_pos["fen"], repro_nodes)
    b1 = run_search(reference, repro_pos["fen"], repro_nodes)
    b2 = run_search(reference, repro_pos["fen"], repro_nodes)
    repro_ok = (a1["move"] == a2["move"] and a1["score"] == a2["score"] and a1["actual_nodes"] == a2["actual_nodes"]
                and b1["move"] == b2["move"] and b1["score"] == b2["score"] and b1["actual_nodes"] == b2["actual_nodes"])
    results["reproducibility_check"] = {"position": repro_pos["label"], "ok": repro_ok}
    print(f"\nreproducibility check ({repro_pos['label']}, repeated call): "
          f"{'OK, identical both times' if repro_ok else 'MISMATCH -- not deterministic, investigate before trusting anything above'}")

    print("\n" + "=" * 72)
    if any_fail_high and any_root_diff:
        verdict = ("REPRODUCED: at least one position produced a reduced fail-high-vs-beta "
                   "event AND the verified reference reached a different root move/score. "
                   "This is a demonstrated discrepancy, not yet a proven strength defect -- "
                   "phase 2 (isolated candidate) is justified.")
    elif any_fail_high and not any_root_diff:
        verdict = ("PARTIALLY REPRODUCED: reduced fail-high-vs-beta events occur on this "
                   "corpus, but the verified reference never changed the root move/score on "
                   "any tested position. The static code lead is confirmed to trigger in "
                   "practice, but no root-level behavioral discrepancy is demonstrated here. "
                   "Do not build a candidate on this evidence alone; widen the corpus or "
                   "check non-root nodes before concluding either way.")
    else:
        verdict = ("FALSIFIED on this corpus: no reduced fail-high-vs-beta event was observed "
                   "at all under a realistic node budget on any tested position. Per "
                   "IMPROVEMENT-003, report this and stop -- do not manufacture a candidate.")
    print(verdict)
    results["verdict"] = verdict
    results["any_fail_high_vs_beta_event"] = any_fail_high
    results["any_root_result_difference"] = any_root_diff

    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EVIDENCE_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nfull evidence written to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
