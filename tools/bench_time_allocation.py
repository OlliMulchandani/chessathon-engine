"""Node-budget affordability benchmark for the unchanged eager-warmup
candidate ("v5" per coordination/MORNING-20260906.md IMPL-004).

Developer-only, diagnostic. Never edits agent_eager_warmup_candidate.py and
never touches agent.py/agent.zip/the staged release ZIP. Calls the
candidate's own `iterative_deepening()` directly on isolated FENs (fresh
TT/history/killers per run -- NOT a live-game replay; explicit, disclosed
limitation, same one REV-006 already flagged for its own node-sweep).

Two position sets:
  - CONTROLS: quiet, non-mistake positions from a WIN, run at 1x/2x/4x of
    the position's own "normal" node budget (computed the same way
    search_position() would from the historical clock). Sanity baseline:
    does the chosen move stay stable and does wall time scale sanely when
    there is no problem to find?
  - FAILURES: reuses REV-006's exact three positions and its own node
    counts (see coordination/HANDOFFS.md, "REV-006" entry) where the search
    was independently shown to converge on Stockfish's preferred move --
    this script does not repeat that node sweep, only measures WALL TIME at
    the position's normal 1x budget versus the specific node count REV-006
    already identified as "where it converges," to answer the affordability
    question: is that depth reachable inside a real game clock, not just
    inside an unbounded diagnostic run?

Usage:
    .venv/bin/python tools/bench_time_allocation.py
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

CANDIDATE_PATH = Path(__file__).resolve().parent.parent / "agent_eager_warmup_candidate.py"

CONTROLS = [
    {"label": "control_r30_ply22_Kf2", "fen": "r3r1k1/pp3p1p/2nR2p1/2p2b2/2P5/4PN2/PP2B1PP/3R2K1 w - - 1 20",
     "clock_ms": 70711, "note": "quiet, near-equal (-30cp), from a win"},
    {"label": "control_r30_ply26_R1d2", "fen": "r3r1k1/pp3p1p/3R2p1/2p5/1nP4N/4P3/PPb1BKPP/3R4 w - - 5 22",
     "clock_ms": 68746, "note": "quiet, dead equal (0cp), from a win"},
    {"label": "control_r30_ply32_Bd1", "fen": "r3r1k1/pp3p1p/3R2p1/2p5/PnP4N/1P2P3/2bRBKPP/8 w - - 1 25",
     "clock_ms": 65034, "note": "quiet, near-equal (-16cp), from a win"},
]

# Reusing REV-006's exact three failure positions and its own identified
# "converges here" node count (see coordination/HANDOFFS.md). Not re-deriving.
FAILURES = [
    {"label": "failure_r33_ply17_a3", "fen": "r1bqk2r/1p2pp1p/2np2pB/1QpNb3/p1P1P3/3P2PP/PP3PB1/R4RK1 b kq - 1 14",
     "clock_ms": 69105, "helpful_nodes": 4_000_000,
     "note": "REV-006: converges to e7e6 (Stockfish's own top choice) at 4M nodes"},
    {"label": "failure_r36_ply26_Rh2", "fen": "3r1r2/1p1q1pbk/p3b1pp/P1ppp2n/R3P2P/1P1P1NP1/2PB1PB1/3QK2R w K - 0 19",
     "clock_ms": 67505, "helpful_nodes": 8_000_000,
     "note": "REV-006: converges to e1g1 (castling, Stockfish's own top choice) at 8-16M nodes"},
    {"label": "failure_r37_ply21_Qd7", "fen": "1r1qkb2/1p3p2/p1np2rp/P2Npb2/2N5/2P2B2/1P3PPP/R2Q1RK1 b - - 0 19",
     "clock_ms": 70988, "helpful_nodes": 16_000_000,
     "note": "REV-006: never converges to f5e6 even at 16M nodes -- included for the negative wall-time result"},
]


def load_agent(path):
    spec = importlib.util.spec_from_file_location("agent_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["agent_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def run_search(a, fen, max_nodes):
    """Fresh scratch state every call -- isolated-FEN diagnostic, not a live
    replay (no game history/TT/killers carried over between moves). Uses the
    module's own new_search_state()/new_tt() so buffer shapes always match
    whatever this build actually expects, rather than guessing them here."""
    st = a.from_fen(fen)
    moves, mscores, undo, killers, history, hist, ctl, tctl, out = a.new_search_state()
    tt_key, tt_depth, tt_flag, tt_val, tt_move = a.new_tt()
    t0 = time.monotonic()
    depth = a.iterative_deepening(st, a.MAX_DEPTH, max_nodes,
                                   moves, mscores, undo,
                                   tt_key, tt_depth, tt_flag, tt_val, tt_move,
                                   killers, history, hist, 0, ctl, tctl, out)
    wall_s = time.monotonic() - t0
    move_uci = a.move_to_uci(np.uint32(out[0])) if out[0] else None
    return {
        "requested_nodes": int(max_nodes),
        "actual_nodes": int(ctl[a.C_NODES]),
        "depth": int(depth),
        "move": move_uci,
        "score": int(out[1]),
        "wall_s": round(wall_s, 3),
    }


def normal_budget(a, clock_ms):
    budget_s = a._time_budget_ms(clock_ms) / 1000.0
    return a._node_budget(budget_s)


def main():
    print(f"loading {CANDIDATE_PATH.name} (fresh process, cold state)")
    a = load_agent(CANDIDATE_PATH)

    print("\n=== CONTROLS: 1x/2x/4x of each position's own normal node budget ===")
    for pos in CONTROLS:
        base = normal_budget(a, pos["clock_ms"])
        print(f"\n{pos['label']} -- {pos['note']} (normal budget ~{base:.0f} nodes @ clock {pos['clock_ms']}ms)")
        for mult in (1, 2, 4):
            r = run_search(a, pos["fen"], int(base * mult))
            cold = " (COLD -- includes JIT compile)" if pos is CONTROLS[0] and mult == 1 else ""
            print(f"  {mult}x ({r['requested_nodes']:>10,} nodes): "
                  f"actual={r['actual_nodes']:>10,} depth={r['depth']:>2} "
                  f"move={r['move']} score={r['score']:>6} wall={r['wall_s']:>7.3f}s{cold}")

    print("\n=== FAILURES: normal 1x budget vs. REV-006's identified 'converges here' node count ===")
    for pos in FAILURES:
        base = normal_budget(a, pos["clock_ms"])
        print(f"\n{pos['label']} -- {pos['note']}")
        r_normal = run_search(a, pos["fen"], int(base))
        r_helpful = run_search(a, pos["fen"], pos["helpful_nodes"])
        print(f"  normal 1x  ({r_normal['requested_nodes']:>10,} nodes): "
              f"actual={r_normal['actual_nodes']:>10,} depth={r_normal['depth']:>2} "
              f"move={r_normal['move']} score={r_normal['score']:>6} wall={r_normal['wall_s']:>7.3f}s")
        print(f"  'helpful'  ({r_helpful['requested_nodes']:>10,} nodes): "
              f"actual={r_helpful['actual_nodes']:>10,} depth={r_helpful['depth']:>2} "
              f"move={r_helpful['move']} score={r_helpful['score']:>6} wall={r_helpful['wall_s']:>7.3f}s")
        ratio = r_helpful["wall_s"] / max(r_normal["wall_s"], 1e-6)
        print(f"  wall-time ratio (helpful / normal): {ratio:.1f}x")


if __name__ == "__main__":
    main()
