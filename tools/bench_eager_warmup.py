"""Developer-only benchmark for the eager-JIT-warmup candidate.

Not part of the submission. Compares `agent.py` (shipped, lazy compile) against
`agent_eager_warmup_candidate.py` (candidate, eager compile at import) on:

  1. import/init time
  2. first real get_move() time
  3. second and third move time
  4. standalone importlib loading stability (matches how tools/match.py and
     the contest runner both load agent.py -- via importlib, not `import`)
  5. legal moves across the existing edge-case suite

Every measurement runs in a FRESH subprocess per trial, since numba's
lazy-vs-eager compilation timing only means anything measured from a cold
process (a warm process has everything compiled already regardless of which
build it is, which would hide the entire effect being measured).

Usage:
    .venv/bin/python tools/bench_eager_warmup.py [--trials N]
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV_PY = ROOT / ".venv" / "bin" / "python3"

EDGE_CASES = [
    ("start position", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 120_000),
    ("only move", "7k/8/8/8/8/8/6PP/6K1 w - - 0 1", 5_000),
    ("en passant available", "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", 5_000),
    ("promotion available", "8/P6k/8/8/8/8/7K/8 w - - 0 1", 5_000),
    ("insufficient material", "8/8/8/4k3/8/8/8/4K3 w - - 0 1", 5_000),
    ("low clock", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 800),
    ("very low clock", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 120),
    ("in check, not mate", "rnbqkbnr/pppp1Bpp/8/4p3/4P3/8/PPPP1PPP/RNBQK1NR b KQkq - 0 2", 5_000),
    ("mate in 1 for us", "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", 5_000),
    ("tablebase KPvK", "8/8/8/4k3/8/8/4P3/4K3 w - - 0 1", 10_000),
]

TIMING_SCRIPT = r'''
import sys, time, json
sys.path.insert(0, {root!r})
import importlib.util
spec = importlib.util.spec_from_file_location("agent_under_test", {module_path!r})
t_import_start = time.monotonic()
mod = importlib.util.module_from_spec(spec)
sys.modules["agent_under_test"] = mod  # match tools/match.py's loader exactly --
# REV-001 (coordination/HANDOFFS.md) found that omitting this registration
# before exec_module produces a spurious "numba jitted function aborted due
# to unresolved symbol" failure that does NOT occur under this project's own
# validated loading pattern (tools/match.py, plain `import agent`). Confirmed
# independently below before trusting any timing number from this harness.
spec.loader.exec_module(mod)
t_import = time.monotonic() - t_import_start

import chess
board = chess.Board()
move_times = []
for i in range(3):
    t0 = time.monotonic()
    uci = mod.get_move(board.fen(), 90_000)
    elapsed = time.monotonic() - t0
    m = chess.Move.from_uci(uci)
    assert m in board.legal_moves, f"illegal move at move {{i}}: {{uci}}"
    board.push(m)
    move_times.append(elapsed)

print(json.dumps({{
    "import_s": t_import,
    "move1_s": move_times[0],
    "move2_s": move_times[1],
    "move3_s": move_times[2],
}}))
'''

EDGE_CASE_SCRIPT = r'''
import sys, json
sys.path.insert(0, {root!r})
import importlib.util
spec = importlib.util.spec_from_file_location("agent_under_test", {module_path!r})
mod = importlib.util.module_from_spec(spec)
sys.modules["agent_under_test"] = mod  # see TIMING_SCRIPT comment
spec.loader.exec_module(mod)

import chess
cases = {cases!r}
results = []
for label, fen, tl in cases:
    board = chess.Board(fen)
    legal = {{m.uci() for m in board.legal_moves}}
    try:
        uci = mod.get_move(fen, tl)
        ok = uci in legal
        results.append((label, ok, uci))
    except Exception as e:
        results.append((label, False, f"EXCEPTION: {{type(e).__name__}}: {{e}}"))
print(json.dumps(results))
'''


def run_timing_trial(module_path, debug=True):
    script = TIMING_SCRIPT.format(root=str(ROOT), module_path=str(module_path))
    env_prefix = ["env", "AGENT_DEBUG=1"] if debug else []
    result = subprocess.run(
        env_prefix + [str(VENV_PY), "-c", script],
        capture_output=True, text=True, cwd=str(ROOT), timeout=180,
    )
    if result.returncode != 0:
        return {"error": result.stderr[-4000:]}
    # last line is the JSON (numba warnings go to stderr, but be defensive)
    for line in reversed(result.stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            return json.loads(line)
    return {"error": "no JSON found in stdout: " + result.stdout[-2000:]}


def run_edge_cases(module_path, debug=True):
    script = EDGE_CASE_SCRIPT.format(root=str(ROOT), module_path=str(module_path), cases=EDGE_CASES)
    env_prefix = ["env", "AGENT_DEBUG=1"] if debug else []
    result = subprocess.run(
        env_prefix + [str(VENV_PY), "-c", script],
        capture_output=True, text=True, cwd=str(ROOT), timeout=180,
    )
    if result.returncode != 0:
        return {"error": result.stderr[-4000:]}
    for line in reversed(result.stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("["):
            return json.loads(line)
    return {"error": "no JSON found in stdout: " + result.stdout[-2000:]}


def summarize(label, trials):
    ok_trials = [t for t in trials if "error" not in t]
    err_trials = [t for t in trials if "error" in t]
    print(f"\n=== {label}: {len(ok_trials)}/{len(trials)} clean fresh-process trials ===")
    if err_trials:
        print(f"  {len(err_trials)} trial(s) FAILED:")
        for t in err_trials[:3]:
            print("   ", t["error"][:500])
    if not ok_trials:
        return
    for key in ("import_s", "move1_s", "move2_s", "move3_s"):
        vals = [t[key] for t in ok_trials]
        print(f"  {key:10s}: min={min(vals):7.3f}s  max={max(vals):7.3f}s  "
              f"mean={sum(vals)/len(vals):7.3f}s   all={['%.3f' % v for v in vals]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()

    shipped = ROOT / "agent.py"
    candidate = ROOT / "agent_eager_warmup_candidate.py"

    print(f"Fresh-process timing trials: {args.trials} each, AGENT_DEBUG=1 (fallback masking disabled)")

    print("\n--- SHIPPED (agent.py, lazy compile) ---")
    shipped_trials = [run_timing_trial(shipped) for _ in range(args.trials)]
    summarize("shipped agent.py", shipped_trials)

    print("\n--- CANDIDATE (agent_eager_warmup_candidate.py, eager compile) ---")
    candidate_trials = [run_timing_trial(candidate) for _ in range(args.trials)]
    summarize("candidate (eager warmup)", candidate_trials)

    print("\n--- Edge cases: shipped agent.py ---")
    shipped_edge = run_edge_cases(shipped)
    if "error" in shipped_edge:
        print("  ERROR:", shipped_edge["error"][:1000])
    else:
        for label, ok, uci in shipped_edge:
            print(f"  {'OK  ' if ok else 'FAIL'} {label}: {uci}")

    print("\n--- Edge cases: candidate ---")
    candidate_edge = run_edge_cases(candidate)
    if "error" in candidate_edge:
        print("  ERROR:", candidate_edge["error"][:1000])
    else:
        for label, ok, uci in candidate_edge:
            print(f"  {'OK  ' if ok else 'FAIL'} {label}: {uci}")

    print("\n--- Standalone importlib loading stability (candidate, 10 fresh loads) ---")
    stability_trials = [run_timing_trial(candidate) for _ in range(10)]
    n_ok = sum(1 for t in stability_trials if "error" not in t)
    print(f"  {n_ok}/10 fresh importlib loads succeeded with a real, legal, timed first move")
    if n_ok < 10:
        for t in stability_trials:
            if "error" in t:
                print("   FAILURE:", t["error"][:500])


if __name__ == "__main__":
    main()
