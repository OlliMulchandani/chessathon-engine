#!/usr/bin/env bash
# Builds agent.zip for submission: agent.py plus any model/data files, all
# flattened to the zip root (the docs' pictured layout has no subfolder —
# "these sit at its root, not inside a folder"). Checked against the 50MB
# unzipped limit, then smoke-tested from a clean unzip so what gets uploaded
# is exactly what gets tested.
#
# Bundles the Syzygy tablebases from tb/syzygy/, flattened alongside agent.py
# rather than shipped as a tb/syzygy/ tree -- same flat-root rule as
# everything else here. agent.py looks for them next to itself first and
# falls back to tb/syzygy/ for local dev, so both layouts work.
#
# History: an earlier revision of this script dropped the tablebases on the
# reading that the third-party-engine ban covered them ("a database of engine
# moves or evaluations shipped for lookup at runtime is an engine, not
# training data"). That reading was wrong. It has since been confirmed
# directly with the organiser, and the docs already said so outright: "Books
# and tablebases are permitted as shipped data, and chess.polyglot and
# chess.syzygy are in the base image."
set -euo pipefail

cd "$(dirname "$0")/.."

STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT

cp agent.py "$STAGE/"
for f in nn_weights.npz model.onnx; do
  if [ -f "$f" ]; then
    cp "$f" "$STAGE/"
  fi
done

# Syzygy tables, flattened to the root next to agent.py.
if [ -d tb/syzygy ]; then
  cp tb/syzygy/*.rtbw tb/syzygy/*.rtbz "$STAGE/" 2>/dev/null || true
  TB_COUNT=$(ls -1 "$STAGE"/*.rtbw "$STAGE"/*.rtbz 2>/dev/null | wc -l | tr -d ' ')
  echo "staged $TB_COUNT Syzygy table files"
  if [ "$TB_COUNT" -eq 0 ]; then
    echo "ERROR: tb/syzygy exists but no table files were staged" >&2
    exit 1
  fi
fi

rm -f agent.zip
(cd "$STAGE" && zip -q -r - .) > agent.zip

UNZIPPED_KB=$(unzip -l agent.zip | tail -1 | awk '{print $1}')
UNZIPPED_MB=$((UNZIPPED_KB / 1024 / 1024))
echo "agent.zip contents:"
unzip -l agent.zip
if [ "$UNZIPPED_KB" -gt $((50 * 1024 * 1024)) ]; then
  echo "ERROR: unzipped size exceeds 50MB (${UNZIPPED_MB}MB)" >&2
  exit 1
fi
echo "unzipped size OK (~${UNZIPPED_MB}MB)"

VERIFY=$(mktemp -d)
trap 'rm -rf "$STAGE" "$VERIFY"' EXIT
unzip -q agent.zip -d "$VERIFY"
PYBIN=python3
[ -x ".venv/bin/python3" ] && PYBIN=".venv/bin/python3"
"$PYBIN" - "$VERIFY" <<'EOF'
import os, sys, chess
# Probe from the unzipped tree only. Clear any dev-machine override so this
# tests the shipped flat layout rather than the repo's tb/syzygy/.
os.environ.pop("AICHESSATHON_SYZYGY_PATH", None)
sys.path.insert(0, sys.argv[1])
import agent

board = chess.Board()
for _ in range(4):
    move = agent.get_move(board.fen(), 10_000)
    m = chess.Move.from_uci(move)
    assert m in board.legal_moves, f"illegal move from packaged agent: {move}"
    board.push(m)
print("smoke test OK, sample moves:", [m.uci() for m in board.move_stack])

# The tablebases must actually resolve from the FLAT zip layout. This is the
# whole reason the lookup has two candidate directories: if it silently found
# nothing, the agent would still play legal moves and the failure would never
# surface -- so assert on it rather than trusting it.
tb_fen = "8/8/8/4k3/8/8/4P3/4K3 w - - 0 1"   # KPvK, a won position
tb_move = agent.get_move(tb_fen, 10_000)
assert chess.Move.from_uci(tb_move) in chess.Board(tb_fen).legal_moves, \
    f"illegal move in KPvK: {tb_move}"

# Two tablebase integration styles have existed across engine revisions --
# the flattened-numba style (_tb / _tb_resolve_dir / _tb_move_uci) and the
# python-chess style (best_tb_move(board) called internally). Check whichever
# this build actually has rather than assuming one.
if hasattr(agent, "best_tb_move"):
    mv = agent.best_tb_move(chess.Board(tb_fen))
    assert mv is not None, "packaged agent's best_tb_move found no tablebase move for KPvK"
    print(f"tablebase OK (python-chess style): KPvK -> {mv.uci()}")
elif hasattr(agent, "_tb_move_uci"):
    assert agent._tb is not None, (
        "packaged agent did NOT load the Syzygy tables from the flat zip root; "
        f"looked in {agent._tb_resolve_dir()!r}")
    assert agent._tb_move_uci(tb_fen) is not None, "KPvK probe returned no move"
    print(f"tablebase OK (flattened-numba style): loaded from {agent._tb_resolve_dir()!r}, "
          f"{len(agent._tb_covered)} material keys, KPvK -> {tb_move}")
else:
    raise AssertionError("packaged agent has neither known tablebase integration style")
EOF

echo "agent.zip is ready to submit."
