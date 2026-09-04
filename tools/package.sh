#!/usr/bin/env bash
# Builds agent.zip for submission: agent.py plus any model/data files, all
# flattened to the zip root (the docs' pictured layout has no subfolder —
# "these sit at its root, not inside a folder"). Checked against the 50MB
# unzipped limit, then smoke-tested from a clean unzip so what gets uploaded
# is exactly what gets tested.
#
# Deliberately does NOT bundle the Syzygy tablebases from tb/syzygy/, even
# though earlier versions of this script did. The organisers clarified the
# third-party-engine ban covers this: "a database of engine moves or
# evaluations shipped for lookup at runtime is an engine, not training
# data" -- which is exactly what a Syzygy tablebase is (a precomputed
# database of perfect evaluations, looked up by position, not computed by
# our own search or learned by our own model). Not worth the compliance
# risk, retroactive disqualification included. See tb/REPORT.md for what
# the feature used to do; it's kept in the repo for reference only and must
# never be wired back into what ships.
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
import sys, chess
sys.path.insert(0, sys.argv[1])
import agent
board = chess.Board()
for _ in range(4):
    move = agent.get_move(board.fen(), 10_000)
    m = chess.Move.from_uci(move)
    assert m in board.legal_moves, f"illegal move from packaged agent: {move}"
    board.push(m)
print("smoke test OK, sample moves:", [m.uci() for m in board.move_stack])
EOF

echo "agent.zip is ready to submit."
