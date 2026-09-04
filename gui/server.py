"""Local play-against-the-agent GUI. Dev tool only -- not part of the submission.

Runs a single-game server: python-chess is the authority on legality, the
project's agent.py plays one side, a browser page (templates/index.html)
plays the other. Time controls mirror the contest's clock semantics -- the
agent gets its actual time_left_ms exactly as it would from the real runner
-- except in "casual" mode, where a fixed think-time is fed to the agent on
every move instead of a draining clock, so a human opponent gets snappy
replies without worrying about running the agent's clock down.
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import chess
from flask import Flask, jsonify, render_template, request

import agent

app = Flask(__name__)

TIME_CONTROLS = {
    "contest": {"clock_ms": 120_000, "increment_ms": 500, "casual_think_ms": None},
    "blitz": {"clock_ms": 300_000, "increment_ms": 0, "casual_think_ms": None},
    "casual": {"clock_ms": None, "increment_ms": None, "casual_think_ms": 15_000},
}

STATE = {
    "board": chess.Board(),
    "human_color": chess.WHITE,
    "clocks": {chess.WHITE: 120_000, chess.BLACK: 120_000},
    "increment_ms": 500,
    "casual_think_ms": None,
    "last_agent_think_ms": None,
    "moves": [],
}


def _agent_color():
    return not STATE["human_color"]


def _reset_agent_state():
    agent.TT.clear()
    agent.history_table.clear()
    agent.persistent_history.clear()
    agent.search_counts.clear()
    agent.correction_history.clear()


def _agent_time_left_ms():
    if STATE["casual_think_ms"] is not None:
        return STATE["casual_think_ms"]
    return max(int(STATE["clocks"][_agent_color()]), 1)


def _play_agent_move():
    board = STATE["board"]
    if board.is_game_over(claim_draw=True):
        return
    time_left = _agent_time_left_ms()
    start = time.monotonic()
    move_uci = agent.get_move(board.fen(), time_left)
    elapsed_ms = (time.monotonic() - start) * 1000
    move = chess.Move.from_uci(move_uci)
    if move not in board.legal_moves:
        # Should be structurally impossible given agent.py's own safety net,
        # but this is a hand-run local tool, not the graded harness -- fail
        # loudly instead of silently corrupting the game.
        raise RuntimeError(f"agent produced an illegal move: {move_uci} for fen {board.fen()}")
    board.push(move)
    STATE["last_agent_think_ms"] = elapsed_ms
    if STATE["casual_think_ms"] is None:
        color = _agent_color()
        STATE["clocks"][color] = max(0, STATE["clocks"][color] - elapsed_ms + STATE["increment_ms"])
    STATE["moves"].append(move_uci)


def _serialize_state():
    board = STATE["board"]
    result = None
    if board.is_game_over(claim_draw=True):
        result = board.result(claim_draw=True)
    return {
        "fen": board.fen(),
        "turn": "white" if board.turn == chess.WHITE else "black",
        "human_color": "white" if STATE["human_color"] == chess.WHITE else "black",
        "in_check": board.is_check(),
        "game_over": board.is_game_over(claim_draw=True),
        "result": result,
        "moves": STATE["moves"],
        "clocks_ms": {"white": STATE["clocks"][chess.WHITE], "black": STATE["clocks"][chess.BLACK]},
        "casual": STATE["casual_think_ms"] is not None,
        "last_agent_think_ms": STATE["last_agent_think_ms"],
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/new_game", methods=["POST"])
def new_game():
    body = request.get_json(force=True) or {}
    side = body.get("side", "white")
    tc_key = body.get("time_control", "contest")
    tc = TIME_CONTROLS.get(tc_key, TIME_CONTROLS["contest"])

    import random
    if side == "random":
        human_color = random.choice([chess.WHITE, chess.BLACK])
    else:
        human_color = chess.WHITE if side == "white" else chess.BLACK

    _reset_agent_state()
    STATE["board"] = chess.Board()
    STATE["human_color"] = human_color
    if tc["casual_think_ms"] is not None:
        STATE["casual_think_ms"] = tc["casual_think_ms"]
        STATE["clocks"] = {chess.WHITE: 0, chess.BLACK: 0}
        STATE["increment_ms"] = 0
    else:
        STATE["casual_think_ms"] = None
        STATE["clocks"] = {chess.WHITE: tc["clock_ms"], chess.BLACK: tc["clock_ms"]}
        STATE["increment_ms"] = tc["increment_ms"]
    STATE["last_agent_think_ms"] = None
    STATE["moves"] = []

    if STATE["human_color"] != chess.WHITE:
        _play_agent_move()

    return jsonify(_serialize_state())


@app.route("/api/human_move", methods=["POST"])
def human_move():
    body = request.get_json(force=True) or {}
    uci = body.get("uci", "")
    board = STATE["board"]

    if board.is_game_over(claim_draw=True):
        return jsonify(_serialize_state())
    if board.turn != STATE["human_color"]:
        return jsonify({"error": "not your turn"}), 400

    try:
        move = chess.Move.from_uci(uci)
    except Exception:
        return jsonify({"error": f"malformed move {uci!r}"}), 400
    if move not in board.legal_moves:
        return jsonify({"error": f"illegal move {uci}"}), 400

    board.push(move)
    STATE["moves"].append(uci)

    if not board.is_game_over(claim_draw=True):
        _play_agent_move()

    return jsonify(_serialize_state())


@app.route("/api/state")
def state():
    return jsonify(_serialize_state())


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    app.run(host="127.0.0.1", port=port, debug=False)
