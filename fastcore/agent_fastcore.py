"""Contest-shaped shim around the fastcore JIT engine.

Exposes `get_move(fen, time_left_ms) -> uci` so this candidate can be dropped
into `tools/match.py` opposite the current `agent.py`.

Per-game state (TT, history heuristic, killers, repetition memory) lives in this
module's globals, so `tools/match.py`'s per-game module reload gives each game a
clean slate -- while `fastcore.engine` itself is imported once per process and
keeps its compiled code, so the JIT cost is paid once rather than per game.

NOTE ON COMPILATION (updated -- was eager, now lazy): every `@njit` in
`bitboard.py`/`engine.py` used to carry an explicit type signature, which forces
numba to compile the whole call graph at import time (~8-26s measured on the dev
machine, highly variable run to run). That put the entire compile cost inside the
contest's hard 60s init budget, with no room for a slower sandbox core to run
long and fail to start at all -- an unrecoverable "init" loss regardless of how
strong the engine is once running.

The signatures were removed so compilation happens lazily, on each function's
first real call instead. Import is now ~0.15-0.3s. The same compile cost still
happens -- it just lands inside the *first* `get_move`, which draws from the
much more forgiving 120,000ms match clock rather than the 60,000ms init budget.
Measured: first call ~26s (compile cascade + a shallow search), second call
~1.5s (everything already compiled). The one real cost is a shallower first
move, since its own time budget gets eaten by compilation before real search
time -- a small, one-time strength cost far preferable to the failure mode it
replaces. See REPORT.md for the full before/after measurement.
"""

import os
import random
import time

import numpy as np

from .engine import (
    iterative_deepening, new_tt, new_search_state, MAX_DEPTH,
)
from .fenio import from_fen, move_to_uci
from .bitboard import gen_legal, new_buffers

_DEBUG = bool(os.environ.get("AGENT_DEBUG"))

# ------------------------------------------------------- per-game state
_TT_KEY, _TT_DEPTH, _TT_FLAG, _TT_VAL, _TT_MOVE = new_tt()
(_MOVES, _MSCORES, _UNDO, _KILLERS, _HISTORY,
 _HIST, _CTL, _TCTL, _OUT) = new_search_state()

# zobrist hashes of every root position seen this game, in order
_game_hashes = []

# scratch buffers for the legal-move fallback path
_FB_MOVES, _FB_UNDO = new_buffers()


def _time_budget_ms(time_left_ms):
    """Identical shape to agent.py's _time_budget_ms."""
    increment_ms = 500
    budget = time_left_ms / 30 + increment_ms * 0.6
    budget = min(budget, time_left_ms * 0.30)
    if time_left_ms < 3000:
        budget = min(budget, max(20, time_left_ms * 0.08))
    budget = max(budget, 20)
    budget = min(budget, max(time_left_ms - 150, 20))
    return budget


def _reset_game_state():
    """Clear per-game tables. Called when the position history suggests a new
    game has started (e.g. the harness reused the process)."""
    global _game_hashes
    _game_hashes = []
    _TT_KEY.fill(0)
    _TT_DEPTH.fill(-1)
    _TT_MOVE.fill(0)
    _HISTORY.fill(0)
    _KILLERS.fill(0)


def search_position(fen, time_left_ms, max_depth=MAX_DEPTH):
    """Core path: returns (uci, score, depth_completed, nodes)."""
    st = from_fen(fen)

    # Fast exit when there is only one legal move -- no point spending clock.
    n_legal = gen_legal(st, _FB_MOVES, _FB_UNDO, 0)
    if n_legal == 0:
        return None, 0, 0, 0
    if n_legal == 1:
        return move_to_uci(_FB_MOVES[0, 0]), 0, 0, 0

    _game_hashes.append(int(st[20]))
    # keep the repetition ring bounded
    if len(_game_hashes) > 900:
        del _game_hashes[:len(_game_hashes) - 900]

    hist_len = len(_game_hashes)
    for i, h in enumerate(_game_hashes):
        _HIST[i] = np.uint64(h)

    _KILLERS.fill(0)

    budget_s = _time_budget_ms(time_left_ms) / 1000.0
    deadline = time.monotonic() + budget_s

    depth_done = iterative_deepening(
        st, max_depth, deadline,
        _MOVES, _MSCORES, _UNDO,
        _TT_KEY, _TT_DEPTH, _TT_FLAG, _TT_VAL, _TT_MOVE,
        _KILLERS, _HISTORY, _HIST, hist_len, _CTL, _TCTL, _OUT)

    mv = np.uint32(_OUT[0])
    score = int(_OUT[1])
    nodes = int(_CTL[0])
    if mv == 0:
        # search produced nothing usable (should not happen) -- fall back
        return move_to_uci(_FB_MOVES[0, 0]), score, depth_done, nodes
    return move_to_uci(mv), score, depth_done, nodes


def get_move(fen: str, time_left_ms: int) -> str:
    try:
        uci, _score, _depth, _nodes = search_position(fen, time_left_ms)
        if uci is None:
            return "0000"
        return uci
    except Exception:
        if _DEBUG:
            raise
        # Crash safety, mirroring agent.py: never return garbage if we can
        # produce any legal move at all.
        try:
            st = from_fen(fen)
            n = gen_legal(st, _FB_MOVES, _FB_UNDO, 0)
            if n:
                return move_to_uci(_FB_MOVES[0, random.randrange(n)])
        except Exception:
            pass
        return "0000"
