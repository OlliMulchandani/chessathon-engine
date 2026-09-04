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
    root_search, INF, C_STOP, C_NODES, C_MAXNODES,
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
    """How much wall-clock time this move is allowed to spend.

    Retuned for this engine's throughput (carried over from the merged
    fastcore build): the python-chess engine's original time_left/30 formula
    left 40-60s of a 120s clock unused at game end, because it was written
    for a search ~150-190x slower. Smaller divisor, higher percent-of-
    remaining ceiling, more of the increment banked in. Low-clock panic mode
    unchanged.
    """
    increment_ms = 500
    budget = time_left_ms / 18 + increment_ms * 0.8
    budget = min(budget, time_left_ms * 0.45)
    if time_left_ms < 3000:
        budget = min(budget, max(20, time_left_ms * 0.08))
    budget = max(budget, 20)
    budget = min(budget, max(time_left_ms - 150, 20))
    return budget


# ------------------------------------------------- node-budget calibration
#
# The jitted search is bounded by a NODE budget, never by the wall clock --
# see the long comment at engine.time_up(). All wall-clock reasoning lives
# here, in plain Python, where time.monotonic() is free of any numba
# coupling.
#
# The conversion from "seconds I may spend" to "nodes I may search" needs a
# nodes-per-second estimate, and getting that estimate wrong in the
# optimistic direction is the dangerous failure mode: a budget that is too
# small merely returns a slightly shallower move, while a budget that is too
# large overruns the clock and flags the game. So the estimate is
# deliberately pessimistic in three separate ways:
#
#   1. It uses the MINIMUM of the last _NPS_WINDOW measurements, not the
#      mean. Nodes-per-second varies substantially with position type
#      (quiescence-heavy tactical positions burn far more time per node than
#      quiet endgames), and one lucky fast measurement must not license an
#      over-long search on the next, harder position.
#   2. That minimum is scaled by _NPS_SAFETY (< 1).
#   3. Before any measurement exists it falls back to _NPS_COLD, which is
#      roughly an order of magnitude below the rate this engine actually
#      achieves on current hardware.
#
# Cold start / JIT compilation: the first search of a process pays numba's
# lazy compile cascade (measured 14-26s) inside its elapsed time. Its
# apparent nodes-per-second is therefore wildly unrepresentative -- roughly
# 30x too low -- and must not be extrapolated forward, or the engine would
# spend the rest of the game convinced it is 30x slower than it is. That
# first measurement is discarded outright (_searches_done gate below). This
# is also why the node budget is a strict improvement over the old
# wall-clock deadline for move 1: compilation used to consume the entire
# wall-clock budget before real search began, so move 1 completed depth 1
# on ~46 nodes and returned an essentially unevaluated move. A node budget
# is immune to time spent compiling -- move 1 now gets its full node
# allotment, at the cost of some extra wall time, which the first move's
# 120,000ms clock share absorbs comfortably.

_NPS_COLD = 250_000.0          # conservative pre-measurement assumption
_NPS_SAFETY = 0.80             # extra margin on top of "minimum of window"
_NPS_WINDOW = 8                # measurements retained
_MIN_NODES = 8_000             # floor, so a tiny budget still yields a real move
#                              (8k nodes reliably completes depth 3-4; at the
#                              pessimistic cold estimate that is ~32ms, which
#                              still fits inside the 20ms-floor budget's clock
#                              on the tightest panic-mode setting)
_MAX_NODES = 2_000_000_000     # absolute ceiling, guards against overflow
_SAMPLE_MIN_NODES = 20_000     # below this a measurement is timing noise
_SAMPLE_MIN_SECONDS = 0.01
_OVERRUN_FACTOR = 1.5          # elapsed > budget * this is reported

_nps_samples = []              # recent measured nodes/second, newest last
_searches_done = 0             # iterative_deepening calls made this process
_last_overrun = None           # (elapsed_s, budget_s) of the last overrun


def _estimated_nps():
    """Conservative nodes-per-second estimate for budget calibration."""
    if not _nps_samples:
        return _NPS_COLD
    return min(_nps_samples) * _NPS_SAFETY


def _node_budget(budget_s):
    nodes = int(_estimated_nps() * budget_s)
    if nodes < _MIN_NODES:
        nodes = _MIN_NODES
    elif nodes > _MAX_NODES:
        nodes = _MAX_NODES
    return nodes


def _record_nps(nodes, elapsed_s):
    """Fold one completed search into the nodes-per-second history.

    Skips the first search of the process (contaminated by JIT compilation)
    and any measurement too small to time accurately.
    """
    global _searches_done
    _searches_done += 1
    if _searches_done <= 1:
        return
    if nodes < _SAMPLE_MIN_NODES or elapsed_s < _SAMPLE_MIN_SECONDS:
        return
    _nps_samples.append(nodes / elapsed_s)
    if len(_nps_samples) > _NPS_WINDOW:
        del _nps_samples[:len(_nps_samples) - _NPS_WINDOW]


def _reset_game_state():
    """Clear per-game tables. Called when the position history suggests a new
    game has started (e.g. the harness reused the process)."""
    global _game_hashes, _last_overrun
    _game_hashes = []
    _TT_KEY.fill(0)
    _TT_DEPTH.fill(-1)
    _TT_MOVE.fill(0)
    _HISTORY.fill(0)
    _KILLERS.fill(0)
    _last_overrun = None
    # The nodes-per-second history is deliberately NOT cleared: it measures
    # this machine, not this game, and throwing it away would send the next
    # game's first move back to the pessimistic cold-start estimate for no
    # reason. _searches_done is likewise left alone, so a reused process does
    # not re-discard a measurement as "compilation" when compilation is long
    # since done.


def search_position(fen, time_left_ms, max_depth=MAX_DEPTH):
    """Core path: returns (uci, score, depth_completed, nodes)."""
    global _last_overrun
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
    max_nodes = _node_budget(budget_s)

    t0 = time.monotonic()
    depth_done = iterative_deepening(
        st, max_depth, max_nodes,
        _MOVES, _MSCORES, _UNDO,
        _TT_KEY, _TT_DEPTH, _TT_FLAG, _TT_VAL, _TT_MOVE,
        _KILLERS, _HISTORY, _HIST, hist_len, _CTL, _TCTL, _OUT)
    elapsed_s = time.monotonic() - t0

    mv = np.uint32(_OUT[0])
    score = int(_OUT[1])
    nodes = int(_CTL[C_NODES])

    # Safety net, in plain Python where it is trivial: did this search
    # actually respect the wall-clock budget it was calibrated for? A node
    # budget cannot be violated, but a bad nodes-per-second estimate can
    # still turn a correct node budget into too much wall time. Recording
    # the real rate below makes the next call self-correcting; this branch
    # exists so an overrun is visible rather than silent.
    if elapsed_s > budget_s * _OVERRUN_FACTOR:
        _last_overrun = (elapsed_s, budget_s)
        if _DEBUG:
            print("WARN search overran: %.3fs used vs %.3fs budget "
                  "(%d nodes, budget %d, nps est %.0f)"
                  % (elapsed_s, budget_s, nodes, max_nodes, _estimated_nps()))

    _record_nps(nodes, elapsed_s)
    if mv == 0:
        # No depth completed even a single fully-searched root move (e.g. an
        # extremely tight remaining clock, or unexpected per-call overhead).
        # Falling back to _FB_MOVES[0, 0] here would return a completely
        # unevaluated move -- this is the exact mechanism that hung a queen
        # for free in a live round: negamax discards a move's score and
        # returns without recording anything when it's interrupted mid-search,
        # so if that happens on the very first move at the very first depth,
        # there is no evaluated move to fall back to at all.
        #
        # A bare static eval isn't enough to fix this: evaluate() only scores
        # material as it stands *before* the opponent's reply, so it cannot
        # see that a piece is about to be captured -- exactly the blind spot
        # that let the queen hang in the first place. Instead, run one
        # guaranteed-cheap *real* search (depth 2, so it sees the opponent's
        # best reply) using the same validated root_search/negamax, on its
        # own short deadline independent of the one that just ran out. Any
        # jitted function this touches is already compiled by this point
        # (compilation happens whole, before a function's first call even
        # starts running its own logic -- it cannot itself be interrupted by
        # our time checks), so this runs at full native speed regardless of
        # why the primary search came up empty.
        # Node-budgeted like the primary search, on its own fresh allowance
        # independent of the one that just ran out.
        fallback_s = min(max(time_left_ms / 1000.0 * 0.5, 0.05), 1.0)
        _CTL[C_STOP] = 0
        _CTL[C_NODES] = 0
        _CTL[C_MAXNODES] = _node_budget(fallback_s)
        root_search(st, 2, np.uint32(0), np.int32(-INF), np.int32(INF),
                     _MOVES, _MSCORES, _UNDO,
                     _TT_KEY, _TT_DEPTH, _TT_FLAG, _TT_VAL, _TT_MOVE,
                     _KILLERS, _HISTORY, _HIST, hist_len, _CTL, _TCTL, _OUT)
        mv2 = np.uint32(_OUT[0])
        if mv2 != 0:
            return move_to_uci(mv2), int(_OUT[1]), 0, int(_CTL[0])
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
