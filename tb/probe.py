"""
Syzygy endgame tablebase probing for the aichessathon agent.

INTEGRATION (this is the whole calling convention)
--------------------------------------------------
    from tb.probe import best_tb_move

    def get_move(board, ...):
        mv = best_tb_move(board)
        if mv is not None:
            return mv            # perfect play, skip the search entirely
        ...                      # normal alpha-beta search

`best_tb_move(board)` returns a `chess.Move` that is legal in `board`, or
`None`.  It NEVER raises and NEVER mutates `board` (it pushes and pops
internally, leaving the board exactly as it was found, including on the
exception path).  `None` always means "no tablebase help here, fall back to
normal search" -- it is not an error signal and needs no special handling.

The move returned is game-theoretically optimal under the 50-move rule
(DTZ50''): it preserves a win, preserves a draw, or maximises resistance in a
lost position.  No search depth can improve on it.

Tables live in `tb/syzygy/` next to this file.  Coverage is the complete
3-piece and 4-piece sets plus a hand-picked subset of 5-piece classes; see
tb/REPORT.md.  Positions outside that coverage return `None`.

Everything is lazy: the tablebase is opened on first use and the open handle
is cached for the life of the process.  Opening costs a directory listing and
a handful of file descriptors; individual probes are memory-mapped reads.
"""

from __future__ import annotations

import os
import threading
from typing import List, Optional, Set, Tuple

import chess
import chess.syzygy

__all__ = ["best_tb_move", "probe_wdl", "max_pieces", "tablebase_available"]


# Directory holding the .rtbw / .rtbz files.  Override with the
# AICHESSATHON_SYZYGY_PATH environment variable if the tables get relocated.
_DEFAULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "syzygy")
SYZYGY_DIR = os.environ.get("AICHESSATHON_SYZYGY_PATH", _DEFAULT_DIR)

# Hard ceiling. We never ship 6-piece tables, so anything above this is an
# instant reject without touching the filesystem.
_ABSOLUTE_MAX_PIECES = 5

_lock = threading.Lock()
_loaded = False
_tb: Optional[chess.syzygy.Tablebase] = None
_covered: Set[str] = set()      # material keys we actually shipped, e.g. "KRvKP"
_max_pieces = 0                 # largest piece count present on disk


def _load() -> None:
    """Open the tablebase once. Any failure degrades to 'no tablebase'."""
    global _loaded, _tb, _covered, _max_pieces
    if _loaded:
        return
    with _lock:
        if _loaded:
            return
        _loaded = True  # set first: a failed load must not be retried per-probe
        if not os.path.isdir(SYZYGY_DIR):
            return
        try:
            tb = chess.syzygy.open_tablebase(SYZYGY_DIR)
        except Exception:
            return

        # Take the covered material keys straight off the loaded object rather
        # than parsing filenames. python-chess registers every table under BOTH
        # its key and its mirrored key ("KQvKB" and "KBvKQ"), which is exactly
        # what calc_key() may hand back depending on which colour happens to be
        # the stronger side. Deriving the set from filenames alone silently
        # misses the mirrored half and disables the tablebase for every
        # position where White is the weaker side.
        try:
            covered = set(tb.wdl)
        except Exception:
            covered = set()
        if not covered:
            try:
                tb.close()
            except Exception:
                pass
            return

        # "KRvKP" -> 5 pieces; the 'v' is just the side separator.
        biggest = max(len(k) - k.count("v") for k in covered)

        _tb = tb
        _covered = covered
        _max_pieces = min(biggest, _ABSOLUTE_MAX_PIECES)


def tablebase_available() -> bool:
    """True if tables loaded successfully. Diagnostics only."""
    _load()
    return _tb is not None


def max_pieces() -> int:
    """Largest total piece count covered by the shipped tables (0 if none)."""
    _load()
    return _max_pieces


def _coverable(board: chess.Board) -> bool:
    """Cheap pre-checks: can this position possibly be in our tables?"""
    if _tb is None:
        return False
    if chess.popcount(board.occupied) > _max_pieces:
        return False
    # Syzygy tables are built assuming no castling rights remain. python-chess
    # will happily return nonsense (or raise) if we probe such a position.
    if board.has_castling_rights(chess.WHITE) or board.has_castling_rights(chess.BLACK):
        return False
    try:
        return chess.syzygy.calc_key(board) in _covered
    except Exception:
        return False


def probe_wdl(board: chess.Board) -> Optional[int]:
    """
    Win/draw/loss from the side-to-move's point of view, or None if unknown.

    2 = win, 1 = cursed win (win, but drawn by the 50-move rule), 0 = draw,
    -1 = blessed loss, -2 = loss. Useful as a search-node cutoff; move
    selection should use best_tb_move instead.
    """
    _load()
    if not _coverable(board):
        return None
    try:
        return _tb.probe_wdl(board)
    except Exception:
        return None


def _child_score(board: chess.Board, move: chess.Move) -> Optional[Tuple[int, int, int, int, int]]:
    """
    Rank one root move. Returns a sort key (bigger is better) from the point of
    view of the side to move in `board`, or None if the child is unprobeable.

    Key layout: (wdl, mate_now, zeroing_pref, progress_pref, dtz_pref)

      wdl           -- primary, and the only term that matters for
                       correctness: the game-theoretic result we keep by
                       playing this move. Every later term only breaks ties
                       between moves that reach the *same* result, so no
                       tiebreak can ever cost us a win or a draw.
      mate_now      -- take an available checkmate immediately, ahead of any
                       "tidier" conversion.
      zeroing_pref  -- when winning, prefer a capture or pawn move: it resets
                       the 50-move counter, banking progress that cannot be
                       lost, and it is the only way a pawn endgame ever
                       terminates. When losing, avoid zeroing for the same
                       reason. This term is what stops the engine shuffling
                       its king while the pawn sits still: DTZ measures the
                       distance to the next zeroing move, so in a pawn ending
                       nearly every move ties on DTZ and DTZ alone cannot
                       distinguish progress from drift.
      progress_pref -- when winning, avoid repeating a position; when not
                       winning, welcome it. Last-resort insurance against a
                       deterministic cycle when every preceding term ties.
      dtz_pref      -- when winning, convert fast (smallest
                       distance-to-zeroing); when losing, drag it out. If the
                       DTZ table for this class is absent the term is 0 and
                       the preceding terms still guarantee a correct result.
    """
    # NB: must be computed BEFORE the push. chess.Board.is_zeroing() inspects
    # the board it is called on, so after a push it reports on the wrong
    # position and returns True for essentially every move.
    zeroing = board.is_zeroing(move)

    board.push(move)
    try:
        if board.is_checkmate():
            return (2, 1, 1, 1, 0)
        # Stalemate / insufficient material / other immediate draws.
        if board.is_stalemate() or board.is_insufficient_material():
            return (0, 0, 0, 0, 0)

        try:
            wdl = -_tb.probe_wdl(board)
        except Exception:
            return None

        repeating = board.is_repetition(2)

        if wdl > 0:
            zeroing_pref = 1 if zeroing else 0
            progress_pref = 0 if repeating else 1
        elif wdl < 0:
            zeroing_pref = 0 if zeroing else 1
            progress_pref = 1 if repeating else 0
        else:
            zeroing_pref = 0
            progress_pref = 1 if repeating else 0

        dtz_pref = 0
        try:
            child_dtz = _tb.probe_dtz(board)
        except Exception:
            child_dtz = None
        if child_dtz is not None:
            # child_dtz is from the opponent's point of view; its magnitude is
            # the ply distance to the next forced zeroing move.
            magnitude = abs(child_dtz)
            if wdl > 0:
                dtz_pref = -magnitude      # winning: shorter is better
            elif wdl < 0:
                dtz_pref = magnitude       # losing: longer is better

        return (wdl, 0, zeroing_pref, progress_pref, dtz_pref)
    finally:
        board.pop()


def best_tb_move(board: chess.Board) -> Optional[chess.Move]:
    """
    Return a game-theoretically optimal move for `board`, or None.

    None means "not covered by the shipped tables, or something went wrong" --
    the caller should fall back to normal search. This function never raises.

    `board` is left unmodified.
    """
    try:
        _load()
        if _tb is None:
            return None
        if board.is_game_over(claim_draw=False):
            return None
        # The root must be covered. That is necessary but not sufficient: a
        # capture only shrinks the material (and the 3- and 4-piece sets are
        # complete, so those children are always covered), but a PROMOTION
        # keeps the piece count and changes the class, which can leave
        # coverage. The all-children check at the bottom is what catches that.
        if not _coverable(board):
            return None

        best_move: Optional[chess.Move] = None
        best_key: Optional[Tuple[int, int, int, int, int]] = None
        scored = 0
        legal: List[chess.Move] = list(board.legal_moves)
        if not legal:
            return None

        for move in legal:
            key = _child_score(board, move)
            if key is None:
                continue
            scored += 1
            if best_key is None or key > best_key:
                best_key = key
                best_move = move

        if best_key is None:
            return None

        # Every legal move must have been evaluated, or we say nothing.
        #
        # An unprobeable child's true value is unknown, and it might have been
        # the only move that holds the result. In practice the unprobeable
        # children are promotions: promoting changes the material signature, so
        # in a 5-piece position it lands in a class we did not ship (c8=Q in
        # KBPPvK gives KQBPvK).
        #
        # It is tempting to answer anyway when the best move we *can* see is an
        # outright win, on the grounds that nothing can beat a win. That is
        # true of the result and false of the game: in KBPPvK the win requires
        # promoting, so every winning move is invisible to us, and the best
        # visible "winning" move is a king shuffle. Returning it preserves WDL 2
        # forever and draws by the 75-move rule. Measured: 11 of 205 stress
        # playouts drew exactly this way.
        #
        # So: bail out, and let the search promote the pawn. It is good at that.
        # Positions with no promotion available are unaffected, which is nearly
        # all of them -- coverage stops only at the moment a pawn reaches the
        # 7th rank, and hands back to search precisely when search is strong.
        if scored != len(legal):
            return None

        return best_move
    except Exception:
        return None
