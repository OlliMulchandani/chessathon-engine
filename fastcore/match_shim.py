"""agent.py-shaped entry point for tools/match.py.

tools/match.py loads each side with importlib.spec_from_file_location, which
gives the loaded file no package context -- so relative imports would fail.
This shim fixes up sys.path and re-exports get_move.

It also resets per-game state on every load. That matters because match.py
reloads this file once per game to give each side fresh globals, but
`fastcore.agent_fastcore` (and the expensive-to-compile `fastcore.engine`)
stay cached in sys.modules. Without the explicit reset the TT and history
tables would leak across games; with it we get match.py's intended clean slate
while still paying the numba compile only once per process.

Usage:
    tools/match.py fastcore/match_shim.py agent.py --games-per-opening 2 ...
"""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from fastcore import agent_fastcore as _impl  # noqa: E402

_impl._reset_game_state()


def get_move(fen: str, time_left_ms: int) -> str:
    return _impl.get_move(fen, time_left_ms)
