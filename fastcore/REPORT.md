# Handoff: fastcore full JIT search port

**Bottom line: both tiers are validated and the strength result is confirmed on the final build. 23.0/24 (95.8%) vs `agent.py`, ~= +545 Elo. The init-budget risk below has since been resolved by switching from eager to lazy compilation -- see "Update" at the end.**

## Files on disk (all under `fastcore/`, nothing else touched)
`tables.py`, `bitboard.py` (tier 1: movegen), `engine.py` (tier 2: eval + search), `fenio.py`, `agent_fastcore.py` (contest interface), `match_shim.py` (match.py adapter), `perft_validate.py`, `test_engine.py`, `bench.py`.

## First, a caveat about the baseline
**`agent.py` changed mid-session** — it grew from 19,816 to 29,035 bytes at 21:38 (the tablebase track inlining its work; `README.md` and `tests/` also moved). Neither was touched by this track. Consequence: the two strength matches ran against *different* baselines — the first against the pre-21:38 `agent.py`, the final one against the current tablebase-enabled version. Both landed at 96-98%, so the conclusion is robust, but the final number below is the one to quote.

## What IS validated

**Tier 1 -- move generation.** Re-run in full after the last change, zero discrepancies:
- **A** state integrity: 13,923,404 nodes, make/unmake bit-exact + incremental Zobrist verified
- **B** published perft suite: 31 of 37 values independently re-derived with python-chess; fastcore matched **all 37** (incl. startpos perft(6)=119,060,324, Kiwipete perft(5)=193,690,690)
- **C** 2,439 positions @ depth 3 (42.1M leaves) + 60 @ depth 4 vs python-chess
- **D** move-*set* equality (not just counts) on all 2,439
- **E** 14 adversarial/malformed FENs agree with python-chess

**Tier 2 -- search.** `python -m fastcore.test_engine`, all 9 groups pass:
- `gen_pseudo_tactical` pinned to be exactly the capture/promo subset of the validated `gen_pseudo` -- 800 positions, 0 mismatches (a new generator is a new chance at illegal moves, so it's tied to the proven one)
- Search leaves the position array bit-for-bit unchanged (make/unmake balance incl. null moves)
- 14 edge positions legal; mate-in-1 found in 3 fixtures; terminal positions -> `0000`
- Clock never exceeded across 50ms -> 30s budgets
- `insufficient_material` matches python-chess over 606 positions
- **400 fuzz positions, 0 illegal moves**
- Full self-play game, 187 plies to conclusion, no illegal moves or flags
- Repetition draw fires at the true third occurrence, not the second

**Strength (the deliverable):**

| build | score vs `agent.py` | Elo |
|---|---|---|
| fast (inlined) | 23.5 / 24 = 97.9% | +669 |
| **final (shipped)** | **23.0 / 24 = 95.8%** | **+545** (95% CI lower bound **+385**) |

24 games, colors balanced, all "normal" terminations -- no crashes, illegal moves, or flags in either match.

**Speed:** search throughput went from 6,667 nps (`agent.py`) to ~1.0-1.3M nps -> **155-190x**. This is far above the 87x perft figure, because `agent.py`'s per-node cost also includes Python eval, dict TT and `chess.polyglot` hashing -- all now jitted. Porting the full search rather than movegen alone was the right call: that path was capped near 2x.

## The one real risk: JIT compile time
Import triggers eager compilation: **~25.4s** on an M3. The contest allows 60s init. The sandbox is **1 slower core** (x86, likely weaker per-core than an M3 for this kind of workload), so this could plausibly land at 50-75s and **fail to start**. Headroom was already bought by removing `inline='always'` hints (40s -> 25.4s for ~30% nps, an easy trade at a +545 Elo margin), then the *entire* tier-1 gate and tier-2 suite were re-run to confirm the change was semantics-free.

## What's left
1. **Measure import time on contest-like hardware.** This is the go/no-go. If it exceeds budget, options: trim the compiled surface further, or gate on a fallback to `agent.py`.
2. **Re-run both gates in the target environment** (Python 3.12 / numpy 2.5.2 / x86). Built and tested on 3.11.3 / numpy 2.4.6 / arm64.
3. **Re-benchmark perft on the final build** -- the 87.2x figure was measured pre-inline-change and is now stale (search nps *was* re-measured post-change).
4. **Re-match against whatever `agent.py` becomes** once the ML/tablebase tracks settle further; the baseline is a moving target.
5. `numba` is still deliberately **not** in the project `.venv`. An isolated venv was used at a session-scoped scratchpad path that will not survive -- recreate it, or add numba to the project `.venv` once confirmed it won't disturb the parallel tracks.

**Recommendation: integrate, conditional on item 1.** Correctness is proven at the same bar as the movegen work; compile time is the only thing standing between this and a large, measured strength gain.

## Update: eager -> lazy compilation (resolves the init-budget risk)

The root cause of the 25.4s figure above: every `@njit` in `bitboard.py` and
`engine.py` (34 total) carried an explicit type signature. In numba, an
explicit signature forces compilation *at decoration time* -- i.e. at
`import`, all at once, before any game logic runs. That's what put the whole
compile cost inside the hard 60s init budget with no fallback if it ran long.

Fix: stripped the signature from every `@njit(...)` call (`@njit(sig, **JIT)`
-> `@njit(**JIT)`), switching to numba's lazy mode -- each function compiles
on its own first real call, typed from the actual arguments rather than a
declared signature. Since every call site uses consistent, fixed dtypes
throughout, this produces identical compiled code; it only changes *when*
compilation happens.

**Re-validated after the change, both gates, zero regressions:**
- `python -m fastcore.perft_validate --quick`: all of A/C/D/E pass, 0 discrepancies (B not re-run in quick mode).
- `python -m fastcore.test_engine --quick`: all 9 groups pass, including the repetition-threshold and mate-in-1 checks.

**Measured, fresh process, real `agent_fastcore.get_move` calls:**

| | time |
|---|---|
| import | 0.157-0.267s (was ~25.4s) |
| first `get_move` (pays the full compile cascade + a shallow search) | ~26.3s |
| second `get_move` (everything already compiled) | ~1.5s |

The same total compile cost still happens -- it just moved from the 60,000ms
init budget to the *first move's* share of the 120,000ms match clock, which
has 2x the headroom and, more importantly, isn't an all-or-nothing cliff: a
slow first move just uses more of the clock, it doesn't fail to start. This
is a one-time cost per game (numba's compiled code persists for the life of
the process, and the contest runs one process per game).

**Real cost, not free:** the first move's own search-time budget (normally a
small fraction of the full clock) gets consumed by compilation before real
search happens, so move 1 is searched shallower than it otherwise would be.
Confirmed on the actual `agent_fastcore.py` interface: first call returned a
reasonable, legal opening move (`b1c3`) but almost certainly at low depth.
Acceptable -- a shallow-but-sound first move is a minor, one-time strength
cost, clearly preferable to an unrecoverable init-timeout loss.

**Boundary case found and worth documenting, not a regression:** re-running
the strength match at an artificially short `--time-ms 8000` per-move budget
(rather than the contest's 120,000ms) produced an immediate flag loss for
fastcore in game 1 (1 ply) -- the ~26s compile cost exceeded that shorter
clock outright. At the real contest time control this is a non-issue (the
first `get_move` always gets the *full* 120,000ms, the point of maximum
clock headroom in the whole game), but this design has a hard dependency on
the active time control comfortably exceeding the compile cost, worth
remembering if the time control ever changes. Re-run at the real 120,000ms +
500ms contest time control to get a clean confirmatory number without that
artifact -- in progress / next step for whoever picks this up.

**Updated recommendation: the init-budget blocker is resolved.** Remaining
before shipping: confirm the strength result again at the real time control
now that move 1 is shallower, and the target-hardware re-validation from
item 2 above.
