# Chessathon engine

My entry in the [AI Chessathon](https://aichessathon.com), a week-long
tournament between chess engines in September 2026. I played as
"blundered my queen 💔".

**Result:** 181st of 465 teams (top 39%), with 39 wins, 26 draws and 38 losses.
My rating peaked at 1857 and finished at 1731.

This is version 6, uploaded on 8 September.

## The constraints

- One Python file, with no compiled binaries
- One CPU core, 2 GB of memory and no internet
- 120 seconds per game, plus half a second per move
- No outside chess engines, such as Stockfish, in the submission
- An illegal move, a crash or running out of time loses the game

## How it works

Everything that plays chess is in [`agent.py`](agent.py).

- **Speed:** the board is stored as 64-bit integers, and Numba compiles the move
  generation and search when the file loads.
- **Search:** it looks one move deeper at a time, skips lines that can't matter,
  and spends less effort on moves that look weak. If one of those turns out
  better than expected, it checks again at full depth.
- **Time:** it turns the time left into a number of positions to search, based on
  how fast it has been running.
- **Endgames:** with five or fewer pieces it can look up perfect play in Syzygy
  tables. They're optional and not included here because of their size.

## How it was built

I directed AI coding agents (Claude Code and Codex), and they wrote the code. One
agent led, one built changes, and one tried to prove those changes wrong. I set
the direction, uploaded the builds and questioned the testing.

- **A rough start:** the first version was too slow and lost more than it won.
  An early rebuild had a bug that made it play almost random moves. Once that was
  fixed, it went 10 games without losing.
- **Better tests:** an overnight match was going to replay six openings over and
  over. Both engines play nearly the same way every time, so that says very
  little. I had it changed to 31 different openings, each played from both sides.
- **An idea that failed:** I wanted to spend the time saved at startup on deeper
  thinking. It scored 15.5 out of 36 against the version without it, so it was
  dropped.

New versions played the old one under the contest's clock. These were small
samples: version 6 scored 12 out of 20 against version 5.

## Try it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import agent, chess; print(agent.get_move(chess.STARTING_FEN, 60000))"
```

The first run takes a little while because Numba is compiling the engine.

## Tests and tools

| File | What it does |
| --- | --- |
| `tests/test_agent.py` | Checks legal moves, time use, repetition and a short game against itself |
| `tests/perft_validate.py` | Compares move generation with python-chess (`--quick` for a shorter run) |
| `tests/test_match_*.py` | Checks that the match referee handles crashes, hangs and lost time |
| `tests/test_analyze_rounds.py` | Checks the mistake finder |
| `tools/match_verified.py` | Plays two versions against each other under the contest clock |
| `tools/analyze_rounds.py` | Uses Stockfish to find the biggest mistakes in finished games |

```bash
python tests/test_agent.py
python tests/perft_validate.py --quick
python -m unittest tests.test_match_verified tests.test_match_cleanup tests.test_analyze_rounds
```

## About the history

I didn't commit often during the contest. I rebuilt this history afterwards from
the few commits made at the time and from dated copies of the files. Commits restored
from a copy say so and use that copy's date. Three early ones have approximate times. Some show the last saved state of a
file, not its first draft. I left out large data files, internal notes and other
teams' games, and shortened folder paths.
