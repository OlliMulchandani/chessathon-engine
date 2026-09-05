"""Offline Stockfish mistake-finder for played AI Chessathon rounds.

Developer-only analysis tool. Read-only with respect to the submission: never
imports, edits, or runs agent.py/agent.zip, and never starts a match. Reads a
directory of `<round>.pgn` (+ optional matching `<round>.log`) files, screens
every move made by OUR team, deeply rechecks the largest apparent mistakes,
and writes machine-readable results, annotated PGNs, and a short report.

Two-tier design:
  1. SCREEN (cheap, every one of our moves): analyse the position before the
     move (unrestricted, gives Stockfish's best move + score) and the
     position after the actual move was played (unrestricted, from the same
     fixed side -- ours -- via `.pov(OUR_COLOR)` so both numbers are directly
     comparable without manually negating a sign each time). This is fast
     and approximate; it exists only to rank candidates for step 2.
  2. DEEP RECHECK (expensive, only for the largest screened losses + always
     each game's single worst): at the SAME root position (before the move),
     run two searches at an EQUAL, larger node budget: one unrestricted
     (Stockfish's own preferred move) and one with `root_moves` restricted to
     just the move that was actually played (forces Stockfish to search that
     specific move to the same depth/nodes as the alternative, rather than
     comparing a shallow "after" search against a deep "before" search).
     Both scores are read via `.pov(board.turn)` at that shared root, so
     "mover-perspective" here means "relative to whoever was actually on the
     move at that position" -- the same convention UCI itself uses, and the
     one that keeps the two compared numbers unambiguous since they share a
     root and therefore a mover.

Mate scores are NEVER folded into a centipawn number. `evaluate_move()`
returns a `category` (e.g. "cp", "mate_missed", "got_mated") and either a
`cp_loss` or a `mate_detail` dict, never a synthetic cp value standing in for
mate. A single `rank_value` sentinel elevates mate-relevant categories above
ordinary cp losses ONLY for sorting the top-10 list -- it is never presented
to a reader as a centipawn loss.

Everything is cached in a SQLite file keyed by (fen, root-move restriction,
node budget, engine identity), so an interrupted run resumes for free and a
second run over the same files does no redundant engine work.

Usage:
    .venv/bin/python tools/analyze_rounds.py \
        --input-dir "~/Downloads/rounds 13-25" \
        --output-dir "analysis/rounds-13-25" \
        --team "blundered my queen 💔"
"""
import argparse
import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path

import chess
import chess.engine
import chess.pgn

STOCKFISH_DEFAULT = "/opt/homebrew/bin/stockfish"
SCREEN_NODES = 300_000
DEEP_NODES = 2_000_000
DEEP_PER_GAME = 3          # always deep-recheck at least this many per game
DEEP_GLOBAL_EXTRA = 20     # plus this many more of the globally worst screened moves
TOP_N_REPORT = 10
HASH_MB = 64
THREADS = 1

# Annotation thresholds (centipawns), documented rather than left implicit --
# roughly in line with common lichess/chess.com blunder-detector conventions.
NAG_THRESHOLDS = [(300, "??"), (150, "?"), (75, "?!")]


# --------------------------------------------------------------- cache

def open_cache(path):
    con = sqlite3.connect(path)
    con.execute("""
        CREATE TABLE IF NOT EXISTS analysis (
            cache_key TEXT PRIMARY KEY,
            fen TEXT NOT NULL,
            root_moves TEXT NOT NULL,
            nodes INTEGER NOT NULL,
            engine_id TEXT NOT NULL,
            result_json TEXT NOT NULL,
            created_at REAL NOT NULL
        )
    """)
    con.commit()
    return con


def _history_key(board):
    """The root FEN plus the FULL move sequence played to reach `board`, not
    just the resulting position. A cache key built from the resting FEN
    alone would let two games that transpose into the same position but
    arrived via different paths silently share a cached score -- exactly
    the repetition-awareness this tool is required to preserve, since a
    position's proximity to a threefold repetition depends on how it was
    reached, not just what it looks like."""
    return board.root().fen() + "|" + " ".join(m.uci() for m in board.move_stack)


def _cache_key(history_key, root_moves_uci, nodes, engine_id):
    raw = f"{history_key}|{','.join(sorted(root_moves_uci))}|{nodes}|{engine_id}"
    return hashlib.sha256(raw.encode()).hexdigest()


def cached_analyse(engine, con, engine_id, board, nodes, root_moves=None):
    """analyse() with an on-disk cache. root_moves, if given, is a list of
    chess.Move restricting the root -- forcing Stockfish's own search down
    that specific line instead of letting it pick freely."""
    fen = board.fen()
    root_uci = [m.uci() for m in root_moves] if root_moves else []
    key = _cache_key(_history_key(board), root_uci, nodes, engine_id)
    row = con.execute("SELECT result_json FROM analysis WHERE cache_key=?", (key,)).fetchone()
    if row is not None:
        return json.loads(row[0])

    limit = chess.engine.Limit(nodes=nodes)
    kwargs = {"root_moves": root_moves} if root_moves else {}
    t0 = time.monotonic()
    info = engine.analyse(board, limit, **kwargs)
    elapsed = time.monotonic() - t0

    score = info["score"].pov(board.turn)
    if score.is_mate():
        score_type, score_value = "mate", score.mate()
    else:
        score_type, score_value = "cp", score.score()
    pv = [m.uci() for m in info.get("pv", [])]
    result = {
        "best_move": pv[0] if pv else None,
        "score_type": score_type,
        "score_value": score_value,
        "pv": pv,
        "depth": info.get("depth"),
        "seldepth": info.get("seldepth"),
        "actual_nodes": info.get("nodes"),
        "time_s": round(elapsed, 3),
    }
    con.execute(
        "INSERT OR REPLACE INTO analysis VALUES (?,?,?,?,?,?,?)",
        (key, fen, ",".join(root_uci), nodes, engine_id, json.dumps(result), time.time()),
    )
    con.commit()
    return result


# --------------------------------------------------------- move evaluation

MATE_SENTINEL = 100_000  # ranking-only sentinel; never reported as a cp value


def evaluate_move(best, played_restricted, played_move_uci):
    """Compare an unrestricted search (`best`) against the same root's search
    restricted to the move actually played (`played_restricted`), both taken
    from the same mover's perspective. Returns a dict with a `category`, and
    EITHER `cp_loss` (only for a pure cp-vs-cp comparison) OR `mate_detail`
    (for anything involving mate) -- never both, never a value that mixes
    the two representations.

    If the played move IS the unrestricted search's own top choice, this
    short-circuits to a clean zero-loss verdict regardless of what the two
    searches' raw numbers say: by definition there is no better alternative
    Stockfish found, so calling this "a mistake" would be wrong no matter
    the delta. This matters in practice -- observed directly in this
    project's own round-15..26 dataset (round-19 ply-101, `Kb4`): a
    root-move-restricted search gets its ENTIRE node budget on that one
    line, which can reach a materially different effective depth than an
    unrestricted search splitting the same budget across many candidate
    first moves, so the two searches can disagree sharply on the score of
    the very same move. Trusting that numeric delta would fabricate a
    "7600cp blunder" out of a move that was never anything but the engine's
    own preferred choice."""
    if best["best_move"] == played_move_uci:
        return {"category": "matches_engine_top_choice", "cp_loss": 0,
                "mate_detail": None, "rank_value": 0}
    bt, bv = best["score_type"], best["score_value"]
    ft, fv = played_restricted["score_type"], played_restricted["score_value"]

    if bt == "cp" and ft == "cp":
        loss = bv - fv
        return {"category": "cp", "cp_loss": loss, "mate_detail": None,
                "rank_value": max(loss, 0)}

    detail = {"best": {"type": bt, "value": bv}, "played": {"type": ft, "value": fv}}

    if bt == "mate" and bv > 0:
        # A forced mate was available for the mover.
        if ft == "mate" and fv > 0:
            if fv <= bv:
                return {"category": "mate_kept", "cp_loss": None, "mate_detail": detail,
                        "rank_value": 0}
            return {"category": "mate_slower", "cp_loss": None, "mate_detail": detail,
                     "rank_value": (fv - bv) * 10}
        if ft == "mate" and fv < 0:
            return {"category": "mate_missed_got_mated", "cp_loss": None, "mate_detail": detail,
                    "rank_value": MATE_SENTINEL * 2}
        return {"category": "mate_missed", "cp_loss": None, "mate_detail": detail,
                "rank_value": MATE_SENTINEL - bv * 100}

    if bt == "cp" and ft == "mate" and fv < 0:
        # Position was fine on the clock; the played move walks into a forced mate.
        return {"category": "got_mated", "cp_loss": None, "mate_detail": detail,
                "rank_value": MATE_SENTINEL * 2 - fv}

    if bt == "mate" and bv < 0:
        # Already lost by force regardless of this move -- not attributable
        # to this specific move as "the mistake"; kept for the audit trail.
        return {"category": "already_lost_by_force", "cp_loss": None, "mate_detail": detail,
                "rank_value": 1}

    return {"category": "other_mate_context", "cp_loss": None, "mate_detail": detail,
            "rank_value": 1}


def nag_suffix(cp_loss):
    if cp_loss is None:
        return ""
    for threshold, suffix in NAG_THRESHOLDS:
        if cp_loss >= threshold:
            return suffix
    return ""


# --------------------------------------------------------------- PGN I/O

def find_round_files(input_dir):
    """Pairs each .pgn with its same-stem .log if present. One game per file,
    consistent with every round file observed in this project so far."""
    pairs = []
    for pgn_path in sorted(Path(input_dir).glob("*.pgn")):
        log_path = pgn_path.with_suffix(".log")
        pairs.append((pgn_path, log_path if log_path.exists() else None))
    return pairs


def our_color(game, team_name, log_path):
    white, black = game.headers.get("White", ""), game.headers.get("Black", "")
    if white == team_name:
        color = chess.WHITE
    elif black == team_name:
        color = chess.BLACK
    else:
        raise ValueError(f"team {team_name!r} not found in White/Black headers "
                          f"({white!r} / {black!r})")
    if log_path is not None:
        text = log_path.read_text(errors="replace")
        if "Colour         White" in text and color != chess.WHITE:
            raise ValueError(f"{log_path}: log says White, PGN headers say otherwise")
        if "Colour         Black" in text and color != chess.BLACK:
            raise ValueError(f"{log_path}: log says Black, PGN headers say otherwise")
    return color


# ------------------------------------------------------------- main pass

def screen_game(engine, con, engine_id, game, team_name, log_path, round_id, screen_nodes):
    color = our_color(game, team_name, log_path)
    board = game.board()
    records = []
    node = game
    ply = 0
    last_our_clock_after = None  # our own clock only ticks down on our turns;
    # the immediately-preceding PGN node's clock() alternates between the two
    # players each ply, so it must NOT be used directly as "our clock before
    # this move" -- track our own last reading explicitly instead.
    for move in game.mainline_moves():
        ply += 1
        mover_is_us = board.turn == color
        san = board.san(move)
        if mover_is_us:
            fen_before = board.fen()
            move_number = board.fullmove_number  # must be read BEFORE push():
            # python-chess increments fullmove_number only after BLACK's own
            # move is pushed, so reading it afterward is correct for a White
            # move (no increment happened) but one too HIGH for a Black move
            # (the increment for THIS move has already happened) -- confirmed
            # as a real, reproducible off-by-one for every Black-side round
            # in the original run (e.g. round 25 ply 77 was stored as move 45
            # when the position's own FEN encodes fullmove 44).
            clock_before = last_our_clock_after
            best = cached_analyse(engine, con, engine_id, board, screen_nodes)
            board.push(move)
            realized = cached_analyse(engine, con, engine_id, board, screen_nodes)
            # Both requested from OUR fixed perspective (different movers are
            # to move before/after, so this avoids a manual sign flip) --
            # this is the cheap screening comparison, not the deep recheck.
            best_ours = best["score_value"] if best["score_type"] == "cp" else None
            after_ours_pov = None
            if realized["score_type"] == "cp":
                # realized is from the (opponent's) mover perspective at the
                # post-move board; negate to express it in OUR perspective.
                after_ours_pov = -realized["score_value"]
            screen_loss = None
            if best_ours is not None and after_ours_pov is not None:
                screen_loss = best_ours - after_ours_pov
            node_after = node.variations[0]
            clock_after = node_after.clock()
            last_our_clock_after = clock_after
            time_spent_s = None
            if clock_before is not None and clock_after is not None:
                # Assumes this project's standard 0.5s increment (seen
                # throughout tools/match.py, tools/match_verified.py, and
                # every round log here) -- an approximation, documented.
                time_spent_s = round(clock_before - clock_after + 0.5, 3)
            records.append({
                "ply": ply,
                "move_number": move_number,
                "san": san,
                "uci": move.uci(),
                "fen_before": fen_before,
                "screen_best_move": best["best_move"],
                "screen_best_score": {"type": best["score_type"], "value": best["score_value"]},
                "screen_realized_score_ours": (
                    {"type": "cp", "value": after_ours_pov} if after_ours_pov is not None
                    else {"type": realized["score_type"], "value": realized["score_value"]}
                ),
                "screen_cp_loss": screen_loss,
                "clock_before_s": clock_before,
                "clock_after_s": clock_after,
                "time_spent_s_approx": time_spent_s,
            })
        else:
            board.push(move)
        node = node.variations[0] if node.variations else node
    return {
        "round": round_id,
        "opponent": game.headers.get("Black") if color == chess.WHITE else game.headers.get("White"),
        "our_color": "white" if color == chess.WHITE else "black",
        "result": game.headers.get("Result"),
        "termination": game.headers.get("Termination"),
        "start_fen": game.headers.get("FEN", chess.STARTING_FEN),
        "moves": records,
    }


def deep_recheck(engine, con, engine_id, game, team_name, log_path, screen_result, ply_set, deep_nodes):
    """Re-derives the exact board at each requested ply (walking the game's
    OWN move history from its start, never an isolated FEN) and runs the
    equal-budget restricted-root comparison there."""
    color = our_color(game, team_name, log_path)
    board = game.board()
    ply = 0
    confirmed = {}
    for move in game.mainline_moves():
        ply += 1
        if ply in ply_set:
            best = cached_analyse(engine, con, engine_id, board, deep_nodes)
            forced = cached_analyse(engine, con, engine_id, board, deep_nodes, root_moves=[move])
            verdict = evaluate_move(best, forced, move.uci())
            confirmed[ply] = {
                "fen": board.fen(),
                "played_move_uci": move.uci(),
                "played_move_san": board.san(move),
                "deep_best": best,
                "deep_forced_played": forced,
                **verdict,
            }
        board.push(move)
    return confirmed


def annotate_pgn(game, team_name, log_path, screen_result, confirmed_by_ply):
    color = our_color(game, team_name, log_path)
    board = game.board()
    node = game
    ply = 0
    by_ply_screen = {r["ply"]: r for r in screen_result["moves"]}
    for move in list(game.mainline_moves()):
        ply += 1
        node = node.variations[0]
        if board.turn == color:
            bits = []
            sr = by_ply_screen.get(ply)
            conf = confirmed_by_ply.get(ply)
            if conf:
                if conf["category"] == "cp":
                    bits.append(f"confirmed cp_loss={conf['cp_loss']} best={conf['deep_best']['best_move']}")
                elif conf["mate_detail"]:
                    # PGN comments are delimited by { }; a raw Python dict
                    # repr contains its own braces and corrupts/truncates the
                    # comment on write (confirmed by round-tripping a draft
                    # of this file through chess.pgn.read_game -- the text
                    # silently cut off mid-dict). Use a brace-free summary.
                    bd, pd = conf["mate_detail"]["best"], conf["mate_detail"]["played"]

                    def fmt(d):
                        return f"mate_in_{d['value']}" if d["type"] == "mate" else f"{d['value']}cp"
                    bits.append(f"confirmed {conf['category']} best={conf['deep_best']['best_move']} "
                                f"detail: best_line={fmt(bd)} played_line={fmt(pd)}")
                suffix = nag_suffix(conf.get("cp_loss")) if conf["category"] == "cp" else (
                    "??" if conf["category"] in ("got_mated", "mate_missed_got_mated", "mate_missed") else "")
                if suffix:
                    node.comment = f"{(node.comment + ' ') if node.comment else ''}[{suffix}] " + "; ".join(bits)
                elif bits:
                    node.comment = f"{(node.comment + ' ') if node.comment else ''}" + "; ".join(bits)
            elif sr and sr["screen_cp_loss"] is not None:
                bits.append(f"screen cp_loss~={sr['screen_cp_loss']} best~={sr['screen_best_move']}")
                node.comment = f"{(node.comment + ' ') if node.comment else ''}" + "; ".join(bits)
        board.push(move)
    return game


# ------------------------------------------------------------------- CLI

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--team", default="blundered my queen \U0001F494")
    p.add_argument("--stockfish", default=STOCKFISH_DEFAULT)
    p.add_argument("--screen-nodes", type=int, default=SCREEN_NODES)
    p.add_argument("--deep-nodes", type=int, default=DEEP_NODES)
    p.add_argument("--top-n", type=int, default=TOP_N_REPORT)
    args = p.parse_args()

    out = Path(args.output_dir)
    (out / "games").mkdir(parents=True, exist_ok=True)
    (out / "annotated").mkdir(parents=True, exist_ok=True)
    con = open_cache(out / "cache.sqlite")

    engine = chess.engine.SimpleEngine.popen_uci(args.stockfish)
    engine.configure({"Threads": THREADS, "Hash": HASH_MB})
    engine_name = engine.id.get("name", "stockfish")
    engine_id = f"{engine_name}|threads={THREADS}|hash={HASH_MB}"

    pairs = find_round_files(args.input_dir)
    if not pairs:
        raise SystemExit(f"no .pgn files found under {args.input_dir}")

    # Incremental: a round whose games/<round>.screen.json already exists in
    # this output directory is loaded from disk instead of re-screened, and
    # its existing confirmed_mistakes.json entries are carried forward
    # untouched rather than reconsidered for deep-recheck. This is what lets
    # "add one new round" mean exactly that -- no engine time spent on
    # already-analyzed games, and their prior evidence is never overwritten.
    existing_confirmed_path = out / "confirmed_mistakes.json"
    existing_confirmed = (json.loads(existing_confirmed_path.read_text())
                           if existing_confirmed_path.exists() else [])

    all_screens = []
    newly_screened_rounds = set()
    try:
        for pgn_path, log_path in pairs:
            round_id = pgn_path.stem
            screen_path = out / "games" / f"{round_id}.screen.json"
            game = chess.pgn.read_game(pgn_path.open(encoding="utf-8"))
            if game is None:
                print(f"WARN: could not parse {pgn_path}", file=sys.stderr)
                continue
            if screen_path.exists():
                screen = json.loads(screen_path.read_text())
                print(f"reused (already screened): {round_id}", flush=True)
            else:
                screen = screen_game(engine, con, engine_id, game, args.team, log_path, round_id,
                                      args.screen_nodes)
                screen_path.write_text(json.dumps(screen, indent=2))
                newly_screened_rounds.add(round_id)
                print(f"screened {round_id}: {len(screen['moves'])} of our moves "
                      f"(result={screen['result']}, opponent={screen['opponent']})", flush=True)
            all_screens.append((pgn_path, log_path, game, screen))

        # Select deep-recheck candidates only from NEWLY screened rounds --
        # an already-confirmed round keeps its existing confirmed_mistakes.json
        # entries exactly as they were, with no new engine time spent on it.
        candidates_by_game = {}
        global_candidates = []
        for pgn_path, log_path, game, screen in all_screens:
            if screen["round"] not in newly_screened_rounds:
                continue
            ranked = sorted(
                [m for m in screen["moves"] if m["screen_cp_loss"] is not None],
                key=lambda m: m["screen_cp_loss"], reverse=True,
            )
            per_game = {m["ply"] for m in ranked[:DEEP_PER_GAME]}
            # Mate-context moves (screen_cp_loss is None because a mate score
            # was involved) are always included too -- they can't be ranked
            # on the same axis but must never be silently skipped.
            mate_context = {m["ply"] for m in screen["moves"]
                             if m["screen_cp_loss"] is None
                             and (m["screen_best_score"]["type"] == "mate"
                                  or m["screen_realized_score_ours"]["type"] == "mate")}
            candidates_by_game[screen["round"]] = per_game | mate_context
            for m in ranked:
                global_candidates.append((m["screen_cp_loss"], screen["round"], m["ply"]))
        global_candidates.sort(reverse=True)
        for _, round_id, ply in global_candidates[:args.top_n + DEEP_GLOBAL_EXTRA]:
            candidates_by_game.setdefault(round_id, set()).add(ply)

        confirmed_new = []
        for pgn_path, log_path, game, screen in all_screens:
            if screen["round"] not in newly_screened_rounds:
                continue
            ply_set = candidates_by_game.get(screen["round"], set())
            if not ply_set:
                continue
            confirmed = deep_recheck(engine, con, engine_id, game, args.team, log_path, screen, ply_set,
                                      args.deep_nodes)
            by_ply_screen = {m["ply"]: m for m in screen["moves"]}
            for ply, c in confirmed.items():
                sr = by_ply_screen[ply]
                confirmed_new.append({
                    "round": screen["round"], "opponent": screen["opponent"],
                    "our_color": screen["our_color"], "result": screen["result"],
                    "ply": ply, "move_number": sr["move_number"], "san": sr["san"],
                    "clock_before_s": sr["clock_before_s"], "clock_after_s": sr["clock_after_s"],
                    **c,
                })
            annotated_game = annotate_pgn(game, args.team, log_path, screen, confirmed)
            (out / "annotated" / f"{screen['round']}.annotated.pgn").write_text(str(annotated_game) + "\n")

        confirmed_all = [c for c in existing_confirmed if c["round"] not in newly_screened_rounds] + confirmed_new
        (out / "confirmed_mistakes.json").write_text(json.dumps(confirmed_all, indent=2))

        # Top-10 across the whole set, by rank_value (mate-relevant categories
        # already sentinel-boosted inside evaluate_move -- see its docstring).
        top10 = sorted(confirmed_all, key=lambda c: c["rank_value"], reverse=True)[:args.top_n]
        # Each game's single worst confirmed mistake.
        worst_per_game = {}
        for c in confirmed_all:
            cur = worst_per_game.get(c["round"])
            if cur is None or c["rank_value"] > cur["rank_value"]:
                worst_per_game[c["round"]] = c
        report = {"top_n": top10, "worst_per_game": list(worst_per_game.values())}
        (out / "top_mistakes.json").write_text(json.dumps(report, indent=2))

        print(f"\nDone. {len(confirmed_all)} positions deep-rechecked across {len(all_screens)} games.")
        print(f"Top-{args.top_n} and per-game worst written to {out / 'top_mistakes.json'}")
    finally:
        engine.quit()
        con.close()


if __name__ == "__main__":
    main()
