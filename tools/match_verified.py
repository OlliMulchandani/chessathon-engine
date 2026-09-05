"""Clock-enforced local matches. Developer tooling, never submission code.

Example:
  .venv/bin/python tools/match_verified.py agent_eager_warmup_candidate.py agent.py \
      --opening-count 2 --output-dir /tmp/chess-confirmation

Fresh subprocesses, 90s initialization, 120s+0.5s, actual repetition/fifty-move
draws and 300-ply adjudication. POSIX process groups are stopped between moves.
This is NOT a security sandbox or an emulator of EPYC performance: RAM/network
restrictions are not enforced; Linux uses one CPU via affinity when available.
Parent-observed latency includes IPC, conservatively charging it to the clock.
Each run snapshots sources/data and saves a manifest, PGN, JSONL and stderr.
Existing completed games can be resumed only with the identical manifest.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import select
import shutil
import signal
import subprocess
import sys
import time

import chess
import chess.pgn

try:
    from .match import OPENINGS, material_adjudication
except ImportError:
    from match import OPENINGS, material_adjudication

WORKER = Path(__file__).with_name("match_worker.py")
ROOT = Path(__file__).resolve().parent.parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class EngineFailure(Exception):
    def __init__(self, kind, detail, elapsed_ms=0):
        super().__init__(detail)
        self.kind, self.detail, self.elapsed_ms = kind, detail, elapsed_ms


def debit_clock(remaining_ms, elapsed_ms, increment_ms):
    """A late move loses before increment, including a mating move."""
    if elapsed_ms >= remaining_ms:
        raise EngineFailure("flag", "move exceeded pre-increment clock", elapsed_ms)
    return remaining_ms - elapsed_ms + increment_ms


class Engine:
    def __init__(self, path, log_path, init_seconds=90, debug=True):
        self.proc = None
        self.log = None
        self.buffer = b""
        self.init_ms = None
        # Harness-side diagnostics that must never affect scoring (see
        # coordination/HANDOFFS.md HARNESS-002): a suspend-confirmation
        # timeout in pause() means the harness's own 1s waitpid loop missed
        # its deadline, not that the agent did anything wrong. Populated by
        # pause()'s callers below rather than raised, so a legal, on-time
        # response is never discarded and init is never scored as a loss
        # over this. cleanup_problem is populated by close() if a child
        # will not reap within its SIGKILL grace period.
        self.infra_warnings = []
        self.cleanup_problem = None
        env = os.environ.copy()
        env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1",
                    "AGENT_DEBUG": "1" if debug else "0"})
        # Tablebase discovery must exercise the snapshot, not a dev override.
        env.pop("AICHESSATHON_SYZYGY_PATH", None)
        self.log = open(log_path, "wb")
        start = time.monotonic()
        try:
            self.proc = subprocess.Popen(
                [sys.executable, "-u", str(WORKER), str(Path(path).resolve())],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                cwd=str(Path(path).resolve().parent), env=env,
                start_new_session=True, bufsize=0)
            response = self._receive(start + init_seconds, "init")
            self.init_ms = (time.monotonic() - start) * 1000
            if response.get("ready") is not True:
                raise EngineFailure("init", response.get("error", str(response)), self.init_ms)
            try:
                self.pause()
            except EngineFailure as exc:
                if exc.kind != "infra":
                    raise
                # The agent already completed its ready handshake correctly;
                # a harness suspend-confirmation timeout right afterward is
                # not an init failure attributable to the agent.
                self.infra_warnings.append(exc.detail)
        except BaseException:
            self.close()
            raise

    def _receive(self, deadline, timeout_kind):
        while b"\n" not in self.buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise EngineFailure(timeout_kind, "parent deadline expired")
            readable, _, _ = select.select([self.proc.stdout], [], [], remaining)
            if not readable:
                raise EngineFailure(timeout_kind, "parent deadline expired")
            chunk = os.read(self.proc.stdout.fileno(), 4096)
            if not chunk:
                raise EngineFailure("crash", "worker exited without a response")
            self.buffer += chunk
            if len(self.buffer) > 65536:
                raise EngineFailure("malformed", "worker response exceeds harness limit")
        if time.monotonic() >= deadline:
            raise EngineFailure(timeout_kind, "response arrived after deadline")
        line, self.buffer = self.buffer.split(b"\n", 1)
        try:
            response = json.loads(line)
            if not isinstance(response, dict):
                raise ValueError("response is not an object")
            return response
        except (ValueError, UnicodeError) as exc:
            raise EngineFailure("malformed", str(exc)) from exc

    def pause(self):
        try:
            os.killpg(self.proc.pid, signal.SIGSTOP)
            # Acknowledge suspension before the other player is allowed to run.
            deadline = time.monotonic() + 1
            while time.monotonic() < deadline:
                pid, status = os.waitpid(self.proc.pid, os.WUNTRACED | os.WNOHANG)
                if pid:
                    if os.WIFSTOPPED(status):
                        return
                    # The OS has confirmed the process itself is gone -- a
                    # verified process exit, not a harness timing miss.
                    raise EngineFailure("crash", "worker exited before suspension")
                time.sleep(.001)
            # SIGSTOP was sent; only OUR confirmation loop missed its 1s
            # deadline (plausible under CPU contention). The process is very
            # likely stopped or about to be -- this is a harness observation
            # gap, not evidence the agent did anything wrong, and callers
            # must not score it as a crash. Kept distinct from the
            # confirmed-exit branch above, which IS a real process failure.
            raise EngineFailure("infra", "could not confirm worker suspension within 1s")
        except (ProcessLookupError, ChildProcessError) as exc:
            raise EngineFailure("crash", "worker disappeared") from exc

    def move(self, fen, clock_ms):
        start = time.monotonic()
        try:
            os.killpg(self.proc.pid, signal.SIGCONT)
            request = {"fen": fen, "time_left_ms": int(clock_ms)}
            self.proc.stdin.write((json.dumps(request) + "\n").encode())
            self.proc.stdin.flush()
            response = self._receive(start + clock_ms / 1000, "flag")
            elapsed = (time.monotonic() - start) * 1000
            try:
                self.pause()
            except EngineFailure as exc:
                if exc.kind != "infra":
                    raise
                # The agent's response already arrived, on time, before this
                # re-suspension attempt was even made -- a harness suspend-
                # confirmation timeout afterward must not discard it or
                # score this move as a crash.
                self.infra_warnings.append(exc.detail)
            if "error" in response:
                raise EngineFailure("crash", response["error"], elapsed)
            if "malformed" in response or not isinstance(response.get("move"), str):
                raise EngineFailure("malformed", str(response), elapsed)
            return response["move"], elapsed
        except EngineFailure as exc:
            if not exc.elapsed_ms:
                exc.elapsed_ms = (time.monotonic() - start) * 1000
            raise
        except (OSError, ValueError) as exc:
            raise EngineFailure("crash", str(exc), (time.monotonic()-start)*1000) from exc

    def close(self):
        if self.proc:
            try:
                # Reap exited children first. macOS sandbox can return EPERM
                # rather than ESRCH for a now-nonexistent process group.
                exited = self.proc.poll() is not None
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    if not exited:
                        self.proc.kill()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired as exc:
                    # SIGKILL cannot be blocked, but the kernel can still
                    # defer it (e.g. an uninterruptible wait). Report this
                    # rather than letting it propagate: an uncaught
                    # TimeoutExpired here previously stopped play_game's
                    # cleanup loop after the FIRST engine, leaking every
                    # sibling engine's process and replacing play_game's
                    # already-computed return value with this exception,
                    # aborting the whole match campaign (see REV-002 finding
                    # in tests/test_match_verified_review.py). Every engine's
                    # close() must still be attempted regardless.
                    self.cleanup_problem = f"pid {self.proc.pid} did not exit within 5s of SIGKILL: {exc}"
            finally:
                for stream in (self.proc.stdin, self.proc.stdout):
                    if stream:
                        stream.close()
        if self.log:
            self.log.close()


def outcome(board):
    result = board.outcome(claim_draw=False)
    if result:
        return result.result()
    # Claim actual occurrences, not a draw that could be claimed on a future move.
    if board.is_repetition(3) or board.is_fifty_moves():
        return "1/2-1/2"
    return None


def play_game(white, black, fen, output_dir, *, time_ms=120000, inc_ms=500,
              max_plies=300, init_seconds=90, debug=True):
    board = chess.Board(fen)
    if not board.is_valid():
        raise ValueError("invalid opening FEN")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    engines, init, failures = {}, {}, {}
    record = {"fen": fen, "white": str(white), "black": str(black),
              "init": init, "moves": [], "time_ms": time_ms, "inc_ms": inc_ms,
              "max_plies": max_plies, "init_seconds": init_seconds, "debug": debug}
    clocks = {chess.WHITE: float(time_ms), chess.BLACK: float(time_ms)}
    pgn = chess.pgn.Game()
    pgn.setup(board)
    pgn.headers.update({"Event": "AI Chessathon local verification",
                        "White": str(white), "Black": str(black),
                        "TimeControl": f"{time_ms/1000:g}+{inc_ms/1000:g}"})
    node = pgn
    events = open(output_dir / "moves.jsonl", "x")
    try:
        for color, path in [(chess.WHITE, white), (chess.BLACK, black)]:
            name = "white" if color else "black"
            try:
                engines[color] = Engine(path, output_dir / f"{name}.stderr.log", init_seconds, debug)
                init[name] = {"ms": engines[color].init_ms, "status": "ready"}
                if engines[color].infra_warnings:
                    init[name]["infra_warnings"] = list(engines[color].infra_warnings)
            except EngineFailure as exc:
                failures[color] = exc
                init[name] = {"status": exc.kind, "detail": exc.detail}
        if failures:
            record["termination"] = "void" if len(failures) == 2 else "init"
            record["result"] = "*" if len(failures) == 2 else ("0-1" if chess.WHITE in failures else "1-0")
        else:
            for ply in range(max_plies):
                result = outcome(board)
                if result:
                    record.update(result=result, termination="normal")
                    break
                mover = board.turn
                event = {"ply": ply + 1, "color": "white" if mover else "black",
                         "fen": board.fen(), "clock_before_ms": clocks[mover]}
                infra_before = len(engines[mover].infra_warnings)
                try:
                    uci, elapsed = engines[mover].move(board.fen(), clocks[mover])
                    event.update(move=uci, elapsed_ms=elapsed)
                    if len(engines[mover].infra_warnings) > infra_before:
                        event["infra_warning"] = engines[mover].infra_warnings[-1]
                    next_clock = debit_clock(clocks[mover], elapsed, inc_ms)
                    try:
                        move = chess.Move.from_uci(uci)
                    except ValueError as exc:
                        raise EngineFailure("malformed", str(exc), elapsed) from exc
                    if move not in board.legal_moves:
                        raise EngineFailure("illegal", f"illegal move {uci}", elapsed)
                    board.push(move)
                    clocks[mover] = next_clock
                    node = node.add_variation(move)
                    node.set_clock(next_clock / 1000)
                    node.set_emt(elapsed / 1000)
                    event["clock_after_ms"] = next_clock
                except EngineFailure as exc:
                    event.update(failure=exc.kind, detail=exc.detail, elapsed_ms=exc.elapsed_ms)
                    record.update(result="0-1" if mover else "1-0", termination=exc.kind)
                record["moves"].append(event)
                events.write(json.dumps(event) + "\n")
                events.flush()
                if "failure" in event:
                    break
            else:
                result = outcome(board)
                record.update(result=result or material_adjudication(board),
                              termination="normal" if result else "adjudication")
        record["final_fen"] = board.fen()
        record["clocks_ms"] = {"white": clocks[chess.WHITE], "black": clocks[chess.BLACK]}
        pgn.headers["Result"] = record["result"]
        pgn.headers["Termination"] = record["termination"]
        with open(output_dir / "game.pgn", "x") as f:
            f.write(str(pgn) + "\n")
        # Result is the completion marker. Write last, atomically.
        temp = output_dir / "result.pending.json"
        temp.write_text(json.dumps(record, indent=2) + "\n")
        temp.replace(output_dir / "result.json")
        return record
    finally:
        events.close()
        # Every engine must be attempted regardless of a sibling's close()
        # raising or its wait() timing out (see REV-002 finding in
        # tests/test_match_verified_review.py: an uncaught
        # subprocess.TimeoutExpired from one engine's close() previously
        # stopped this loop after the first engine, leaking the other
        # engine's process, and replaced play_game's already-computed
        # return value with that exception, aborting the whole match
        # campaign). Cleanup problems are reported explicitly rather than
        # silently swallowed or allowed to propagate.
        cleanup_problems = []
        for color, engine in engines.items():
            name = "white" if color else "black"
            try:
                engine.close()
            except Exception as exc:
                cleanup_problems.append(f"{name}: close() raised {exc!r}")
            if engine.cleanup_problem:
                cleanup_problems.append(f"{name}: {engine.cleanup_problem}")
        if cleanup_problems:
            # This write itself must not be allowed to escape `finally` and
            # replace the already-computed `return record` above -- the
            # exact same class of defect this fix set out to close, just one
            # statement later (found independently by REV-003; see
            # tests/test_match_verified_review_003.py). By this point every
            # engine's close() has already been attempted, so there is
            # nothing left to leak; a failure here is a lost diagnostic, not
            # a lost game result or a leaked process.
            try:
                (output_dir / "cleanup_warnings.json").write_text(
                    json.dumps(cleanup_problems, indent=2) + "\n")
            except OSError:
                pass


def run_match(args):
    if os.name != "posix":
        raise RuntimeError("POSIX process suspension is required")
    cpus = None
    if hasattr(os, "sched_getaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cpus[0]})
    openings = OPENINGS[args.opening_start:args.opening_start + args.opening_count]
    if not openings:
        raise ValueError("no openings selected")
    sources = [Path(args.agent_a).resolve(), Path(args.agent_b).resolve()]
    data = Path(args.data_dir).resolve() if args.data_dir else None
    files = sorted(p for p in data.iterdir() if p.is_file() and p.suffix in (".rtbw", ".rtbz")) if data else []
    manifest = {"agents": [{"path": str(p), "sha256": sha(p)} for p in sources],
                "data": {p.name: sha(p) for p in files}, "openings": openings,
                "time_ms": args.time_ms, "inc_ms": args.inc_ms, "max_plies": args.max_plies,
                "init_seconds": args.init_seconds, "debug": not args.production,
                "python": sys.version, "platform": platform.platform(),
                "harness_sha256": sha(__file__), "worker_sha256": sha(WORKER),
                "one_cpu_affinity": cpus[0] if cpus else None,
                "limitations": "No RAM/network sandbox; local CPU, IPC-inclusive clocks"}
    root = Path(args.output_dir).resolve()
    manifest_path = root / "manifest.json"
    if root.exists():
        if not args.resume or not manifest_path.exists():
            raise ValueError("output exists; use a new directory or --resume")
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("resume manifest differs; refusing to mix evidence")
    else:
        root.mkdir(parents=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        for side, source in zip(("A", "B"), sources):
            directory = root / "inputs" / side
            directory.mkdir(parents=True)
            shutil.copyfile(source, directory / "agent.py")
            for p in files:
                shutil.copyfile(p, directory / p.name)
    for side, entry in zip(("A", "B"), manifest["agents"]):
        directory = root / "inputs" / side
        if sha(directory / "agent.py") != entry["sha256"]:
            raise ValueError("snapshot source hash mismatch")
        for name, digest in manifest["data"].items():
            if sha(directory / name) != digest:
                raise ValueError("snapshot tablebase hash mismatch")
    score = total = 0
    for idx, fen in enumerate(openings):
        for swap in range(2):
            directory = root / f"game-{idx:03d}-{swap}"
            paths = [root / "inputs" / s / "agent.py" for s in (("A", "B") if not swap else ("B", "A"))]
            if (directory / "result.json").exists():
                record = json.loads((directory / "result.json").read_text())
            else:
                if directory.exists():
                    # Preserve incomplete diagnostics rather than overwrite them.
                    directory.rename(root / f"{directory.name}-interrupted-{time.time_ns()}")
                record = play_game(*paths, fen, directory, time_ms=args.time_ms,
                                   inc_ms=args.inc_ms, max_plies=args.max_plies,
                                   init_seconds=args.init_seconds, debug=not args.production)
            result = record["result"]
            if result != "*":
                total += 1
                score += .5 if result == "1/2-1/2" else int(result == ("1-0" if not swap else "0-1"))
            print(f"opening={idx} A={'black' if swap else 'white'} result={result} "
                  f"termination={record['termination']} A_score={score}/{total}", flush=True)
    print(f"Saved evidence: {root}", flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("agent_a")
    p.add_argument("agent_b")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--time-ms", type=int, default=120000)
    p.add_argument("--inc-ms", type=int, default=500)
    p.add_argument("--max-plies", type=int, default=300)
    p.add_argument("--init-seconds", type=float, default=90)
    p.add_argument("--opening-start", type=int, default=0)
    p.add_argument("--opening-count", type=int, default=len(OPENINGS))
    p.add_argument("--data-dir", default=str(ROOT / "tb" / "syzygy"))
    p.add_argument("--production", action="store_true", help="disable AGENT_DEBUG for a final production smoke")
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    if min(args.time_ms, args.max_plies, args.init_seconds, args.opening_count) <= 0 or args.inc_ms < 0:
        raise SystemExit("invalid clock, ply, initialization, or opening limit")
    run_match(args)
