"""Measure single-position inference latency for the three deployment paths.

Alpha-beta calls the static evaluation once per leaf node with no batching
opportunity, so what matters is per-call latency on ONE 776-dim vector, not
throughput on a batch. Fixed per-call dispatch overhead therefore dominates,
which is why a hand-rolled numpy matmul can beat both onnxruntime and torch on
a network this small.

Everything is pinned to a single thread, because the contest sandbox gives the
agent one dedicated CPU core; letting torch or onnxruntime spin up 8 intra-op
threads here would produce a number that does not transfer.

The benchmark also times ``agent.evaluate`` (the existing hand-written eval).
That is the number that decides whether this whole exercise is worth shipping:
the learned evaluation only helps if the extra accuracy per node outweighs the
nodes lost to it being slower.

Usage:
    .venv/bin/python ml/bench_forward_latency.py
"""

import os
import random
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

# Pin every backend to one thread BEFORE importing them.
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

import chess          # noqa: E402
import agent          # noqa: E402
import features       # noqa: E402
import shipping_features as ship  # noqa: E402

N_WARMUP = 200
N_ITERS = 4000


def make_positions(n=256, seed=3):
    rng = random.Random(seed)
    boards, board = [], chess.Board()
    while len(boards) < n:
        if board.is_game_over() or board.fullmove_number > 60:
            board = chess.Board()
        board.push(rng.choice(list(board.legal_moves)))
        boards.append(board.copy())
    return boards


def time_it(fn, n_iters=N_ITERS, n_warmup=N_WARMUP):
    """Return (mean_us, median_us, p95_us) over individual timed calls."""
    for _ in range(n_warmup):
        fn()
    samples = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e6)
    samples.sort()
    return (statistics.fmean(samples), samples[len(samples) // 2],
            samples[int(len(samples) * 0.95)])


def main():
    model_path = os.path.join(HERE, "model.npz")
    if not os.path.exists(model_path):
        raise SystemExit("ml/model.npz missing -- run ml/train.py first")

    boards = make_positions()
    vecs = [features.board_to_features(b) for b in boards]
    counter = {"i": 0}

    def next_vec():
        counter["i"] = (counter["i"] + 1) % len(vecs)
        return vecs[counter["i"]]

    def next_board():
        counter["i"] = (counter["i"] + 1) % len(boards)
        return boards[counter["i"]]

    results = []

    # ---- (a) hand-rolled numpy -----------------------------------------
    assert ship.load_nn(model_path), "failed to load model.npz"
    results.append(("numpy forward only", *time_it(lambda: ship.nn_forward(next_vec()))))
    results.append(("numpy features+forward",
                    *time_it(lambda: ship.evaluate_nn(next_board()))))

    # ---- (b) onnxruntime -----------------------------------------------
    onnx_path = os.path.join(HERE, "model.onnx")
    if os.path.exists(onnx_path):
        try:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
            in_name = sess.get_inputs()[0].name
            out_name = sess.get_outputs()[0].name

            def run_ort():
                x = next_vec().reshape(1, -1)
                return sess.run([out_name], {in_name: x})[0]

            results.append(("onnxruntime forward only", *time_it(run_ort)))

            # io_binding avoids some of the per-call marshalling overhead
            try:
                run_opts = ort.RunOptions()

                def run_ort_fast():
                    x = next_vec().reshape(1, -1)
                    return sess.run_with_ort_values(
                        [out_name],
                        {in_name: ort.OrtValue.ortvalue_from_numpy(x)},
                        run_opts)[0]

                results.append(("onnxruntime (ortvalue)", *time_it(run_ort_fast, 2000)))
            except Exception as exc:
                print(f"  (ortvalue variant skipped: {exc})")
        except Exception as exc:
            print(f"onnxruntime unavailable/failed: {exc}")
    else:
        print("model.onnx missing -- skipping onnxruntime")

    # ---- (c) torch ------------------------------------------------------
    try:
        import torch
        torch.set_num_threads(1)
        torch.set_grad_enabled(False)
        d = np.load(model_path)
        lin1 = torch.nn.Linear(d["W1"].shape[0], d["W1"].shape[1])
        lin2 = torch.nn.Linear(d["W2"].shape[0], d["W2"].shape[1])
        lin3 = torch.nn.Linear(d["W3"].shape[0], 1)
        with torch.no_grad():
            lin1.weight.copy_(torch.from_numpy(d["W1"].T.copy()))
            lin1.bias.copy_(torch.from_numpy(d["b1"]))
            lin2.weight.copy_(torch.from_numpy(d["W2"].T.copy()))
            lin2.bias.copy_(torch.from_numpy(d["b2"]))
            lin3.weight.copy_(torch.from_numpy(d["W3"].T.copy()))
            lin3.bias.copy_(torch.from_numpy(d["b3"]))
        net = torch.nn.Sequential(lin1, torch.nn.ReLU(), lin2, torch.nn.ReLU(), lin3)
        net.eval()

        def run_torch():
            x = torch.from_numpy(next_vec()).unsqueeze(0)
            return net(x).item()

        results.append(("torch eager forward only", *time_it(run_torch, 2000)))

        try:
            traced = torch.jit.trace(net, torch.zeros(1, 776))
            traced = torch.jit.freeze(traced.eval())

            def run_traced():
                x = torch.from_numpy(next_vec()).unsqueeze(0)
                return traced(x).item()

            results.append(("torch jit-traced", *time_it(run_traced, 2000)))
        except Exception as exc:
            print(f"  (torchscript variant skipped: {exc})")
    except Exception as exc:
        print(f"torch unavailable/failed: {exc}")

    # ---- reference: the existing hand-written eval -----------------------
    results.append(("agent.evaluate (classical, reference)",
                    *time_it(lambda: agent.evaluate(next_board()), 2000)))
    results.append(("features only (no forward pass)",
                    *time_it(lambda: features.board_to_features(next_board()), 2000)))

    # ---- report ----------------------------------------------------------
    print(f"\nSingle-position inference latency, 1 thread, "
          f"{N_ITERS} iterations (microseconds)\n")
    print(f"{'path':<40} {'mean':>9} {'median':>9} {'p95':>9}")
    print("-" * 70)
    for name, mean, med, p95 in results:
        print(f"{name:<40} {mean:9.2f} {med:9.2f} {p95:9.2f}")

    forward_paths = [r for r in results if "forward only" in r[0] or "ortvalue" in r[0]
                     or "jit-traced" in r[0]]
    if forward_paths:
        best = min(forward_paths, key=lambda r: r[1])
        print(f"\nFastest forward pass: {best[0]} at {best[1]:.2f} us mean")

    classical = next((r for r in results if r[0].startswith("agent.evaluate")), None)
    nn_e2e = next((r for r in results if r[0] == "numpy features+forward"), None)
    if classical and nn_e2e:
        print(f"\nEnd-to-end static eval cost:")
        print(f"  classical agent.evaluate : {classical[1]:8.2f} us")
        print(f"  numpy learned eval       : {nn_e2e[1]:8.2f} us "
              f"({nn_e2e[1]/classical[1]:.2f}x classical)")


if __name__ == "__main__":
    main()
