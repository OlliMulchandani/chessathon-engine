"""Clean held-out benchmark: does the learned eval approximate deep search
better than the hand-written eval does?

This is the headline question for the whole exercise, so it gets its own
script and its own freshly generated ground truth rather than reusing anything
the network could have seen.

Method:
  1. Take positions only from games in the VALIDATION split (same seed and
     split function as ml/train.py, so the split is identical).
  2. Re-label them from scratch at depth 8 -- deeper than the depth-4 labels
     the network was trained on -- using multiprocessing across all cores.
  3. Compare, against that ground truth, the mean absolute error of
       (a) the learned network, and
       (b) agent.evaluate, the existing hand-written evaluation.

Both are static evaluations of the same position, so this is an apples-to-
apples measure of which one better predicts what a real search would find.
A lower MAE for the network is the evidence that it is worth wiring in.

Usage:
    .venv/bin/python ml/eval_vs_deep.py --n 400 --depth 8
"""

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import chess          # noqa: E402

import train as T     # noqa: E402  (reuse load_shards / group_split verbatim)

LABEL_CLIP = 3000.0


def _label_one(task):
    fen, depth = task
    sys.path.insert(0, ROOT)
    import agent
    agent.deadline = time.monotonic() + 1e9
    score = agent.negamax(chess.Board(fen), depth, -agent.INF, agent.INF, 0)
    return float(max(-LABEL_CLIP, min(LABEL_CLIP, score)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import shipping_features as ship
    model_path = os.path.join(HERE, "model.npz")
    if not ship.load_nn(model_path):
        raise SystemExit("could not load ml/model.npz -- run ml/train.py first")
    import agent

    data = T.load_shards()
    _, va = T.group_split(data["game_id"])
    val_fens = data["fen"][va]
    rng = np.random.default_rng(args.seed)
    pick = rng.choice(len(val_fens), size=min(args.n, len(val_fens)), replace=False)
    fens = [str(val_fens[i]) for i in pick]
    print(f"{len(fens)} positions sampled from validation games only")
    print(f"re-labelling at depth {args.depth} on {args.workers} workers ...")

    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    t0 = time.monotonic()
    with ctx.Pool(args.workers) as pool:
        truth = np.array(pool.map(_label_one, [(f, args.depth) for f in fens]),
                         dtype=np.float32)
    print(f"  done in {(time.monotonic()-t0)/60:.1f} min")

    boards = [chess.Board(f) for f in fens]
    net = np.array([ship.nn_forward(ship.board_to_features(b)) for b in boards],
                   dtype=np.float32)
    classical = np.array([agent.evaluate(b) for b in boards], dtype=np.float32)

    def report(name, pred):
        mae = float(np.abs(pred - truth).mean())
        rmse = float(np.sqrt(((pred - truth) ** 2).mean()))
        pear = float(np.corrcoef(pred, truth)[0, 1])
        ra = np.argsort(np.argsort(pred)).astype(float)
        rb = np.argsort(np.argsort(truth)).astype(float)
        spear = float(np.corrcoef(ra, rb)[0, 1])
        sign = float((np.sign(pred) == np.sign(truth)).mean())
        return {"name": name, "mae_cp": mae, "rmse_cp": rmse,
                "pearson": pear, "spearman": spear, "sign_agreement": sign}

    rows = [report("learned network", net), report("agent.evaluate (classical)", classical)]

    print(f"\nAgainst depth-{args.depth} ground truth, "
          f"{len(fens)} held-out positions\n")
    print(f"{'static evaluator':<30} {'MAE cp':>9} {'RMSE cp':>9} "
          f"{'pearson':>9} {'spearman':>9} {'sign':>7}")
    print("-" * 78)
    for r in rows:
        print(f"{r['name']:<30} {r['mae_cp']:9.1f} {r['rmse_cp']:9.1f} "
              f"{r['pearson']:9.3f} {r['spearman']:9.3f} {r['sign_agreement']:7.3f}")

    better = rows[0]["mae_cp"] < rows[1]["mae_cp"]
    delta = rows[1]["mae_cp"] - rows[0]["mae_cp"]
    print(f"\nnetwork is {'BETTER' if better else 'WORSE'} than the classical eval "
          f"by {abs(delta):.1f} cp MAE "
          f"({abs(delta)/rows[1]['mae_cp']*100:.1f}% "
          f"{'reduction' if better else 'increase'})")

    out = os.path.join(HERE, "eval_vs_deep.json")
    with open(out, "w") as fh:
        json.dump({"n": len(fens), "depth": args.depth, "results": rows}, fh, indent=2)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
