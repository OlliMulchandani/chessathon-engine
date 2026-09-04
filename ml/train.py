"""Train the value network on the search-labelled positions from ml/gen_data.py.

Architecture: 776 -> 256 (ReLU) -> 32 (ReLU) -> 1 (linear).  ~207k parameters.

Two details worth knowing before reading the code:

1.  The network is trained to predict PAWNS (label / 100), not centipawns.
    That is purely for optimiser conditioning -- targets near unit scale train
    a lot more stably with a fixed learning rate.  At export time the factor of
    100 is folded into the final layer's weight and bias, so the exported model
    emits centipawns directly and inference pays nothing for the change.

2.  The loss is Huber (SmoothL1), not MSE.  The label distribution is heavy
    tailed: ~6% of positions sit at the +/-3000 clip because self-play games
    become decisive and then run on to mate.  Under MSE those few positions
    would dominate the gradient, at the expense of the near-equal positions
    where evaluation accuracy actually changes which move gets played.

Train/val is split on ``game_id``, never on individual positions.  Consecutive
plies of one game are near-duplicates; splitting per position would leak them
across the boundary and make the validation loss meaningless.

Usage:
    .venv/bin/python ml/train.py
    .venv/bin/python ml/train.py --epochs 60 --hidden 256
"""

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_DIR = os.path.join(HERE, "data")
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import chess          # noqa: E402
import torch          # noqa: E402
import torch.nn as nn  # noqa: E402

import features       # noqa: E402

TARGET_SCALE = 100.0   # centipawns per unit target (i.e. train in pawns)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_shards():
    paths = sorted(glob.glob(os.path.join(DATA_DIR, "shard_*.npz")))
    if not paths:
        raise SystemExit(f"no shards in {DATA_DIR} -- run ml/gen_data.py first")
    fen, label, game_id, source = [], [], [], []
    deep_fen, deep_label = [], []
    for path in paths:
        d = np.load(path)
        fen.append(d["fen"])
        label.append(d["label"])
        game_id.append(d["game_id"])
        source.append(d["source"])
        if len(d["deep_fen"]):
            deep_fen.append(d["deep_fen"])
            deep_label.append(d["deep_label"])
    out = {
        "fen": np.concatenate(fen),
        "label": np.concatenate(label).astype(np.float32),
        "game_id": np.concatenate(game_id),
        "source": np.concatenate(source),
        "deep_fen": np.concatenate(deep_fen) if deep_fen else np.zeros(0, dtype=np.str_),
        "deep_label": (np.concatenate(deep_label).astype(np.float32)
                       if deep_label else np.zeros(0, dtype=np.float32)),
    }
    print(f"loaded {len(paths)} shards: {len(out['fen'])} positions, "
          f"{len(out['deep_fen'])} deep-labelled")
    return out


def featurise(fens):
    X = np.empty((len(fens), features.FEATURE_DIM), dtype=np.float32)
    for i, fen in enumerate(fens):
        X[i] = features.board_to_features(chess.Board(str(fen)))
    return X


def group_split(game_id, val_frac=0.08, seed=0):
    """Split on whole games so correlated plies never straddle train/val."""
    rng = np.random.default_rng(seed)
    games = np.unique(game_id)
    rng.shuffle(games)
    n_val = max(1, int(len(games) * val_frac))
    val_games = set(games[:n_val].tolist())
    is_val = np.array([g in val_games for g in game_id])
    return ~is_val, is_val


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class ValueNet(nn.Module):
    """776 -> h1 -> h2 -> 1 MLP with ReLU activations.

    Dropout is applied after the first hidden layer only, and only during
    training. It is exported away entirely: the shipped forward pass in
    shipping_features.py is a plain three-matmul chain with no dropout, which
    is correct because dropout is an identity at eval time.
    """

    def __init__(self, in_dim=776, h1=256, h2=32, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, 1)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        x = self.drop(self.act(self.fc1(x)))
        x = self.act(self.fc2(x))
        return self.fc3(x)


# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------

def _predict(model, boards):
    X = np.stack([features.board_to_features(b) for b in boards])
    with torch.no_grad():
        y = model(torch.from_numpy(X)).squeeze(-1).numpy()
    return y * TARGET_SCALE


def sanity_material(model):
    """Removing a queen must move the evaluation strongly in the right direction.

    Uses real val-like positions rather than toy endgames: for each position we
    delete the side-to-move's queen (should tank) and, separately, the
    opponent's queen (should jump).
    """
    import random
    rng = random.Random(5)
    base_boards, minus_ours, minus_theirs = [], [], []
    board = chess.Board()
    tries = 0
    while len(base_boards) < 60 and tries < 4000:
        tries += 1
        if board.is_game_over() or board.fullmove_number > 40:
            board = chess.Board()
        board.push(rng.choice(list(board.legal_moves)))
        us, them = board.turn, not board.turn
        our_q = list(board.pieces(chess.QUEEN, us))
        their_q = list(board.pieces(chess.QUEEN, them))
        if not our_q or not their_q:
            continue
        a = board.copy(); a.remove_piece_at(our_q[0])
        b = board.copy(); b.remove_piece_at(their_q[0])
        if not (a.is_valid() and b.is_valid()):
            continue
        base_boards.append(board.copy())
        minus_ours.append(a)
        minus_theirs.append(b)

    base = _predict(model, base_boards)
    down = _predict(model, minus_ours)
    up = _predict(model, minus_theirs)
    d_down = (down - base)
    d_up = (up - base)
    result = {
        "n": len(base_boards),
        "mean_delta_losing_our_queen_cp": float(d_down.mean()),
        "mean_delta_winning_their_queen_cp": float(d_up.mean()),
        "frac_correct_sign_losing": float((d_down < 0).mean()),
        "frac_correct_sign_winning": float((d_up > 0).mean()),
    }
    return result


def sanity_vs_classical(model, fens, labels, n=4000):
    """Agreement with the hand-written eval and with the search labels."""
    import agent
    fens = fens[:n]
    labels = labels[:n]
    boards = [chess.Board(str(f)) for f in fens]
    pred = _predict(model, boards)
    classical = np.array([agent.evaluate(b) for b in boards], dtype=np.float32)

    def stats(a, b):
        keep = np.isfinite(a) & np.isfinite(b)
        a, b = a[keep], b[keep]
        pear = float(np.corrcoef(a, b)[0, 1])
        ra = np.argsort(np.argsort(a)).astype(np.float64)
        rb = np.argsort(np.argsort(b)).astype(np.float64)
        spear = float(np.corrcoef(ra, rb)[0, 1])
        sign = float((np.sign(a) == np.sign(b)).mean())
        return {"pearson": pear, "spearman": spear, "sign_agreement": sign}

    return {
        "n": len(boards),
        "net_vs_search_label": stats(pred, labels),
        "net_vs_classical_eval": stats(pred, classical),
        "classical_eval_vs_search_label": stats(classical, labels),
        "net_mae_cp": float(np.abs(pred - labels).mean()),
        "classical_mae_cp": float(np.abs(classical - labels).mean()),
    }


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def export(model, out_npz, out_onnx, in_dim):
    """Write model.npz and model.onnx, both emitting CENTIPAWNS.

    torch stores Linear weights as (out, in) and computes ``x @ W.T``. The npz
    stores them transposed to (in, out) so the shipped forward pass is a plain
    ``x @ W + b`` with no transpose at inference time.
    """
    scaled = ValueNet(in_dim, model.fc1.out_features, model.fc2.out_features)
    scaled.load_state_dict(model.state_dict())
    with torch.no_grad():
        scaled.fc3.weight.mul_(TARGET_SCALE)   # fold pawns -> centipawns
        scaled.fc3.bias.mul_(TARGET_SCALE)
    scaled.eval()

    sd = scaled.state_dict()
    np.savez(
        out_npz,
        W1=sd["fc1.weight"].T.contiguous().numpy().astype(np.float32),
        b1=sd["fc1.bias"].numpy().astype(np.float32),
        W2=sd["fc2.weight"].T.contiguous().numpy().astype(np.float32),
        b2=sd["fc2.bias"].numpy().astype(np.float32),
        W3=sd["fc3.weight"].T.contiguous().numpy().astype(np.float32),
        b3=sd["fc3.bias"].numpy().astype(np.float32),
    )
    print(f"wrote {out_npz} ({os.path.getsize(out_npz)/1e6:.2f} MB)")

    dummy = torch.zeros(1, in_dim, dtype=torch.float32)
    for kwargs in ({"dynamo": False}, {}):
        try:
            torch.onnx.export(
                scaled, dummy, out_onnx,
                input_names=["features"], output_names=["score"],
                dynamic_axes={"features": {0: "batch"}, "score": {0: "batch"}},
                opset_version=17, **kwargs,
            )
            print(f"wrote {out_onnx} ({os.path.getsize(out_onnx)/1e6:.2f} MB)")
            break
        except Exception as exc:
            print(f"ONNX export attempt {kwargs} failed: {exc}")
    else:
        print("ONNX export failed (non-fatal; model.npz is the shipping path)")

    # ---- verify the shipping path reproduces torch --------------------
    # This is the handoff contract: whatever agent.py computes with the
    # hand-rolled numpy forward pass must match what was actually trained.
    import shipping_features as ship
    if not ship.load_nn(out_npz):
        raise SystemExit("FATAL: shipping_features could not load the exported model.npz")
    import random
    rng = random.Random(17)
    board = chess.Board()
    worst = 0.0
    for _ in range(400):
        if board.is_game_over() or board.fullmove_number > 50:
            board = chess.Board()
        board.push(rng.choice(list(board.legal_moves)))
        if board.is_game_over():
            continue
        x = features.board_to_features(board)
        with torch.no_grad():
            ref = float(scaled(torch.from_numpy(x).unsqueeze(0)).item())
        got = ship.nn_forward(x)
        worst = max(worst, abs(ref - got))
    print(f"numpy-vs-torch max abs difference over 400 positions: {worst:.4f} cp")
    if worst > 0.5:
        raise SystemExit("FATAL: exported numpy forward pass disagrees with torch")

    return scaled


def train_one(Xtr, ytr, Xva, yva, cfg, verbose=True):
    """Train one configuration. Returns (best model, best val loss, curve, n_params)."""
    torch.manual_seed(cfg["seed"])
    model = ValueNet(features.FEATURE_DIM, cfg["hidden"], cfg["hidden2"], cfg["dropout"])
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    loss_fn = nn.SmoothL1Loss(beta=1.0)   # Huber, delta = 1 pawn

    n = Xtr.shape[0]
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    curve = []

    if verbose:
        print(f"\nmodel: {features.FEATURE_DIM} -> {cfg['hidden']} -> "
              f"{cfg['hidden2']} -> 1  ({n_params} parameters)")
        print(f"\n{'epoch':>5} {'train(Huber)':>13} {'val(Huber)':>11} "
              f"{'val MAE cp':>11} {'lr':>9}")

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        perm = torch.randperm(n)
        running = 0.0
        for i in range(0, n, cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
            running += loss.item() * len(idx)
        train_loss = running / n

        model.eval()
        with torch.no_grad():
            pv = model(Xva)
            val_loss = loss_fn(pv, yva).item()
            val_mae_cp = (pv - yva).abs().mean().item() * TARGET_SCALE
        sched.step()
        lr_now = opt.param_groups[0]["lr"]
        curve.append({"epoch": epoch, "train": train_loss, "val": val_loss,
                      "val_mae_cp": val_mae_cp, "lr": lr_now})
        if verbose:
            print(f"{epoch:5d} {train_loss:13.5f} {val_loss:11.5f} "
                  f"{val_mae_cp:11.1f} {lr_now:9.2e}")

        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["patience"]:
                if verbose:
                    print(f"early stop: no val improvement for {cfg['patience']} epochs")
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, best_val, curve, n_params


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--hidden2", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sweep", action="store_true",
                    help="try a small grid and keep the best model by val loss")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)

    data = load_shards()
    t0 = time.time()
    X = featurise(data["fen"])
    print(f"featurised {len(X)} positions in {time.time()-t0:.1f}s "
          f"({(time.time()-t0)/len(X)*1e6:.1f} us each)")
    y = data["label"] / TARGET_SCALE

    tr, va = group_split(data["game_id"])
    print(f"train {tr.sum()}  val {va.sum()}  "
          f"({len(np.unique(data['game_id']))} games, split on game id)")

    Xtr = torch.from_numpy(X[tr]); ytr = torch.from_numpy(y[tr]).unsqueeze(1)
    Xva = torch.from_numpy(X[va]); yva = torch.from_numpy(y[va]).unsqueeze(1)

    if args.sweep:
        # The first run overfit hard (train Huber 0.88 vs val 1.35 with 40k
        # training positions against 207k parameters), so search capacity and
        # regularisation rather than guessing.
        grid = [
            {"hidden": 256, "hidden2": 32, "dropout": 0.0, "weight_decay": 1e-4},
            {"hidden": 256, "hidden2": 32, "dropout": 0.15, "weight_decay": 1e-3},
            {"hidden": 128, "hidden2": 32, "dropout": 0.0, "weight_decay": 1e-3},
            {"hidden": 128, "hidden2": 32, "dropout": 0.0, "weight_decay": 1e-2},
            {"hidden": 96, "hidden2": 32, "dropout": 0.0, "weight_decay": 1e-3},
            {"hidden": 64, "hidden2": 32, "dropout": 0.0, "weight_decay": 1e-3},
            {"hidden": 64, "hidden2": 32, "dropout": 0.0, "weight_decay": 1e-2},
            {"hidden": 48, "hidden2": 32, "dropout": 0.0, "weight_decay": 1e-3},
            {"hidden": 32, "hidden2": 32, "dropout": 0.0, "weight_decay": 1e-3},
            {"hidden": 32, "hidden2": 16, "dropout": 0.0, "weight_decay": 1e-3},
            {"hidden": 24, "hidden2": 16, "dropout": 0.0, "weight_decay": 1e-3},
            {"hidden": 16, "hidden2": 16, "dropout": 0.0, "weight_decay": 1e-3},
        ]
    else:
        grid = [{"hidden": args.hidden, "hidden2": args.hidden2,
                 "dropout": args.dropout, "weight_decay": args.weight_decay}]

    results = []
    best_overall = None
    for cfg in grid:
        cfg = dict(cfg)
        cfg.update({"lr": args.lr, "epochs": args.epochs, "batch": args.batch,
                    "patience": args.patience, "seed": args.seed})
        model, best_val, curve, n_params = train_one(
            Xtr, ytr, Xva, yva, cfg, verbose=(len(grid) == 1))
        results.append({"config": cfg, "best_val_huber": best_val,
                        "n_params": n_params, "curve": curve})
        print(f"  h1={cfg['hidden']:<4} drop={cfg['dropout']:<5} "
              f"wd={cfg['weight_decay']:<7} params={n_params:<7} "
              f"best val Huber {best_val:.5f}")
        if best_overall is None or best_val < best_overall[1]:
            best_overall = (model, best_val, cfg, curve, n_params)

    model, best_val, best_cfg, curve, n_params = best_overall
    model.eval()
    print(f"\nselected: {best_cfg}  (val Huber {best_val:.5f}, {n_params} params)")

    # ---- sanity checks -------------------------------------------------
    print("\n--- sanity checks ---")
    mat = sanity_material(model)
    for k, v in mat.items():
        print(f"  {k}: {v}")
    agree = sanity_vs_classical(model, data["fen"][va], data["label"][va])
    print(json.dumps(agree, indent=2))

    # ---- depth-6 subset, VALIDATION GAMES ONLY --------------------------
    # The deep subset is sampled across every generated game, so most of it
    # sits in the training split. Comparing against all of it would be
    # measuring memorisation, not generalisation. Filter to val games.
    deep = None
    if len(data["deep_fen"]):
        fen_to_gid = {}
        for f, g in zip(data["fen"].tolist(), data["game_id"].tolist()):
            fen_to_gid.setdefault(f, g)
        val_games = set(np.unique(data["game_id"][va]).tolist())
        in_val = np.array([fen_to_gid.get(str(f), -1) in val_games
                           for f in data["deep_fen"]])
        import agent

        def deep_stats(mask, name):
            if mask.sum() < 2:
                return None
            boards = [chess.Board(str(f)) for f in data["deep_fen"][mask]]
            pred = _predict(model, boards)
            lab = data["deep_label"][mask]
            classical = np.array([agent.evaluate(b) for b in boards], dtype=np.float32)
            return {
                "split": name,
                "n": int(mask.sum()),
                "net_mae_vs_depth6_cp": float(np.abs(pred - lab).mean()),
                "classical_mae_vs_depth6_cp": float(np.abs(classical - lab).mean()),
                "net_pearson_vs_depth6": float(np.corrcoef(pred, lab)[0, 1]),
                "classical_pearson_vs_depth6": float(np.corrcoef(classical, lab)[0, 1]),
            }

        deep = {
            "val_games_only": deep_stats(in_val, "val games only (honest)"),
            "train_games": deep_stats(~in_val, "train games (memorisation, for contrast)"),
        }
        print("\n--- vs depth-6 labels ---")
        print(json.dumps(deep, indent=2))

    # ---- export --------------------------------------------------------
    print("\n--- export ---")
    export(model, os.path.join(HERE, "model.npz"),
           os.path.join(HERE, "model.onnx"), features.FEATURE_DIM)

    with open(os.path.join(HERE, "train_log.json"), "w") as fh:
        json.dump({
            "cli": vars(args),
            "selected_config": best_cfg,
            "n_positions": int(len(X)),
            "n_train": int(tr.sum()),
            "n_val": int(va.sum()),
            "n_games": int(len(np.unique(data["game_id"]))),
            "n_params": n_params,
            "best_val_huber": best_val,
            "curve": curve,
            "sweep": [{"config": r["config"], "best_val_huber": r["best_val_huber"],
                       "n_params": r["n_params"]} for r in results],
            "sanity_material": mat,
            "sanity_agreement": agree,
            "deep_label_check": deep,
        }, fh, indent=2)
    print("wrote ml/train_log.json")


if __name__ == "__main__":
    main()
