
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data import CLASSES, load_data
from partition import dirichlet_partition, iid_partition, train_val_split
from report import build_report, plot_clients
from train import run_centralized, run_federated, run_local_only

EXPERIMENTS = ["centralized", "fedavg_iid", "fedavg_noniid", "fedprox_noniid", "local_noniid"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--experiments", nargs="+", default=EXPERIMENTS, choices=EXPERIMENTS)
    p.add_argument("--clients", type=int, default=5, help="K")
    p.add_argument("--rounds", type=int, default=20, help="R")
    p.add_argument("--local-epochs", type=int, default=1, help="E")
    p.add_argument("--participation", type=float, default=1.0, help="C")
    p.add_argument("--alpha", type=float, default=0.5, help="Dirichlet skew")
    p.add_argument("--mu", type=float, default=0.01, help="FedProx strength")
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weighted-loss", action="store_true", help="sqrt inverse-frequency class weights")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quick", action="store_true", help="2 rounds on a small subset, to check setup")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print("device:", device)

    (x, y), (x_test, y_test) = load_data(args.data_dir)
    if args.quick:
        keep = np.random.default_rng(args.seed).permutation(len(y))[:8000]
        x, y, args.rounds = x[keep], y[keep], 2
        args.out = args.out + "_quick"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    rng = np.random.default_rng(args.seed)
    partitions = {
        "iid": iid_partition(y, args.clients, rng),
        "noniid": dirichlet_partition(y, args.clients, args.alpha, rng),
    }
    plot_clients(y, partitions, out)
    clients = {name: [train_val_split(ix, y, args.val_frac, rng) for ix in parts]
               for name, parts in partitions.items()}

    class_weight = None
    if args.weighted_loss:
        counts = np.bincount(y, minlength=len(CLASSES))
        w = np.sqrt(counts.sum() / np.maximum(counts, 1))
        class_weight = torch.tensor(w / w.mean(), dtype=torch.float32, device=device)

    data = (torch.from_numpy(x).to(device), torch.from_numpy(y).to(device),
            torch.from_numpy(x_test).to(device), y_test, class_weight)

    for name in args.experiments:
        print(f"\n=== {name} ===")
        set_seed(args.seed)  # same initial weights for every experiment
        if name == "centralized":
            model, history, final = run_centralized(data, clients["iid"], args)
        elif name == "local_noniid":
            model, history, final = run_local_only(data, clients["noniid"], args)
        else:
            split = "iid" if name.endswith("_iid") else "noniid"
            mu = args.mu if name.startswith("fedprox") else 0.0
            model, history, final = run_federated(data, clients[split], args, mu=mu)

        run_dir = out / name
        run_dir.mkdir(exist_ok=True)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        (run_dir / "metrics.json").write_text(json.dumps(final, indent=2))
        if model is not None:
            torch.save(model.state_dict(), run_dir / "model.pt")
        build_report(out)

    print(f"\nDone. See {out / 'summary.md'} and the PNG files in {out}/")


if __name__ == "__main__":
    main()
