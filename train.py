
import copy

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)

from model import ECGNet

N_CLASSES = 5


def train_epochs(model, x, y, idx, args, epochs, opt=None, global_params=None, mu=0.0,
                 class_weight=None):
    """Mini-batch training on the samples in idx. mu > 0 adds the FedProx term."""
    model.train()
    opt = opt or torch.optim.Adam(model.parameters(), lr=args.lr)
    idx = torch.as_tensor(idx, device=x.device)
    for _ in range(epochs):
        order = idx[torch.randperm(len(idx), device=x.device)]
        for batch in order.split(args.batch_size):
            opt.zero_grad()
            loss = F.cross_entropy(model(x[batch]), y[batch], weight=class_weight)
            if mu > 0:
                prox = sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
                loss = loss + 0.5 * mu * prox
            loss.backward()
            opt.step()


@torch.no_grad()
def predict(model, x, batch_size=1024):
    model.eval()
    return torch.cat([model(b).softmax(1) for b in x.split(batch_size)]).cpu().numpy()


def compute_metrics(y_true, probs):
    y_pred = probs.argmax(1)
    labels = list(range(N_CLASSES))
    out = {"accuracy": accuracy_score(y_true, y_pred)}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=avg, zero_division=0)
        out.update({f"precision_{avg}": p, f"recall_{avg}": r, f"f1_{avg}": f})
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    out["per_class_precision"], out["per_class_recall"], out["per_class_f1"] = (
        p.tolist(), r.tolist(), f.tolist())

    # One-vs-rest ranking metrics, macro-averaged over classes present in y_true.
    present = [c for c in labels if 0 < (y_true == c).sum() < len(y_true)]
    out["roc_auc_macro"] = float(np.mean([roc_auc_score(y_true == c, probs[:, c]) for c in present]))
    out["pr_auc_macro"] = float(np.mean(
        [average_precision_score(y_true == c, probs[:, c]) for c in present]))
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return out


def fedavg(states, sizes):
    total = sum(sizes)
    return {key: sum(s[key] * (n / total) for s, n in zip(states, sizes)) for key in states[0]}


def run_federated(data, clients, args, mu=0.0):
    x, y, x_test, y_test, class_weight = data
    rng = np.random.default_rng(args.seed)
    global_model = ECGNet().to(x.device)
    val_idx = np.concatenate([v for _, v in clients])
    m = max(1, int(round(args.participation * len(clients))))
    history = []

    for rnd in range(1, args.rounds + 1):
        chosen = rng.choice(len(clients), m, replace=False)
        global_params = [p.detach().clone() for p in global_model.parameters()]
        states, sizes = [], []
        for k in chosen:
            local = copy.deepcopy(global_model)  # only weights leave a client, never signals
            train_idx = clients[k][0]
            train_epochs(local, x, y, train_idx, args, args.local_epochs,
                         global_params=global_params, mu=mu, class_weight=class_weight)
            states.append(local.state_dict())
            sizes.append(len(train_idx))
        global_model.load_state_dict(fedavg(states, sizes))

        test = compute_metrics(y_test, predict(global_model, x_test))
        # Stands in for each client reporting its own validation score.
        val_pred = predict(global_model, x[torch.as_tensor(val_idx, device=x.device)])
        val = compute_metrics(y[torch.as_tensor(val_idx, device=x.device)].cpu().numpy(), val_pred)
        history.append(row(rnd, test, val))
        log(rnd, args.rounds, test, val)

    return global_model, history, test


def run_centralized(data, clients, args):
    """Upper bound: pooled local-train data, same total epoch budget."""
    x, y, x_test, y_test, class_weight = data
    model = ECGNet().to(x.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    train_idx = np.concatenate([t for t, _ in clients])
    val_idx = torch.as_tensor(np.concatenate([v for _, v in clients]), device=x.device)
    history = []
    for rnd in range(1, args.rounds + 1):
        train_epochs(model, x, y, train_idx, args, args.local_epochs, opt=opt,
                     class_weight=class_weight)
        test = compute_metrics(y_test, predict(model, x_test))
        val = compute_metrics(y[val_idx].cpu().numpy(), predict(model, x[val_idx]))
        history.append(row(rnd, test, val))
        log(rnd, args.rounds, test, val)
    return model, history, test


def run_local_only(data, clients, args):
    """No aggregation: each client trains alone. Reported values are client averages."""
    x, y, x_test, y_test, class_weight = data
    models = [ECGNet().to(x.device)]
    models += [copy.deepcopy(models[0]) for _ in clients[1:]]
    opts = [torch.optim.Adam(m.parameters(), lr=args.lr) for m in models]
    history = []
    for rnd in range(1, args.rounds + 1):
        tests, vals = [], []
        for model, opt, (train_idx, val_idx) in zip(models, opts, clients):
            train_epochs(model, x, y, train_idx, args, args.local_epochs, opt=opt,
                         class_weight=class_weight)
            tests.append(compute_metrics(y_test, predict(model, x_test)))
            v = torch.as_tensor(val_idx, device=x.device)
            vals.append(compute_metrics(y[v].cpu().numpy(), predict(model, x[v])))
        test, val = average(tests), average(vals)
        history.append(row(rnd, test, val))
        log(rnd, args.rounds, test, val)
    return None, history, test


def average(results):
    out = {k: np.mean([r[k] for r in results], axis=0).tolist()
           for k in results[0] if k != "confusion_matrix"}
    out["confusion_matrix"] = np.sum([r["confusion_matrix"] for r in results], axis=0).tolist()
    return out


def row(rnd, test, val):
    keys = ["accuracy", "f1_macro", "f1_weighted", "precision_macro", "recall_macro",
            "roc_auc_macro", "pr_auc_macro"]
    return {"round": rnd, **{f"test_{k}": test[k] for k in keys},
            "val_accuracy": val["accuracy"], "val_f1_macro": val["f1_macro"]}


def log(rnd, total, test, val):
    print(f"  round {rnd:>2}/{total}  test acc {test['accuracy']:.4f}  "
          f"test macro-F1 {test['f1_macro']:.4f}  val macro-F1 {val['f1_macro']:.4f}", flush=True)
