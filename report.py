
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import CLASSES

SUMMARY_KEYS = ["accuracy", "precision_macro", "precision_weighted", "recall_macro",
                "recall_weighted", "f1_macro", "f1_weighted", "roc_auc_macro", "pr_auc_macro"]


def plot_clients(y, partitions, out):
    """Stacked bars showing how many beats of each class every client holds."""
    fig, axes = plt.subplots(1, len(partitions), figsize=(6 * len(partitions), 4), squeeze=False)
    for ax, (name, parts) in zip(axes[0], partitions.items()):
        counts = np.array([np.bincount(y[ix], minlength=len(CLASSES)) for ix in parts])
        bottom = np.zeros(len(parts))
        for c, label in enumerate(CLASSES):
            ax.bar(range(1, len(parts) + 1), counts[:, c], bottom=bottom, label=label)
            bottom += counts[:, c]
        ax.set(title=f"{name} split", xlabel="client", ylabel="beats")
        ax.legend()
        pd.DataFrame(counts, columns=CLASSES).to_csv(out / f"client_counts_{name}.csv", index_label="client")
    fig.tight_layout()
    fig.savefig(out / "client_distribution.png", dpi=150)
    plt.close(fig)


def plot_confusion(cm, title, path):
    cm = np.array(cm)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set(title=title, xlabel="predicted", ylabel="true")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build_report(out):
    out = Path(out)
    runs = {p.parent.name: json.loads(p.read_text()) for p in sorted(out.glob("*/metrics.json"))}
    if not runs:
        return

    summary = pd.DataFrame({n: {k: m[k] for k in SUMMARY_KEYS} for n, m in runs.items()}).T
    summary.to_csv(out / "summary.csv", index_label="experiment")
    text = "## Final test metrics\n\n" + summary.to_markdown(floatfmt=".4f") + "\n"

    for key, title in [("per_class_recall", "Per-class recall"), ("per_class_f1", "Per-class F1")]:
        table = pd.DataFrame({n: m[key] for n, m in runs.items()}, index=CLASSES).T
        table.to_csv(out / f"{key}.csv", index_label="experiment")
        text += f"\n## {title}\n\n" + table.to_markdown(floatfmt=".4f") + "\n"

    if {"fedavg_iid", "fedavg_noniid"} <= runs.keys():
        gap = summary.loc["fedavg_iid"] - summary.loc["fedavg_noniid"]
        text += "\n## IID minus Non-IID gap (FedAvg)\n\n" + gap.to_frame("gap").to_markdown(floatfmt=".4f") + "\n"
    (out / "summary.md").write_text(text)

    for metric in ("test_accuracy", "test_f1_macro"):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for name in runs:
            h = pd.read_csv(out / name / "history.csv")
            ax.plot(h["round"], h[metric], label=name)
        ax.set(xlabel="communication round (epochs x E for non-federated)", ylabel=metric)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"curve_{metric}.png", dpi=150)
        plt.close(fig)

    for name, m in runs.items():
        title = f"{name} (sum over clients)" if name.startswith("local") else name
        plot_confusion(m["confusion_matrix"], title, out / name / "confusion_matrix.png")
