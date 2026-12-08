"""Plot loss, BLEU and gradients from a per-epoch CSV."""

import csv
import json
from pathlib import Path


def plot_history(csv_path, output_dir=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    csv_path = Path(csv_path)
    directory = Path(output_dir) if output_dir else csv_path.parent / "plots"
    directory.mkdir(parents=True, exist_ok=True)
    with csv_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No epoch records in {csv_path}")
    if not {"epoch", "train_loss", "val_loss", "val_bleu4"} <= set(rows[0]):
        raise ValueError("Plotting requires an epoch CSV produced with --record-diagnostics or an existing RNN history.")
    epochs = [int(r["epoch"]) for r in rows]
    specs = [
        ("loss", "Cross entropy per effective target token", [("train_loss", "Train"), ("val_loss", "Validation")]),
        ("bleu4", "Validation corpus BLEU-4 (0-100)", [("val_bleu4", "Greedy BLEU-4")]),
        ("gradient_norm", "Gradient norm before clipping", [("grad_norm_before_clip_mean", "Mean"),
                                                           ("grad_norm_before_clip_max", "Maximum")]),
    ]
    if "grad_stats" in rows[0]:
        gradients = [json.loads(r["grad_stats"]) for r in rows]
        layer_curves = [("grad_norm_before_clip_mean", "Mean"), ("grad_norm_before_clip_max", "Maximum")]
        for row, stats in zip(rows, gradients):
            row.update(grad_norm_before_clip_mean=stats["global_mean"], grad_norm_before_clip_max=stats["global_max"])
        for side in ("encoder", "decoder"):
            for index in range(len(gradients[0][side + "_layers"])):
                key = f"{side}_{index}"
                layer_curves.append((key, f"{side.title()} {index + 1}"))
                for row, stats in zip(rows, gradients):
                    row[key] = stats[side + "_layers"][index]
        specs[-1] = ("gradient_norm", "Gradient norm before clipping", layer_curves)
    for stem, ylabel, series in specs:
        fig, ax = plt.subplots(figsize=(7.2, 4.5))
        for key, label in series:
            ax.plot(epochs, [float(r[key]) for r in rows], label=label, linewidth=1.7)
        ax.set(xlabel="Epoch", ylabel=ylabel)
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(directory / f"{stem}.png", dpi=180)
        fig.savefig(directory / f"{stem}.pdf")
        plt.close(fig)
    return directory
