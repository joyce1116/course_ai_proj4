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


def length_group_scores(predictions, variants):
    """Recompute corpus BLEU within common source-length bins (no BOS/EOS)."""
    from .metrics import bleu

    groups = {variant: {int(row["sample_id"]): row for row in predictions
                        if row["variant"] == variant and row["split"] == "test"} for variant in variants}
    baseline = groups[variants[0]]
    if not baseline:
        raise ValueError("Final test predictions are required for length-group plots.")
    for variant, rows in groups.items():
        if rows.keys() != baseline.keys():
            raise ValueError("Length groups require identical test sample IDs for all variants.")
        for sample_id, row in rows.items():
            other = baseline[sample_id]
            if any(row[key] != other[key] for key in ("source", "reference", "source_length", "reference_tokens")):
                raise ValueError(f"Mismatched test sample {sample_id} in {variant}.")
    buckets = [[], [], [], []]
    for sample_id, row in baseline.items():
        length = row["source_length"]
        buckets[0 if length <= 10 else 1 if length <= 20 else 2 if length <= 30 else 3].append(sample_id)
    values = {variant: [bleu([rows[index] for index in ids], 4) if ids else float("nan") for ids in buckets]
              for variant, rows in groups.items()}
    return [len(ids) for ids in buckets], values


def plot_ablation(run_dir, variants=("standard", "local", "relative", "local_relative")):
    """Read only this run's saved data; never generate translations or scores."""
    import textwrap

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from .transformer.visualization import plot_ablation_modules

    root = Path(run_dir)
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    def read_rows(path):
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def number(value):
        return float(value) if value not in (None, "") else float("nan")

    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(figures / name, dpi=170)
        plt.close(fig)

    summary = {row["variant"]: row for row in read_rows(root / "ablation_summary.csv")}
    predictions = [json.loads(line) for line in (root / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    diagnostics = json.loads((figures / "attention_data.json").read_text(encoding="utf-8"))
    colors = {variant: f"C{index}" for index, variant in enumerate(("standard", "local", "relative", "local_relative"))}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for variant in variants:
        rows = [row for row in read_rows(root / variant / "history.csv") if int(row["epoch"]) > 0]
        best_epoch = int(summary[variant]["best_epoch"])
        best = next(row for row in rows if int(row["epoch"]) == best_epoch)
        for ax, key, label in zip(axes, ("train_loss", "val_loss", "val_bleu4"),
                                  ("Train loss / effective token", "Validation loss / effective token", "Validation corpus BLEU-4 (0-100)")):
            ax.plot([int(row["epoch"]) for row in rows], [float(row[key]) for row in rows], color=colors[variant], label=variant)
            ax.scatter([best_epoch], [float(best[key])], color=colors[variant], marker="*", s=95, zorder=3)
            ax.set(xlabel="Epoch (* = selected best epoch)", ylabel=label)
            ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    finish(fig, "training_curves.png")

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    baseline = number(summary.get("standard", {}).get("test_bleu4"))
    values = [[number(summary[v].get(key)) for v in variants]
              for key in ("test_bleu4", "test_rouge_l", "test_bertscore_f1")]
    panels = [(values[0], "Test corpus BLEU-4 (0-100)"),
              ([value - baseline for value in values[0]], "BLEU-4 difference from this run's standard"),
              (values[1], "Test ROUGE-L (0-1)"), (values[2], "Test BERTScore F1 (0-1)")]
    for ax, (scores, title) in zip(axes, panels):
        ax.bar(range(len(variants)), scores, color=[colors[v] for v in variants])
        ax.set_xticks(range(len(variants)), variants, rotation=25, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        for index, value in enumerate(scores):
            if np.isfinite(value):
                ax.annotate(f"{value:.4f}" if "(0-1)" in title else f"{value:.2f}", (index, value),
                            textcoords="offset points", xytext=(0, 4 if value >= 0 else -12), ha="center", fontsize=8)
            else:
                ax.text(index, 0.05, "missing", ha="center", transform=ax.get_xaxis_transform(), fontsize=8)
    axes[1].axhline(0, color="black", linewidth=0.7)
    finish(fig, "test_metrics.png")

    counts, scores = length_group_scores(predictions, variants)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(4)
    width = 0.8 / len(variants)
    for index, variant in enumerate(variants):
        positions = x + (index - (len(variants) - 1) / 2) * width
        ax.bar(positions, scores[variant], width, label=variant, color=colors[variant])
    ax.set_xticks(x, [f"{label}\nn={count}" for label, count in zip(("<=10", "11-20", "21-30", ">=31"), counts)])
    ax.set(xlabel="Source token count (BOS/EOS excluded), same samples for every model", ylabel="Group corpus BLEU-4 (0-100)")
    for index, count in enumerate(counts):
        if not count:
            ax.text(index, 0.05, "empty / missing", ha="center", transform=ax.get_xaxis_transform(), fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    finish(fig, "source_length_bleu4.png")

    plot_ablation_modules(diagnostics, figures, variants)
    by_key = {(row["variant"], row["split"], row["sample_id"]): row for row in predictions}
    blocks = []
    for sample in diagnostics["samples"]:
        parts = [("Source", sample["source"]), ("Reference", sample["reference"])]
        parts += [(variant, by_key[(variant, "validation", sample["sample_id"])]["prediction"]) for variant in variants]
        blocks.append((sample["sample_id"], [line for label, value in parts
                                              for line in textwrap.wrap(f"{label}: {value or '[empty]'}", width=115,
                                                                        subsequent_indent="    ")] ))
    heights = [max(4.0, 0.25 * (len(lines) + 3)) for _, lines in blocks]
    fig, axes = plt.subplots(len(blocks), 1, figsize=(14, sum(heights)), squeeze=False,
                             gridspec_kw={"height_ratios": heights})
    for ax, (sample_id, lines) in zip(axes[:, 0], blocks):
        ax.set_axis_off()
        ax.set_title(f"Fixed validation sample {sample_id}", loc="left")
        ax.text(0, 0.98, "\n".join(lines), va="top", family="monospace", fontsize=10, transform=ax.transAxes)
    finish(fig, "generation_examples.png")
    return figures
