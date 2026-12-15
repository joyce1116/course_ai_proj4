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


def plot_ablation_overview(run_dir, variants=("standard", "local", "relative", "local_relative")):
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


def _paired_test_predictions(predictions):
    from .data import SPLIT_SIZES

    variants = ("standard", "local", "relative", "local_relative")
    groups = {variant: {} for variant in variants}
    for row in predictions:
        if row["split"] != "test" or row["variant"] not in groups:
            continue
        sample_id = int(row["sample_id"])
        group = groups[row["variant"]]
        if sample_id in group:
            raise ValueError(f"Duplicate test prediction: {row['variant']}/{sample_id}")
        group[sample_id] = row
    ids = sorted(groups["standard"])
    if ids != list(range(SPLIT_SIZES["test"])):
        raise ValueError("The paired figure requires all original test sample IDs.")
    for variant, group in groups.items():
        if sorted(group) != ids:
            raise ValueError(f"Unpaired test sample IDs in {variant}.")
        for sample_id in ids:
            if any(group[sample_id][key] != groups["standard"][sample_id][key]
                   for key in ("source", "reference", "reference_tokens", "source_length")):
                raise ValueError(f"Mismatched paired test sample: {variant}/{sample_id}")
    return variants, [[groups[variant][sample_id] for sample_id in ids] for variant in variants]


def _bleu_statistics(rows):
    """Additive NLTK corpus-BLEU statistics, using the existing saved tokens.

    One reference per sentence. In particular, an empty/short hypothesis still
    contributes max(1, ngram_count) to each precision denominator, as in NLTK.
    This avoids recounting ngrams in every bootstrap replicate.
    """
    from collections import Counter

    import numpy as np

    result = np.zeros((len(rows), 10), dtype=np.int64)
    for index, row in enumerate(rows):
        reference, prediction = row["reference_tokens"], row["prediction_tokens"]
        for order in range(1, 5):
            ref = Counter(tuple(reference[j:j + order]) for j in range(len(reference) - order + 1))
            hyp = Counter(tuple(prediction[j:j + order]) for j in range(len(prediction) - order + 1))
            result[index, order - 1] = sum(min(count, ref[gram]) for gram, count in hyp.items())
            result[index, order + 3] = max(1, sum(hyp.values()))
        result[index, 8:] = len(prediction), len(reference)
    return result


def _bleu4_from_statistics(totals):
    """Corpus BLEU-4 (0-100), weights=1/4, no extra smoothing/reweighting.

    Match NLTK's default method0 for zero higher-order counts, including its
    float-minimum convention, and return zero for zero unigram matches.
    """
    import numpy as np

    counts = np.asarray(totals, dtype=np.float64)
    precision = counts[..., :4] / np.maximum(counts[..., 4:8], 1)
    precision = np.where(precision > 0, precision, np.finfo(np.float64).tiny)
    log_bp = np.minimum(0.0, 1.0 - counts[..., 9] / np.maximum(counts[..., 8], 1))
    scores = 100.0 * np.exp(np.log(precision).sum(axis=-1) / 4.0 + log_bp)
    return np.where((counts[..., 0] > 0) & (counts[..., 8] > 0), scores, 0.0)


def paired_bootstrap_bleu4(predictions, *, repetitions=2000, seed=42):
    """Sentence-paired percentile intervals; re-score each resampled CORPUS.

    All models share each replicate's sampled sentence indices, within the
    overall corpus or the indicated source-length stratum. Empty predictions
    remain in the sample. Empty strata have missing statistics, not zeros.
    """
    import numpy as np

    if repetitions <= 0:
        raise ValueError("Bootstrap repetitions must be positive.")
    variants, paired = _paired_test_predictions(predictions)
    lengths = np.array([row["source_length"] for row in paired[0]])
    strata = [("overall", np.ones(len(lengths), dtype=bool)), ("<=10", lengths <= 10),
              ("11-15", (lengths >= 11) & (lengths <= 15)),
              ("16-20", (lengths >= 16) & (lengths <= 20)), (">=21", lengths >= 21)]
    statistics = np.stack([_bleu_statistics(rows) for rows in paired])
    result = []
    for group_index, (name, mask) in enumerate(strata):
        selected = statistics[:, mask, :]
        n = selected.shape[1]
        group = {"group": name, "n": n, "variants": {}}
        if n:
            observed = _bleu4_from_statistics(selected.sum(axis=1))
            draws = np.empty((repetitions, len(variants) - 1))
            rng = np.random.default_rng(np.random.SeedSequence([seed, group_index]))
            for start in range(0, repetitions, 64):
                stop = min(start + 64, repetitions)
                indices = rng.integers(0, n, size=(stop - start, n))
                scores = _bleu4_from_statistics(selected[:, indices, :].sum(axis=2))
                draws[start:stop] = (scores[1:] - scores[:1]).T
            intervals = np.percentile(draws, (2.5, 97.5), axis=0)
            for index, variant in enumerate(variants[1:]):
                group["variants"][variant] = {"delta": float(observed[index + 1] - observed[0]),
                                                "low": float(intervals[0, index]), "high": float(intervals[1, index])}
        result.append(group)
    return result


def _apply_ablation_font(figure):
    """Use the requested face for every title, label, tick and legend entry."""
    from matplotlib import font_manager
    from matplotlib.text import Text

    family = "Comic Sans MS"
    try:
        font_manager.findfont(font_manager.FontProperties(family=family), fallback_to_default=False)
    except ValueError as exc:
        raise RuntimeError("Comic Sans MS is unavailable to Matplotlib; make this font available before redrawing.") from exc
    figure.canvas.draw()
    for text in figure.findobj(Text):
        text.set_fontfamily(family)


def plot_bleu_intervals(predictions, output_path):
    """Labeled landscape interval plot with a muted, consistent palette."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator

    results = paired_bootstrap_bleu4(predictions, repetitions=2000, seed=42)
    fig, ax = plt.subplots(figsize=(11.2, 4.1))
    palette = ("#276F82", "#654D9C", "#AC416F")
    names = ("Local", "Relative", "Local + Relative")
    for row in (0, 2, 4):
        ax.axhspan(row - 0.48, row + 0.48, color="#F6F7F9", zorder=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E6E9EE", linewidth=0.65)
    ax.axvline(0, color="#7C8794", linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    handles = []
    for variant, name, marker, offset, color in zip(("local", "relative", "local_relative"), names,
                                                    ("o", "s", "^"), (-0.21, 0, 0.21), palette):
        handles.append(Line2D([], [], color=color, marker=marker, markersize=6.0, linewidth=1.5,
                              markeredgecolor="white", markeredgewidth=0.6, label=name))
        for index, group in enumerate(results):
            if variant not in group["variants"]:
                continue
            values, y = group["variants"][variant], index + offset
            ax.hlines(y, values["low"], values["high"], color=color, linewidth=1.7)
            ax.vlines([values["low"], values["high"]], y - 0.035, y + 0.035, color=color, linewidth=1.0)
            ax.plot(values["delta"], y, marker=marker, markersize=6.2, linestyle="none", color=color,
                    markeredgecolor="white", markeredgewidth=0.65, zorder=3)
    ax.set_ylim(len(results) - 0.45, -0.55)
    labels = ("Overall", "≤10 tokens", "11–15 tokens", "16–20 tokens", "≥21 tokens")
    ax.set_yticks(range(len(results)), [f"{label}   n={group['n']:,}" for label, group in zip(labels, results)],
                  fontsize=9.5, color="black")
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.set_xlabel("Δ BLEU-4 relative to Standard", fontsize=10.5, color="black", labelpad=8)
    ax.set_ylabel("Source sentence length", fontsize=9.5, color="black", labelpad=12)
    ax.tick_params(axis="y", length=0, pad=12)
    ax.tick_params(axis="both", labelcolor="black")
    ax.tick_params(axis="x", colors="black", labelsize=9.5, length=3)
    ax.minorticks_off()
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#D8DDE4")
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.01, 1.01), ncol=3, frameon=False,
              fontsize=9.5, handlelength=2.1, columnspacing=2.0, labelcolor="black")
    fig.text(0.22, 0.95, "Test BLEU-4 improvement over Standard", fontsize=13, weight="bold", color="black")
    fig.subplots_adjust(left=0.22, right=0.97, bottom=0.16, top=0.82)
    _apply_ablation_font(fig)
    fig.savefig(output_path, dpi=240, facecolor="white")
    plt.close(fig)
    return results


def plot_ablation(run_dir, variants=("standard", "local", "relative", "local_relative"), *, gpus="0", figure="both"):
    """Only the two requested PNGs; existing unrelated plots/data stay intact."""
    root = Path(run_dir)
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    if figure not in ("both", "bleu", "attention"):
        raise ValueError("figure must be both, bleu or attention.")
    predictions = [json.loads(line) for line in (root / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    obsolete = []
    if figure in ("both", "bleu"):
        if set(variants) != {"standard", "local", "relative", "local_relative"}:
            raise ValueError("The paired BLEU figure requires all four variants.")
        plot_bleu_intervals(predictions, figures / "paired_bleu4_intervals.png")
        obsolete += ["test_metrics.png", "source_length_bleu4.png"]
    if figure in ("both", "attention"):
        from .transformer.visualization import extract_decoder_cross_sample, plot_decoder_cross_comparison

        traces = extract_decoder_cross_sample(root, predictions, gpus=gpus, sample_id=619)
        plot_decoder_cross_comparison(traces, figures / "decoder_cross_0619.png")
        obsolete += ["encoder_sample_0619.png"]
    # Delete only the superseded plots, after all requested replacements succeed.
    for name in obsolete:
        (figures / name).unlink(missing_ok=True)
    return figures
