"""On-demand plots for an exported encoder trace; never imported by search."""

from pathlib import Path


def distance_attention(attention, distances):
    """Mean over valid query/key PAIRS per signed distance, for every head.

    Inputs are already PAD-filtered exports. Call with clipped_distances to
    obtain the actual learned relative buckets, or signed_distances for raw
    offsets. Return counts so buckets of unequal size are never weighted alike.
    """
    import numpy as np

    values, delta = np.asarray(attention), np.asarray(distances)
    if values.ndim != 3 or tuple(values.shape[1:]) != tuple(delta.shape):
        raise ValueError("Expected [heads,S,S] attention and [S,S] signed distances.")
    offsets = np.unique(delta)
    counts = np.array([(delta == offset).sum() for offset in offsets])
    means = np.stack([values[:, delta == offset].sum(axis=-1) / count
                      for offset, count in zip(offsets, counts)], axis=-1)
    return {"distance": offsets.tolist(), "pair_count": counts.tolist(), "mean_attention": means.tolist()}


def plot_encoder_trace(trace, output_dir):
    """Accept either the live tensor trace or its JSON-loaded representation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    tokens = trace["source_tokens"]

    def heatmap(ax, values, title, *, logits=False, labels=None):
        array = np.asarray(values)
        if logits:
            limit = max(float(np.abs(array).max()), 1e-9)
            img = ax.imshow(array, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
        else:
            img = ax.imshow(array, aspect="auto", cmap="viridis", vmin=0, vmax=1)
        ax.set_title(title)
        ax.set_yticks(range(len(tokens)), tokens, fontsize=7)
        xlabels = tokens if labels is None else labels
        ax.set_xticks(range(len(xlabels)), xlabels, rotation=90, fontsize=7)
        ax.figure.colorbar(img, ax=ax, label="logit (unscaled)" if logits else "probability")

    details = trace.get("encoder_details", [])
    for layer_index, layer in enumerate(details, 1):
        attention = np.asarray(layer["attention"])
        if "local" in layer:
            weights = layer["local"]["kernel_weights"]
            kernels = sorted(weights, key=int)
            groups = np.asarray(weights[kernels[0]]).shape[0]
            for group in range(groups):
                head = group % len(attention)
                fig, axes = plt.subplots(1, 1 + len(kernels), figsize=(14, 5), squeeze=False)
                heatmap(axes[0, 0], attention[head], f"Global attention: layer {layer_index}, head {head + 1}")
                for ax, kernel in zip(axes[0, 1:], kernels):
                    radius = int(kernel) // 2
                    heatmap(ax, weights[kernel][group], f"Local k={kernel}, group {group + 1}",
                            labels=list(range(-radius, radius + 1)))
                    ax.set_xlabel("Neighbor offset (key minus query)")
                fig.tight_layout()
                fig.savefig(root / f"local_layer_{layer_index}_group_{group + 1}.png", dpi=180)
                plt.close(fig)
        if "S_cc" in layer:
            statistics = distance_attention(attention, layer["clipped_distances"])
            for head in range(len(attention)):
                fig, axes = plt.subplots(1, 4, figsize=(18, 5))
                for ax, key in zip(axes, ("S_cc", "S_cp", "S_pc", "attention")):
                    heatmap(ax, np.asarray(layer[key])[head], key, logits=key != "attention")
                fig.suptitle(f"Relative attention: layer {layer_index}, head {head + 1}")
                fig.tight_layout()
                fig.savefig(root / f"relative_layer_{layer_index}_head_{head + 1}.png", dpi=180)
                plt.close(fig)
                fig, ax = plt.subplots(figsize=(7, 4))
                ax.plot(statistics["distance"], statistics["mean_attention"][head], marker=".")
                ax.set(xlabel="Clipped signed distance (key minus query)", ylabel="Mean attention per valid pair",
                       title=f"Layer {layer_index}, head {head + 1}")
                ax.grid(alpha=0.25)
                fig.tight_layout()
                fig.savefig(root / f"distance_layer_{layer_index}_head_{head + 1}.png", dpi=180)
                plt.close(fig)
    steps = trace.get("steps", [])
    if steps and "interventions" in steps[0]:
        fig, ax = plt.subplots(figsize=(max(8, len(steps) * 0.4), 4.5))
        for name in steps[0]["interventions"]:
            ax.plot(range(1, len(steps) + 1), [row["interventions"][name]["delta_log_probability"] for row in steps], label=name)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(range(1, len(steps) + 1), [row["token"] for row in steps], rotation=90)
        ax.set(xlabel="Full-model generated candidate (fixed full-model prefix)", ylabel="Intervened log p - full log p")
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(root / "intervention_log_probability.png", dpi=180)
        plt.close(fig)
    return root


def export_ablation_diagnostics(run_dir, config, variants, predictions, *, figures_dir=None):
    """Two shared length-quantile validation samples; final layer/head mean only."""
    import gc
    import json
    from types import SimpleNamespace

    import torch

    from ..data import write_json
    from ..evaluation import load_selected_model
    from ..plotting import figure_input
    from . import generation_attention

    root = Path(run_dir)
    reference = [row for row in predictions if row["variant"] == variants[0] and row["split"] == "validation"]
    ordered = sorted(reference, key=lambda row: (row["source_length"], row["sample_id"]))
    sample_ids = [ordered[round((len(ordered) - 1) * quantile)]["sample_id"] for quantile in (0.5, 0.9)]
    by_key = {(row["variant"], row["split"], row["sample_id"]): row for row in predictions}
    path = root / "figures" / "attention_data.json"
    cached_path = figure_input(root, "attention_data.json", figures_dir)
    import csv

    with (root / "ablation_summary.csv").open(encoding="utf-8", newline="") as stream:
        selections = {row["variant"]: {"epoch": int(row["best_epoch"]), "val_loss": float(row["val_loss"]),
                                       "val_bleu4": float(row["val_bleu4"])}
                      for row in csv.DictReader(stream) if row["best_epoch"] and row["val_bleu4"]}
    if cached_path.exists():
        saved = json.loads(cached_path.read_text(encoding="utf-8"))
        if (saved.get("sample_ids") == sample_ids
                and all(saved.get("best_checkpoints", {}).get(v) == selections.get(v) for v in variants)
                and saved.get("max_new_tokens") == config["max_new_tokens"]
                and all(v in sample["variants"] for sample in saved["samples"] for v in variants)):
            if cached_path != path:
                write_json(path, saved)
            return saved
    result = {"sample_ids": sample_ids, "best_checkpoints": {v: selections[v] for v in variants},
              "max_new_tokens": config["max_new_tokens"], "source_includes_bos_eos": True,
              "target_steps_include_initial_bos": False, "target_steps_include_first_eos": True, "samples": []}
    for sample_id in sample_ids:
        row = by_key[(variants[0], "validation", sample_id)]
        result["samples"].append({"sample_id": sample_id, "source": row["source"], "reference": row["reference"], "variants": {}})
    for variant in variants:
        args = SimpleNamespace(checkpoint=root / variant / "best.pt", gpus=config["gpus"])
        checkpoint, model, device, tokenizers, source, target = load_selected_model(args)
        for sample in result["samples"]:
            record = by_key[(variant, "validation", sample["sample_id"])]
            if (record["source"], record["reference"]) != (sample["source"], sample["reference"]):
                raise ValueError("Diagnostic sample IDs must refer to identical source/reference pairs.")
            source_ids = source.encode(tokenizers.tokenize(sample["source"], "de"))
            tensor = torch.tensor([source_ids], dtype=torch.long, device=device)
            lengths = torch.tensor([len(source_ids)], dtype=torch.long)
            with torch.inference_mode():
                actual, _ = model.encode(tensor, lengths)
                diagnostic, _, _ = model.attention_encode(tensor, lengths)
                torch.testing.assert_close(actual, diagnostic, atol=2e-6, rtol=1e-5)
            trace = generation_attention(model, source_ids, source, target, checkpoint["config"]["max_new_tokens"],
                                          include_interventions="local" in variant)
            compact = {"source_tokens": trace["source_tokens"], "attention": trace["encoder_self"][-1].mean(0).tolist(),
                       "steps": [{key: row[key] for key in ("token", "probability", "log_probability", "interventions") if key in row}
                                 for row in trace["steps"]]}
            if trace.get("encoder_details"):
                last = trace["encoder_details"][-1]
                if "local" in last:
                    compact["local_weights"] = {key: value.mean(0).tolist() for key, value in last["local"]["kernel_weights"].items()}
                if "S_cc" in last:
                    compact.update({key: last[key].mean(0).tolist() for key in ("S_cc", "S_cp", "S_pc")})
                    compact["clipped_distances"] = last["clipped_distances"].tolist()
                    compact["signed_distances"] = last["signed_distances"].tolist()
                    compact["distance_attention"] = distance_attention([compact["attention"]], compact["clipped_distances"])
            sample["variants"][variant] = compact
            del trace, compact, actual, diagnostic, tensor
        del checkpoint, model, tokenizers, source, target, device
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, result)
    return result


def plot_ablation_modules(diagnostics, figures, variants):
    """Compact final-layer plots: one matrix panel per sample, two joint figures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    figures = Path(figures)
    figures.mkdir(parents=True, exist_ok=True)
    samples = diagnostics["samples"]
    for sample in samples:
        fig, axes = plt.subplots(len(variants), 6, figsize=(23, 4.3 * len(variants)), squeeze=False)
        for row_index, variant in enumerate(variants):
            data = sample["variants"][variant]
            tokens = data["source_tokens"]
            panels = [("Attention probability", data["attention"], False, tokens)]
            if "S_cc" in data:
                panels = [(key + " (logits)", data[key], True, tokens) for key in ("S_cc", "S_cp", "S_pc")] + panels
            for kernel, weights in sorted(data.get("local_weights", {}).items(), key=lambda item: int(item[0])):
                radius = int(kernel) // 2
                panels.append((f"k={kernel} offset probability", weights, False, list(range(-radius, radius + 1))))
            for column, ax in enumerate(axes[row_index]):
                if column >= len(panels):
                    ax.set_axis_off()
                    continue
                title, values, logits, labels = panels[column]
                matrix = np.asarray(values)
                options = {"cmap": "viridis", "vmin": 0, "vmax": 1}
                if logits:
                    bound = max(float(np.abs(matrix).max()), 1e-9)
                    options = {"cmap": "RdBu_r", "vmin": -bound, "vmax": bound}
                image = ax.imshow(matrix, aspect="auto", **options)
                ax.set_title(f"{variant}\n{title}", fontsize=9)
                ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=5)
                ax.set_yticks(range(len(tokens)), tokens, fontsize=5)
                fig.colorbar(image, ax=ax, fraction=0.04)
        fig.suptitle(f"Validation sample {sample['sample_id']} | last encoder layer, head/group mean")
        fig.tight_layout()
        fig.savefig(figures / f"encoder_sample_{sample['sample_id']:04d}.png", dpi=150)
        plt.close(fig)
    fig, axes = plt.subplots(1, len(samples), figsize=(8 * len(samples), 4), squeeze=False)
    for ax, sample in zip(axes[0], samples):
        for variant in variants:
            stats = sample["variants"][variant].get("distance_attention")
            if stats:
                ax.plot(stats["distance"], stats["mean_attention"][0], marker=".", label=variant)
        ax.set(title=f"Validation {sample['sample_id']}", xlabel="Clipped signed distance (key - query)",
               ylabel="Mean attention per valid source pair")
        ax.grid(alpha=0.25)
        if ax.lines:
            ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "relative_distance.png", dpi=160)
    plt.close(fig)
    locals_ = [variant for variant in variants if "local" in variant]
    if locals_:
        fig, axes = plt.subplots(len(samples), len(locals_), figsize=(8 * len(locals_), 4.5 * len(samples)), squeeze=False)
        for row_index, sample in enumerate(samples):
            for column, variant in enumerate(locals_):
                ax = axes[row_index, column]
                rows = sample["variants"][variant]["steps"]
                ax.plot(range(1, len(rows) + 1), [0.0] * len(rows), label="full", color="black")
                for name in rows[0].get("interventions", {}) if rows else []:
                    ax.plot(range(1, len(rows) + 1), [r["interventions"][name]["delta_log_probability"] for r in rows], label=name)
                ax.set_xticks(range(1, len(rows) + 1), [r["token"] for r in rows], rotation=90, fontsize=7)
                ax.set(title=f"{variant} | validation {sample['sample_id']}", xlabel="Same candidate and full-model prefix",
                       ylabel="Intervened log p - full log p")
                ax.grid(alpha=0.25)
                ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(figures / "local_interventions.png", dpi=160)
        plt.close(fig)


def extract_decoder_cross_sample(run_dir, predictions, *, gpus="0", sample_id=619, figures_dir=None):
    """In-memory export from each best model's own greedy prefixes.

    A matching existing diagnostic export supplies the EXACT encoded source
    tokens, including UNK and boundaries. Otherwise restore the checkpoint's
    saved spaCy tokenizer. No new JSON, predictions or metrics are written.
    """
    import gc
    import json

    import torch

    from ..data import Vocabulary, restore_preprocessing
    from ..models import build_model
    from ..plotting import figure_input
    from ..runtime import load_checkpoint, seed_everything, select_device
    from . import generation_attention

    root = Path(run_dir)
    meta = json.loads((root / "experiment_config.json").read_text(encoding="utf-8"))
    cached_path = figure_input(root, "attention_data.json", figures_dir)
    cached = json.loads(cached_path.read_text(encoding="utf-8")) if cached_path.exists() else {}
    sample = next((row for row in cached.get("samples", []) if row["sample_id"] == sample_id), None)
    records = {}
    for variant in ("standard", "local"):
        rows = [row for row in predictions if row["variant"] == variant and row["split"] == "validation"
                and int(row["sample_id"]) == sample_id]
        if len(rows) != 1:
            raise ValueError(f"Expected one validation prediction for {variant}/{sample_id}.")
        records[variant] = rows[0]
    if any(records["standard"][key] != records["local"][key] for key in ("source", "reference", "source_length")):
        raise ValueError("Cross-attention panels must use the same validation source.")
    device = select_device(gpus)
    results = {}
    for variant in ("standard", "local"):
        checkpoint = load_checkpoint(root / variant / "best.pt")
        config = checkpoint["config"]
        stamp = {key: checkpoint[key] for key in ("epoch", "val_loss", "val_bleu4")}
        if (config["model"] != "transformer" or config.get("encoder_variant", "standard") != variant
                or checkpoint.get("kind", "best") != "best"
                or checkpoint["epoch"] != checkpoint.get("best", checkpoint).get("epoch")):
            raise ValueError(f"{variant}/best.pt is not the selected Transformer structure.")
        if meta.get("prediction_checkpoints", {}).get(variant, {}).get("validation") != stamp:
            raise ValueError(f"{variant} checkpoint does not match the saved validation predictions.")
        saved = checkpoint.get("artifacts", checkpoint)
        source, target = Vocabulary(saved["source_vocab"]), Vocabulary(saved["target_vocab"])
        prior = sample.get("variants", {}).get(variant) if sample else None
        reuse = (prior is not None and cached.get("best_checkpoints", {}).get(variant) == stamp
                 and sample["source"] == records[variant]["source"]
                 and sample["reference"] == records[variant]["reference"])
        if reuse:
            source_tokens = prior["source_tokens"]
            if (not source_tokens or source_tokens[0] != source.itos[source.bos]
                    or source_tokens[-1] != source.itos[source.eos]
                    or len(source_tokens) != records[variant]["source_length"] + 2
                    or any(token not in source.stoi for token in source_tokens)):
                raise ValueError("Saved diagnostic source tokens are inconsistent with the checkpoint vocabulary.")
            source_ids = [source.stoi[token] for token in source_tokens]
        else:
            tokenizers, source, target = restore_preprocessing(checkpoint)
            source_ids = source.encode(tokenizers.tokenize(records[variant]["source"], "de"))
            del tokenizers
        seed_everything(config["seed"], config["deterministic"])
        model = build_model(config, source, target)
        model.load_state_dict(checkpoint["model_state"])
        model.to(device=device, dtype=torch.float32).eval()
        try:
            trace = generation_attention(model, source_ids, source, target, config["max_new_tokens"])
            if (reuse and cached.get("max_new_tokens") == config["max_new_tokens"]
                    and [row["token"] for row in trace["steps"]] != [row["token"] for row in prior["steps"]]):
                raise ValueError(f"Regenerated {variant}/{sample_id} tokens differ from the matching saved trace.")
            # Each map is [heads, current-query=1, non-PAD source]. Keep the
            # actual last-layer cross-attention, averaged over heads only.
            matrix = torch.stack([step["decoder_cross"][-1].mean(dim=0)[0] for step in trace["steps"]])
            # Source columns are lexical tokens (BOS/EOS removed, no renormalization).
            # Target rows retain all actual emitted tokens, including the first EOS.
            columns = [i for i, token in enumerate(trace["source_tokens"])
                       if token not in (source.itos[source.bos], source.itos[source.eos], source.itos[source.pad])]
            results[variant] = {"sample_id": sample_id, "source_tokens": [trace["source_tokens"][i] for i in columns],
                                "target_tokens": [step["token"] for step in trace["steps"]],
                                "attention": matrix[:, columns].tolist()}
            del trace, matrix
        finally:
            del checkpoint, model, source, target
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if results["standard"]["source_tokens"] != results["local"]["source_tokens"]:
        raise ValueError("Cross-attention panels have different source-token columns.")
    return results


def _phrase_rows(tokens, phrase, occurrence):
    starts = [i for i in range(len(tokens) - len(phrase) + 1) if tokens[i:i + len(phrase)] == list(phrase)]
    if len(starts) < occurrence:
        raise ValueError(f"Generated tokens do not contain occurrence {occurrence} of {' '.join(phrase)!r}.")
    return starts[occurrence - 1], len(phrase)


def plot_decoder_cross_comparison(traces, output_path):
    """Compact labeled token grids and one shared blue probability scale.

    Boundary-token rows are omitted for display only. Shorter outputs leave
    genuinely empty space below them, rather than stretching their token rows.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Rectangle
    import numpy as np

    from ..plotting import _apply_ablation_font

    variants = ("standard", "local")
    tokens, arrays = {}, {}
    for variant in variants:
        values = np.asarray(traces[variant]["attention"], dtype=float)
        expected = len(traces[variant]["target_tokens"]), len(traces[variant]["source_tokens"])
        if values.shape != expected or not np.isfinite(values).all():
            raise ValueError("Cross-attention rows/columns must match the generated/source tokens.")
        indices = [i for i, token in enumerate(traces[variant]["target_tokens"]) if token not in ("<bos>", "<eos>", "<pad>")]
        tokens[variant] = [traces[variant]["target_tokens"][i] for i in indices]
        arrays[variant] = values[indices]
        if not len(indices):
            raise ValueError("The selected heatmap has no lexical generated tokens.")
    if traces["standard"]["source_tokens"] != traces["local"]["source_tokens"]:
        raise ValueError("The panels must have identical source-token columns.")
    source_tokens = traces["standard"]["source_tokens"]
    boxes = {"standard": _phrase_rows(tokens["standard"], ("a", "boat", "drives"), 2),
             "local": _phrase_rows(tokens["local"], ("a", "boat", "passes", "by"), 1)}
    scale = Normalize(vmin=0.0, vmax=max(float(values.max()) for values in arrays.values()) or 1.0)
    cmap = LinearSegmentedColormap.from_list("cross_attention_blue", ["#E8F0F7", "#A9C6DE", "#6194BE", "#315F8C", "#153858"])
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.2))
    max_rows = max(len(words) for words in tokens.values())
    for ax, variant, title in zip(axes, variants, ("Standard", "Local")):
        values = arrays[variant]
        image = ax.imshow(values, origin="upper", aspect="auto", interpolation="nearest", cmap=cmap, norm=scale)
        start, height = boxes[variant]
        ax.add_patch(Rectangle((-0.48, start - 0.5), values.shape[1] - 0.04, height, zorder=4,
                               linewidth=1.05, edgecolor="#A0526C", facecolor="none"))
        ax.set_title(title, loc="left", fontsize=10.5, weight="bold", color="black", pad=8)
        ax.set_xlim(-0.5, len(source_tokens) - 0.5)
        ax.set_ylim(max_rows - 0.5, -0.5)
        ax.set_xticks(range(len(source_tokens)), source_tokens, rotation=45, ha="right", rotation_mode="anchor", fontsize=8)
        ax.set_yticks(range(len(tokens[variant])), tokens[variant], fontsize=8.5)
        ax.set_xlabel("German source tokens", fontsize=9, color="black", labelpad=-4)
        ax.tick_params(axis="both", length=0, colors="black", pad=4)
        for index, label in enumerate(ax.get_yticklabels()):
            if start <= index < start + height:
                label.set_color("black")
                label.set_weight("bold")
        ax.set_xticks(np.arange(-0.5, len(source_tokens), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(tokens[variant]), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.4)
        ax.tick_params(which="minor", length=0)
        for spine in ax.spines.values():
            spine.set_color("#DCE3E9")
            spine.set_linewidth(0.65)
    axes[0].set_ylabel("Generated English tokens", fontsize=9, color="black", labelpad=9)
    fig.text(0.08, 0.955, "Decoder cross-attention · validation sample 619", fontsize=13, weight="bold", color="black")
    fig.subplots_adjust(left=0.08, right=0.89, bottom=0.22, top=0.84, wspace=0.33)
    fig.canvas.draw()
    position = axes[0].get_position()
    color_axes = fig.add_axes([0.925, position.y0, 0.012, position.height])
    colorbar = fig.colorbar(image, cax=color_axes)
    colorbar.set_label("Mean attention weight", fontsize=9, color="black", labelpad=8)
    colorbar.ax.tick_params(labelsize=8, colors="black", length=3)
    colorbar.outline.set_visible(False)
    _apply_ablation_font(fig)
    fig.savefig(output_path, dpi=240, facecolor="white")
    plt.close(fig)
