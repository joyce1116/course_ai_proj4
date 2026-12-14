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
