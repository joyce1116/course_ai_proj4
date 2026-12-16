"""Serial four-structure ablation. --stage all includes final scoring and figures."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from seq2seq.config import DEFAULTS, configure_environment, normalize_kernel_sizes, validate_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "train", "evaluate", "visualize"), default="all")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--figure", choices=("both", "bleu", "attention"), default="both",
                        help="For visualize: both PNGs, predictions-only BLEU, or sample-619 cross-attention.")
    parser.add_argument("--variants", nargs="+", default=["standard", "local", "relative", "local_relative"])
    parser.add_argument("--data-dir")
    parser.add_argument("--cache-dir")
    parser.add_argument("--offline", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--metrics-only", action="store_true", help="Reuse saved predictions; do not generate again.")
    parser.add_argument("--metrics", nargs="+", choices=("bleu1", "bleu2", "bleu4", "rouge_l", "bertscore_f1"),
                        default=["bleu1", "bleu2", "bleu4", "rouge_l", "bertscore_f1"])
    args = parser.parse_args()
    allowed = ("standard", "local", "relative", "local_relative")
    selected = [part for word in args.variants for part in word.split(",")]
    if len(set(selected)) != len(selected) or any(v not in allowed for v in selected):
        parser.error("--variants must name distinct standard/local/relative/local_relative structures.")
    args.variants = [variant for variant in allowed if variant in selected]
    if args.metrics_only and args.stage != "evaluate":
        parser.error("--metrics-only requires --stage evaluate.")
    if args.figure != "both" and args.stage != "visualize":
        parser.error("--figure requires --stage visualize.")
    args.run_dir = args.run_dir.expanduser().resolve()
    saved = args.run_dir / "experiment_config.json"
    if saved.exists():
        config = json.loads(saved.read_text(encoding="utf-8"))["config"]
    else:
        config = {**DEFAULTS, **json.loads((ROOT / "configs/transformer_ablation.json").read_text(encoding="utf-8"))}
    if args.config:
        extra = json.loads(args.config.expanduser().read_text(encoding="utf-8"))
        unknown = set(extra) - set(DEFAULTS)
        if unknown:
            parser.error(f"Unknown config keys: {sorted(unknown)}")
        config.update(extra)
    for key in ("data_dir", "cache_dir", "offline"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    config["gpus"] = args.gpus
    config["encoder_variant"] = "standard"
    config["local_kernel_sizes"] = normalize_kernel_sizes(config["local_kernel_sizes"])
    for key in ("data_dir", "cache_dir"):
        config[key] = str(Path(config[key]).expanduser().resolve())
    validate_config(config)
    if config["model"] != "transformer":
        parser.error("Ablation requires model=transformer.")
    args.cache_dir, args.offline = config["cache_dir"], config["offline"]
    configure_environment(args)
    if args.stage == "visualize":
        from seq2seq.plotting import plot_ablation

        print(plot_ablation(args.run_dir, args.variants, gpus=args.gpus, figure=args.figure, figures_dir=args.figures_dir))
        return 0
    from seq2seq.ablation import run_ablation

    return run_ablation(args, config)


if __name__ == "__main__":
    raise SystemExit(main())
