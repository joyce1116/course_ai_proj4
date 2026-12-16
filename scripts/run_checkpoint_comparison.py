"""GPU-0 final tests by default; comparison figures are an explicit later stage."""

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from seq2seq.config import DEFAULTS, configure_environment

TRIALS = (
    ("baseline_lstm", "outputs/rnn_search_2/best_overall.pt", "rnn"),
    ("baseline_transformer", "outputs/transformer_search_2/best_overall.pt", "transformer"),
    ("matched_lstm", "outputs/rnn_retrain/20261215_153004_306894/best.pt", "rnn"),
    ("matched_attention", "outputs/rnn_attention_retrain/20261215_155416_341643/best.pt", "rnn_attention"),
    ("matched_coverage", "outputs/rnn_coverage_search/best_overall.pt", "rnn_coverage"),
)
METRICS = ("bleu1", "bleu2", "bleu4", "rouge_l", "bertscore_f1")
BERT_MODEL = "microsoft/deberta-large-mnli"


def run(command):
    return subprocess.run([sys.executable, "-B", *map(str, command)], cwd=ROOT, check=False).returncode


def common_options(args):
    values = ["--gpus", "0", "--data-source", args.data_source, "--data-dir", args.data_dir,
              "--cache-dir", args.cache_dir, "--dataset-revision", args.dataset_revision]
    return values + (["--offline"] if args.offline else [])


def checkpoint_metadata():
    from seq2seq.runtime import load_checkpoint

    results, vocab = {}, None
    for name, relative, model_type in TRIALS:
        checkpoint = load_checkpoint(ROOT / relative)
        if checkpoint["config"]["model"] != model_type or checkpoint.get("kind", "best") != "best":
            raise ValueError(f"Unexpected selected checkpoint for {name}.")
        selected = checkpoint.get("best", checkpoint)
        if checkpoint["epoch"] != selected.get("epoch"):
            raise ValueError(f"{name} is not validation-selected.")
        saved = checkpoint.get("artifacts", checkpoint)
        current = (saved["source_vocab"], saved["target_vocab"], saved["tokenizers"]["spacy_version"])
        if vocab is not None and current != vocab:
            raise ValueError("The five checkpoints must use identical vocabularies and tokenizer versions.")
        vocab = current
        results[name] = {key: checkpoint[key] for key in ("epoch", "val_loss", "val_bleu4", "config")}
        del checkpoint
    keys = ("embedding_dim", "hidden_size", "num_layers", "attention_dim", "learning_rate", "dropout", "batch_size",
            "weight_decay", "epochs", "patience", "seed", "adam_beta1", "adam_beta2", "adam_eps", "teacher_forcing_ratio")
    base = results["matched_lstm"]["config"]
    for name in ("matched_attention", "matched_coverage"):
        if any(results[name]["config"].get(key, DEFAULTS[key]) != base.get(key, DEFAULTS[key]) for key in keys):
            raise ValueError("The three matched RNN runs use different common hyperparameters.")
    return results


def original_test(args):
    from seq2seq.data import load_raw_splits

    raw, _ = load_raw_splits(args.data_source, args.data_dir, args.cache_dir, args.dataset_revision, splits=("test",))
    rows = raw["test"]
    if [row["sample_id"] for row in rows] != list(range(1000)):
        raise ValueError("The original test split must contain sample IDs 0 through 999.")
    return {row["sample_id"]: (row["de"], row["en"]) for row in rows}


def validate_result(directory, relative, checkpoint, reference):
    values = json.loads((directory / "test_metrics.json").read_text(encoding="utf-8"))
    stored_path = str(values.get("checkpoint", "")).replace("\\", "/")
    if not stored_path.endswith("/" + relative):
        raise ValueError(f"{directory.name}: checkpoint path does not match.")
    required = {"samples": 1000, "checkpoint_epoch": checkpoint["epoch"], "batch_size": 128, "max_new_tokens": 100,
                "bertscore_complete": 1, "bertscore_model": BERT_MODEL, "bertscore_lang": "en", "split": "test", "decoding": "greedy"}
    if any(values.get(key) != expected for key, expected in required.items()):
        raise ValueError(f"{directory.name}: incomplete scores or different evaluation settings.")
    if any(values.get("checkpoint_" + key) != checkpoint[key] for key in ("val_loss", "val_bleu4")):
        raise ValueError(f"{directory.name}: selected validation metrics do not match.")
    if not all(math.isfinite(float(values[name])) for name in METRICS):
        raise ValueError(f"{directory.name}: a required score is missing or nonfinite.")
    with (directory / "test_predictions.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = [int(row["sample_id"]) for row in rows]
    if sorted(ids) != list(range(1000)):
        raise ValueError(f"{directory.name}: test predictions are missing or duplicate sample IDs.")
    per_sample = []
    for row in rows:
        if (row["source"], row["reference"]) != reference[int(row["sample_id"])]:
            raise ValueError(f"{directory.name}: mismatched source/reference pair.")
        value = float(row["bertscore_f1"])
        if not math.isfinite(value):
            raise ValueError(f"{directory.name}: incomplete per-sample BERTScore.")
        per_sample.append(value)
    if not math.isclose(sum(per_sample) / 1000, float(values["bertscore_f1"]), abs_tol=1e-9, rel_tol=1e-9):
        raise ValueError(f"{directory.name}: BERTScore mean does not match the CSV.")
    return values


def validate_transformer_reuse(reference, figures_dir=None):
    """Validate reused test DATA only; figures and fonts are not prerequisites."""
    root = ROOT / "outputs/transformer_ablation"
    with (root / "ablation_summary.csv").open(encoding="utf-8", newline="") as stream:
        summary = {row["variant"]: row for row in csv.DictReader(stream)}
    meta = json.loads((root / "experiment_config.json").read_text(encoding="utf-8"))
    groups = {name: {} for name in ("standard", "local", "relative", "local_relative")}
    with (root / "predictions.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["split"] == "test" and row["variant"] in groups:
                group = groups[row["variant"]]
                if row["sample_id"] in group:
                    raise ValueError("Duplicate reused Transformer test sample.")
                group[row["sample_id"]] = (row["source"], row["reference"])
    for name, rows in groups.items():
        if rows != reference:
            raise ValueError(f"Reused Transformer {name} test samples do not align.")
        if not all(math.isfinite(float(summary[name]["test_" + metric])) for metric in METRICS):
            raise ValueError(f"Reused Transformer {name} has missing test scores.")
        if any(key.startswith(name + "/test/") for key in meta.get("scoring_errors", {})):
            raise ValueError(f"Reused Transformer {name} has a recorded scoring failure.")
    print("Reused four Transformer test results.", flush=True)


def evaluate_trials(args, metadata, reference):
    failed = []
    for name, relative, _ in TRIALS:
        directory = args.output_dir / name
        try:
            values = validate_result(directory, relative, metadata[name], reference)
        except (OSError, ValueError, KeyError, TypeError):
            print(f"Evaluating {name} on GPU 0", flush=True)
            status = run([ROOT / "evaluate.py", "--checkpoint", ROOT / relative, "--split", "test",
                          "--batch-size", "128", "--max-new-tokens", "100", "--output-dir", directory, *common_options(args)])
            if status:
                failed.append(name)
                continue
            try:
                values = validate_result(directory, relative, metadata[name], reference)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                print(f"{name}: {exc}", file=sys.stderr, flush=True)
                failed.append(name)
                continue
        print(f"{name}: 1,000 paired test samples; bertscore_complete=1; BLEU4={values['bleu4']:.2f}", flush=True)
    if failed:
        raise RuntimeError("Incomplete test runs: " + ", ".join(failed))
    print("All five runs: identical original 1,000 test sample IDs; bertscore_complete=1.", flush=True)


def font_setup(args):
    from matplotlib import font_manager

    for path in args.font_file:
        font_manager.fontManager.addfont(str(path.expanduser().resolve()))


def curves(args):
    from seq2seq.plotting import plot_baseline_comparison

    font_setup(args)
    path = args.figures_dir / "baseline_training_curves.png"
    plot_baseline_comparison(ROOT / "outputs/rnn_search_2/run_0001.csv", ROOT / "outputs/transformer_search_2/run_0004.csv", path)
    print(path, flush=True)


def gradients(args):
    from seq2seq.plotting import plot_rnn_gradient_comparison

    font_setup(args)
    path = args.figures_dir / "rnn_gradient_norms.png"
    plot_rnn_gradient_comparison((ROOT / TRIALS[2][1]).with_name("history.csv"),
                                 (ROOT / TRIALS[3][1]).with_name("history.csv"), path)
    print(path, flush=True)


def attention(args, metadata=None, *, generate=True):
    from seq2seq.data import write_json
    from seq2seq.plotting import figure_input, plot_rnn_attention_comparison

    font_setup(args)
    first = args.output_dir / "figures/rnn_attention.json"
    second = args.output_dir / "figures/rnn_coverage.json"
    cached_paths = [figure_input(args.output_dir, name, args.figures_dir) for name in (first.name, second.name)]
    if not generate:
        if not all(path.is_file() for path in cached_paths):
            raise FileNotFoundError("Plot-only mode requires exported rnn_attention.json and rnn_coverage.json.")
        path = args.figures_dir / "rnn_attention_coverage.png"
        plot_rnn_attention_comparison(*cached_paths, path)
        print(path, flush=True)
        return
    metadata = metadata or checkpoint_metadata()
    cached = False
    try:
        traces = [json.loads(path.read_text(encoding="utf-8")) for path in cached_paths]
        cached = (traces[0]["sample_id"] == traces[1]["sample_id"] and traces[0]["source_tokens"] == traces[1]["source_tokens"]
                  and traces[0]["prediction"] != traces[1]["prediction"])
        for trace, (name, relative, _) in zip(traces, TRIALS[3:]):
            cached = cached and str(trace["checkpoint"]).replace("\\", "/").endswith("/" + relative)
            cached = cached and all(trace[key] == metadata[name][key] for key in ("epoch", "val_loss", "val_bleu4"))
            cached = cached and trace["max_new_tokens"] == 100
    except (OSError, ValueError, KeyError, TypeError):
        cached = False
    if cached:
        for path, previous, trace in zip((first, second), cached_paths, traces):
            if path != previous:
                write_json(path, trace)
    command = [ROOT / "scripts/extract_attention.py", "--checkpoint", ROOT / TRIALS[3][1], "--compare-checkpoint", ROOT / TRIALS[4][1],
               "--output", first, "--compare-output", second, "--batch-size", "128", "--max-new-tokens", "100", *common_options(args)]
    if not cached and run(command):
        raise RuntimeError("Attention/Coverage export failed. No replacement heatmap was generated.")
    path = args.figures_dir / "rnn_attention_coverage.png"
    plot_rnn_attention_comparison(first, second, path)
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "evaluate", "curves", "gradients", "attention", "plots", "validate"), default="evaluate",
                        help="evaluate tests only; plots reads existing CSV/attention data without GPU inference; all evaluates first.")
    parser.add_argument("--gpus", choices=("0",), default="0")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/final_comparison")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--data-source", choices=("local", "hf"), default="local")
    parser.add_argument("--data-dir", default=str(ROOT / "data/multi30k"))
    parser.add_argument("--cache-dir", default=str(ROOT / ".cache/huggingface"))
    parser.add_argument("--dataset-revision", default="main")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--font-file", type=Path, action="append", default=[], help="Register an existing Comic Sans MS font file, without installing it.")
    args = parser.parse_args()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.figures_dir = args.figures_dir.expanduser().resolve()
    configure_environment(args)
    success, metadata = True, None
    if args.stage in ("all", "evaluate", "attention"):
        # A separate preflight process releases its CUDA context before testing.
        code = ("from seq2seq.runtime import select_device; select_device('0'); "
                "import spacy,nltk,bert_score; print('GPU 0 and evaluation imports ready.')")
        if run(["-c", code]):
            raise RuntimeError("GPU 0 preflight failed. CPU fallback and automatic dependency installation are disabled.")
    if args.stage in ("all", "evaluate", "validate"):
        try:
            metadata, reference = checkpoint_metadata(), original_test(args)
            if args.stage == "validate":
                for name, relative, _ in TRIALS:
                    validate_result(args.output_dir / name, relative, metadata[name], reference)
                print("All five runs: identical original 1,000 test sample IDs; bertscore_complete=1.", flush=True)
            else:
                evaluate_trials(args, metadata, reference)
            # Existing ablation data must not prevent the five new test runs
            # from executing. Check its alignment only after those are done.
            validate_transformer_reuse(reference)
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            print(str(exc), file=sys.stderr, flush=True)
            success = False
        if args.stage == "all" and not success:
            return 1
    if args.stage in ("all", "curves", "plots"):
        try:
            curves(args)
        except (OSError, ValueError, RuntimeError) as exc:
            print(str(exc), file=sys.stderr, flush=True)
            success = False
    if args.stage in ("all", "gradients", "plots"):
        try:
            gradients(args)
        except (OSError, ValueError, RuntimeError) as exc:
            print(str(exc), file=sys.stderr, flush=True)
            success = False
    if args.stage in ("all", "attention", "plots"):
        try:
            attention(args, metadata, generate=args.stage != "plots")
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            print(str(exc), file=sys.stderr, flush=True)
            success = False
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
