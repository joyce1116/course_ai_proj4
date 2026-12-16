"""Export generated-prefix Transformer or additive LSTM attention on demand."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seq2seq.config import checkpoint_parser, configure_environment


def write_trace(path, checkpoint_path, checkpoint, sample_id, trace, *, source=None, reference=None, prediction=None, limit=100):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    payload = {"sample_id": sample_id, "epoch": checkpoint["epoch"], "checkpoint": str(Path(checkpoint_path).resolve()),
               "val_bleu4": checkpoint["val_bleu4"], "val_loss": checkpoint["val_loss"], "max_new_tokens": limit,
               "source": source, "reference": reference, "prediction": prediction, **trace}
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, default=lambda tensor: tensor.tolist())
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def export_different_pair(args):
    """Choose on validation only, then export both models' actual greedy steps."""
    from seq2seq.config import DEFAULTS
    from seq2seq.evaluation import generate_split, load_selected_model, load_split
    from seq2seq.metrics import TextProcessor
    from seq2seq.rnn_attention import generation_attention

    loaded = [load_selected_model(args), load_selected_model(SimpleNamespace(**{**vars(args), "checkpoint": args.compare_checkpoint}))]
    first, second = loaded[0][0], loaded[1][0]
    if (first["config"]["model"], second["config"]["model"]) != ("rnn_attention", "rnn_coverage"):
        raise ValueError("Comparison requires an Attention checkpoint followed by a Coverage checkpoint.")
    keys = ("embedding_dim", "hidden_size", "num_layers", "attention_dim", "dropout", "batch_size", "learning_rate",
            "weight_decay", "seed", "min_freq", "adam_beta1", "adam_beta2", "adam_eps", "teacher_forcing_ratio")
    if any(first["config"].get(key, DEFAULTS[key]) != second["config"].get(key, DEFAULTS[key]) for key in keys):
        raise ValueError("Attention and Coverage must use the same common hyperparameters.")
    if any(first[key] != second[key] for key in ("source_vocab", "target_vocab")):
        raise ValueError("Attention and Coverage must use identical vocabularies.")
    datasets, predictions = [], []
    limit = args.max_new_tokens if args.max_new_tokens is not None else 100
    for checkpoint, model, device, tokenizers, source, target in loaded:
        dataset = load_split(args, "validation", tokenizers, source, target)
        rows, _ = generate_split(model, dataset, source, target, tokenizers, device, args.batch_size, limit, checkpoint["config"]["seed"])
        datasets.append(dataset)
        predictions.append(rows)
    if len(predictions[0]) != len(predictions[1]):
        raise ValueError("Validation sample counts differ.")
    for a, b in zip(datasets[0].items, datasets[1].items):
        if any(a[key] != b[key] for key in ("sample_id", "de", "en", "source_tokens", "source_ids", "target_ids")):
            raise ValueError("Validation sources, tokenizers or sample IDs do not align.")
    candidates = []
    for index, (a, b) in enumerate(zip(*predictions)):
        if a["sample_id"] != b["sample_id"]:
            raise ValueError("Unpaired validation predictions.")
        if args.sample_id is not None and a["sample_id"] != args.sample_id:
            continue
        if a["prediction"] == b["prediction"] or not a["prediction_tokens"] or not b["prediction_tokens"]:
            continue
        readable = (10 <= a["source_length"] <= 20 and all(5 <= row["generated_length"] <= 22
                    and not row["hit_length_limit"] for row in (a, b)))
        candidates.append((not readable, abs(a["source_length"] - 15), max(a["generated_length"], b["generated_length"]), a["sample_id"], index))
    for *_, index in sorted(candidates):
        traces, texts = [], []
        for position, (checkpoint, model, device, tokenizers, source, target) in enumerate(loaded):
            trace = generation_attention(model, datasets[position].items[index]["source_ids"], source, target, limit)
            processor = TextProcessor(tokenizers)
            text, tokens = processor.prepare(processor.detokenize(target.decode([row["token_id"] for row in trace["steps"]])))
            traces.append(trace)
            texts.append((text, tokens))
        if texts[0][0] == texts[1][0] or not all(tokens for _, tokens in texts):
            continue
        if traces[0]["source_tokens"] != traces[1]["source_tokens"]:
            raise ValueError("Exported source-token columns differ.")
        row = datasets[0].items[index]
        for path, checkpoint_path, item, trace, (text, _) in zip(
                (args.output, args.compare_output), (args.checkpoint, args.compare_checkpoint), loaded, traces, texts):
            write_trace(path, checkpoint_path, item[0], row["sample_id"], trace, source=row["de"],
                        reference=row["en"], prediction=text, limit=limit)
        print(f"Validation sample {row['sample_id']}: exported different greedy translations.")
        print(args.output)
        print(args.compare_output)
        return
    raise ValueError("No requested validation sample has two different nonempty greedy translations.")


def main():
    parser = checkpoint_parser(__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--text", help="Tokenize this German sentence using the checkpoint tokenizer.")
    inputs.add_argument("--sample-id", type=int, help="Zero-based validation sample (default: 0).")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, help="Default: checkpoint setting.")
    parser.add_argument("--compare-checkpoint", type=Path, help="Find a shared validation example with different Attention/Coverage outputs.")
    parser.add_argument("--compare-output", type=Path, help="Coverage trace output in comparison mode.")
    parser.add_argument("--batch-size", type=int, default=128, help="Validation generation batch size in comparison mode.")
    parser.add_argument("--interventions", action="store_true", help="Local branch/scale log probabilities with fixed full-model prefixes.")
    parser.add_argument("--plot-dir", type=Path, help="Explicitly draw enhanced encoder plots into this directory.")
    args = parser.parse_args()
    configure_environment(args)
    if args.compare_checkpoint:
        if args.compare_output is None or args.text is not None or args.plot_dir or args.interventions:
            parser.error("Comparison requires --compare-output and validation input, without --plot-dir or --interventions.")
        if args.compare_output.resolve() == args.output.resolve():
            parser.error("Comparison output paths must differ.")
        if args.batch_size <= 0 or (args.max_new_tokens is not None and args.max_new_tokens <= 0):
            parser.error("Generation limits and batch size must be positive.")
        export_different_pair(args)
        return
    if args.compare_output:
        parser.error("--compare-output requires --compare-checkpoint.")

    from seq2seq.evaluation import load_selected_model, load_split

    checkpoint, model, _, tokenizers, source_vocab, target_vocab = load_selected_model(args)
    if checkpoint["config"]["model"] in ("rnn_attention", "rnn_coverage"):
        from seq2seq.rnn_attention import generation_attention
    else:
        from seq2seq.transformer import generation_attention
    if args.text is None:
        samples = load_split(args, "validation", tokenizers, source_vocab, target_vocab)
        sample_id = args.sample_id if args.sample_id is not None else 0
        if not 0 <= sample_id < len(samples):
            parser.error("--sample-id is outside the validation set.")
        source_ids = samples[sample_id]["source_ids"]
    else:
        sample_id = None
        source_ids = source_vocab.encode(tokenizers.tokenize(args.text, "de"))
    limit = args.max_new_tokens if args.max_new_tokens is not None else checkpoint["config"]["max_new_tokens"]
    if args.interventions and (checkpoint["config"]["model"] != "transformer"
                               or checkpoint["config"].get("encoder_variant", "standard") not in ("local", "local_relative")):
        parser.error("--interventions requires a Transformer local/local_relative encoder.")
    if args.plot_dir and checkpoint["config"].get("encoder_variant", "standard") == "standard":
        parser.error("--plot-dir requires an enhanced Transformer encoder.")
    options = {"include_interventions": args.interventions} if checkpoint["config"]["model"] == "transformer" else {}
    trace = generation_attention(model, source_ids, source_vocab, target_vocab, limit, **options)
    write_trace(args.output, args.checkpoint, checkpoint, sample_id, trace, limit=limit)
    print(args.output)
    if args.plot_dir:
        from seq2seq.transformer.visualization import plot_encoder_trace

        print(plot_encoder_trace(trace, args.plot_dir))


if __name__ == "__main__":
    main()
