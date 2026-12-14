"""Export generated-prefix Transformer or additive LSTM attention on demand."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seq2seq.config import checkpoint_parser, configure_environment


def main():
    parser = checkpoint_parser(__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--text", help="Tokenize this German sentence using the checkpoint tokenizer.")
    inputs.add_argument("--sample-id", type=int, help="Zero-based validation sample (default: 0).")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, help="Default: checkpoint setting.")
    parser.add_argument("--interventions", action="store_true", help="Local branch/scale log probabilities with fixed full-model prefixes.")
    parser.add_argument("--plot-dir", type=Path, help="Explicitly draw enhanced encoder plots into this directory.")
    args = parser.parse_args()
    configure_environment(args)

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
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        json.dump({"sample_id": sample_id, "epoch": checkpoint["epoch"], **trace}, stream,
                  ensure_ascii=False, allow_nan=False, default=lambda tensor: tensor.tolist())
        stream.write("\n")
    print(args.output)
    if args.plot_dir:
        from seq2seq.transformer.visualization import plot_encoder_trace

        print(plot_encoder_trace(trace, args.plot_dir))


if __name__ == "__main__":
    main()
