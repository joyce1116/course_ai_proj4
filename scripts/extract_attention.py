"""Export per-layer, per-head attention for one generated translation."""

import json
from pathlib import Path

from seq2seq.config import checkpoint_parser, configure_environment


def main():
    parser = checkpoint_parser(__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--text", help="Tokenize this German sentence using the checkpoint tokenizer.")
    inputs.add_argument("--sample-id", type=int, help="Zero-based validation sample (default: 0).")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configure_environment(args)

    from seq2seq.evaluation import load_selected_model, load_split
    from seq2seq.transformer import generation_attention

    checkpoint, model, _, tokenizers, source_vocab, target_vocab = load_selected_model(args)
    if args.text is None:
        samples = load_split(args, "validation", tokenizers, source_vocab, target_vocab)
        sample_id = args.sample_id if args.sample_id is not None else 0
        if not 0 <= sample_id < len(samples):
            parser.error("--sample-id is outside the validation set.")
        source_ids = samples[sample_id]["source_ids"]
    else:
        sample_id = None
        source_ids = source_vocab.encode(tokenizers.tokenize(args.text, "de"))
    trace = generation_attention(model, source_ids, source_vocab, target_vocab, checkpoint["config"]["max_new_tokens"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        json.dump({"sample_id": sample_id, "epoch": checkpoint["epoch"], **trace}, stream,
                  ensure_ascii=False, allow_nan=False, default=lambda tensor: tensor.tolist())
        stream.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
