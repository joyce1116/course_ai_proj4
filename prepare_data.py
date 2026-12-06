"""Download original splits or convert existing local data to portable JSONL.

No tokenizer model is downloaded. Existing output directories are rejected.
Example: python prepare_data.py --data-dir data/multi30k --cache-dir .cache/huggingface
Local conversion: add --local-input /path/to/original_dataset_directory
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path

from seq2seq.config import configure_environment


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default="data/multi30k")
    p.add_argument("--cache-dir", default=".cache/huggingface")
    p.add_argument("--dataset-revision", default="main", help="May be pinned to a HF dataset commit.")
    p.add_argument("--local-input", type=Path)
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    args.gpus = "cpu"
    configure_environment(args)
    from seq2seq.data import load_raw_splits, write_json, write_jsonl

    out = Path(args.data_dir).expanduser()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}; use a new --data-dir or load it directly.")
    raw, provenance = load_raw_splits("local" if args.local_input else "hf",
                                     args.local_input or args.data_dir, args.cache_dir, args.dataset_revision)
    out.mkdir(parents=True, exist_ok=False)
    for split, rows in raw.items():
        write_jsonl(out / f"{split}.jsonl", rows)
    provenance["downloaded_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(out / "manifest.json", provenance)
    print(f"Original splits saved to {out.resolve()}: " + ", ".join(f"{s}={len(r)}" for s, r in raw.items()))


if __name__ == "__main__":
    main()
