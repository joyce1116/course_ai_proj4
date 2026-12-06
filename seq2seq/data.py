"""Model-independent raw data, persisted tokenizers/vocabularies and dynamic batches.

Local directory formats: train/validation/test.{jsonl,json,csv,tsv,parquet},
with val/valid accepted as filenames for the original validation split,
or a datasets.DatasetDict saved with save_to_disk. Rows need de/en string fields
(a translation={de: ..., en: ...} field is also accepted). No sample is dropped.
"""

import base64
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path


DATASET_ID = "bentrevett/multi30k"
SPLIT_SIZES = {"train": 29000, "validation": 1014, "test": 1000}
HF_SPLIT_FILES = {"train": "train.jsonl", "validation": "val.jsonl", "test": "test.jsonl"}
SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]
SPECIAL_IDS = {token: index for index, token in enumerate(SPECIALS)}


def content_hash(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _read_local_file(path):
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open(encoding="utf-8-sig") as f:
            return [json.loads(line) for line in f if line.strip()]
    if suffix == ".json":
        text = path.read_text(encoding="utf-8-sig")
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        if isinstance(value, list):
            return value
        if isinstance(value, dict) and isinstance(value.get("data"), list):
            return value["data"]
        raise ValueError(f"Expected a JSON list or JSON lines in {path}.")
    if suffix in (".csv", ".tsv"):
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f, delimiter="\t" if suffix == ".tsv" else ","))
    if suffix == ".parquet":
        from datasets import Dataset

        return Dataset.from_parquet(str(path)).to_list()
    raise ValueError(f"Unsupported local file: {path}")


def load_raw_splits(source, data_dir, cache_dir, revision="main", splits=None):
    """Original order and indices are retained; enforce original split counts."""
    splits = tuple(splits or SPLIT_SIZES)
    if any(split not in SPLIT_SIZES for split in splits):
        raise ValueError(f"Unsupported splits: {splits}. Use train, validation or test.")
    root = Path(data_dir).expanduser()
    provenance = {"dataset": DATASET_ID, "source": source, "revision_requested": revision}
    if source == "hf":
        from huggingface_hub import hf_hub_download

        # datasets' automatic file discovery can generate glob patterns that
        # older datasets/newer fsspec combinations reject. Download the exact
        # original JSONL files and parse them directly, without datasets/fsspec.
        hub_cache = Path(cache_dir).expanduser().resolve() / "hub"
        local_only = os.environ.get("HF_HUB_OFFLINE", "").upper() in ("1", "ON", "YES", "TRUE")
        download_revision = revision
        raw = {}
        provenance["download_method"] = "hf_hub_download; explicit original JSONL filenames"
        provenance["hf_files"] = {}
        for split in splits:
            filename = HF_SPLIT_FILES[split]
            try:
                cached_path = Path(hf_hub_download(
                    repo_id=DATASET_ID, repo_type="dataset", filename=filename,
                    revision=download_revision, cache_dir=str(hub_cache),
                    local_files_only=local_only,
                ))
            except Exception as exc:
                raise RuntimeError(
                    f"Cannot load {DATASET_ID}/{filename} at revision {download_revision!r}. "
                    f"Hub cache: {hub_cache}; offline={local_only}. "
                    "For already downloaded files, use --data-source local with --data-dir, "
                    "or prepare_data.py --local-input."
                ) from exc
            # Hub paths retain snapshots/<commit>/<filename>. Pin subsequent
            # files to the first resolved commit, even if a branch moves while
            # downloading. Do not resolve symlinks: that would lead to blobs/.
            commit = cached_path.parent.name
            if (cached_path.parent.parent.name == "snapshots" and len(commit) == 40
                    and all(c in "0123456789abcdef" for c in commit)):
                download_revision = commit
                provenance["revision_resolved"] = commit
            provenance["hf_files"][split] = {"filename": filename, "cache_path": str(cached_path)}
            raw[split] = _read_local_file(cached_path)
    elif source == "local":
        if not root.is_dir():
            raise FileNotFoundError(f"Local data directory does not exist: {root}. Run prepare_data.py first.")
        provenance["directory"] = str(root.resolve())
        if (root / "dataset_dict.json").exists():
            from datasets import load_from_disk

            original = load_from_disk(str(root))
            raw = {s: original[s] for s in splits}
        else:
            raw = {}
            for split in splits:
                names = ("validation", "val", "valid") if split == "validation" else (split,)
                paths = [root / (name + ext) for name in names
                         for ext in (".jsonl", ".json", ".csv", ".tsv", ".parquet")]
                found = [p for p in paths if p.is_file()]
                if len(found) != 1:
                    raise ValueError(f"Need exactly one local file for {split}; found {found}.")
                raw[split] = _read_local_file(found[0])
        if (root / "manifest.json").exists():
            provenance["download_manifest"] = read_json(root / "manifest.json")
    else:
        raise ValueError(f"Unknown data source: {source}")
    result = {}
    identities = {}
    for split in splits:
        rows = []
        for index, row in enumerate(raw[split]):
            pair = row.get("translation", row)
            if not isinstance(pair, dict) or not all(isinstance(pair.get(k), str) for k in ("de", "en")):
                raise ValueError(f"{split}[{index}] must have string fields de/en. No rows are skipped.")
            rows.append({"sample_id": index, "split": split, "de": pair["de"], "en": pair["en"]})
        if len(rows) != SPLIT_SIZES[split]:
            raise ValueError(f"{split}: expected {SPLIT_SIZES[split]} original rows, got {len(rows)}.")
        identities[split] = {"count": len(rows), "sha256": content_hash(rows)}
        manifest = provenance.get("download_manifest", {})
        expected = manifest.get("splits", {}).get(split)
        if expected and expected != identities[split]:
            raise ValueError(f"Local {split} differs from its download manifest.")
        result[split] = rows
    provenance["splits"] = identities
    return result, provenance


class Tokenizers:
    """Exact spaCy tokenizer bytes are checkpointed, not just language names."""

    def __init__(self, state=None):
        import spacy

        self.nlp = {lang: spacy.blank(lang) for lang in ("de", "en")}
        if state is not None:
            if state["spacy_version"] != spacy.__version__:
                raise RuntimeError(f"Tokenizer requires spaCy {state['spacy_version']}; got {spacy.__version__}.")
            for lang in self.nlp:
                blob = base64.b64decode(state["tokenizer_bytes_base64"][lang])
                if hashlib.sha256(blob).hexdigest() != state["sha256"][lang]:
                    raise ValueError(f"Corrupt {lang} tokenizer state.")
                self.nlp[lang].tokenizer.from_bytes(blob)
        self.version = spacy.__version__

    def tokenize(self, text, lang):
        return [token.text for token in self.nlp[lang].tokenizer(text) if not token.is_space]

    def state(self):
        blobs = {lang: nlp.tokenizer.to_bytes() for lang, nlp in self.nlp.items()}
        return {
            "implementation": "spacy.blank(lang).tokenizer; persisted bytes",
            "spacy_version": self.version, "languages": ["de", "en"],
            "lowercase": False, "unicode_normalization": None, "discard_space_tokens": True,
            "truncate_input": False, "special_tokens": SPECIAL_IDS,
            "tokenizer_bytes_base64": {k: base64.b64encode(v).decode("ascii") for k, v in blobs.items()},
            "sha256": {k: hashlib.sha256(v).hexdigest() for k, v in blobs.items()},
        }


class Vocabulary:
    def __init__(self, state):
        self.itos = state["itos"]
        self.stoi = {word: index for index, word in enumerate(self.itos)}
        self.saved = state
        if self.itos[:4] != SPECIALS or len(self.stoi) != len(self.itos) or state["special_ids"] != SPECIAL_IDS:
            raise ValueError("Invalid vocabulary or special-token indices.")
        self.pad, self.unk, self.bos, self.eos = range(4)

    @classmethod
    def build(cls, sentences, min_freq):
        counts = Counter(word for words in sentences for word in words)
        # Sorting resolves frequency ties independently of dict/set iteration.
        words = sorted((w for w, n in counts.items() if n >= min_freq and w not in SPECIALS),
                       key=lambda w: (-counts[w], w))
        return cls({"itos": SPECIALS + words, "special_ids": SPECIAL_IDS,
                    "min_freq": min_freq, "built_from": "train only",
                    "train_frequencies": dict(sorted(counts.items())),
                    "ordering": "specials; descending frequency; lexicographic ties"})

    def encode(self, words):
        return [self.bos] + [self.stoi.get(w, self.unk) for w in words] + [self.eos]

    def decode(self, ids):
        words = []
        for index in ids:
            if index == self.eos:
                break
            if index not in SPECIAL_IDS.values():
                words.append(self.itos[index])
        return words

    def __len__(self):
        return len(self.itos)


class TranslationDataset:
    def __init__(self, rows, tokenizers, source_vocab, target_vocab):
        self.items = []
        for row in rows:
            source_tokens = tokenizers.tokenize(row["de"], "de")
            target_tokens = tokenizers.tokenize(row["en"], "en")
            self.items.append({**row, "source_tokens": source_tokens, "target_tokens": target_tokens,
                               "source_ids": source_vocab.encode(source_tokens),
                               "target_ids": target_vocab.encode(target_tokens)})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]

    def statistics(self, source_vocab, target_vocab):
        result = {"samples": len(self), "no_truncation": True, "lengths_exclude_bos_eos": True}
        for name, vocab in (("source", source_vocab), ("target", target_vocab)):
            lengths = [len(row[name + "_tokens"]) for row in self.items]
            unknown = sum(i == vocab.unk for row in self.items for i in row[name + "_ids"])
            result[name] = {"tokens": sum(lengths), "min_length": min(lengths), "max_length": max(lengths),
                            "mean_length": sum(lengths) / len(lengths), "unknown_tokens": unknown,
                            "unknown_rate": unknown / max(1, sum(lengths)), "vocab_size": len(vocab)}
        result["loss_target_tokens_including_eos"] = sum(len(r["target_ids"]) - 1 for r in self.items)
        return result


class DynamicCollator:
    def __init__(self, source_pad, target_pad):
        self.source_pad = source_pad
        self.target_pad = target_pad

    def __call__(self, rows):
        import torch
        from torch.nn.utils.rnn import pad_sequence

        return {
            "source": pad_sequence([torch.tensor(r["source_ids"], dtype=torch.long) for r in rows],
                                   batch_first=True, padding_value=self.source_pad),
            "target": pad_sequence([torch.tensor(r["target_ids"], dtype=torch.long) for r in rows],
                                   batch_first=True, padding_value=self.target_pad),
            "source_lengths": torch.tensor([len(r["source_ids"]) for r in rows], dtype=torch.long),
            "target_lengths": torch.tensor([len(r["target_ids"]) for r in rows], dtype=torch.long),
            "rows": rows,
        }


def create_artifacts(raw, min_freq, provenance):
    tokenizers = Tokenizers()
    source = Vocabulary.build((tokenizers.tokenize(row["de"], "de") for row in raw["train"]), min_freq)
    target = Vocabulary.build((tokenizers.tokenize(row["en"], "en") for row in raw["train"]), min_freq)
    artifacts = {"schema_version": 1, "source_vocab": source.saved, "target_vocab": target.saved,
                 "tokenizers": tokenizers.state(), "data_provenance": provenance}
    return artifacts, tokenizers, source, target


def restore_artifacts(artifacts):
    if artifacts["schema_version"] != 1:
        raise ValueError("Unsupported preprocessing schema.")
    return (Tokenizers(artifacts["tokenizers"]), Vocabulary(artifacts["source_vocab"]),
            Vocabulary(artifacts["target_vocab"]))


def save_artifacts(directory, artifacts):
    root = Path(directory)
    write_json(root / "source_vocab.json", artifacts["source_vocab"])
    write_json(root / "target_vocab.json", artifacts["target_vocab"])
    settings = dict(artifacts["tokenizers"])
    for lang, blob in settings.pop("tokenizer_bytes_base64").items():
        root.mkdir(parents=True, exist_ok=True)
        (root / f"tokenizer_{lang}.bin").write_bytes(base64.b64decode(blob))
    write_json(root / "tokenization.json", settings)
    write_json(root / "data_provenance.json", artifacts["data_provenance"])
    write_json(root / "data_statistics.json", artifacts["statistics"])
    write_json(root / "preprocessing_fingerprint.json", {"sha256": content_hash(artifacts)})
