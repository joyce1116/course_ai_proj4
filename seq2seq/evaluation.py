"""Full-test scores and predictions from a validation-selected best model."""

import math
import time

import torch
from torch.utils.data import DataLoader

from .data import DynamicCollator, TranslationDataset, load_raw_splits, restore_preprocessing, write_csv, write_json
from .inference import generate_predictions
from .metrics import BERTSCORE_MODEL, bleu, rouge_l, rouge_l_f1
from .models import build_model
from .runtime import (PREDICTION_FIELDS, load_checkpoint, make_logger, new_directory,
                      seed_everything, select_device, synchronize)


def load_selected_model(args):
    checkpoint = load_checkpoint(args.checkpoint)
    if checkpoint.get("kind", "best") != "best":
        raise ValueError("Evaluation requires a validation-selected checkpoint.")
    selected = checkpoint.get("best", checkpoint)
    if checkpoint["epoch"] != selected.get("epoch"):
        raise ValueError("Checkpoint must be the validation-selected best model.")
    config = checkpoint["config"]
    device = select_device(args.gpus)
    seed_everything(config["seed"], config["deterministic"])
    tokenizers, source_vocab, target_vocab = restore_preprocessing(checkpoint)
    model = build_model(config, source_vocab, target_vocab)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device=device, dtype=torch.float32).eval()
    return checkpoint, model, device, tokenizers, source_vocab, target_vocab


def load_split(args, split, tokenizers, source_vocab, target_vocab):
    raw, _ = load_raw_splits(args.data_source, args.data_dir, args.cache_dir, args.dataset_revision, splits=(split,))
    return TranslationDataset(raw[split], tokenizers, source_vocab, target_vocab)


def _lexical_metrics(predictions):
    values, timings = {}, {}
    for name in ("bleu1", "bleu2", "bleu4", "rouge_l"):
        started = time.perf_counter()
        values[name] = lexical_metric(predictions, name)
        timings[name + "_time_sec"] = time.perf_counter() - started
    return values, timings


def lexical_metric(predictions, name):
    functions = {"bleu1": lambda rows: bleu(rows, 1), "bleu2": lambda rows: bleu(rows, 2),
                 "bleu4": lambda rows: bleu(rows, 4), "rouge_l": rouge_l}
    return functions[name](predictions)


def generate_split(model, dataset, source_vocab, target_vocab, tokenizers, device,
                   batch_size=128, max_new_tokens=100, seed=42):
    """Structured generation only: no directories, metrics or checkpoint writes."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False,
                        collate_fn=DynamicCollator(source_vocab.pad, target_vocab.pad),
                        num_workers=0, pin_memory=device.type == "cuda",
                        generator=torch.Generator().manual_seed(seed + 2))
    synchronize(device)
    started = time.perf_counter()
    rows = generate_predictions(model, loader, device, target_vocab, tokenizers, max_new_tokens)
    synchronize(device)
    return rows, time.perf_counter() - started


class BertScoreEvaluator:
    """One lazy, reusable default BERTScore scorer for a final test phase."""
    def __init__(self, device):
        self.device, self.scorer, self.error = str(device), None, None

    def score(self, predictions):
        if self.error is not None:
            raise RuntimeError(f"BERTScore initialization failed: {self.error}")
        if self.scorer is None:
            from bert_score import BERTScorer

            try:
                self.scorer = BERTScorer(model_type=BERTSCORE_MODEL, lang="en", device=self.device)
            except Exception as exc:
                self.error = exc
                raise
        _, _, f1 = self.scorer.score([r["prediction"] for r in predictions],
                                     [r["reference_metric_text"] for r in predictions])
        values = f1.cpu().tolist()
        if len(values) != len(predictions) or not all(math.isfinite(value) for value in values):
            raise RuntimeError("BERTScore must return one finite F1 per sample.")
        return float(f1.double().mean().item())


def evaluate(args):
    evaluation_started = time.perf_counter()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    original_stat = checkpoint_path.stat()
    checkpoint, model, device, tokenizers, source_vocab, target_vocab = load_selected_model(args)
    selected = checkpoint.get("best", checkpoint)
    config = checkpoint["config"]
    split = getattr(args, "split", "test")
    max_new_tokens = args.max_new_tokens if args.max_new_tokens is not None else config["max_new_tokens"]
    batch_size = args.batch_size if args.batch_size is not None else config["eval_batch_size"]
    if max_new_tokens <= 0 or batch_size <= 0:
        raise ValueError("batch_size and max_new_tokens must be positive.")
    if split == "validation" and (max_new_tokens != config["max_new_tokens"] or batch_size != config["eval_batch_size"]):
        raise ValueError("Supplementary validation must use the checkpoint's generation settings.")
    dataset = load_split(args, split, tokenizers, source_vocab, target_vocab)
    predictions, generation_time = generate_split(model, dataset, source_vocab, target_vocab, tokenizers, device,
                                                   batch_size, max_new_tokens, config["seed"])
    scores, elapsed = _lexical_metrics(predictions)
    if split == "validation":
        summary = checkpoint_path.parent / "search_summary.csv"
        if checkpoint_path.name == "best_overall.pt" and summary.is_file():
            from .search import supplement_summary

            current_stat = checkpoint_path.stat()
            if (current_stat.st_mtime_ns, current_stat.st_size) != (original_stat.st_mtime_ns, original_stat.st_size):
                raise RuntimeError("The selected checkpoint changed during validation. Run again after search has stopped.")
            supplement_summary(summary, checkpoint, scores)
            print(f"Updated {summary} (group {checkpoint['group_id']}, epoch {checkpoint['epoch']})")
        print("Validation | BLEU1={bleu1:.2f} BLEU2={bleu2:.2f} BLEU4={bleu4:.2f} ROUGE-L={rouge_l:.4f}".format(**scores))
        return scores

    explicit_output = getattr(args, "output_dir", None)
    out = explicit_output.expanduser().resolve() if explicit_output is not None else new_directory(args.output_root)
    out.mkdir(parents=True, exist_ok=True)
    logger = make_logger(out)
    logger.info("Output: %s", out)
    results = {
        "checkpoint": str(checkpoint_path), "model": config["model"], "split": "test", "decoding": "greedy",
        "samples": len(predictions), "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_val_bleu4": selected["val_bleu4"], "checkpoint_val_loss": selected["val_loss"],
        "batch_size": batch_size, "max_new_tokens": max_new_tokens,
        "bertscore_model": BERTSCORE_MODEL, "bertscore_lang": "en",
        "test_generation_time_sec": generation_time,
        "empty_predictions": sum(not p["prediction_tokens"] for p in predictions),
        "length_limited_predictions": sum(p["hit_length_limit"] for p in predictions),
        "mean_generated_length": sum(p["generated_length"] for p in predictions) / len(predictions),
        "data_statistics": dataset.statistics(source_vocab, target_vocab),
        **scores, **elapsed,
    }
    del model, checkpoint, selected
    if device.type == "cuda":
        torch.cuda.empty_cache()
    for row in predictions:
        row["rouge_l_f1"] = rouge_l_f1(row["reference_tokens"], row["prediction_tokens"])
    fields = [*PREDICTION_FIELDS, "rouge_l_f1"]
    write_csv(out / "test_predictions.csv", predictions, fields)
    results["bertscore_complete"] = 0
    write_json(out / "test_metrics.json", results)
    synchronize(device)
    started = time.perf_counter()
    try:
        from bert_score import score

        # Keep all scoring defaults; only the required backbone/lang and compute
        # device are specified. Empty and truncated predictions are kept.
        _, _, f1 = score([row["prediction"] for row in predictions],
                         [row["reference_metric_text"] for row in predictions],
                         model_type=BERTSCORE_MODEL, lang="en", device=str(device))
        synchronize(device)
        values = f1.cpu().tolist()
        if len(values) != len(predictions) or not all(math.isfinite(v) for v in values):
            raise RuntimeError("BERTScore must return one finite F1 per test sample.")
        results["bertscore_f1"] = float(f1.double().mean().item())
        results["bertscore_complete"] = 1
        for row, value in zip(predictions, values):
            row["bertscore_f1"] = value
        write_csv(out / "test_predictions.csv", predictions, [*fields, "bertscore_f1"])
    finally:
        synchronize(device)
        results["bertscore_time_sec"] = time.perf_counter() - started
        results["evaluation_wall_time_sec"] = time.perf_counter() - evaluation_started
        write_json(out / "test_metrics.json", results)
    logger.info("Test | BLEU1=%.2f BLEU2=%.2f BLEU4=%.2f ROUGE-L=%.4f BERTScore-F1=%.4f",
                results["bleu1"], results["bleu2"], results["bleu4"], results["rouge_l"], results["bertscore_f1"])
    return out
