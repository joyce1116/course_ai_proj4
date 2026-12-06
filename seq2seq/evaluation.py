"""Full-test scores and predictions from a validation-selected best model."""

import math
import time

import torch
from torch.utils.data import DataLoader

from .data import DynamicCollator, TranslationDataset, load_raw_splits, restore_preprocessing, write_json
from .inference import generate_predictions
from .metrics import BERTSCORE_MODEL, bleu, rouge_l, rouge_l_f1
from .models import build_model
from .runtime import (PREDICTION_FIELDS, load_checkpoint, make_logger, new_directory,
                      seed_everything, select_device, synchronize, write_csv)


def evaluate(args):
    evaluation_started = time.perf_counter()
    checkpoint = load_checkpoint(args.checkpoint)
    if checkpoint.get("kind", "best") != "best":
        raise ValueError("Final evaluation requires best.pt.")
    selected = checkpoint.get("best", checkpoint)
    if checkpoint["epoch"] != selected.get("epoch"):
        raise ValueError("Checkpoint must be the validation-selected best model.")
    config = checkpoint["config"]
    max_new_tokens = args.max_new_tokens if args.max_new_tokens is not None else config["max_new_tokens"]
    batch_size = args.batch_size if args.batch_size is not None else config["eval_batch_size"]
    if max_new_tokens <= 0 or batch_size <= 0:
        raise ValueError("batch_size and max_new_tokens must be positive.")
    device = select_device(args.gpus)
    seed_everything(config["seed"], config["deterministic"])
    tokenizers, source_vocab, target_vocab = restore_preprocessing(checkpoint)
    raw, _ = load_raw_splits(args.data_source, args.data_dir, args.cache_dir, args.dataset_revision, splits=("test",))
    dataset = TranslationDataset(raw["test"], tokenizers, source_vocab, target_vocab)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False,
                        collate_fn=DynamicCollator(source_vocab.pad, target_vocab.pad),
                        num_workers=0, pin_memory=device.type == "cuda",
                        generator=torch.Generator().manual_seed(config["seed"] + 2))
    out = new_directory(args.output_root)
    logger = make_logger(out)
    logger.info("Output: %s", out)
    model = build_model(config, source_vocab, target_vocab)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device=device, dtype=torch.float32).eval()
    synchronize(device)
    started = time.perf_counter()
    predictions = generate_predictions(model, loader, device, target_vocab, tokenizers, max_new_tokens)
    synchronize(device)
    results = {
        "samples": len(predictions), "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_val_bleu4": selected["val_bleu4"], "checkpoint_val_loss": selected["val_loss"],
        "batch_size": batch_size, "max_new_tokens": max_new_tokens,
        "test_generation_time_sec": time.perf_counter() - started,
        "empty_predictions": sum(not p["prediction_tokens"] for p in predictions),
        "length_limited_predictions": sum(p["hit_length_limit"] for p in predictions),
        "mean_generated_length": sum(p["generated_length"] for p in predictions) / len(predictions),
        "data_statistics": dataset.statistics(source_vocab, target_vocab),
    }
    del model, loader, checkpoint, selected
    if device.type == "cuda":
        torch.cuda.empty_cache()
    for order in (1, 2, 4):
        started = time.perf_counter()
        results[f"bleu{order}"] = bleu(predictions, order)
        results[f"bleu{order}_time_sec"] = time.perf_counter() - started
    started = time.perf_counter()
    results["rouge_l"] = rouge_l(predictions)
    results["rouge_l_time_sec"] = time.perf_counter() - started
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
