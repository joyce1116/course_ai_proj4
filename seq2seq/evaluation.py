"""One full-test evaluation of the validation-selected best checkpoint."""

import inspect
import json
import math
import time

import torch
from torch.utils.data import DataLoader

from .data import (DynamicCollator, SPLIT_SIZES, TranslationDataset, content_hash,
                   load_raw_splits, restore_artifacts, write_json, write_jsonl)
from .inference import generate_predictions
from .metrics import BERTSCORE_MODEL, TextProcessor, bleu, rouge_l, rouge_l_f1
from .models import build_model
from .runtime import (dependency_versions, file_hash, load_checkpoint, make_logger,
                      new_directory, seed_everything, select_device, synchronize, write_csv)


def evaluate(args):
    evaluation_started = time.perf_counter()
    checkpoint = load_checkpoint(args.checkpoint)
    if checkpoint.get("kind") != "best" or checkpoint["epoch"] != checkpoint["best"]["epoch"]:
        raise ValueError("Final evaluation requires the validation-selected best.pt checkpoint.")
    artifacts = checkpoint["artifacts"]
    if content_hash(artifacts) != checkpoint["preprocessing_sha256"]:
        raise ValueError("Checkpoint preprocessing fingerprint is invalid.")
    config = checkpoint["config"]
    max_new_tokens = args.max_new_tokens if args.max_new_tokens is not None else config["max_new_tokens"]
    batch_size = args.batch_size if args.batch_size is not None else config["eval_batch_size"]
    if max_new_tokens <= 0 or batch_size <= 0:
        raise ValueError("batch_size and max_new_tokens must be positive.")
    device = select_device(args.gpus)
    seed_everything(config["seed"], config["deterministic"])
    tokenizers, source_vocab, target_vocab = restore_artifacts(artifacts)
    raw, provenance = load_raw_splits(args.data_source, args.data_dir, args.cache_dir,
                                     args.dataset_revision, splits=("test",))
    # If fitting used a portable download manifest, ensure test matches that
    # same dataset snapshot as well, without inspecting test during fitting.
    original_manifest = artifacts["data_provenance"].get("download_manifest", {})
    expected_test = original_manifest.get("splits", {}).get("test")
    if expected_test and expected_test != provenance["splits"]["test"]:
        raise ValueError("Test data differs from the dataset snapshot used for training.")
    dataset = TranslationDataset(raw["test"], tokenizers, source_vocab, target_vocab)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False,
                        collate_fn=DynamicCollator(source_vocab.pad, target_vocab.pad),
                        num_workers=0, pin_memory=device.type == "cuda",
                        generator=torch.Generator().manual_seed(config["seed"] + 2))
    out = new_directory(args.output_root, "test_" + config["model"])
    logger = make_logger(out, "evaluate.log")
    logger.info("Evaluation directory: %s", out)
    logger.info("Checkpoint epoch=%d | validation BLEU4=%.2f", checkpoint["epoch"], checkpoint["best"]["val_bleu4"])
    model = build_model(config, source_vocab, target_vocab)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device=device, dtype=torch.float32).eval()
    versions = dependency_versions(device)
    settings = TextProcessor(tokenizers).settings()
    write_json(out / "dependencies.json", versions)
    write_json(out / "data_provenance.json", provenance)
    write_json(out / "data_statistics.json", dataset.statistics(source_vocab, target_vocab))
    evaluation_config = {"checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": file_hash(args.checkpoint),
                         "checkpoint_epoch": checkpoint["epoch"], "checkpoint_validation": checkpoint["best"],
                         "preprocessing_sha256": checkpoint["preprocessing_sha256"],
                         "batch_size": batch_size, "max_new_tokens": max_new_tokens,
                         "device": str(device), "gpus": args.gpus, "offline": args.offline,
                         "cache_dir": args.cache_dir, "split": "test", "expected_samples": SPLIT_SIZES["test"],
                         "training_config": config, "training_dependencies": checkpoint["dependencies"],
                         "timing": {"generation": "synchronized end-to-end generation with transfers and text processing",
                                    "bertscore": "includes import, tokenizer/model loading (and download if uncached) and all sample scoring",
                                    "metrics": "each metric timed separately after text processing",
                                    "evaluation_wall": "includes setup, generation, scoring and output preparation"}}
    write_json(out / "evaluation_config.json", evaluation_config)
    write_json(out / "metric_settings.json", settings)
    synchronize(device)
    started = time.perf_counter()
    predictions = generate_predictions(model, loader, device, target_vocab, tokenizers, max_new_tokens)
    synchronize(device)
    timings = {"test_generation_time_sec": time.perf_counter() - started}
    if len(predictions) != SPLIT_SIZES["test"]:
        raise RuntimeError("All original test examples must be evaluated.")
    # Save before the large scoring backbone loads, so generation is retained
    # even if a missing backbone/cache or insufficient memory causes an error.
    write_jsonl(out / "test_predictions.jsonl", predictions)
    del model, loader, checkpoint
    if device.type == "cuda":
        torch.cuda.empty_cache()
    metrics = {}
    for order in (1, 2, 4):
        started = time.perf_counter()
        metrics[f"bleu{order}"] = bleu(predictions, order)
        timings[f"bleu{order}_time_sec"] = time.perf_counter() - started
    started = time.perf_counter()
    metrics["rouge_l"] = rouge_l(predictions)
    timings["rouge_l_time_sec"] = time.perf_counter() - started
    # Only device placement is specified in addition to the mandatory model/lang.
    # num_layers, idf, rescale_with_baseline, batch_size, tokenizer etc. remain
    # exactly the installed bert_score.score defaults (no alternative backbone).
    synchronize(device)
    started = time.perf_counter()
    try:
        from bert_score import score
        from bert_score.utils import model2layers

        default_parameters = {
            name: parameter.default for name, parameter in inspect.signature(score).parameters.items()
            if parameter.default is not inspect.Parameter.empty
        }
        settings["bertscore"] = {
            "model_type": BERTSCORE_MODEL, "lang": "en", "device": str(device),
            "other_parameters": default_parameters,
            "resolved_default_num_layers": model2layers[BERTSCORE_MODEL],
            "aggregation": "arithmetic mean of per-sample F1 over the full test set",
            "scale": "0-1 (unrescaled)", "empty_predictions": "passed unchanged to bert_score.score",
        }
        write_json(out / "metric_settings.json", settings)
        precision, recall, f1 = score(
            [row["prediction"] for row in predictions],
            [row["reference_metric_text"] for row in predictions],
            model_type=BERTSCORE_MODEL, lang="en", device=str(device),
        )
        synchronize(device)
        timings["bertscore_time_sec"] = time.perf_counter() - started
        f1_values = f1.cpu().tolist()
        if len(f1_values) != len(predictions) or not all(math.isfinite(v) for v in f1_values):
            raise RuntimeError("BERTScore must return one finite F1 for every test sample.")
        metrics["bertscore_f1"] = float(f1.double().mean().item())
    except Exception:
        synchronize(device)
        timings["bertscore_failed_after_sec"] = time.perf_counter() - started
        write_json(out / "partial_metrics.json", {"status": "bertscore_failed", "metrics": metrics, "timings": timings})
        logger.exception("BERTScore failed; no backbone/parameter fallback. Predictions and partial metrics were saved.")
        raise
    for row, score_value in zip(predictions, f1_values):
        row["bertscore_f1"] = score_value
        row["rouge_l_f1"] = rouge_l_f1(row["reference_tokens"], row["prediction_tokens"])
    write_jsonl(out / "test_predictions.jsonl", predictions)
    fields = ["sample_id", "split", "source", "reference", "prediction", "generated_length", "generated_steps",
              "ended_with_eos", "hit_length_limit", "reached_max_new_tokens", "rouge_l_f1", "bertscore_f1"]
    write_csv(out / "test_predictions.csv", [{key: row[key] for key in fields} for row in predictions], fields)
    timings["evaluation_wall_time_sec"] = time.perf_counter() - evaluation_started
    results = {"split": "test", "samples": len(predictions), "metrics": metrics, "timings": timings,
               "checkpoint_epoch": evaluation_config["checkpoint_epoch"],
               "checkpoint_validation": evaluation_config["checkpoint_validation"],
               "checkpoint_sha256": evaluation_config["checkpoint_sha256"],
               "empty_predictions": sum(not row["prediction_tokens"] for row in predictions),
               "length_limited_predictions": sum(row["hit_length_limit"] for row in predictions),
               "scales": {"bleu1": "0-100", "bleu2": "0-100", "bleu4": "0-100",
                          "rouge_l": "0-1", "bertscore_f1": "0-1"}}
    write_json(out / "test_metrics.json", results)
    write_csv(out / "test_metrics.csv", [{"samples": len(predictions), **metrics, **timings,
                                          "checkpoint_epoch": results["checkpoint_epoch"],
                                          "checkpoint_val_bleu4": results["checkpoint_validation"]["val_bleu4"],
                                          "checkpoint_val_loss": results["checkpoint_validation"]["val_loss"],
                                          "empty_predictions": results["empty_predictions"],
                                          "length_limited_predictions": results["length_limited_predictions"]}])
    logger.debug("Test results: %s", json.dumps(results, ensure_ascii=False, sort_keys=True, allow_nan=False))
    logger.info("Test | BLEU1=%.2f BLEU2=%.2f BLEU4=%.2f ROUGE-L=%.4f BERTScore-F1=%.4f",
                metrics["bleu1"], metrics["bleu2"], metrics["bleu4"], metrics["rouge_l"], metrics["bertscore_f1"])
    return out
