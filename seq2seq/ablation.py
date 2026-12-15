"""Four-structure experiment orchestration; no test data is used by fitting."""

import csv
import gc
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from .config import DEFAULTS, HYPERPARAMETER_KEYS, normalize_kernel_sizes
from .data import SPLIT_SIZES, write_csv, write_json, write_jsonl
from .evaluation import BertScoreEvaluator, generate_split, lexical_metric, load_selected_model, load_split
from .runtime import atomic_torch_save, load_checkpoint, select_device
from .search import LEAN_FIELDS
from .training import fit_epochs, model_payload, prepare_experiment, prepare_training_data


VARIANTS = ("standard", "local", "relative", "local_relative")
SUMMARY_FIELDS = ["variant", "parameter_count", "best_epoch", "total_train_time_sec", "val_loss",
                  "val_bleu1", "val_bleu2", "val_bleu4", "val_rouge_l", "test_bleu1", "test_bleu2",
                  "test_bleu4", "test_rouge_l", "test_bertscore_f1"]
PREDICTION_FIELDS = ["variant", "split", "sample_id", "source", "reference", "prediction", "reference_tokens",
                     "prediction_tokens", "source_length", "generated_length", "generated_steps", "ended_with_eos",
                     "hit_length_limit", "reached_max_new_tokens", "reference_metric_text"]
COMPLETE = {"completed", "early_stopped"}


def read_csv(path):
    if not Path(path).exists():
        return []
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_predictions(root):
    path = Path(root) / "predictions.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def save_predictions(root, rows):
    path = Path(root) / "predictions.jsonl"
    order = {variant: index for index, variant in enumerate(VARIANTS)}
    rows = sorted(rows, key=lambda row: (order[row["variant"]], row["split"] != "validation", row["sample_id"]))
    keys = [(row["variant"], row["split"], row["sample_id"]) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate prediction sample keys.")
    temporary = path.with_suffix(".jsonl.tmp")
    try:
        write_jsonl(temporary, [{key: row[key] for key in PREDICTION_FIELDS} for row in rows])
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _same_config(left, right):
    for key in (*HYPERPARAMETER_KEYS, "data_source", "data_dir", "dataset_revision"):
        a, b = left.get(key, DEFAULTS.get(key)), right.get(key, DEFAULTS.get(key))
        if key == "local_kernel_sizes":
            a, b = normalize_kernel_sizes(a), normalize_kernel_sizes(b)
        if a != b:
            return False
    return True


def _release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Experiment:
    def __init__(self, root, config, stage):
        self.root, self.config = Path(root), config
        path = self.root / "experiment_config.json"
        if path.exists():
            self.meta = json.loads(path.read_text(encoding="utf-8"))
            if self.meta["variants"] != list(VARIANTS) or not _same_config(self.meta["config"], config):
                raise ValueError("This run directory belongs to a different ablation configuration.")
        else:
            if stage not in ("train", "all"):
                raise ValueError("Create this run with --stage train or all first.")
            if self.root.exists() and any(self.root.iterdir()):
                raise FileExistsError("Use an empty --run-dir for a new ablation; existing results are never imported.")
            self.root.mkdir(parents=True, exist_ok=True)
            self.meta = {"config": config, "variants": list(VARIANTS)}
            self.save_meta()
        existing = {row["variant"]: row for row in read_csv(self.root / "ablation_summary.csv")}
        self.summary = {variant: {"variant": variant, **existing.get(variant, {})} for variant in VARIANTS}

    def save_meta(self):
        path = self.root / "experiment_config.json"
        temporary = path.with_suffix(".json.tmp")
        try:
            write_json(temporary, self.meta)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def save_summary(self):
        write_csv(self.root / "ablation_summary.csv", [self.summary[v] for v in VARIANTS], SUMMARY_FIELDS)

    def error(self, key, exc=None):
        errors = self.meta.setdefault("scoring_errors", {})
        if exc is None:
            errors.pop(key, None)
        else:
            errors[key] = f"{type(exc).__name__}: {exc}"
            print(f"{key}: {errors[key]}", flush=True)
        self.save_meta()

    def config_for(self, variant):
        return {**self.config, "encoder_variant": variant}

    def completed(self, variant, *, required=False):
        directory = self.root / variant
        history = read_csv(directory / "history.csv")
        valid = bool(history) and all(row.get("run_status") in COMPLETE for row in history)
        if not valid:
            if required:
                raise ValueError(f"{variant} has not completed validation-based model selection. Test evaluation is blocked.")
            return None
        if [int(row["epoch"]) for row in history] != list(range(1, len(history) + 1)):
            raise ValueError(f"{variant} has incomplete epoch records.")
        checkpoint = load_checkpoint(directory / "best.pt")
        if not _same_config(checkpoint["config"], self.config_for(variant)):
            raise ValueError(f"{variant}/best.pt uses a different configuration.")
        best = min(history, key=lambda row: (-float(row["val_bleu4"]), float(row["val_loss"]), int(row["epoch"])))
        if (checkpoint["epoch"] != int(best["epoch"]) or checkpoint["val_bleu4"] != float(best["val_bleu4"])
                or checkpoint["val_loss"] != float(best["val_loss"])):
            raise ValueError(f"{variant}/best.pt does not match the best validation epoch.")
        return checkpoint

    def require_all_selected(self):
        preprocessing = None
        for variant in VARIANTS:
            checkpoint = self.completed(variant, required=True)
            current = (checkpoint["source_vocab"], checkpoint["target_vocab"], checkpoint["tokenizers"].get("spacy_version"))
            if preprocessing is not None and current != preprocessing:
                raise ValueError("The four ablation models must use identical vocabularies and tokenizer versions.")
            preprocessing = current
            del checkpoint

    def update_training(self, variant, checkpoint, history):
        self.summary[variant].update(parameter_count=checkpoint["parameter_counts"]["total_trainable"],
                                     best_epoch=checkpoint["epoch"], val_loss=checkpoint["val_loss"],
                                     total_train_time_sec=sum(float(row["train_time_sec"]) for row in history))
        self.save_summary()


def _train_one(experiment, variant, prepared):
    config = experiment.config_for(variant)
    directory = experiment.root / variant
    directory.mkdir(exist_ok=True)
    # An interrupted group is restarted, never warm-started from its partial best.
    (directory / "best.pt").unlink(missing_ok=True)
    history, status, error = [], "running", ""
    def save_history():
        rows = [{**row, "run_status": status, "error_message": error} for row in history]
        write_csv(directory / "history.csv", rows or [{"epoch": 0, "run_status": status, "error_message": error}], LEAN_FIELDS)
    save_history()
    try:
        model, optimizer, loaders, datasets, tokenizers, source, target, device, counts = prepare_experiment(config, prepared=prepared)
        for result in fit_epochs(model, optimizer, loaders, datasets, tokenizers, source, target, device, config):
            history.append(result)
            if result["improved"]:
                payload = model_payload(model, config, source, target, tokenizers,
                                        VARIANTS.index(variant) + 1, result["best"], counts)
                payload["config"].update({key: config[key] for key in ("data_source", "data_dir", "dataset_revision")})
                atomic_torch_save(directory / "best.pt", payload)
                del payload
            save_history()
            print(f"{variant} | epoch {result['epoch']:02d} | loss={result['train_loss']:.4f}/{result['val_loss']:.4f} | BLEU4={result['val_bleu4']:.2f}", flush=True)
        if not history:
            raise RuntimeError("No completed epochs.")
        status = "early_stopped" if history[-1]["early_stopped"] else "completed"
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save_history()


def train_variants(experiment, variants):
    pending = []
    for variant in variants:
        checkpoint = experiment.completed(variant)
        if checkpoint is None:
            pending.append(variant)
        else:
            experiment.update_training(variant, checkpoint, read_csv(experiment.root / variant / "history.csv"))
            print(f"{variant}: already completed.", flush=True)
        del checkpoint
    if not pending:
        return
    if any(row["split"] == "test" for row in read_predictions(experiment.root)):
        raise ValueError("Test predictions already exist. Start a new run directory to train new weights.")
    prepared = prepare_training_data(experiment.config)
    for variant in pending:
        try:
            _train_one(experiment, variant, prepared)
            checkpoint = experiment.completed(variant, required=True)
            experiment.update_training(variant, checkpoint, read_csv(experiment.root / variant / "history.csv"))
            del checkpoint
        finally:
            _release()


def _prediction_group(rows, variant, split):
    group = sorted([row for row in rows if row["variant"] == variant and row["split"] == split], key=lambda row: row["sample_id"])
    return group if [row["sample_id"] for row in group] == list(range(SPLIT_SIZES[split])) else []


def _checkpoint_stamp(checkpoint):
    return {key: checkpoint[key] for key in ("epoch", "val_loss", "val_bleu4")}


def evaluate_variants(experiment, variants, metrics, *, metrics_only=False):
    # This gate runs BEFORE loading any test data, generating test predictions,
    # creating BERTScore, or reading test scores for this evaluation stage.
    experiment.require_all_selected()
    predictions = read_predictions(experiment.root)
    cache = experiment.meta.setdefault("prediction_checkpoints", {})
    success = True
    shared_args = {key: experiment.config[key] for key in ("gpus", "data_source", "data_dir", "cache_dir", "dataset_revision")}
    # Validate every requested best checkpoint on validation before ANY test generation.
    for split in ("validation", "test"):
        for variant in variants:
            checkpoint = experiment.completed(variant, required=True)
            if split == "validation":
                experiment.update_training(variant, checkpoint, read_csv(experiment.root / variant / "history.csv"))
            stamp = _checkpoint_stamp(checkpoint)
            group = _prediction_group(predictions, variant, split)
            cached = cache.get(variant, {}).get(split) == stamp
            if not group or not cached:
                if metrics_only:
                    raise ValueError(f"Missing/stale {variant}/{split} predictions. Run evaluate without --metrics-only first.")
                args = SimpleNamespace(**shared_args, checkpoint=experiment.root / variant / "best.pt")
                loaded = load_selected_model(args)
                _, model, device, tokenizers, source, target = loaded
                dataset = load_split(args, split, tokenizers, source, target)
                group, _ = generate_split(model, dataset, source, target, tokenizers, device,
                                          checkpoint["config"]["eval_batch_size"], checkpoint["config"]["max_new_tokens"],
                                          checkpoint["config"]["seed"])
                group = [{"variant": variant, **row} for row in group]
                predictions = [row for row in predictions if (row["variant"], row["split"]) != (variant, split)] + group
                save_predictions(experiment.root, predictions)  # always before scoring
                cache.setdefault(variant, {})[split] = stamp
                experiment.save_meta()
                del loaded, model, dataset, tokenizers, source, target, device
                _release()
            if split == "validation":
                actual = lexical_metric(group, "bleu4")
                if not math.isclose(actual, checkpoint["val_bleu4"], rel_tol=1e-6, abs_tol=1e-5):
                    raise ValueError(f"{variant} validation BLEU4={actual} differs from best.pt={checkpoint['val_bleu4']}; test evaluation is blocked.")
                experiment.summary[variant]["val_loss"] = checkpoint["val_loss"]
                experiment.summary[variant]["val_bleu4"] = actual
            for name in ("bleu1", "bleu2", "bleu4", "rouge_l"):
                if name not in metrics:
                    continue
                key = f"{variant}/{split}/{name}"
                try:
                    experiment.summary[variant][("val_" if split == "validation" else "test_") + name] = lexical_metric(group, name)
                    experiment.error(key)
                except Exception as exc:
                    experiment.summary[variant][("val_" if split == "validation" else "test_") + name] = ""
                    experiment.error(key, exc)
                    success = False
            experiment.save_summary()
            print(f"{variant}: {split} predictions and requested lexical metrics saved.", flush=True)
            del checkpoint
    if "bertscore_f1" in metrics:
        scorer = BertScoreEvaluator(select_device(experiment.config["gpus"]))
        try:
            for variant in variants:
                group = _prediction_group(predictions, variant, "test")
                try:
                    experiment.summary[variant]["test_bertscore_f1"] = scorer.score(group)
                    experiment.error(f"{variant}/test/bertscore_f1")
                except Exception as exc:
                    experiment.summary[variant]["test_bertscore_f1"] = ""
                    experiment.error(f"{variant}/test/bertscore_f1", exc)
                    success = False
                experiment.save_summary()
                value = experiment.summary[variant]["test_bertscore_f1"]
                print(f"{variant}: test BERTScore-F1={value if value != '' else 'missing'}", flush=True)
        finally:
            del scorer
            _release()
    return success


def visualize_variants(experiment, variants):
    from .plotting import plot_ablation
    from .transformer.visualization import export_ablation_diagnostics

    rows = read_predictions(experiment.root)
    for variant in variants:
        checkpoint = experiment.completed(variant, required=True)
        for split in ("validation", "test"):
            if (not _prediction_group(rows, variant, split)
                    or experiment.meta.get("prediction_checkpoints", {}).get(variant, {}).get(split) != _checkpoint_stamp(checkpoint)):
                raise ValueError(f"Run --stage evaluate before visualize; current {variant}/{split} predictions are required.")
    export_ablation_diagnostics(experiment.root, experiment.config, variants, rows)
    plot_ablation(experiment.root, variants)


def run_ablation(args, config):
    experiment = Experiment(args.run_dir, config, args.stage)
    print(f"Ablation: {experiment.root}", flush=True)
    success = True
    if args.stage in ("all", "train"):
        train_variants(experiment, args.variants)
    if args.stage in ("all", "evaluate"):
        success = evaluate_variants(experiment, args.variants, args.metrics, metrics_only=args.metrics_only)
    if args.stage in ("all", "visualize"):
        visualize_variants(experiment, args.variants)
    return 0 if success else 1
