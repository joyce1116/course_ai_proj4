"""Full-validation model selection and resumable, epoch-boundary FP32 training."""

import json
import math
import shutil
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .config import DEFAULTS, validate_config
from .data import (DynamicCollator, SPLIT_SIZES, TranslationDataset, content_hash, create_artifacts,
                   load_raw_splits, restore_artifacts, save_artifacts, write_json, write_jsonl)
from .inference import generate_predictions, validation_loss
from .metrics import TextProcessor, bleu
from .models import build_model, parameter_counts
from .plotting import plot_history
from .runtime import (HISTORY_FIELDS, atomic_copy, atomic_torch_save, dependency_versions, file_hash, load_checkpoint,
                      make_logger, new_directory, restore_rng, rng_state, seed_everything,
                      select_device, synchronize, worker_init, write_csv)


def make_loaders(datasets, source_vocab, target_vocab, config, device, train_generator):
    common = {"collate_fn": DynamicCollator(source_vocab.pad, target_vocab.pad),
              "num_workers": config["num_workers"], "pin_memory": device.type == "cuda",
              "worker_init_fn": worker_init, "drop_last": False}
    training = DataLoader(datasets["train"], batch_size=config["batch_size"], shuffle=True,
                          generator=train_generator, **common)
    # A separate RNG prevents iterator creation during validation from changing
    # dropout/scheduled-sampling RNG or the next training shuffle.
    val_generator = torch.Generator().manual_seed(config["seed"] + 1)
    validation = DataLoader(datasets["validation"], batch_size=config["eval_batch_size"], shuffle=False,
                            generator=val_generator, **common)
    return training, validation


def train_epoch(model, loader, optimizer, device, config, target_pad):
    model.train()
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    loss_sum = 0.0
    token_count = 0
    norm_sum, norm_max, batches = 0.0, 0.0, 0
    for batch in loader:
        source = batch["source"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        labels = target[:, 1:]
        effective_tokens = labels.ne(target_pad).sum().item()
        optimizer.zero_grad(set_to_none=True)
        logits = model(source, batch["source_lengths"], target[:, :-1], config["teacher_forcing_ratio"])
        summed_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                                      ignore_index=target_pad, reduction="sum")
        loss = summed_loss / effective_tokens
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Nonfinite training loss; stopping without replacing the last checkpoint.")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"],
                                              error_if_nonfinite=True).item()
        optimizer.step()
        loss_sum += summed_loss.item()
        token_count += effective_tokens
        norm_sum += norm
        norm_max = max(norm_max, norm)
        batches += 1
    synchronize(device)
    elapsed = time.perf_counter() - started
    return {
        "train_loss": loss_sum / token_count, "train_time_sec": elapsed,
        "train_target_tokens": token_count, "train_tokens_per_sec": token_count / elapsed,
        "train_peak_memory_allocated_mib": torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.type == "cuda" else 0.0,
        "train_peak_memory_reserved_mib": torch.cuda.max_memory_reserved(device) / 2 ** 20 if device.type == "cuda" else 0.0,
        "grad_norm_before_clip_mean": norm_sum / batches, "grad_norm_before_clip_max": norm_max,
    }


def _resolve_resume(args):
    supplied = {k: getattr(args, k) for k in DEFAULTS}
    if not args.resume:
        return supplied, None, None
    previous = load_checkpoint(args.resume)
    if previous.get("kind") != "last":
        raise ValueError("--resume must point to last.pt, not best.pt.")
    if content_hash(previous["artifacts"]) != previous["preprocessing_sha256"]:
        raise ValueError("Checkpoint preprocessing fingerprint is invalid.")
    config = dict(previous["config"])
    mutable = {"data_source", "data_dir", "cache_dir", "dataset_revision", "offline",
               "output_root", "run_name", "gpus", "epochs"}
    for key in args.explicit_keys & set(DEFAULTS):
        if key not in mutable and supplied[key] != config[key]:
            raise ValueError(f"Cannot change {key} during resume: {config[key]} -> {supplied[key]}. Start a new run.")
    for key in mutable:
        if key in args.explicit_keys or key in {"gpus", "cache_dir", "offline", "output_root", "run_name"}:
            config[key] = supplied[key]
    # GPU visibility/cache environment was already set by the entry point.
    best_path = Path(args.resume).resolve().parent / previous["best_checkpoint_file"]
    if not best_path.is_file() or file_hash(best_path) != previous["best_checkpoint_sha256"]:
        raise ValueError("Resume requires the matching saved best checkpoint snapshot (missing or SHA256 mismatch). "
                         "Keep the complete run directory when moving checkpoints.")
    if config["epochs"] <= previous["epoch"]:
        raise ValueError(f"Already completed epoch {previous['epoch']}; increase --epochs (total target epochs).")
    validate_config(config)
    return config, previous, best_path


def _save_prediction_files(directory, predictions):
    write_jsonl(Path(directory) / "best_validation_predictions.jsonl", predictions)
    fields = ["sample_id", "split", "source", "reference", "prediction", "generated_length",
              "generated_steps", "ended_with_eos", "hit_length_limit", "reached_max_new_tokens"]
    write_csv(Path(directory) / "best_validation_predictions.csv",
              [{k: p[k] for k in fields} for p in predictions], fields)


def train(args):
    process_started = time.perf_counter()
    config, previous, previous_best_path = _resolve_resume(args)
    device = select_device(config["gpus"])
    seed_everything(config["seed"], config["deterministic"])
    # Never load test data during fitting or validation/model selection.
    data_started = time.perf_counter()
    raw, provenance = load_raw_splits(config["data_source"], config["data_dir"], config["cache_dir"],
                                     config["dataset_revision"], splits=("train", "validation"))
    if previous:
        artifacts = previous["artifacts"]
        if provenance["splits"] != artifacts["data_provenance"]["splits"]:
            raise ValueError("Resume dataset content/order differs from the saved train/validation data.")
        tokenizers, source_vocab, target_vocab = restore_artifacts(artifacts)
    else:
        artifacts, tokenizers, source_vocab, target_vocab = create_artifacts(raw, config["min_freq"], provenance)
    datasets = {s: TranslationDataset(rows, tokenizers, source_vocab, target_vocab) for s, rows in raw.items()}
    statistics = {s: ds.statistics(source_vocab, target_vocab) for s, ds in datasets.items()}
    if previous and statistics != artifacts["statistics"]:
        raise ValueError("Resume tokenization/statistics differs from the saved run.")
    artifacts["statistics"] = statistics
    data_setup_time = time.perf_counter() - data_started

    out = new_directory(config["output_root"], config["run_name"])
    logger = make_logger(out, "train.log")
    logger.info("Run directory: %s", out)
    logger.debug("Device: %s (physical GPU selection: %s)", device, config["gpus"])
    logger.debug("Configuration: %s", json.dumps(config, ensure_ascii=False, sort_keys=True))
    save_artifacts(out / "artifacts", artifacts)
    write_json(out / "config.json", config)
    write_json(out / "metric_settings.json", TextProcessor(tokenizers).settings())
    versions = dependency_versions(device)
    write_json(out / "dependencies.json", versions)
    write_json(out / "timing_definitions.json", {
        "train_time_sec": "synchronized train loop wall time; includes batches, transfers, forward/backward, clipping and optimizer; excludes validation, IO checkpoints, plots, dataset setup and test",
        "train_target_tokens": "non-PAD labels after shifting target; EOS included, initial BOS excluded",
        "train_tokens_per_sec": "train_target_tokens / train_time_sec",
        "train_peak_memory": "CUDA allocator peak during the train loop; includes model/optimizer; MiB; CPU reports 0",
        "grad_norm": "L2 norm returned by clip_grad_norm_ before clipping; arithmetic mean/max across batches",
        "val_generation_bleu_time_sec": "full autoregressive validation, transfers, text reconstruction, tokenization and corpus BLEU-4",
        "training_wall_time_sec_this_session": "epoch loop through final checkpoints/plots/summary preparation; includes validation, logging and checkpoint IO, excludes data setup and final test",
        "process_wall_time_sec_this_session": "entire train function up to summary; includes loading/downloading/setup",
        "resume": "completed epoch boundary only; cumulative pure training seconds are exact sums of saved epoch rows",
        "cumulative_training_wall_sec": "previous session time recorded up to its last checkpoint snapshot plus this session's loop wall time; downtime is excluded; an interrupted session's tail after the snapshot is not recoverable",
    })
    model = build_model(config, source_vocab, target_vocab).to(device=device, dtype=torch.float32)
    counts = parameter_counts(model)
    write_json(out / "parameter_counts.json", counts)
    (out / "model.txt").write_text(str(model) + "\n", encoding="utf-8")
    logger.info("Device: %s | Trainable parameters: %s", device, format(counts["total_trainable"], ","))
    logger.debug("Trainable parameters: %s", json.dumps(counts, ensure_ascii=False))
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                 betas=(config["adam_beta1"], config["adam_beta2"]),
                                 eps=config["adam_eps"], weight_decay=config["weight_decay"])
    train_generator = torch.Generator().manual_seed(config["seed"])
    training_loader, validation_loader = make_loaders(datasets, source_vocab, target_vocab,
                                                     config, device, train_generator)
    history, fixed_history, best_predictions = [], [], []
    best = {"epoch": 0, "val_bleu4": -1.0, "val_loss": None}
    start_epoch, bad_epochs, cumulative_train = 1, 0, 0.0
    best_sha256 = None
    best_checkpoint_file = None
    previous_wall_until_checkpoint = 0.0
    if previous:
        model.load_state_dict(previous["model_state"])
        optimizer.load_state_dict(previous["optimizer_state"])
        history = list(previous["history"])
        fixed_history = list(previous["fixed_sample_history"])
        best_predictions = previous["best_validation_predictions"]
        best = dict(previous["best"])
        start_epoch = previous["epoch"] + 1
        bad_epochs = previous["epochs_without_improvement"]
        cumulative_train = previous["cumulative_train_time_sec"]
        shutil.copyfile(previous_best_path, out / "best.pt")
        best_checkpoint_file = "checkpoints/best_resumed.pt"
        (out / "checkpoints").mkdir(exist_ok=True)
        shutil.copyfile(previous_best_path, out / best_checkpoint_file)
        best_sha256 = file_hash(out / "best.pt")
        previous_wall_until_checkpoint = previous["cumulative_training_wall_sec_until_snapshot"]
        write_csv(out / "history.csv", history, HISTORY_FIELDS)
        _save_prediction_files(out, best_predictions)
        for record in fixed_history:
            write_jsonl(out / "samples" / f"epoch_{record['epoch']:04d}.jsonl", record["predictions"])
        write_json(out / "resume.json", {"from": str(Path(args.resume).resolve()),
                                         "checkpoint_sha256": file_hash(args.resume),
                                         "last_completed_epoch": previous["epoch"],
                                         "original_config": previous["config"],
                                         "original_dependencies": previous["dependencies"],
                                         "current_data_provenance": provenance})
        restore_rng(previous["rng_state"], train_generator, device)
        logger.info("Resuming after epoch %d; %d consecutive epochs without improvement.", start_epoch - 1, bad_epochs)

    setup_time = time.perf_counter() - process_started
    wall_started = time.perf_counter()
    stopping_reason = "epochs_completed"
    last_epoch = start_epoch - 1
    try:
        for epoch in range(start_epoch, config["epochs"] + 1):
            if bad_epochs >= config["patience"]:
                stopping_reason = "early_stopping"
                break
            train_stats = train_epoch(model, training_loader, optimizer, device, config, target_vocab.pad)
            if train_stats["train_target_tokens"] != statistics["train"]["loss_target_tokens_including_eos"]:
                raise RuntimeError("Training did not consume all effective target tokens.")
            cumulative_train += train_stats["train_time_sec"]
            synchronize(device)
            started = time.perf_counter()
            val_loss = validation_loss(model, validation_loader, device, target_vocab.pad)
            synchronize(device)
            val_loss_time = time.perf_counter() - started
            synchronize(device)
            started = time.perf_counter()
            predictions = generate_predictions(model, validation_loader, device, target_vocab,
                                                tokenizers, config["max_new_tokens"])
            val_bleu4 = bleu(predictions, 4)
            synchronize(device)
            val_generation_time = time.perf_counter() - started
            if len(predictions) != SPLIT_SIZES["validation"] or not all(math.isfinite(v) for v in (val_loss, val_bleu4)):
                raise RuntimeError("Incomplete or nonfinite validation results.")
            improved = (val_bleu4 > best["val_bleu4"] or
                        (val_bleu4 == best["val_bleu4"] and (best["val_loss"] is None or val_loss < best["val_loss"])))
            if improved:
                best = {"epoch": epoch, "val_bleu4": val_bleu4, "val_loss": val_loss}
                best_predictions = predictions
                bad_epochs = 0
            else:
                bad_epochs += 1
            record = {"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"],
                      **train_stats, "val_loss": val_loss, "val_bleu4": val_bleu4,
                      "val_loss_time_sec": val_loss_time, "val_generation_bleu_time_sec": val_generation_time,
                      "cumulative_train_time_sec": cumulative_train, "best_epoch": best["epoch"],
                      "best_val_bleu4": best["val_bleu4"], "best_val_loss": best["val_loss"],
                      "epochs_without_improvement": bad_epochs}
            history.append(record)
            fixed = {"epoch": epoch, "predictions": predictions[:config["fixed_sample_count"]]}
            fixed_history.append(fixed)
            write_jsonl(out / "samples" / f"epoch_{epoch:04d}.jsonl", fixed["predictions"])
            payload = {
                "schema_version": 1, "kind": "last", "epoch": epoch,
                "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                "best": best, "epochs_without_improvement": bad_epochs, "config": config,
                "rng_state": rng_state(train_generator), "artifacts": artifacts,
                "preprocessing_sha256": content_hash(artifacts), "dependencies": versions,
                "history": history, "fixed_sample_history": fixed_history,
                "best_validation_predictions": best_predictions,
                "cumulative_train_time_sec": cumulative_train,
            }
            if improved:
                # A unique snapshot keeps the preceding last.pt recoverable if
                # interrupted while committing a newly improved best model.
                best_checkpoint_file = f"checkpoints/best_epoch_{epoch:04d}.pt"
                (out / "checkpoints").mkdir(exist_ok=True)
                atomic_torch_save(out / best_checkpoint_file, {**payload, "kind": "best"})
                atomic_copy(out / best_checkpoint_file, out / "best.pt")
                best_sha256 = file_hash(out / "best.pt")
                _save_prediction_files(out, best_predictions)
            payload["best_checkpoint_sha256"] = best_sha256
            payload["best_checkpoint_file"] = best_checkpoint_file
            payload["cumulative_training_wall_sec_until_snapshot"] = (
                previous_wall_until_checkpoint + time.perf_counter() - wall_started)
            atomic_torch_save(out / "last.pt", payload)
            # last.pt is the authoritative commit point. History in it can repair
            # a CSV interrupted between these writes on the next --resume.
            write_csv(out / "history.csv", history, HISTORY_FIELDS)
            logger.debug("Epoch record: %s", json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False))
            logger.info(
                "Epoch %02d/%02d | train_loss=%.4f val_loss=%.4f BLEU4=%.2f | train=%.1fs | best=%.2f@%d%s",
                epoch, config["epochs"], train_stats["train_loss"], val_loss, val_bleu4,
                train_stats["train_time_sec"], best["val_bleu4"], best["epoch"], " *" if improved else "",
            )
            last_epoch = epoch
            if bad_epochs >= config["patience"]:
                stopping_reason = "early_stopping"
                logger.info("Early stopping: %d consecutive epochs without validation improvement.", bad_epochs)
                break
    except BaseException:
        write_json(out / "interrupted_summary.json", {
            "last_committed_epoch": last_epoch,
            "training_wall_time_sec_this_session": time.perf_counter() - wall_started,
            "process_wall_time_sec_this_session": time.perf_counter() - process_started,
            "setup_time_sec_this_session": setup_time,
            "resume_from": str(out / "last.pt") if (out / "last.pt").exists() else None,
        })
        logger.exception("Training interrupted. Resume the most recent fully saved last.pt; the partial epoch is discarded.")
        raise
    # Resume of an already early-stopped run does not silently train more epochs.
    if last_epoch == start_epoch - 1 and previous:
        # Preserve a terminal early-stopped state while keeping its best pointer
        # valid in the new output directory.
        terminal = {**previous, "config": config, "best_checkpoint_file": best_checkpoint_file,
                    "best_checkpoint_sha256": best_sha256}
        atomic_torch_save(out / "last.pt", terminal)
    plot_directory = plot_history(out / "history.csv")
    summary = {"output_directory": str(out), "best": best, "last_epoch": last_epoch,
               "stopping_reason": stopping_reason, "epochs_this_session": last_epoch - start_epoch + 1,
               "cumulative_train_time_sec": cumulative_train,
               "training_wall_time_sec_this_session": time.perf_counter() - wall_started,
               "cumulative_training_wall_sec": previous_wall_until_checkpoint + time.perf_counter() - wall_started,
               "process_wall_time_sec_this_session": time.perf_counter() - process_started,
               "setup_time_sec_this_session": setup_time, "data_loading_preprocessing_time_sec": data_setup_time,
               "train_time_sec_this_session": sum(r["train_time_sec"] for r in history if r["epoch"] >= start_epoch),
               "total_val_loss_time_sec_all_epochs": sum(r["val_loss_time_sec"] for r in history),
               "total_val_generation_bleu_time_sec_all_epochs": sum(r["val_generation_bleu_time_sec"] for r in history),
               "parameter_counts": counts, "plots": str(plot_directory),
               "test_evaluated": False, "bertscore_computed": False}
    write_json(out / "summary.json", summary)
    logger.debug("Training summary: %s", json.dumps(summary, ensure_ascii=False, sort_keys=True))
    logger.info("Finished | best_epoch=%d BLEU4=%.2f | total_train=%.1fs wall=%.1fs",
                best["epoch"], best["val_bleu4"], cumulative_train, summary["training_wall_time_sec_this_session"])
    logger.info("Best checkpoint: %s", out / "best.pt")
    return out
