"""Full-validation model selection with compact, analysis-oriented output."""

import math
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .config import DEFAULTS, HYPERPARAMETER_KEYS
from .data import SPLIT_SIZES, DynamicCollator, TranslationDataset, create_preprocessing, load_raw_splits, write_json
from .inference import generate_predictions, validation_loss
from .metrics import bleu
from .models import build_model, parameter_counts
from .runtime import (HISTORY_FIELDS, PREDICTION_FIELDS, atomic_torch_save, make_logger,
                      new_directory, seed_everything, select_device, synchronize, worker_init, write_csv)


def make_loaders(datasets, source_vocab, target_vocab, config, device):
    common = {"collate_fn": DynamicCollator(source_vocab.pad, target_vocab.pad),
              "num_workers": config["num_workers"], "pin_memory": device.type == "cuda",
              "worker_init_fn": worker_init, "drop_last": False}
    training = DataLoader(datasets["train"], batch_size=config["batch_size"], shuffle=True,
                          generator=torch.Generator().manual_seed(config["seed"]), **common)
    validation = DataLoader(datasets["validation"], batch_size=config["eval_batch_size"], shuffle=False,
                            generator=torch.Generator().manual_seed(config["seed"] + 1), **common)
    return training, validation


def train_epoch(model, loader, optimizer, device, config, target_pad):
    model.train()
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    loss_sum, token_count = 0.0, 0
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
            raise FloatingPointError("Nonfinite training loss.")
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


def train(args):
    process_started = time.perf_counter()
    config = {key: getattr(args, key) for key in DEFAULTS}
    hyperparameters = {key: config[key] for key in HYPERPARAMETER_KEYS}
    device = select_device(config["gpus"])
    seed_everything(config["seed"], config["deterministic"])
    raw, _ = load_raw_splits(config["data_source"], config["data_dir"], config["cache_dir"],
                             config["dataset_revision"], splits=("train", "validation"))
    tokenizers, source_vocab, target_vocab = create_preprocessing(raw, config["min_freq"])
    datasets = {split: TranslationDataset(rows, tokenizers, source_vocab, target_vocab)
                for split, rows in raw.items()}
    data_statistics = {split: ds.statistics(source_vocab, target_vocab) for split, ds in datasets.items()}
    preprocessing = {"source_vocab": source_vocab.saved, "target_vocab": target_vocab.saved,
                     "tokenizers": tokenizers.state()}
    out = new_directory(config["output_root"])
    logger = make_logger(out)
    logger.info("Output: %s", out)
    write_json(out / "config.json", hyperparameters)
    model = build_model(config, source_vocab, target_vocab).to(device=device, dtype=torch.float32)
    counts = parameter_counts(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                 betas=(config["adam_beta1"], config["adam_beta2"]),
                                 eps=config["adam_eps"], weight_decay=config["weight_decay"])
    training_loader, validation_loader = make_loaders(datasets, source_vocab, target_vocab, config, device)
    history, fixed_samples = [], []
    best = {"epoch": 0, "val_bleu4": -1.0, "val_loss": None}
    bad_epochs, cumulative_train = 0, 0.0
    wall_started = time.perf_counter()
    setup_time = wall_started - process_started
    try:
        for epoch in range(1, config["epochs"] + 1):
            train_stats = train_epoch(model, training_loader, optimizer, device, config, target_vocab.pad)
            if train_stats["train_target_tokens"] != data_statistics["train"]["loss_target_tokens_including_eos"]:
                raise RuntimeError("Training must consume all effective target tokens.")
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
            generation_time = time.perf_counter() - started
            if len(predictions) != SPLIT_SIZES["validation"] or not all(math.isfinite(v) for v in (val_loss, val_bleu4)):
                raise RuntimeError("Incomplete or nonfinite validation results.")
            improved = (val_bleu4 > best["val_bleu4"] or
                        (val_bleu4 == best["val_bleu4"] and (best["val_loss"] is None or val_loss < best["val_loss"])))
            if improved:
                best = {"epoch": epoch, "val_bleu4": val_bleu4, "val_loss": val_loss}
                bad_epochs = 0
                # Only inference essentials: no optimizer, RNG, history or snapshots.
                atomic_torch_save(out / "best.pt", {"epoch": epoch, "val_loss": val_loss,
                                  "val_bleu4": val_bleu4, "config": hyperparameters,
                                  "model_state": model.state_dict(), **preprocessing})
                write_csv(out / "best_validation_predictions.csv", predictions, PREDICTION_FIELDS)
            else:
                bad_epochs += 1
            record = {"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"], **train_stats,
                      "val_loss": val_loss, "val_bleu4": val_bleu4, "val_loss_time_sec": val_loss_time,
                      "val_generation_bleu_time_sec": generation_time, "cumulative_train_time_sec": cumulative_train,
                      "best_epoch": best["epoch"], "best_val_bleu4": best["val_bleu4"], "best_val_loss": best["val_loss"],
                      "epochs_without_improvement": bad_epochs,
                      "val_mean_generated_length": sum(p["generated_length"] for p in predictions) / len(predictions),
                      "val_empty_predictions": sum(not p["prediction_tokens"] for p in predictions),
                      "val_length_limited_predictions": sum(p["hit_length_limit"] for p in predictions)}
            history.append(record)
            fixed_samples.extend({"epoch": epoch, **prediction}
                                 for prediction in predictions[:config["fixed_sample_count"]])
            write_csv(out / "history.csv", history, HISTORY_FIELDS)
            if config["fixed_sample_count"]:
                write_csv(out / "validation_samples.csv", fixed_samples, ["epoch", *PREDICTION_FIELDS])
            logger.info("Epoch %02d/%02d | loss=%.4f/%.4f BLEU4=%.2f | train=%.1fs | best=%.2f@%d%s",
                        epoch, config["epochs"], train_stats["train_loss"], val_loss, val_bleu4,
                        train_stats["train_time_sec"], best["val_bleu4"], best["epoch"], " *" if improved else "")
            if bad_epochs >= config["patience"]:
                break
    finally:
        # Preserve available analysis numbers even if an experiment is interrupted.
        write_json(out / "summary.json", {
            "best_epoch": best["epoch"], "best_val_bleu4": best["val_bleu4"], "best_val_loss": best["val_loss"],
            "epochs_completed": len(history), "early_stopped": int(bad_epochs >= config["patience"]),
            "train_time_sec": cumulative_train, "training_wall_time_sec": time.perf_counter() - wall_started,
            "process_wall_time_sec": time.perf_counter() - process_started, "setup_time_sec": setup_time,
            "val_loss_time_sec": sum(r["val_loss_time_sec"] for r in history),
            "val_generation_bleu_time_sec": sum(r["val_generation_bleu_time_sec"] for r in history),
            "parameter_counts": counts, "data_statistics": data_statistics,
        })
    if args.plot:
        from .plotting import plot_history

        plot_history(out / "history.csv")
    logger.info("Best epoch=%d | BLEU4=%.2f | train=%.1fs", best["epoch"], best["val_bleu4"], cumulative_train)
    return out
