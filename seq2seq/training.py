"""Shared fit loop. Diagnostics are opt-in and excluded from validation timing."""

import math
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .config import DEFAULTS, HYPERPARAMETER_KEYS
from .data import SPLIT_SIZES, DynamicCollator, TranslationDataset, create_preprocessing, load_raw_splits
from .inference import generate_predictions, sample_trace, validation_loss
from .metrics import bleu
from .models import build_model, parameter_counts
from .runtime import seed_everything, select_device, synchronize, worker_init


def is_better(bleu4, loss, best):
    return best is None or bleu4 > best["val_bleu4"] or (bleu4 == best["val_bleu4"] and loss < best["val_loss"])


def make_loaders(datasets, source_vocab, target_vocab, config, device):
    common = {"collate_fn": DynamicCollator(source_vocab.pad, target_vocab.pad),
              "num_workers": config["num_workers"], "pin_memory": device.type == "cuda",
              "worker_init_fn": worker_init, "drop_last": False}
    return (DataLoader(datasets["train"], batch_size=config["batch_size"], shuffle=True,
                       generator=torch.Generator().manual_seed(config["seed"]), **common),
            DataLoader(datasets["validation"], batch_size=config["eval_batch_size"], shuffle=False,
                       generator=torch.Generator().manual_seed(config["seed"] + 1), **common))


def prepare_training_data(config):
    raw, _ = load_raw_splits(config["data_source"], config["data_dir"], config["cache_dir"],
                             config["dataset_revision"], splits=("train", "validation"))
    tokenizers, source_vocab, target_vocab = create_preprocessing(raw, config["min_freq"])
    datasets = {split: TranslationDataset(rows, tokenizers, source_vocab, target_vocab) for split, rows in raw.items()}
    return datasets, tokenizers, source_vocab, target_vocab


def prepare_experiment(config, *, prepared=None):
    device = select_device(config["gpus"])
    seed_everything(config["seed"], config["deterministic"])
    datasets, tokenizers, source_vocab, target_vocab = prepared or prepare_training_data(config)
    model = build_model(config, source_vocab, target_vocab).to(device=device, dtype=torch.float32)
    counts = parameter_counts(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                 betas=(config["adam_beta1"], config["adam_beta2"]),
                                 eps=config["adam_eps"], weight_decay=config["weight_decay"])
    loaders = make_loaders(datasets, source_vocab, target_vocab, config, device)
    return model, optimizer, loaders, datasets, tokenizers, source_vocab, target_vocab, device, counts


def _layer_groups(model):
    groups = {}
    for side in ("encoder", "decoder"):
        module = getattr(model, side)
        if isinstance(module, torch.nn.LSTM):
            groups[side] = [[p for name, p in module.named_parameters() if name.rsplit("_l", 1)[-1] == str(layer)]
                            for layer in range(module.num_layers)]
        else:
            groups[side] = [list(layer.parameters()) for layer in module.layers]
    return groups


def _gradient_norm(parameters):
    norms = [p.grad.detach().norm(2) for p in parameters if p.grad is not None]
    return torch.stack(norms).norm(2).item() if norms else 0.0


def train_epoch(model, loader, optimizer, device, config, target_pad, *, record_diagnostics=False,
                record_costs=False, record_grad_norm=False):
    model.train()
    groups = _layer_groups(model) if record_diagnostics else {}
    sums = {side: [0.0] * len(layers) for side, layers in groups.items()}
    norm_sum, norm_max, batches = 0.0, 0.0, 0
    loss_sum, token_count = 0.0, 0
    synchronize(device)
    if record_costs and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for batch in loader:
        source = batch["source"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        labels = target[:, 1:]
        effective_tokens = labels.ne(target_pad).sum().item()
        optimizer.zero_grad(set_to_none=True)
        logits = model(source, batch["source_lengths"], target[:, :-1], config["teacher_forcing_ratio"])
        summed = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                                 ignore_index=target_pad, reduction="sum")
        loss = summed / effective_tokens
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Nonfinite training loss.")
        loss.backward()
        # Layer norms are measured BEFORE the global clip modifies any gradient.
        if record_diagnostics:
            for side, layers in groups.items():
                for index, parameters in enumerate(layers):
                    sums[side][index] += _gradient_norm(parameters)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"], error_if_nonfinite=True)
        if record_diagnostics or record_grad_norm:
            value = norm.item()
            norm_sum += value
            norm_max = max(norm_max, value)
        optimizer.step()
        loss_sum += summed.item()
        token_count += effective_tokens
        batches += 1
    synchronize(device)
    stats = {"train_loss": loss_sum / token_count, "train_time_sec": time.perf_counter() - started,
             "train_target_tokens": token_count}
    if record_grad_norm:
        # Unweighted mean and maximum of the per-batch global L2 norm returned
        # by clip_grad_norm_: these values describe gradients BEFORE clipping.
        stats.update(grad_norm_before_clip_mean=norm_sum / batches, grad_norm_before_clip_max=norm_max)
    if record_diagnostics:
        stats["grad_stats"] = {"global_mean": norm_sum / batches, "global_max": norm_max,
                               **{side + "_layers": [value / batches for value in values] for side, values in sums.items()}}
    if record_costs:
        stats.update(train_tokens_per_sec=token_count / stats["train_time_sec"],
                     train_peak_memory_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0,
                     train_peak_memory_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20 if device.type == "cuda" else 0)
    return stats


def validation_epoch(model, loader, device, target_vocab, tokenizers, max_new_tokens):
    synchronize(device)
    started = time.perf_counter()
    loss = validation_loss(model, loader, device, target_vocab.pad)
    synchronize(device)
    loss_finished = time.perf_counter()
    predictions = generate_predictions(model, loader, device, target_vocab, tokenizers, max_new_tokens)
    score = bleu(predictions, 4)
    synchronize(device)
    elapsed = time.perf_counter() - started
    if len(predictions) != SPLIT_SIZES["validation"] or not all(math.isfinite(v) for v in (loss, score)):
        raise RuntimeError("Incomplete or nonfinite validation results.")
    loss_time = loss_finished - started
    return {"val_loss": loss, "val_bleu4": score, "val_time_sec": elapsed,
            "val_loss_time_sec": loss_time, "val_generation_bleu_time_sec": elapsed - loss_time}


def fit_epochs(model, optimizer, loaders, datasets, tokenizers, source_vocab, target_vocab, device, config,
               *, record_diagnostics=False, record_costs=False, record_trace=False, record_grad_norm=False):
    best, bad_epochs = None, 0
    expected_tokens = sum(len(row["target_ids"]) - 1 for row in datasets["train"].items)
    for epoch in range(1, config["epochs"] + 1):
        train = train_epoch(model, loaders[0], optimizer, device, config, target_vocab.pad,
                            record_diagnostics=record_diagnostics, record_costs=record_costs,
                            record_grad_norm=record_grad_norm)
        if train["train_target_tokens"] != expected_tokens:
            raise RuntimeError("Training must consume all train samples.")
        validation = validation_epoch(model, loaders[1], device, target_vocab, tokenizers, config["max_new_tokens"])
        improved = is_better(validation["val_bleu4"], validation["val_loss"], best)
        if improved:
            best = {"epoch": epoch, "val_bleu4": validation["val_bleu4"], "val_loss": validation["val_loss"]}
            bad_epochs = 0
        else:
            bad_epochs += 1
        trace = []
        if record_trace:
            trace = sample_trace(model, datasets["validation"], source_vocab, target_vocab, device, config["max_new_tokens"])
            synchronize(device)  # Do not charge diagnostic work to the next train/validation timer.
        yield {"epoch": epoch, **train, **validation, "sample_trace": trace,
               "improved": improved, "best": dict(best), "early_stopped": bad_epochs >= config["patience"]}
        if bad_epochs >= config["patience"]:
            break


def model_payload(model, config, source_vocab, target_vocab, tokenizers, group_id, best, counts):
    return {"group_id": group_id, "epoch": best["epoch"], "best_epoch": best["epoch"],
            "val_bleu4": best["val_bleu4"], "val_loss": best["val_loss"],
            "config": {key: config.get(key, DEFAULTS[key]) for key in HYPERPARAMETER_KEYS}, "parameter_counts": counts,
            "model_state": model.state_dict(), "source_vocab": source_vocab.saved,
            "target_vocab": target_vocab.saved, "tokenizers": tokenizers.state()}


def train(args):
    # A single configuration uses the same compact search store and fit loop.
    from .search import run_compact_trial

    config = {key: getattr(args, key) for key in DEFAULTS}
    args.search_dir = config["output_root"] if config["output_root"] != "outputs" else "outputs/" + config["model"]
    result = run_compact_trial(args, record_diagnostics=args.record_diagnostics or args.plot)
    if result:
        raise SystemExit(result)
    if args.plot:
        from .plotting import plot_history
        from pathlib import Path

        plot_history(Path(args.search_dir) / f"run_{args.group_id:04d}.csv")
