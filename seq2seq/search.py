"""Serial trial records for RNN and Transformer. Setup failures also get a CSV row."""

import csv
import json
import math
import signal
import time
from pathlib import Path

from .config import DEFAULTS, HYPERPARAMETER_KEYS, configure_environment, parse_train_args
from .data import write_csv


SEARCH_VALUES = ["learning_rate", "dropout", "batch_size", "weight_decay"]
CONFIG_FIELDS = ["group_id", *SEARCH_VALUES]
BEST_FIELDS = ["best_epoch", "best_val_bleu4", "best_val_loss"]
STATUS_FIELDS = ["run_status", "error_message"]
SUPPLEMENT_FIELDS = ["val_bleu1", "val_bleu2", "val_rouge_l"]
COMPACT_FIELDS = [*CONFIG_FIELDS, *BEST_FIELDS, *STATUS_FIELDS]
PROCESS_FIELDS = ["epoch", "train_loss", "val_loss", "val_bleu4", "train_time_sec", "val_time_sec", "grad_stats", "sample_trace"]
SUMMARY_FIELDS = [*CONFIG_FIELDS, *BEST_FIELDS, "total_train_time_sec", *STATUS_FIELDS, *SUPPLEMENT_FIELDS]
EPOCH_FIELDS = [
    *CONFIG_FIELDS, "seed", "parameter_count", "epoch", "train_loss", "val_loss", "val_bleu4", *BEST_FIELDS,
    "train_time_sec", "cumulative_train_time_sec", "val_loss_time_sec", "val_generation_bleu_time_sec",
    "validation_time_sec", "cumulative_validation_time_sec", "run_wall_time_sec", "train_peak_memory_allocated_mib",
    "train_peak_memory_reserved_mib", "train_tokens_per_sec", "grad_norm_before_clip_mean", "grad_norm_before_clip_max",
    "epoch_completed", "is_best_epoch", "run_status", "early_stopped", "error_message",
]
EPOCH_SUMMARY_FIELDS = [
    *CONFIG_FIELDS, "seed", "parameter_count", *BEST_FIELDS, "epochs_completed", "total_train_time_sec",
    "total_validation_time_sec", "run_wall_time_sec", "train_peak_memory_allocated_mib",
    "train_peak_memory_reserved_mib", "run_status", "early_stopped", "error_message",
]
COMPLETE = {"completed", "early_stopped"}


def read_rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _rank(row):
    bleu4 = float(row["best_val_bleu4"]) if row.get("best_val_bleu4") not in ("", None) else -math.inf
    loss = float(row["best_val_loss"]) if row.get("best_val_loss") not in ("", None) else math.inf
    return -bleu4, loss, int(row["group_id"])


def _best_columns(best):
    return dict(zip(BEST_FIELDS, (best["epoch"], best["val_bleu4"], best["val_loss"]))) if best else {}


def _same_result(row, best):
    return best and all(row.get(key) not in (None, "") and float(row[key]) == value
                        for key, value in _best_columns(best).items())


def supplement_summary(path, checkpoint, scores):
    """Store extra metrics only beside the matching selected checkpoint."""
    rows = read_rows(path)
    group = checkpoint.get("group_id")
    matches = [row for row in rows if int(row["group_id"]) == group]
    best = checkpoint.get("best", checkpoint)
    if len(matches) != 1 or not _same_result(matches[0], best):
        raise ValueError("The checkpoint does not match the group and selected epoch in search_summary.csv.")
    row = matches[0]
    if any(float(row[key]) != float(checkpoint["config"][key]) for key in SEARCH_VALUES):
        raise ValueError("The checkpoint hyperparameters do not match search_summary.csv.")
    fields = list(rows[0])
    row.update(val_bleu1=scores["bleu1"], val_bleu2=scores["bleu2"], val_rouge_l=scores["rouge_l"])
    write_csv(path, rows, list(dict.fromkeys([*fields, *SUPPLEMENT_FIELDS])))


def _run(args, *, diagnostics=False, record_epochs=False):
    started = time.perf_counter()
    directory = Path(args.search_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    run_path = directory / f"run_{args.group_id:04d}.csv"
    summary_path = directory / "search_summary.csv"
    model_path = directory / "best_overall.pt"
    config = {key: getattr(args, key) for key in DEFAULTS}
    identity = {"group_id": args.group_id, **{key: config[key] for key in SEARCH_VALUES}}
    summary = read_rows(summary_path)
    previous = next((row for row in summary if int(row["group_id"]) == args.group_id), {})
    old_trial = read_rows(run_path)
    if old_trial and ("sample_trace" in old_trial[0]) != diagnostics:
        raise ValueError("Use a separate --output-root for diagnostic training and compact search.")
    last_identity = previous or (old_trial[0] if old_trial and not diagnostics else {})
    if last_identity and any(float(last_identity[key]) != value for key, value in identity.items()):
        raise ValueError(f"Group {args.group_id} already uses different settings in {directory}.")
    completed = previous.get("run_status") in COMPLETE and old_trial
    if completed and (diagnostics or old_trial[-1].get("run_status") in COMPLETE):
        # A checkout can contain results without the git-ignored model file. Do
        # not silently promote a weaker model if continuing such a search.
        if not model_path.is_file():
            raise ValueError(f"Restore {model_path} or use a fresh output directory.")
        print(f"Group {args.group_id:04d}: already completed.", flush=True)
        return 0
    if not model_path.exists() and any(row.get("best_val_bleu4") for row in summary):
        raise ValueError(f"Restore {model_path} or use a fresh output directory.")

    status, error, reported_best = "running", "", None
    history = []
    train_time, val_time = 0.0, 0.0
    count = None
    code = 0
    fields = list(dict.fromkeys([*(list(summary[0]) if summary else []),
                                *(EPOCH_SUMMARY_FIELDS if record_epochs else SUMMARY_FIELDS)]))

    def summary_row():
        row = {**identity, **_best_columns(reported_best), "total_train_time_sec": train_time,
               "run_status": status, "error_message": error}
        if record_epochs:
            row.update(seed=config["seed"], parameter_count=count, epochs_completed=len(history),
                       total_validation_time_sec=val_time, run_wall_time_sec=time.perf_counter() - started,
                       early_stopped=int(status == "early_stopped"),
                       train_peak_memory_allocated_mib=max((r["train_peak_memory_allocated_mib"] for r in history), default=0),
                       train_peak_memory_reserved_mib=max((r["train_peak_memory_reserved_mib"] for r in history), default=0))
        if _same_result(previous, reported_best):
            row.update({key: previous.get(key, "") for key in SUPPLEMENT_FIELDS})
        return row

    def save_summary():
        rows = [row for row in summary if int(row["group_id"]) != args.group_id] + [summary_row()]
        write_csv(summary_path, sorted(rows, key=_rank), fields)

    def save_trial():
        if diagnostics:
            rows = []
            for row in history:
                rows.append({**row, **{key: json.dumps(row[key], ensure_ascii=False, allow_nan=False)
                                       for key in ("grad_stats", "sample_trace")}})
            write_csv(run_path, rows, PROCESS_FIELDS)
        elif record_epochs:
            rows = [{**identity, **row, "seed": config["seed"], "parameter_count": count,
                     "run_status": status, "early_stopped": int(status == "early_stopped"), "error_message": error,
                     "is_best_epoch": int(reported_best is not None and row["epoch"] == reported_best["epoch"])}
                    for row in history]
            write_csv(run_path, rows or [summary_row()], EPOCH_FIELDS)
        else:
            write_csv(run_path, [summary_row()], COMPACT_FIELDS)

    def interrupt(signum, frame):
        raise KeyboardInterrupt("SIGTERM")

    previous_handler = signal.signal(signal.SIGTERM, interrupt)
    try:
        from .runtime import atomic_torch_save, load_checkpoint
        from .training import fit_epochs, is_better, model_payload, prepare_experiment

        global_best = None
        if model_path.is_file():
            checkpoint = load_checkpoint(model_path)
            saved_config = checkpoint["config"]
            for key in HYPERPARAMETER_KEYS:
                if key not in SEARCH_VALUES and key in saved_config and saved_config[key] != config[key]:
                    print(f"Fixed setting {key} differs from the existing search. Use a separate output directory.", flush=True)
                    return 2
            global_best = {key: checkpoint[key] for key in ("epoch", "val_bleu4", "val_loss")}
            if checkpoint.get("group_id") == args.group_id:
                # An interrupted attempt may already own the global checkpoint.
                # Keep its matching selection while fitting fresh weights below.
                reported_best = dict(global_best)
            del checkpoint
        save_trial()
        model, optimizer, loaders, datasets, tokenizers, source_vocab, target_vocab, device, counts = prepare_experiment(config)
        count = counts["total_trainable"]
        if not summary:
            print(f"Trainable parameters: {count:,}", flush=True)
        if record_epochs and any(row.get("parameter_count") and int(row["parameter_count"]) != count for row in summary):
            raise ValueError("The existing search has a different parameter count.")
        for result in fit_epochs(model, optimizer, loaders, datasets, tokenizers, source_vocab, target_vocab,
                                  device, config, record_diagnostics=diagnostics or record_epochs,
                                  record_costs=record_epochs, record_trace=diagnostics):
            train_time += result["train_time_sec"]
            val_time += result["val_time_sec"]
            candidate = result["best"]
            if result["improved"] and is_better(candidate["val_bleu4"], candidate["val_loss"], global_best):
                atomic_torch_save(model_path, model_payload(model, config, source_vocab, target_vocab,
                                                          tokenizers, args.group_id, candidate, counts))
                global_best = dict(candidate)
            if is_better(candidate["val_bleu4"], candidate["val_loss"], reported_best):
                reported_best = dict(candidate)
            if record_epochs:
                history.append({**result, **_best_columns(candidate), "cumulative_train_time_sec": train_time,
                                "validation_time_sec": result["val_time_sec"], "cumulative_validation_time_sec": val_time,
                                "run_wall_time_sec": time.perf_counter() - started, "epoch_completed": 1,
                                "grad_norm_before_clip_mean": result["grad_stats"]["global_mean"],
                                "grad_norm_before_clip_max": result["grad_stats"]["global_max"]})
            elif diagnostics:
                history.append(result)
            if diagnostics or record_epochs:
                save_trial()
                print(f"Group {args.group_id:04d} | epoch {result['epoch']:02d} | BLEU4={result['val_bleu4']:.2f}", flush=True)
            status = "early_stopped" if result["early_stopped"] else "completed"
    except (Exception, KeyboardInterrupt) as exc:
        interrupted = isinstance(exc, KeyboardInterrupt)
        status = "interrupted" if interrupted else "failed"
        error = f"{type(exc).__name__}: {exc}"
        print(f"Group {args.group_id:04d}: {error}", flush=True)
        code = 130 if interrupted else 1
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
    save_summary()
    save_trial()
    if not code:
        print(f"Group {args.group_id:04d} | {status} | BLEU4={reported_best['val_bleu4']:.2f}@{reported_best['epoch']}", flush=True)
    return code


def run_compact_trial(args, *, record_diagnostics=False):
    return _run(args, diagnostics=record_diagnostics)


def run_trial(args):
    try:
        record_epochs = args.record_epochs or (args.model == "rnn" and not args.compact_search)
        return _run(args, record_epochs=record_epochs)
    except (OSError, ValueError) as exc:
        print(f"Search setup: {exc}", flush=True)
        return 2


if __name__ == "__main__":
    args = parse_train_args(search=True)
    configure_environment(args)
    raise SystemExit(run_trial(args))
