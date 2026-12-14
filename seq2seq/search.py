"""Serial trial records for RNN and Transformer. Setup failures also get a CSV row."""

import csv
import json
import math
import signal
import time
from pathlib import Path

from .config import DEFAULTS, ENCODER_DEFAULTS, HYPERPARAMETER_KEYS, configure_environment, encoder_settings, parse_train_args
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
LEAN_FIXED = [key for key in HYPERPARAMETER_KEYS if key not in SEARCH_VALUES
              and key not in ("nhead", "dim_feedforward", "activation", "norm_first", "bias")
              and key not in ENCODER_DEFAULTS]
LEAN_FIXED += ["data_source", "data_dir", "dataset_revision"]
LEAN_FIELDS = ["epoch", "train_loss", "val_loss", "val_bleu4", "train_time_sec", "val_time_sec", *STATUS_FIELDS]
LEAN_SUMMARY_FIELDS = [*CONFIG_FIELDS, "parameter_count", *BEST_FIELDS, "epochs_completed",
                       "total_train_time_sec", "total_validation_time_sec", *STATUS_FIELDS, *LEAN_FIXED]


def _fixed_settings(config):
    return {**{key: config[key] for key in LEAN_FIXED}, **encoder_settings(config)}


def _lean_summary_fields(config):
    settings = encoder_settings(config)
    extra = list(settings) if settings.get("encoder_variant", "standard") != "standard" else []
    return [*LEAN_SUMMARY_FIELDS, *extra]


def _matches_settings(row, config):
    for key, value in _fixed_settings(config).items():
        stored = row.get(key)
        if key == "encoder_variant" and stored in (None, ""):
            stored = "standard"
        if stored in (None, ""):
            return False
        if isinstance(value, bool):
            if str(stored).lower() != str(value).lower():
                return False
        elif isinstance(value, (int, float)):
            if float(stored) != value:
                return False
        elif str(stored) != str(value):
            return False
    return True


def _check_lean_complete(trial, row):
    if len(trial) != int(row["epochs_completed"]) or not trial:
        raise ValueError("Completed group has missing epoch records.")
    if [int(r["epoch"]) for r in trial] != list(range(1, len(trial) + 1)):
        raise ValueError("Completed group's epochs must be contiguous.")
    if any(r["run_status"] != row["run_status"] for r in trial):
        raise ValueError("Trial and summary completion states differ.")
    winner = min(trial, key=lambda r: (-float(r["val_bleu4"]), float(r["val_loss"]), int(r["epoch"])))
    if (int(winner["epoch"]) != int(row["best_epoch"])
            or float(winner["val_bleu4"]) != float(row["best_val_bleu4"])
            or float(winner["val_loss"]) != float(row["best_val_loss"])):
        raise ValueError("Trial and summary selected results differ.")
    for column, total in (("train_time_sec", "total_train_time_sec"), ("val_time_sec", "total_validation_time_sec")):
        if not math.isclose(sum(float(r[column]) for r in trial), float(row[total]), rel_tol=1e-9, abs_tol=1e-6):
            raise ValueError("Trial and summary elapsed times differ.")


def _recover_lean_commit(directory, checkpoint, summary):
    """Repair a stop between committing the sole model file and final CSV writes."""
    committed = checkpoint.get("search_result")
    if not committed or committed.get("run_status") not in COMPLETE:
        return summary
    group = int(committed["group_id"])
    previous = next((row for row in summary if int(row["group_id"]) == group), {})
    if previous.get("run_status") in COMPLETE:
        return summary
    path = directory / f"run_{group:04d}.csv"
    trial = read_rows(path)
    if not trial or len(trial) != int(committed["epochs_completed"]):
        return summary
    if [int(row.get("epoch", 0)) for row in trial] != list(range(1, len(trial) + 1)):
        return summary
    winner = min(trial, key=lambda row: (-float(row["val_bleu4"]), float(row["val_loss"]), int(row["epoch"])))
    if (int(winner["epoch"]) != checkpoint["epoch"]
            or float(winner["val_bleu4"]) != checkpoint["val_bleu4"]
            or float(winner["val_loss"]) != checkpoint["val_loss"]):
        return summary
    for row in trial:
        row.update(run_status=committed["run_status"], error_message="")
    rows = [row for row in summary if int(row["group_id"]) != group] + [committed]
    fields = list(dict.fromkeys([*(list(summary[0]) if summary else []), *_lean_summary_fields(checkpoint["config"])]))
    write_csv(path, trial, LEAN_FIELDS)
    write_csv(directory / "search_summary.csv", sorted(rows, key=_rank), fields)
    return rows


def read_rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _rank(row):
    bleu4 = float(row["best_val_bleu4"]) if row.get("best_val_bleu4") not in ("", None) else -math.inf
    loss = float(row["best_val_loss"]) if row.get("best_val_loss") not in ("", None) else math.inf
    enhanced = row.get("encoder_variant", "standard") in ("local", "relative", "local_relative")
    epoch = int(row["best_epoch"]) if enhanced and row.get("best_epoch") not in ("", None) else 0
    return -bleu4, loss, epoch, int(row["group_id"])


def _earlier_equal_candidate(candidate, best, config):
    return (config["model"] == "transformer" and config.get("encoder_variant", "standard") != "standard"
            and best is not None and candidate["val_bleu4"] == best["val_bleu4"]
            and candidate["val_loss"] == best["val_loss"] and candidate["epoch"] < best["epoch"])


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


def _run(args, *, diagnostics=False, record_epochs=False, lean=False):
    started = time.perf_counter()
    directory = Path(args.search_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    run_path = directory / f"run_{args.group_id:04d}.csv"
    summary_path = directory / "search_summary.csv"
    model_path = directory / "best_overall.pt"
    config = {key: getattr(args, key) for key in DEFAULTS}
    identity = {"group_id": args.group_id, **{key: config[key] for key in SEARCH_VALUES}}
    summary = read_rows(summary_path)
    lean_checkpoint = None
    if lean:
        # Fixed settings live in summary CSV columns; no sidecar config files.
        if summary and not all(_matches_settings(row, config) for row in summary):
            raise ValueError("The existing search uses different fixed settings or CSV format. Use a separate search directory.")
        if model_path.is_file():
            from .runtime import load_checkpoint

            lean_checkpoint = load_checkpoint(model_path)
            saved = {**DEFAULTS, **lean_checkpoint["config"]}
            expected = _fixed_settings(config)
            actual = _fixed_settings({**config, **saved})
            if any(actual[key] != value for key, value in expected.items() if key in HYPERPARAMETER_KEYS):
                raise ValueError("The global checkpoint belongs to different fixed settings.")
            summary = _recover_lean_commit(directory, lean_checkpoint, summary)
    elif model_path.is_file():
        # Validate before the completed-group shortcut, including callers that
        # use the older compact/diagnostic formats rather than lean-search.
        from .runtime import load_checkpoint

        lean_checkpoint = load_checkpoint(model_path)
        saved = lean_checkpoint["config"]
        if encoder_settings(saved) != encoder_settings(config):
            raise ValueError("Encoder structure differs from the existing search.")
        if any(key not in SEARCH_VALUES and key not in ENCODER_DEFAULTS and key in saved
               and saved[key] != config[key] for key in HYPERPARAMETER_KEYS):
            raise ValueError("Fixed settings differ from the existing search.")
    previous = next((row for row in summary if int(row["group_id"]) == args.group_id), {})
    old_trial = read_rows(run_path)
    if lean and old_trial and (set(old_trial[0]) != set(LEAN_FIELDS) or not previous):
        raise ValueError("Lean trial CSV requires its matching search summary and basic epoch format.")
    if old_trial and ("sample_trace" in old_trial[0]) != diagnostics:
        raise ValueError("Use a separate --output-root for diagnostic training and compact search.")
    last_identity = previous or (old_trial[0] if old_trial and not diagnostics and not lean else {})
    if last_identity and any(float(last_identity[key]) != value for key, value in identity.items()):
        raise ValueError(f"Group {args.group_id} already uses different settings in {directory}.")
    completed = previous.get("run_status") in COMPLETE and old_trial
    if completed and (diagnostics or old_trial[-1].get("run_status") in COMPLETE):
        if lean:
            _check_lean_complete(old_trial, previous)
            eligible = [row for row in summary if row.get("run_status") in COMPLETE]
            selected = min(eligible, key=_rank)
            if (lean_checkpoint is not None
                    and (lean_checkpoint.get("group_id") != int(selected["group_id"])
                         or not _same_result(selected, lean_checkpoint))):
                raise ValueError("The global checkpoint does not match the best completed group.")
        # A checkout can contain results without the git-ignored model file. Do
        # not silently promote a weaker model if continuing such a search.
        if not model_path.is_file():
            raise ValueError(f"Restore {model_path} or use a fresh output directory.")
        print(f"Group {args.group_id:04d}: already completed.", flush=True)
        return 0
    if not model_path.exists() and any(row.get("best_val_bleu4") and (not lean or row.get("run_status") in COMPLETE) for row in summary):
        raise ValueError(f"Restore {model_path} or use a fresh output directory.")

    status, error, reported_best = "running", "", None
    history = []
    train_time, val_time = 0.0, 0.0
    count = None
    code = 0
    fields = list(dict.fromkeys([*(list(summary[0]) if summary else []),
                                *(_lean_summary_fields(config) if lean else EPOCH_SUMMARY_FIELDS if record_epochs else SUMMARY_FIELDS)]))

    def summary_row():
        row = {**identity, **_best_columns(reported_best), "total_train_time_sec": train_time,
               "run_status": status, "error_message": error}
        if lean:
            row.update(_fixed_settings(config))
            row.update(parameter_count=count, epochs_completed=len(history), total_validation_time_sec=val_time)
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
        if lean:
            rows = [{**row, "run_status": status, "error_message": error} for row in history]
            write_csv(run_path, rows or [{"epoch": 0, "run_status": status, "error_message": error}], LEAN_FIELDS)
        elif diagnostics:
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

        global_best, pending_payload = None, None
        if model_path.is_file():
            checkpoint = lean_checkpoint if lean_checkpoint is not None else load_checkpoint(model_path)
            saved_config = checkpoint["config"]
            for key in HYPERPARAMETER_KEYS:
                if key not in SEARCH_VALUES and key not in ENCODER_DEFAULTS and key in saved_config and saved_config[key] != config[key]:
                    print(f"Fixed setting {key} differs from the existing search. Use a separate output directory.", flush=True)
                    return 2
            if encoder_settings(saved_config) != encoder_settings(config):
                print("Encoder structure differs from the existing search. Use a separate output directory.", flush=True)
                return 2
            global_best = {key: checkpoint[key] for key in ("epoch", "val_bleu4", "val_loss")}
            if not lean and checkpoint.get("group_id") == args.group_id:
                # An interrupted attempt may already own the global checkpoint.
                # Keep its matching selection while fitting fresh weights below.
                reported_best = dict(global_best)
            del checkpoint
        if lean:
            save_summary()
        save_trial()
        model, optimizer, loaders, datasets, tokenizers, source_vocab, target_vocab, device, counts = prepare_experiment(config)
        count = counts["total_trainable"]
        if not summary:
            print(f"Trainable parameters: {count:,}", flush=True)
        if (record_epochs or lean) and any(row.get("parameter_count") and int(row["parameter_count"]) != count for row in summary):
            raise ValueError("The existing search has a different parameter count.")
        for result in fit_epochs(model, optimizer, loaders, datasets, tokenizers, source_vocab, target_vocab,
                                  device, config, record_diagnostics=diagnostics or record_epochs,
                                  record_costs=record_epochs, record_trace=diagnostics):
            train_time += result["train_time_sec"]
            val_time += result["val_time_sec"]
            candidate = result["best"]
            if result["improved"] and (is_better(candidate["val_bleu4"], candidate["val_loss"], global_best)
                                       or _earlier_equal_candidate(candidate, global_best, config)):
                payload = model_payload(model, config, source_vocab, target_vocab, tokenizers, args.group_id, candidate, counts)
                if lean:
                    # Keep a trial's candidate in CPU memory, committing only a
                    # completed trial. Interrupted groups restart from scratch;
                    # the previously completed global best remains untouched.
                    payload["model_state"] = {key: value.detach().cpu().clone() for key, value in payload["model_state"].items()}
                    pending_payload = payload
                else:
                    atomic_torch_save(model_path, payload)
                global_best = dict(candidate)
            if is_better(candidate["val_bleu4"], candidate["val_loss"], reported_best):
                reported_best = dict(candidate)
            if record_epochs:
                history.append({**result, **_best_columns(candidate), "cumulative_train_time_sec": train_time,
                                "validation_time_sec": result["val_time_sec"], "cumulative_validation_time_sec": val_time,
                                "run_wall_time_sec": time.perf_counter() - started, "epoch_completed": 1,
                                "grad_norm_before_clip_mean": result["grad_stats"]["global_mean"],
                                "grad_norm_before_clip_max": result["grad_stats"]["global_max"]})
            elif diagnostics or lean:
                history.append(result)
            if diagnostics or record_epochs or lean:
                save_trial()
                print(f"Group {args.group_id:04d} | epoch {result['epoch']:02d} | BLEU4={result['val_bleu4']:.2f}", flush=True)
            if not lean:
                status = "early_stopped" if result["early_stopped"] else "completed"
        if lean:
            if not history:
                raise RuntimeError("No completed training epochs.")
            status = "early_stopped" if history[-1]["early_stopped"] else "completed"
            if pending_payload is not None:
                pending_payload["search_result"] = summary_row()
                atomic_torch_save(model_path, pending_payload)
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
        if getattr(args, "lean_search", False) or args.model in ("rnn_attention", "rnn_coverage"):
            return _run(args, lean=True)
        record_epochs = args.record_epochs or (args.model == "rnn" and not args.compact_search)
        return _run(args, record_epochs=record_epochs)
    except (OSError, ValueError) as exc:
        print(f"Search setup: {exc}", flush=True)
        return 2


if __name__ == "__main__":
    args = parse_train_args(search=True)
    configure_environment(args)
    raise SystemExit(run_trial(args))
