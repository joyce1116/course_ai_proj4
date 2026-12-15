"""Retrain exactly the baseline LSTM and additive-attention LSTM, serially."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from seq2seq.config import DEFAULTS, configure_environment, validate_config


JOBS = {
    "rnn": {"config_file": "configs/rnn.json", "search_dir": "outputs/rnn_search_2", "group_id": 2},
    "rnn_attention": {"config_file": "configs/rnn_attention.json", "search_dir": "outputs/rnn_attention_search", "group_id": 47},
}
FIXED = {
    "learning_rate": 0.002, "dropout": 0.4, "batch_size": 64, "weight_decay": 1e-5,
    "embedding_dim": 256, "hidden_size": 256, "num_layers": 2, "attention_dim": 128,
    "seed": 42, "deterministic": True, "epochs": 80, "patience": 8, "min_freq": 2,
    "teacher_forcing_ratio": 1.0, "max_grad_norm": 1.0, "eval_batch_size": 128,
    "max_new_tokens": 100, "fixed_sample_count": 0,
}
HISTORY_FIELDS = ["epoch", "train_loss", "val_loss", "val_bleu4", "train_time_sec", "val_time_sec",
                  "grad_norm_before_clip_mean", "grad_norm_before_clip_max"]


def load_config(model, args):
    extra = json.loads((ROOT / JOBS[model]["config_file"]).read_text(encoding="utf-8"))
    if extra.get("model") != model or set(extra) - set(DEFAULTS):
        raise ValueError(f"Invalid configuration in {JOBS[model]['config_file']}.")
    config = {**DEFAULTS, **extra, **FIXED, "gpus": args.gpus}
    for key in ("data_dir", "cache_dir"):
        override = getattr(args, key)
        path = Path(override if override is not None else config[key]).expanduser()
        config[key] = str((ROOT / path).resolve())
    if args.offline is not None:
        config["offline"] = args.offline
    validate_config(config)
    return config


def retrain_one(model_name, config, output_root):
    # Called only by a fresh worker, AFTER configure_environment(). No historical
    # checkpoint is read; the shared preparation function builds fresh weights.
    import torch

    from seq2seq.data import write_csv, write_json
    from seq2seq.runtime import atomic_torch_save, new_directory
    from seq2seq.training import fit_epochs, model_payload, prepare_experiment

    directory = new_directory(Path(output_root) / f"{model_name}_retrain")
    config = {**config, "output_root": str(directory)}
    checkpoint_path = directory / "best.pt"
    summary = {
        "config": config, "optimizer": "Adam", "precision": "float32",
        "source_config": JOBS[model_name]["config_file"],
        "source_search_dir": JOBS[model_name]["search_dir"], "source_group_id": JOBS[model_name]["group_id"],
        "gpu_name": None, "parameter_count": None, "epochs_completed": 0,
        "best_epoch": None, "best_val_bleu4": None, "best_val_loss": None,
        "total_train_time_sec": 0.0, "best_checkpoint_path": None,
        "run_status": "running", "error_message": "",
    }
    history = []

    def save_summary():
        path = directory / "run_summary.json"
        temporary = path.with_suffix(".json.tmp")
        try:
            write_json(temporary, summary)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    print(f"{model_name}: {directory}", flush=True)
    write_csv(directory / "history.csv", history, HISTORY_FIELDS)
    save_summary()
    code = 0
    try:
        model, optimizer, loaders, datasets, tokenizers, source, target, device, counts = prepare_experiment(config)
        summary.update(gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                       parameter_count=counts["total_trainable"])
        save_summary()
        for result in fit_epochs(model, optimizer, loaders, datasets, tokenizers, source, target, device,
                                 config, record_grad_norm=True):
            history.append({key: result[key] for key in HISTORY_FIELDS})
            if result["improved"]:
                payload = model_payload(model, config, source, target, tokenizers,
                                        JOBS[model_name]["group_id"], result["best"], counts)
                payload["config"] = dict(config)
                atomic_torch_save(checkpoint_path, payload)
                summary.update(best_epoch=result["best"]["epoch"], best_val_bleu4=result["best"]["val_bleu4"],
                               best_val_loss=result["best"]["val_loss"], best_checkpoint_path=str(checkpoint_path))
                del payload
            write_csv(directory / "history.csv", history, HISTORY_FIELDS)
            print(f"{model_name} | epoch {result['epoch']:02d} | loss={result['train_loss']:.4f}/{result['val_loss']:.4f}"
                  f" | BLEU4={result['val_bleu4']:.2f} | grad(mean/max)="
                  f"{result['grad_norm_before_clip_mean']:.4f}/{result['grad_norm_before_clip_max']:.4f}", flush=True)
            summary["run_status"] = "early_stopped" if result["early_stopped"] else "completed"
        if not history or summary["best_checkpoint_path"] is None:
            raise RuntimeError("Training produced no validation-selected checkpoint.")
    except KeyboardInterrupt as exc:
        summary.update(run_status="interrupted", error_message=f"KeyboardInterrupt: {exc}")
        code = 130
    except Exception as exc:
        summary.update(run_status="failed", error_message=f"{type(exc).__name__}: {exc}")
        print(f"{model_name}: {summary['error_message']}", file=sys.stderr, flush=True)
        code = 1
    finally:
        write_csv(directory / "history.csv", history, HISTORY_FIELDS)
        summary.update(epochs_completed=len(history), total_train_time_sec=sum(row["train_time_sec"] for row in history))
        save_summary()
    print(f"{model_name}: {summary['run_status']} | best epoch={summary['best_epoch']}"
          f" | best BLEU4={summary['best_val_bleu4']}", flush=True)
    return code


def interrupt(signum, frame):
    raise KeyboardInterrupt("SIGTERM")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--offline", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--_model", choices=tuple(JOBS), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.output_root = args.output_root.expanduser().resolve()
    for key in ("data_dir", "cache_dir"):
        if getattr(args, key) is not None:
            setattr(args, key, getattr(args, key).expanduser().resolve())
    previous_handler = signal.signal(signal.SIGTERM, interrupt)
    try:
        if args._model:
            config = load_config(args._model, args)
            # Visibility/cache settings are established before importing torch.
            configure_environment(argparse.Namespace(gpus=args.gpus, cache_dir=config["cache_dir"], offline=config["offline"]))
            return retrain_one(args._model, config, args.output_root)
        failed = False
        for model in JOBS:  # exactly two independent processes; never concurrent
            load_config(model, args)  # validate both base-file protocol and overrides
            command = [sys.executable, "-u", str(Path(__file__).resolve()), "--_model", model,
                       "--output-root", str(args.output_root), "--gpus", args.gpus]
            for key in ("data_dir", "cache_dir"):
                if getattr(args, key) is not None:
                    command += ["--" + key.replace("_", "-"), str(getattr(args, key))]
            if args.offline is not None:
                command.append("--offline" if args.offline else "--no-offline")
            env = {**os.environ, "PYTHONHASHSEED": str(FIXED["seed"])}
            process = subprocess.Popen(command, cwd=ROOT, env=env)
            try:
                code = process.wait()
            except KeyboardInterrupt:
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass  # The worker may already have handled the same SIGINT.
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                return 130
            if code in (130, -signal.SIGINT, -signal.SIGTERM):
                return 130
            failed |= code != 0
        return int(failed)
    finally:
        signal.signal(signal.SIGTERM, previous_handler)


if __name__ == "__main__":
    raise SystemExit(main())
