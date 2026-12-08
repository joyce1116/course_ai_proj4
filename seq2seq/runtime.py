"""Device selection, numeric records and best-model IO."""

import logging
import os
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch


PREDICTION_FIELDS = [
    "sample_id", "source", "reference", "prediction", "generated_length", "generated_steps",
    "ended_with_eos", "hit_length_limit", "reached_max_new_tokens",
]


def new_directory(root):
    parent = Path(root).expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    while True:
        stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
        path = parent / stamp
        try:
            path.mkdir(exist_ok=False)
            return path
        except FileExistsError:
            continue


def make_logger(directory):
    logger = logging.getLogger(str(directory))
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(console)
    return logger


def select_device(gpus):
    torch.set_default_dtype(torch.float32)
    if str(gpus).lower() in ("cpu", "-1"):
        return torch.device("cpu")
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        raise RuntimeError(f"Requested GPU {gpus}, but CUDA is unavailable. Use --gpus cpu explicitly for CPU.")
    device = torch.device("cuda:0")
    try:
        torch.cuda.set_device(device)
        torch.empty(1, device=device)
        torch.cuda.synchronize(device)
    except Exception as exc:
        raise RuntimeError(f"Cannot initialize requested GPU {gpus}; no CPU fallback.") from exc
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return device


def seed_everything(seed, deterministic):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)


def worker_init(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def atomic_torch_save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_checkpoint(path):
    # Accept both the compact model file and the existing older checkpoints.
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not all(key in checkpoint for key in ("model_state", "config", "epoch")):
        raise ValueError("Invalid model checkpoint.")
    return checkpoint
