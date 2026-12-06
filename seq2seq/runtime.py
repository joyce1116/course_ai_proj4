"""Device checks, reproducibility, checkpoint IO and experiment records."""

import csv
import hashlib
import importlib.metadata
import logging
import os
import platform
import random
import shutil
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


HISTORY_FIELDS = [
    "epoch", "learning_rate", "train_loss", "val_loss", "val_bleu4",
    "train_time_sec", "val_loss_time_sec", "val_generation_bleu_time_sec",
    "cumulative_train_time_sec", "train_target_tokens", "train_tokens_per_sec",
    "train_peak_memory_allocated_mib", "train_peak_memory_reserved_mib",
    "grad_norm_before_clip_mean", "grad_norm_before_clip_max",
    "best_epoch", "best_val_bleu4", "best_val_loss", "epochs_without_improvement",
]


def new_directory(root, name):
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = Path(root).expanduser().resolve() / f"{safe}_{timestamp}_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def make_logger(directory, filename):
    logger = logging.getLogger(str(directory))
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    # Keep console output compact while retaining full epoch records in the log.
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(message)s"))
    logfile = logging.FileHandler(Path(directory) / filename, encoding="utf-8")
    logfile.setLevel(logging.DEBUG)
    logfile.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(console)
    logger.addHandler(logfile)
    return logger


def select_device(gpus):
    torch.set_default_dtype(torch.float32)
    if str(gpus).lower() in ("cpu", "-1"):
        return torch.device("cpu")
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        raise RuntimeError(f"Requested physical GPU {gpus}, but CUDA is unavailable. "
                           "Check the GPU index, PyTorch CUDA build and driver; use --gpus cpu explicitly for CPU.")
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
    # Data is already tokenized; no worker consumes the main-process RNG.
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def rng_state(train_generator):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "train_loader_generator": train_generator.get_state()}


def restore_rng(state, train_generator, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if device.type == "cuda":
        states = state["torch_cuda"]
        if len(states) != torch.cuda.device_count():
            raise ValueError("Resume requires the same number of visible CUDA devices.")
        torch.cuda.set_rng_state_all([s.cpu() for s in states])
    train_generator.set_state(state["train_loader_generator"].cpu())


def atomic_torch_save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def atomic_copy(source, target):
    target = Path(target)
    temporary = target.with_name(target.name + ".tmp")
    shutil.copyfile(source, temporary)
    os.replace(temporary, target)


def load_checkpoint(path):
    # Full optimizer and Python/NumPy RNG states need weights_only=False.
    # Only load checkpoints produced by this experiment from trusted storage.
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    if checkpoint.get("schema_version") != 1:
        raise ValueError("Unsupported checkpoint schema.")
    return checkpoint


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    names = fieldnames or (list(rows[0]) if rows else [])
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def dependency_versions(device):
    packages = ("torch", "numpy", "datasets", "huggingface-hub", "spacy", "nltk",
                "bert-score", "transformers", "tokenizers", "matplotlib", "sentencepiece")
    versions = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": sys.version, "platform": platform.platform(), "packages": versions,
            "torch_cuda_build": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "device": str(device), "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "dtype": "float32", "autocast": False, "tf32": False,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
