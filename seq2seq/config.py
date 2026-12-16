"""Standard-library-only CLI: CUDA visibility is set before importing torch."""

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

ENCODER_DEFAULTS = {
    "encoder_variant": "standard", "local_dim": 128, "local_num_heads": 4,
    "local_kernel_sizes": "3,5", "relative_max_distance": 16,
}


def normalize_kernel_sizes(value):
    try:
        items = value.split(",") if isinstance(value, str) else list(value)
        if any(isinstance(item, bool) or (not isinstance(item, str) and type(item) is not int) for item in items):
            raise ValueError
        kernels = tuple(sorted(int(item) for item in items))
    except (TypeError, ValueError):
        raise ValueError("local_kernel_sizes must contain two distinct positive odd integers.") from None
    if len(kernels) != 2 or len(set(kernels)) != 2 or any(k <= 0 or k % 2 == 0 for k in kernels):
        raise ValueError("local_kernel_sizes must contain two distinct positive odd integers.")
    return kernels


def encoder_settings(config):
    """Canonical search identity. Old RNN/standard records need no new fields."""
    if config["model"] != "transformer":
        return {}
    variant = config.get("encoder_variant", "standard")
    settings = {"encoder_variant": variant}
    if variant != "standard":
        settings.update({key: config.get(key, value) for key, value in ENCODER_DEFAULTS.items()})
        settings["local_kernel_sizes"] = ",".join(map(str, normalize_kernel_sizes(settings["local_kernel_sizes"])))
        settings.update({key: config.get(key, DEFAULTS[key])
                         for key in ("nhead", "dim_feedforward", "activation", "norm_first", "bias")})
    return settings


DEFAULTS = {
    "model": "rnn", "data_source": "local", "data_dir": "data/multi30k",
    "cache_dir": ".cache/huggingface", "dataset_revision": "main", "offline": False,
    "output_root": "outputs", "gpus": "0", "seed": 42,
    "min_freq": 2, "embedding_dim": 256, "hidden_size": 256, "num_layers": 2,
    "dropout": 0.2, "batch_size": 128, "eval_batch_size": 128, "epochs": 50,
    "learning_rate": 1e-3, "adam_beta1": 0.9, "adam_beta2": 0.999,
    "adam_eps": 1e-8, "weight_decay": 0.0, "teacher_forcing_ratio": 1.0,
    "max_grad_norm": 1.0, "patience": 8, "max_new_tokens": 100,
    "num_workers": 0, "fixed_sample_count": 8, "deterministic": True,
    "nhead": 4, "dim_feedforward": 256, "activation": "relu", "norm_first": False, "bias": True,
    "attention_dim": 128,
    **ENCODER_DEFAULTS,
}

HYPERPARAMETER_KEYS = (
    "model", "seed", "min_freq", "embedding_dim", "hidden_size", "num_layers", "dropout",
    "batch_size", "eval_batch_size", "epochs", "learning_rate", "adam_beta1", "adam_beta2",
    "adam_eps", "weight_decay", "teacher_forcing_ratio", "max_grad_norm", "patience",
    "max_new_tokens", "num_workers", "fixed_sample_count", "deterministic",
    "nhead", "dim_feedforward", "activation", "norm_first", "bias",
    "attention_dim",
    *ENCODER_DEFAULTS,
)


def configure_environment(args):
    """Only stdlib may be imported before this call in experiment entry points.

    --gpus is a physical GPU index; after masking it becomes cuda:0.
    cpu/-1 explicitly selects CPU. This experiment uses one GPU per process.
    """
    if any(name == "torch" or name.startswith("torch.") for name in sys.modules):
        raise RuntimeError("CUDA visibility must be configured before importing PyTorch.")
    gpu = str(args.gpus).strip().lower()
    if gpu not in ("cpu", "-1") and not re.fullmatch(r"\d+", gpu):
        raise ValueError("--gpus expects one physical GPU index (e.g. 0 or 2), or cpu/-1.")
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if gpu in ("cpu", "-1") else gpu
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["HF_HOME"] = str(Path(args.cache_dir).expanduser().resolve())
    os.environ["HF_DATASETS_CACHE"] = str(Path(os.environ["HF_HOME"]) / "datasets")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"


def parse_train_args(argv=None, *, search=False):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path)
    pre.add_argument("--model", choices=["rnn", "transformer", "rnn_attention", "rnn_coverage"])
    known, _ = pre.parse_known_args(argv)
    defaults = dict(DEFAULTS)
    if known.config:
        extra = json.loads(known.config.read_text(encoding="utf-8"))
        unknown = set(extra) - set(defaults)
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        defaults.update(extra)
    if known.model:
        defaults["model"] = known.model
    if defaults["model"] == "transformer":
        if not known.config or "learning_rate" not in extra:
            defaults["learning_rate"] = 5e-4
        if not known.config or "output_root" not in extra:
            defaults["output_root"] = "outputs/transformer"
    description = "Run one grid-search group using validation." if search else "Train an RNN or Transformer Seq2Seq."
    parser = argparse.ArgumentParser(description=description, parents=[pre])
    for key, value in DEFAULTS.items():
        if key == "model":
            continue
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction)
        else:
            parser.add_argument(flag, type=type(value))
    parser.set_defaults(**defaults)
    if search:
        parser.add_argument("--group-id", type=int, required=True)
        parser.add_argument("--search-dir", type=Path)
        record_mode = parser.add_mutually_exclusive_group()
        record_mode.add_argument("--compact-search", action="store_true")
        record_mode.add_argument("--record-epochs", action="store_true", help="Save all epoch statistics in each trial CSV.")
        record_mode.add_argument("--lean-search", action="store_true", help="Basic epoch CSVs and one global checkpoint.")
    else:
        parser.add_argument("--group-id", type=int, default=1)
        parser.add_argument("--record-diagnostics", action="store_true")
        parser.add_argument("--plot", action="store_true", help="Draw loss, BLEU and gradient curves after training.")
    args = parser.parse_args(argv)
    args.local_kernel_sizes = normalize_kernel_sizes(args.local_kernel_sizes)
    validate_config(vars(args))
    if args.group_id < 1:
        parser.error("--group-id must be positive.")
    if search and args.search_dir is None:
        args.search_dir = Path("outputs") / f"{args.model}_search"
    return args


def validate_config(c):
    if c["model"] not in ("rnn", "transformer", "rnn_attention", "rnn_coverage"):
        raise ValueError("Unknown Seq2Seq model.")
    if c["model"] in ("rnn_attention", "rnn_coverage"):
        if c["teacher_forcing_ratio"] != 1.0:
            raise ValueError("Attention/Coverage LSTM requires teacher_forcing_ratio=1.0.")
        if type(c.get("attention_dim", 128)) is not int or c.get("attention_dim", 128) <= 0:
            raise ValueError("attention_dim must be a positive integer.")
    if c["model"] == "transformer":
        variant = c.get("encoder_variant", "standard")
        if variant not in ("standard", "local", "relative", "local_relative"):
            raise ValueError("Unknown encoder_variant.")
        if variant != "standard":
            if c["norm_first"] or not c["bias"]:
                raise ValueError("Enhanced encoders require Post-LN (norm_first=false) and bias=true.")
            for key in ("local_dim", "local_num_heads", "relative_max_distance"):
                value = c.get(key, ENCODER_DEFAULTS[key])
                if type(value) is not int or value <= 0:
                    raise ValueError(f"{key} must be a positive integer.")
            if c.get("local_dim", 128) % c.get("local_num_heads", 4):
                raise ValueError("local_dim must be divisible by local_num_heads.")
            normalize_kernel_sizes(c.get("local_kernel_sizes", "3,5"))
        if c["teacher_forcing_ratio"] != 1.0:
            raise ValueError("Transformer requires teacher_forcing_ratio=1.0.")
        if any(type(c[key]) is not int or c[key] <= 0 for key in ("embedding_dim", "nhead", "dim_feedforward")):
            raise ValueError("Invalid Transformer attention/FFN dimensions.")
        if c["embedding_dim"] % c["nhead"] or c["activation"] not in ("relu", "gelu"):
            raise ValueError("Transformer requires embedding_dim divisible by nhead and activation relu or gelu.")
    if c["data_source"] not in ("local", "hf"):
        raise ValueError("data_source must be local or hf.")
    for key in ("min_freq", "embedding_dim", "hidden_size", "num_layers", "batch_size",
                "eval_batch_size", "epochs", "patience", "max_new_tokens"):
        if not isinstance(c[key], int) or isinstance(c[key], bool) or c[key] <= 0:
            raise ValueError(f"{key} must be a positive integer.")
    for key in ("num_workers", "fixed_sample_count", "seed"):
        if not isinstance(c[key], int) or c[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer.")
    for key in ("dropout", "teacher_forcing_ratio", "learning_rate", "adam_beta1", "adam_beta2",
                "adam_eps", "weight_decay", "max_grad_norm"):
        if not isinstance(c[key], (int, float)) or not math.isfinite(c[key]):
            raise ValueError(f"{key} must be finite and numeric.")
    if not 0 <= c["dropout"] < 1 or not 0 <= c["teacher_forcing_ratio"] <= 1:
        raise ValueError("dropout must be in [0,1); teacher_forcing_ratio in [0,1].")
    if c["learning_rate"] <= 0 or c["adam_eps"] <= 0 or c["max_grad_norm"] <= 0:
        raise ValueError("learning_rate, adam_eps and max_grad_norm must be positive.")
    if c["weight_decay"] < 0 or not all(0 <= c[k] < 1 for k in ("adam_beta1", "adam_beta2")):
        raise ValueError("Invalid Adam settings.")


def checkpoint_parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-source", choices=["local", "hf"], default="local")
    p.add_argument("--data-dir", default="data/multi30k")
    p.add_argument("--dataset-revision", default="main")
    p.add_argument("--cache-dir", default=".cache/huggingface")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--gpus", default="0")
    return p


def evaluation_parser():
    p = checkpoint_parser("Evaluate a selected checkpoint on the full validation or test split.")
    p.add_argument("--split", choices=["validation", "test"], default="test")
    p.add_argument("--batch-size", type=int, default=None, help="Default: checkpoint eval_batch_size.")
    p.add_argument("--max-new-tokens", type=int, default=None, help="Default: checkpoint setting.")
    p.add_argument("--output-root", default="evaluations")
    p.add_argument("--output-dir", type=Path, help="Save the two test files directly in this directory.")
    return p
