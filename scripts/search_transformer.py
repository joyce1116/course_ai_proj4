"""Run the complete 108-group Transformer grid serially."""

import argparse
import itertools
import signal
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GRID = (("3e-4", "5e-4", "1e-3"), ("0.1", "0.2", "0.3"), ("64", "128", "256"),
        ("0", "1e-6", "1e-5", "1e-4"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--data-dir", default="data/multi30k")
    parser.add_argument("--cache-dir", default=".cache/huggingface")
    parser.add_argument("--search-dir", default="outputs/transformer_search")
    args = parser.parse_args()
    failures = 0
    for group_id, (lr, dropout, batch_size, decay) in enumerate(itertools.product(*GRID), 1):
        print(f"[{group_id:03d}/108] lr={lr} dropout={dropout} batch_size={batch_size} weight_decay={decay}", flush=True)
        command = [sys.executable, "-m", "seq2seq.search", "--config", "configs/transformer.json",
                   "--group-id", str(group_id), "--compact-search", "--search-dir", args.search_dir,
                   "--gpus", args.gpus, "--data-dir", args.data_dir, "--cache-dir", args.cache_dir,
                   "--learning-rate", lr, "--dropout", dropout, "--batch-size", batch_size, "--weight-decay", decay]
        # A separate foreground process frees GPU resources after each trial.
        worker = subprocess.Popen(command, cwd=ROOT)

        def stop_worker(signum, frame):
            if worker.poll() is None:
                worker.terminate()
            raise KeyboardInterrupt

        previous_handler = signal.signal(signal.SIGTERM, stop_worker)
        try:
            code = worker.wait()
        except KeyboardInterrupt:
            try:
                worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                worker.terminate()
                worker.wait()
            return 130
        finally:
            signal.signal(signal.SIGTERM, previous_handler)
        if code in (130, 143, -2, -15):
            return 130
        if code == 2:
            return 2  # Incompatible output directory or command line.
        failures += int(code != 0)
    print(f"Search finished. Failed groups: {failures}. Results: {args.search_dir}", flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
