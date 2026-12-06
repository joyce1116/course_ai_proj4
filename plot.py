"""Replot a completed or interrupted experiment without loading a model."""

import argparse
from pathlib import Path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    from seq2seq.plotting import plot_history

    print(plot_history(args.history, args.output_dir).resolve())
