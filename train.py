"""Server entry point. CLI/environment setup intentionally precedes torch imports."""

from seq2seq.config import configure_environment, parse_train_args


if __name__ == "__main__":
    args = parse_train_args()
    configure_environment(args)
    from seq2seq.training import train

    train(args)
