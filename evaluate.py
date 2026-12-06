"""Independent final test evaluation; BERTScore is never imported by training."""

from seq2seq.config import configure_environment, evaluation_parser


if __name__ == "__main__":
    args = evaluation_parser().parse_args()
    configure_environment(args)
    from seq2seq.evaluation import evaluate

    evaluate(args)
