"""Case-sensitive corpus BLEU and macro sample ROUGE-L, with shared processing."""

from nltk.tokenize.treebank import TreebankWordDetokenizer
from nltk.translate.bleu_score import corpus_bleu

from .data import SPECIALS


BLEU_WEIGHTS = {"bleu1": (1.0,), "bleu2": (0.5, 0.5), "bleu4": (0.25, 0.25, 0.25, 0.25)}
BERTSCORE_MODEL = "microsoft/deberta-large-mnli"


class TextProcessor:
    def __init__(self, tokenizers):
        self.tokenizers = tokenizers
        self.detokenizer = TreebankWordDetokenizer()

    def detokenize(self, words):
        return self.detokenizer.detokenize([w for w in words if w not in SPECIALS])

    def prepare(self, text):
        # Apply the identical round trip to both prediction and reference.
        words = [w for w in self.tokenizers.tokenize(text, "en") if w not in SPECIALS]
        clean = self.detokenize(words)
        tokens = [w for w in self.tokenizers.tokenize(clean, "en") if w not in SPECIALS]
        return clean, tokens

def bleu(rows, order=4):
    if not rows:
        raise ValueError("Cannot score an empty dataset.")
    references = [[row["reference_tokens"]] for row in rows]
    predictions = [row["prediction_tokens"] for row in rows]
    return float(100.0 * corpus_bleu(references, predictions, weights=BLEU_WEIGHTS[f"bleu{order}"],
                                    smoothing_function=None, auto_reweigh=False))


def rouge_l_f1(reference, prediction):
    if not reference or not prediction:
        return 0.0
    # LCS length; one row of memory. No lowercasing, punctuation removal or stemmer.
    previous = [0] * (len(prediction) + 1)
    for ref_token in reference:
        current = [0]
        for index, pred_token in enumerate(prediction, 1):
            current.append(previous[index - 1] + 1 if ref_token == pred_token
                           else max(previous[index], current[-1]))
        previous = current
    return 2.0 * previous[-1] / (len(reference) + len(prediction))


def rouge_l(rows):
    return sum(rouge_l_f1(r["reference_tokens"], r["prediction_tokens"]) for r in rows) / len(rows)
