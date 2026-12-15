"""Reusable full-split loss and autoregressive prediction loops."""

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from .data import DynamicCollator
from .metrics import TextProcessor


@torch.inference_mode()
def validation_loss(model, loader, device, target_pad):
    model.eval()
    loss_sum = 0.0
    token_count = 0
    for batch in loader:
        source = batch["source"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        logits = model(source, batch["source_lengths"], target[:, :-1], teacher_forcing_ratio=1.0)
        labels = target[:, 1:]
        loss_sum += F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                                    ignore_index=target_pad, reduction="sum").item()
        token_count += labels.ne(target_pad).sum().item()
    if token_count == 0:
        raise RuntimeError("No effective target tokens.")
    return loss_sum / token_count


@torch.inference_mode()
def generate_predictions(model, loader, device, target_vocab, tokenizers, max_new_tokens):
    model.eval()
    processor = TextProcessor(tokenizers)
    predictions = []
    for batch in loader:
        source = batch["source"].to(device, non_blocking=True)
        generated = model.generate(source, batch["source_lengths"], target_vocab.bos,
                                   target_vocab.eos, target_vocab.pad, max_new_tokens)
        token_ids = generated.token_ids.cpu().tolist()
        steps = generated.steps.cpu().tolist()
        finished = generated.finished.cpu().tolist()
        for row, ids, count, ended in zip(batch["rows"], token_ids, steps, finished):
            content = target_vocab.decode(ids[:count])
            prediction, prediction_tokens = processor.prepare(processor.detokenize(content))
            reference_text, reference_tokens = processor.prepare(row["en"])
            predictions.append({
                "sample_id": row["sample_id"], "split": row["split"], "source": row["de"],
                "reference": row["en"], "prediction": prediction,
                "source_length": len(row["source_tokens"]),
                "generated_length": len(content), "generated_steps": count,
                "ended_with_eos": ended, "hit_length_limit": not ended,
                "reached_max_new_tokens": count == max_new_tokens,
                "reference_metric_text": reference_text, "reference_tokens": reference_tokens,
                "prediction_tokens": prediction_tokens, "generated_token_ids": ids[:count],
            })
    if len(predictions) != len(loader.dataset):
        raise RuntimeError("Generation must retain every sample, including empty predictions.")
    return predictions


FIXED_SAMPLE_IDS = tuple(range(8))


@torch.inference_mode()
def sample_trace(model, dataset, source_vocab, target_vocab, device, max_new_tokens):
    loader = DataLoader(Subset(dataset, FIXED_SAMPLE_IDS), batch_size=8, shuffle=False,
                        collate_fn=DynamicCollator(source_vocab.pad, target_vocab.pad),
                        generator=torch.Generator().manual_seed(42))
    model.eval()
    traces = []
    for batch in loader:
        output = model.generate(batch["source"].to(device), batch["source_lengths"], target_vocab.bos,
                                target_vocab.eos, target_vocab.pad, max_new_tokens, return_probabilities=True)
        for row, ids, probs, steps in zip(batch["rows"], output.token_ids.cpu().tolist(),
                                         output.probabilities.cpu().tolist(), output.steps.cpu().tolist()):
            traces.append({"sample_id": row["sample_id"], "tokens": [target_vocab.itos[i] for i in ids[:steps]],
                           "probabilities": probs[:steps]})
    return traces
