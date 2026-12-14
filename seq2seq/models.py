"""Shared Seq2Seq interface, greedy decoding and model factory."""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class Generation:
    token_ids: torch.Tensor  # [batch, max_new_tokens], excludes the initial BOS
    steps: torch.Tensor      # Emitted tokens, including the first EOS when present
    finished: torch.Tensor   # Whether EOS was emitted within the generation limit
    probabilities: torch.Tensor | None = None


class Seq2Seq(nn.Module):
    def forward(self, source, source_lengths, target_input, teacher_forcing_ratio=1.0):
        raise NotImplementedError

    def _start_generation(self, source, source_lengths):
        raise NotImplementedError

    def _generation_step(self, prefix, state, active):
        raise NotImplementedError

    @torch.inference_mode()
    def generate(self, source, source_lengths, bos_id, eos_id, pad_id, max_new_tokens=100,
                 *, return_probabilities=False):
        if self.training or max_new_tokens <= 0:
            raise ValueError("Generation requires eval() and positive max_new_tokens.")
        state = self._start_generation(source, source_lengths)
        batch = source.size(0)
        prefix = torch.full((batch, max_new_tokens + 1), pad_id, device=source.device, dtype=torch.long)
        prefix[:, 0] = bos_id
        steps = torch.zeros(batch, device=source.device, dtype=torch.long)
        finished = torch.zeros(batch, device=source.device, dtype=torch.bool)
        probabilities = torch.zeros(batch, max_new_tokens, device=source.device) if return_probabilities else None
        for index in range(max_new_tokens):
            active = ~finished
            logits, state = self._generation_step(prefix[:, :index + 1], state, active)
            selected = torch.where(active, logits.argmax(-1), pad_id)
            prefix[:, index + 1] = selected
            if probabilities is not None:
                chosen = logits.softmax(-1).gather(1, selected[:, None])[:, 0]
                probabilities[:, index] = torch.where(active, chosen, 0.0)
            steps += active.long()
            finished |= active & selected.eq(eos_id)
            if finished.all().item():
                break
        return Generation(prefix[:, 1:], steps, finished, probabilities)


def build_model(config, source_vocab, target_vocab):
    if config["model"] in ("rnn_attention", "rnn_coverage"):
        from .rnn_attention import AttentionLSTMSeq2Seq

        return AttentionLSTMSeq2Seq(
            len(source_vocab), len(target_vocab), source_vocab.pad, target_vocab.pad,
            embedding_dim=config["embedding_dim"], hidden_size=config["hidden_size"],
            num_layers=config["num_layers"], dropout=config["dropout"],
            attention_dim=config.get("attention_dim", 128), use_coverage=config["model"] == "rnn_coverage",
            target_eos=target_vocab.eos,
        )
    if config["model"] == "transformer":
        from .transformer import TransformerSeq2Seq

        return TransformerSeq2Seq(
            len(source_vocab), len(target_vocab), source_vocab.pad, target_vocab.pad,
            embedding_dim=config["embedding_dim"], num_layers=config["num_layers"], dropout=config["dropout"],
            nhead=config.get("nhead", 4), dim_feedforward=config.get("dim_feedforward", 256),
            activation=config.get("activation", "relu"), norm_first=config.get("norm_first", False),
            bias=config.get("bias", True),
            encoder_variant=config.get("encoder_variant", "standard"),
            local_dim=config.get("local_dim", 128), local_num_heads=config.get("local_num_heads", 4),
            local_kernel_sizes=config.get("local_kernel_sizes", "3,5"),
            relative_max_distance=config.get("relative_max_distance", 16),
        )
    if config["model"] != "rnn":
        raise ValueError(f"Unknown model: {config['model']}")
    from .rnn import LSTMSeq2Seq

    return LSTMSeq2Seq(len(source_vocab), len(target_vocab), source_vocab.pad, target_vocab.pad,
                       embedding_dim=config["embedding_dim"], hidden_size=config["hidden_size"],
                       num_layers=config["num_layers"], dropout=config["dropout"])


def parameter_counts(model):
    names = ["source_embedding", "target_embedding", "encoder", "decoder", "output_layer"]
    names += [name for name in ("attention", "fusion", "coverage_projection")
              if getattr(model, name, None) is not None]
    groups = {name: sum(p.numel() for p in getattr(model, name).parameters() if p.requires_grad)
              for name in names}
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if sum(groups.values()) != total:
        raise RuntimeError("Parameter groups must partition every trainable parameter.")
    return {**groups, "total_trainable": total}
