"""Common teacher-forced / autoregressive interface for future model comparisons."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


@dataclass
class Generation:
    token_ids: torch.Tensor  # [batch, max_new_tokens], PAD after the first EOS
    steps: torch.Tensor      # newly emitted tokens, includes EOS when present
    finished: torch.Tensor   # EOS seen; False means truncated at generation limit


class LSTMSeq2Seq(nn.Module):
    """Unidirectional LSTM encoder/decoder; no attention or pretrained weights.

    Embedding dropout, inter-layer LSTM dropout, and decoder output dropout all
    use the same configured probability. For one layer, inter-layer dropout is 0.
    All encoder layers' final h/c directly initialize corresponding decoder layers.
    """

    def __init__(self, source_size, target_size, source_pad, target_pad, embedding_dim=256,
                 hidden_size=256, num_layers=2, dropout=0.2):
        super().__init__()
        self.source_embedding = nn.Embedding(source_size, embedding_dim, padding_idx=source_pad)
        self.target_embedding = nn.Embedding(target_size, embedding_dim, padding_idx=target_pad)
        recurrent_dropout = dropout if num_layers > 1 else 0.0
        self.encoder = nn.LSTM(embedding_dim, hidden_size, num_layers=num_layers,
                               dropout=recurrent_dropout, batch_first=True, bidirectional=False)
        self.decoder = nn.LSTM(embedding_dim, hidden_size, num_layers=num_layers,
                               dropout=recurrent_dropout, batch_first=True, bidirectional=False)
        self.output_layer = nn.Linear(hidden_size, target_size)
        self.dropout = nn.Dropout(dropout)

    def encode(self, source, source_lengths):
        embedded = self.dropout(self.source_embedding(source))
        packed = pack_padded_sequence(embedded, source_lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, state = self.encoder(packed)
        return state

    def decode_step(self, token, state):
        embedded = self.dropout(self.target_embedding(token.unsqueeze(1)))
        output, state = self.decoder(embedded, state)
        return self.output_layer(self.dropout(output[:, 0])), state

    def forward(self, source, source_lengths, target_input, teacher_forcing_ratio=1.0):
        """target_input = full_target[:, :-1]; labels = full_target[:, 1:]."""
        state = self.encode(source, source_lengths)
        if teacher_forcing_ratio == 1.0:
            embedded = self.dropout(self.target_embedding(target_input))
            output, _ = self.decoder(embedded, state)
            return self.output_layer(self.dropout(output))
        # Optional scheduled sampling is configurable, but disabled by default.
        outputs = []
        token = target_input[:, 0]
        for t in range(target_input.size(1)):
            logits, state = self.decode_step(token, state)
            outputs.append(logits)
            if t + 1 < target_input.size(1):
                use_truth = torch.rand(token.shape, device=source.device) < teacher_forcing_ratio
                token = torch.where(use_truth, target_input[:, t + 1], logits.argmax(dim=-1))
        return torch.stack(outputs, dim=1)

    @torch.inference_mode()
    def generate(self, source, source_lengths, bos_id, eos_id, pad_id, max_new_tokens=100):
        """Batched greedy argmax over the full vocabulary, without target inputs.

        Each row stops at its own first EOS. EOS at the last allowed step is a
        successful completion; only rows with no EOS are marked length-limited.
        """
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive.")
        if self.training:
            raise RuntimeError("Call model.eval() before autoregressive generation.")
        batch_size = source.size(0)
        state = self.encode(source, source_lengths)
        token = torch.full((batch_size,), bos_id, dtype=torch.long, device=source.device)
        result = torch.full((batch_size, max_new_tokens), pad_id, dtype=torch.long, device=source.device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=source.device)
        steps = torch.zeros(batch_size, dtype=torch.long, device=source.device)
        for index in range(max_new_tokens):
            logits, next_state = self.decode_step(token, state)
            active = ~finished
            # Preserve completed rows' states even while other rows continue.
            state = tuple(torch.where(active[None, :, None], new, old)
                          for old, new in zip(state, next_state))
            token = torch.where(active, logits.argmax(dim=-1), pad_id)
            result[:, index] = token
            steps += active.long()
            finished |= active & token.eq(eos_id)
            if finished.all().item():
                break
        return Generation(result, steps, finished)


def build_model(config, source_vocab, target_vocab):
    # Register a Transformer here later, keeping forward/generate contracts.
    if config["model"] != "rnn":
        raise ValueError(f"Unknown model: {config['model']}")
    return LSTMSeq2Seq(len(source_vocab), len(target_vocab), source_vocab.pad, target_vocab.pad,
                       embedding_dim=config["embedding_dim"], hidden_size=config["hidden_size"],
                       num_layers=config["num_layers"], dropout=config["dropout"])


def parameter_counts(model):
    groups = {name: sum(p.numel() for p in getattr(model, name).parameters() if p.requires_grad)
              for name in ("source_embedding", "target_embedding", "encoder", "decoder", "output_layer")}
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if sum(groups.values()) != total:
        raise RuntimeError("Parameter groups must partition every trainable parameter.")
    return {**groups, "total_trainable": total, "precision": "float32",
            "encoder_decoder_counts_exclude_embeddings": True,
            "padding_embedding_rows_included": True}
