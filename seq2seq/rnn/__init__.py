"""LSTM encoder and decoder."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from ..models import Seq2Seq


class LSTMSeq2Seq(Seq2Seq):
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

    def _start_generation(self, source, source_lengths):
        return self.encode(source, source_lengths)

    def _generation_step(self, prefix, state, active):
        logits, next_state = self.decode_step(prefix[:, -1], state)
        state = tuple(torch.where(active[None, :, None], new, old)
                      for old, new in zip(state, next_state))
        return logits, state
