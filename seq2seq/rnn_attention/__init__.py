"""LSTM output-fusion additive attention, optionally conditioned on scalar coverage.

Variant: q_t is the current top-layer decoder output. It attends to encoder
outputs, then tanh([q_t; context_t] W_f + b_f) feeds the vocabulary classifier.
Coverage is the unbounded sum of PREVIOUS attention rows, without fertility,
input feeding or auxiliary loss. This is not the full decoder/coverage model
from either paper:
Bahdanau et al. https://arxiv.org/abs/1409.0473
Tu et al. (ACL 2016) https://aclanthology.org/P16-1008/
"""

from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from ..rnn import LSTMSeq2Seq


@dataclass
class AttentionState:
    memory: torch.Tensor
    keys: torch.Tensor
    padding: torch.Tensor
    recurrent: tuple[torch.Tensor, torch.Tensor]
    coverage: torch.Tensor | None = None


class AdditiveAttention(nn.Module):
    def __init__(self, hidden_size, attention_dim):
        super().__init__()
        self.source_projection = nn.Linear(hidden_size, attention_dim, bias=False)
        self.query_projection = nn.Linear(hidden_size, attention_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(attention_dim))
        self.score = nn.Linear(attention_dim, 1, bias=False)

    def forward(self, query, keys, padding, coverage_term=None):
        energy = keys[:, None, :, :] + self.query_projection(query)[:, :, None, :] + self.bias
        if coverage_term is not None:
            energy = energy + coverage_term[:, None, :, :]
        scores = self.score(torch.tanh(energy)).squeeze(-1)
        return scores.masked_fill(padding[:, None, :], -torch.inf).softmax(dim=-1)


class AttentionLSTMSeq2Seq(LSTMSeq2Seq):
    def __init__(self, source_size, target_size, source_pad, target_pad, embedding_dim=256,
                 hidden_size=256, num_layers=2, dropout=0.2, attention_dim=128,
                 use_coverage=False, target_eos=3):
        super().__init__(source_size, target_size, source_pad, target_pad, embedding_dim,
                         hidden_size, num_layers, dropout)
        self.source_pad, self.target_pad, self.target_eos = source_pad, target_pad, target_eos
        self.use_coverage = use_coverage
        self.attention = AdditiveAttention(hidden_size, attention_dim)
        self.fusion = nn.Linear(2 * hidden_size, hidden_size, bias=True)
        self.coverage_projection = nn.Linear(1, attention_dim, bias=False) if use_coverage else None
        if self.coverage_projection is not None:
            nn.init.zeros_(self.coverage_projection.weight)

    def encode(self, source, source_lengths):
        embedded = self.dropout(self.source_embedding(source))
        packed = pack_padded_sequence(embedded, source_lengths.cpu(), batch_first=True, enforce_sorted=False)
        encoded, recurrent = self.encoder(packed)
        memory, _ = pad_packed_sequence(encoded, batch_first=True, total_length=source.size(1))
        padding = source.eq(self.source_pad) | (torch.arange(source.size(1), device=source.device)[None, :]
                                               >= source_lengths.to(source.device)[:, None])
        keys = self.attention.source_projection(memory)  # exactly once per encoding
        coverage = memory.new_zeros(memory.shape[:2]) if self.use_coverage else None
        return AttentionState(memory, keys, padding, recurrent, coverage)

    def _attend(self, query, state, coverage=None):
        term = self.coverage_projection(coverage.unsqueeze(-1)) if self.use_coverage else None
        alpha = self.attention(query, state.keys, state.padding, term)
        context = torch.bmm(alpha, state.memory)
        fused = torch.tanh(self.fusion(torch.cat((query, context), dim=-1)))
        return fused, alpha

    def forward(self, source, source_lengths, target_input, teacher_forcing_ratio=1.0):
        if teacher_forcing_ratio != 1.0:
            raise ValueError("Attention/Coverage LSTM requires teacher_forcing_ratio=1.0.")
        state = self.encode(source, source_lengths)
        query, _ = self.decoder(self.dropout(self.target_embedding(target_input)), state.recurrent)
        fused = []
        if not self.use_coverage:
            # Bound temporary [B,T,S,A] allocations while parallelizing attention.
            for start in range(0, query.size(1), 16):
                value, _ = self._attend(query[:, start:start + 16], state)
                fused.append(value)
        else:
            coverage = state.coverage
            # Input EOS means the preceding output already ended. The query that
            # predicts EOS has a non-EOS prefix token and is still active.
            active = target_input.ne(self.target_pad) & target_input.eq(self.target_eos).cumsum(1).eq(0)
            for step in range(query.size(1)):
                value, alpha = self._attend(query[:, step:step + 1], state, coverage)
                fused.append(value)
                coverage = coverage + alpha[:, 0] * active[:, step, None].to(alpha.dtype)
        return self.output_layer(self.dropout(torch.cat(fused, dim=1)))

    def _start_generation(self, source, source_lengths):
        return self.encode(source, source_lengths)

    def generation_step_with_attention(self, prefix, state, active):
        query, recurrent = self.decoder(self.dropout(self.target_embedding(prefix[:, -1:])), state.recurrent)
        fused, alpha = self._attend(query, state, state.coverage)
        alpha = alpha[:, 0] * active[:, None].to(alpha.dtype)
        recurrent = tuple(torch.where(active[None, :, None], new, old)
                          for old, new in zip(state.recurrent, recurrent))
        coverage = state.coverage + alpha if state.coverage is not None else None
        next_state = replace(state, recurrent=recurrent, coverage=coverage)
        return self.output_layer(self.dropout(fused[:, 0])), next_state, alpha

    def _generation_step(self, prefix, state, active):
        logits, next_state, _ = self.generation_step_with_attention(prefix, state, active)
        return logits, next_state


@torch.inference_mode()
def generation_attention(model, source_ids, source_vocab, target_vocab, max_new_tokens=100):
    """Generated-prefix trace. Source BOS/EOS and emitted EOS are kept, PAD is not.

    Initial target BOS is only a prefix, not a generated row. If greedy decoding
    emits PAD, its row is omitted but 1-based step indices retain the actual time
    index and C_before/C_after retain the actual model's cumulative attention.
    For ordinary attention C is diagnostic only and never enters its scores.
    """
    if not isinstance(model, AttentionLSTMSeq2Seq) or max_new_tokens <= 0:
        raise ValueError("Requires an Attention/Coverage LSTM and positive max_new_tokens.")
    model.eval()
    device = next(model.parameters()).device
    source = torch.tensor([source_ids], dtype=torch.long, device=device)
    state = model._start_generation(source, torch.tensor([len(source_ids)], dtype=torch.long))
    valid = ~state.padding[0]
    if state.coverage is None:
        state = replace(state, coverage=state.memory.new_zeros(state.memory.shape[:2]))
    prefix = torch.tensor([[target_vocab.bos]], dtype=torch.long, device=device)
    rows = []
    for index in range(max_new_tokens):
        before = state.coverage
        logits, state, alpha = model.generation_step_with_attention(
            prefix, state, torch.ones(1, dtype=torch.bool, device=device))
        token = logits.argmax(-1).item()
        if token != target_vocab.pad:
            rows.append({"step": index + 1, "token": target_vocab.itos[token], "token_id": token,
                         "probability": logits.softmax(-1)[0, token].item(),
                         "alpha": alpha[0, valid].cpu(), "C_before": before[0, valid].cpu(),
                         "C_after": state.coverage[0, valid].cpu()})
        prefix = torch.cat((prefix, prefix.new_tensor([[token]])), dim=1)
        if token == target_vocab.eos:
            break
    return {"source_tokens": [source_vocab.itos[i] for i in source[0, valid].tolist()],
            "initial_target_token": target_vocab.itos[target_vocab.bos],
            "source_includes_bos_eos": True, "coverage_in_scores": model.use_coverage,
            "steps": rows}
