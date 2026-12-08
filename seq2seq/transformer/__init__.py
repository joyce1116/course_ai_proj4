"""Transformer encoder and decoder with on-demand attention extraction."""

import math

import torch
from torch import nn

from ..models import Seq2Seq


class SinusoidalPosition(nn.Module):
    def __init__(self, dimension, dropout):
        super().__init__()
        self.dimension = dimension
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("pe", self._make(128), persistent=False)

    def _make(self, length, device=None):
        positions = torch.arange(length, device=device, dtype=torch.float32)[:, None]
        rates = torch.exp(torch.arange(0, self.dimension, 2, device=device, dtype=torch.float32)
                          * (-math.log(10000.0) / self.dimension))
        pe = torch.zeros(1, length, self.dimension, device=device)
        pe[0, :, 0::2] = torch.sin(positions * rates)
        pe[0, :, 1::2] = torch.cos(positions * rates[:self.dimension // 2])
        return pe

    def forward(self, value):
        if value.size(1) > self.pe.size(1):
            self.pe = self._make(value.size(1), value.device)
        return self.dropout(value + self.pe[:, :value.size(1)].to(dtype=value.dtype))


class TransformerSeq2Seq(Seq2Seq):
    def __init__(self, source_size, target_size, source_pad, target_pad, embedding_dim=256,
                 num_layers=2, dropout=0.2, nhead=4, dim_feedforward=256,
                 activation="relu", norm_first=False, bias=True):
        super().__init__()
        self.source_pad, self.target_pad = source_pad, target_pad
        self.dimension = embedding_dim
        self.source_embedding = nn.Embedding(source_size, embedding_dim, padding_idx=source_pad)
        self.target_embedding = nn.Embedding(target_size, embedding_dim, padding_idx=target_pad)
        self.position = SinusoidalPosition(embedding_dim, dropout)
        self.transformer = nn.Transformer(
            d_model=embedding_dim, nhead=nhead, num_encoder_layers=num_layers, num_decoder_layers=num_layers,
            dim_feedforward=dim_feedforward, dropout=dropout, activation=activation,
            batch_first=True, norm_first=norm_first, bias=bias)
        self.output_layer = nn.Linear(embedding_dim, target_size, bias=bias)

    @property
    def encoder(self):
        return self.transformer.encoder

    @property
    def decoder(self):
        return self.transformer.decoder

    def source_mask(self, source, lengths):
        return source.eq(self.source_pad) | (torch.arange(source.size(1), device=source.device)[None, :]
                                           >= lengths.to(source.device)[:, None])

    @staticmethod
    def causal_mask(length, device):
        return torch.ones(length, length, dtype=torch.bool, device=device).triu(1)

    def embed_source(self, source):
        return self.position(self.source_embedding(source) * math.sqrt(self.dimension))

    def embed_target(self, target):
        return self.position(self.target_embedding(target) * math.sqrt(self.dimension))

    def encode(self, source, source_lengths):
        padding = self.source_mask(source, source_lengths)
        return self.encoder(self.embed_source(source), src_key_padding_mask=padding), padding

    def decode_prefix(self, prefix, memory, source_padding):
        return self.decoder(self.embed_target(prefix), memory,
                            tgt_mask=self.causal_mask(prefix.size(1), prefix.device),
                            tgt_key_padding_mask=prefix.eq(self.target_pad),
                            memory_key_padding_mask=source_padding)

    def forward(self, source, source_lengths, target_input, teacher_forcing_ratio=1.0):
        if teacher_forcing_ratio != 1.0:
            raise ValueError("Transformer requires teacher_forcing_ratio=1.0.")
        memory, padding = self.encode(source, source_lengths)
        return self.output_layer(self.decode_prefix(target_input, memory, padding))

    def _start_generation(self, source, source_lengths):
        return self.encode(source, source_lengths)

    def _generation_step(self, prefix, state, active):
        memory, padding = state
        value = self.decode_prefix(prefix, memory, padding)
        return self.output_layer(value[:, -1]), state

    @torch.inference_mode()
    def attention_encode(self, source, source_lengths):
        """Diagnostic path only; explicit per-head weights using the trained layers."""
        if self.training:
            raise ValueError("Attention extraction requires eval().")
        padding = self.source_mask(source, source_lengths)
        value = self.embed_source(source)
        weights = []
        for layer in self.encoder.layers:
            query = layer.norm1(value) if layer.norm_first else value
            attended, heads = layer.self_attn(query, query, query, key_padding_mask=padding,
                                               need_weights=True, average_attn_weights=False)
            value = value + layer.dropout1(attended)
            if not layer.norm_first:
                value = layer.norm1(value)
            feed = layer.norm2(value) if layer.norm_first else value
            value = value + layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(feed)))))
            if not layer.norm_first:
                value = layer.norm2(value)
            weights.append(heads)
        if self.encoder.norm is not None:
            value = self.encoder.norm(value)
        return value, padding, weights

    @torch.inference_mode()
    def attention_decode(self, prefix, memory, source_padding):
        if self.training:
            raise ValueError("Attention extraction requires eval().")
        value = self.embed_target(prefix)
        causal, padding = self.causal_mask(prefix.size(1), prefix.device), prefix.eq(self.target_pad)
        self_heads, cross_heads = [], []
        for layer in self.decoder.layers:
            query = layer.norm1(value) if layer.norm_first else value
            attended, heads = layer.self_attn(query, query, query, attn_mask=causal, key_padding_mask=padding,
                                               need_weights=True, average_attn_weights=False)
            value = value + layer.dropout1(attended)
            if not layer.norm_first:
                value = layer.norm1(value)
            query = layer.norm2(value) if layer.norm_first else value
            attended, cross = layer.multihead_attn(query, memory, memory, key_padding_mask=source_padding,
                                                   need_weights=True, average_attn_weights=False)
            value = value + layer.dropout2(attended)
            if not layer.norm_first:
                value = layer.norm2(value)
            feed = layer.norm3(value) if layer.norm_first else value
            value = value + layer.dropout3(layer.linear2(layer.dropout(layer.activation(layer.linear1(feed)))))
            if not layer.norm_first:
                value = layer.norm3(value)
            self_heads.append(heads)
            cross_heads.append(cross)
        if self.decoder.norm is not None:
            value = self.decoder.norm(value)
        return self.output_layer(value), self_heads, cross_heads


@torch.inference_mode()
def generation_attention(model, source_ids, source_vocab, target_vocab, max_new_tokens=100):
    """One source including BOS/EOS; CPU tensors retain [head, query, key].

    Each diagnostic step uses the generated prefix. Decoder maps retain the
    current query only; encoder maps retain every non-padding source query.
    """
    if not isinstance(model, TransformerSeq2Seq):
        raise ValueError("Attention extraction requires a Transformer checkpoint.")
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive.")
    model.eval()
    device = next(model.parameters()).device
    source = torch.tensor([source_ids], dtype=torch.long, device=device)
    lengths = torch.tensor([len(source_ids)], dtype=torch.long)
    generated = model.generate(source, lengths, target_vocab.bos, target_vocab.eos, target_vocab.pad,
                               max_new_tokens, return_probabilities=True)
    steps = generated.steps[0].item()
    tokens = generated.token_ids[0, :steps].tolist()
    probabilities = generated.probabilities[0, :steps].tolist()
    memory, padding, encoder = model.attention_encode(source, lengths)
    valid = ~padding[0]
    prefix = torch.tensor([[target_vocab.bos]], dtype=torch.long, device=device)
    trace = []
    for token, probability in zip(tokens, probabilities):
        _, self_maps, cross_maps = model.attention_decode(prefix, memory, padding)
        trace.append({"prefix_tokens": [target_vocab.itos[i] for i in prefix[0].tolist()],
                      "token": target_vocab.itos[token], "probability": probability,
                      "decoder_self": [heads[0, :, -1:, :].cpu().clone() for heads in self_maps],
                      "decoder_cross": [heads[0, :, -1:, :][..., valid].cpu() for heads in cross_maps]})
        prefix = torch.cat((prefix, torch.tensor([[token]], device=device)), dim=1)
    return {"source_tokens": [source_vocab.itos[i] for i in source[0, valid].tolist()],
            "encoder_self": [heads[0][:, valid, :][..., valid].cpu() for heads in encoder], "steps": trace}
