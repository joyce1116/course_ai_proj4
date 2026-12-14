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
                 activation="relu", norm_first=False, bias=True, encoder_variant="standard",
                 local_dim=128, local_num_heads=4, local_kernel_sizes="3,5", relative_max_distance=16):
        super().__init__()
        self.source_pad, self.target_pad = source_pad, target_pad
        self.dimension = embedding_dim
        self.encoder_variant = encoder_variant
        self.source_embedding = nn.Embedding(source_size, embedding_dim, padding_idx=source_pad)
        self.target_embedding = nn.Embedding(target_size, embedding_dim, padding_idx=target_pad)
        self.position = SinusoidalPosition(embedding_dim, dropout)
        self.transformer = nn.Transformer(
            d_model=embedding_dim, nhead=nhead, num_encoder_layers=num_layers, num_decoder_layers=num_layers,
            dim_feedforward=dim_feedforward, dropout=dropout, activation=activation,
            batch_first=True, norm_first=norm_first, bias=bias)
        self.output_layer = nn.Linear(embedding_dim, target_size, bias=bias)
        if encoder_variant not in ("standard", "local", "relative", "local_relative"):
            raise ValueError("Unknown encoder_variant.")
        if encoder_variant != "standard":
            from ..config import normalize_kernel_sizes
            from .encoder import EnhancedEncoder

            if norm_first or not bias or local_dim <= 0 or local_num_heads <= 0 or local_dim % local_num_heads:
                raise ValueError("Enhanced encoders require Post-LN, bias and valid local dimensions.")
            if relative_max_distance <= 0:
                raise ValueError("relative_max_distance must be positive.")
            # Baseline initialization has finished. New modules restore CPU RNG
            # on exit, leaving both the shared backbone and dropout RNG intact.
            self.transformer.encoder = EnhancedEncoder(
                self.transformer.encoder, encoder_variant, embedding_dim, nhead, local_dim,
                local_num_heads, normalize_kernel_sizes(local_kernel_sizes), relative_max_distance)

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
        value = self.source_embedding(source) * math.sqrt(self.dimension)
        if "relative" in self.encoder_variant:
            return self.position.dropout(value)
        return self.position(value)

    def embed_target(self, target):
        return self.position(self.target_embedding(target) * math.sqrt(self.dimension))

    def encode(self, source, source_lengths, *, disable_local=False, disabled_scales=()):
        padding = self.source_mask(source, source_lengths)
        if self.encoder_variant != "standard":
            memory = self.encoder(self.embed_source(source), src_key_padding_mask=padding,
                                  disable_local=disable_local, disabled_scales=disabled_scales)
            return memory, padding
        if disable_local or disabled_scales:
            raise ValueError("The standard encoder has no local branch to disable.")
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
    def attention_encode(self, source, source_lengths, *, return_details=False,
                         disable_local=False, disabled_scales=()):
        """Diagnostic path only; explicit per-head weights using the trained layers."""
        if self.training:
            raise ValueError("Attention extraction requires eval().")
        padding = self.source_mask(source, source_lengths)
        value = self.embed_source(source)
        if self.encoder_variant != "standard":
            memory, details = self.encoder(value, src_key_padding_mask=padding, return_details=True,
                                           disable_local=disable_local, disabled_scales=disabled_scales)
            result = (memory, padding, [layer["attention"] for layer in details])
            return (*result, details) if return_details else result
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
        # Standard may use native nested-tensor PAD handling. Preserve that
        # actual memory rather than exposing the manual path's PAD convention.
        value = self.encoder(self.embed_source(source), src_key_padding_mask=padding)
        result = (value, padding, weights)
        return (*result, []) if return_details else result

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
def generation_attention(model, source_ids, source_vocab, target_vocab, max_new_tokens=100, *, include_interventions=False):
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
    memory, padding, encoder, details = model.attention_encode(source, lengths, return_details=True)
    valid = ~padding[0]
    interventions = {}
    if include_interventions:
        if "local" not in model.encoder_variant:
            raise ValueError("Local branch interventions require local or local_relative.")
        interventions["local_off"] = model.encode(source, lengths, disable_local=True)
        for scale in model.encoder.layers[0].local.kernels:
            interventions[f"kernel_{scale}_off"] = model.encode(source, lengths, disabled_scales=(scale,))
    prefix = torch.tensor([[target_vocab.bos]], dtype=torch.long, device=device)
    trace = []
    for token, probability in zip(tokens, probabilities):
        _, self_maps, cross_maps = model.attention_decode(prefix, memory, padding)
        row = {"prefix_tokens": [target_vocab.itos[i] for i in prefix[0].tolist()],
               "token": target_vocab.itos[token], "probability": probability,
               "decoder_self": [heads[0, :, -1:, :].cpu().clone() for heads in self_maps],
               "decoder_cross": [heads[0, :, -1:, :][..., valid].cpu() for heads in cross_maps]}
        if interventions:
            # Every candidate is the full model's chosen token. Neither a
            # reference nor an intervention's own greedy history is fed back.
            full = model.output_layer(model.decode_prefix(prefix, memory, padding)[:, -1]).log_softmax(-1)[0, token].item()
            row["log_probability"] = full
            row["interventions"] = {}
            for name, (other_memory, other_padding) in interventions.items():
                logp = model.output_layer(model.decode_prefix(prefix, other_memory, other_padding)[:, -1]).log_softmax(-1)[0, token].item()
                row["interventions"][name] = {"log_probability": logp, "delta_log_probability": logp - full}
        trace.append(row)
        prefix = torch.cat((prefix, torch.tensor([[token]], device=device)), dim=1)
    result = {"source_tokens": [source_vocab.itos[i] for i in source[0, valid].tolist()],
              "encoder_self": [heads[0][:, valid, :][..., valid].cpu() for heads in encoder], "steps": trace}
    if details:
        result["encoder_variant"] = model.encoder_variant
        result["encoder_details"] = []
        for layer in details:
            exported = {"attention": layer["attention"][0][:, valid, :][..., valid].cpu(),
                        "global_output": layer["global_output"][0, valid].cpu()}
            if "S_cc" in layer:
                for key in ("S_cc", "S_cp", "S_pc"):
                    exported[key] = layer[key][0][:, valid, :][..., valid].cpu()
                for key in ("signed_distances", "clipped_distances"):
                    exported[key] = layer[key][valid][:, valid].cpu()
            if "local" in layer:
                local = layer["local"]
                exported["local"] = {
                    "kernel_weights": {key: value[0][:, valid, :].cpu() for key, value in local["kernel_weights"].items()},
                    "scale_outputs": {key: value[0, valid].cpu() for key, value in local["scale_outputs"].items()},
                    "output": local["output"][0, valid].cpu(),
                }
            result["encoder_details"].append(exported)
    return result
