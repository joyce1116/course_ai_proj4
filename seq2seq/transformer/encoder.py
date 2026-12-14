"""Explicit Post-LN encoder layers; diagnostics use the training computation.

Relative sign convention: delta(i,j)=clip(j-i,-K,K). The cp term uses delta(i,j),
and the pc term uses delta(j,i). Relative encoders replace source absolute PE;
target absolute PE and the entire decoder remain unchanged.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def masked_softmax(scores, valid):
    masked = scores.masked_fill(~valid, -torch.inf)
    masked = masked.masked_fill(~valid.any(dim=-1, keepdim=True), 0.0)
    return masked.softmax(dim=-1).masked_fill(~valid, 0.0)


class DynamicLocalConvolution(nn.Module):
    def __init__(self, dimension, local_dim, heads, kernels):
        super().__init__()
        self.local_dim, self.heads, self.kernels = local_dim, heads, tuple(kernels)
        self.norm = nn.LayerNorm(dimension)
        self.input_projection = nn.Linear(dimension, 2 * local_dim)
        self.kernel_projection = nn.Linear(local_dim, heads * sum(kernels))
        self.output_projection = nn.Linear(len(kernels) * local_dim, dimension)

    def forward(self, value, padding, *, return_details=False, disable_local=False, disabled_scales=()):
        if not set(disabled_scales).issubset(self.kernels):
            raise ValueError("Unknown local convolution scale.")
        clean = value.masked_fill(padding[:, :, None], 0.0)
        local = F.glu(self.input_projection(self.norm(clean)), dim=-1)
        local = local.masked_fill(padding[:, :, None], 0.0)
        batch, length, _ = local.shape
        channels = self.local_dim // self.heads
        grouped = local.view(batch, length, self.heads, channels).permute(0, 2, 3, 1)
        logits = self.kernel_projection(local).split([self.heads * k for k in self.kernels], dim=-1)
        values, weights, scale_outputs = [], {}, {}
        for kernel, scale_logits in zip(self.kernels, logits):
            radius = kernel // 2
            neighbors = F.pad(grouped, (radius, radius)).unfold(-1, kernel, 1).permute(0, 3, 1, 4, 2)
            valid = F.pad(~padding, (radius, radius), value=False).unfold(1, kernel, 1)
            valid = valid[:, :, None, :] & ~padding[:, :, None, None]
            scale_weights = masked_softmax(scale_logits.reshape(batch, length, self.heads, kernel), valid)
            output = torch.einsum("bshk,bshkc->bshc", scale_weights, neighbors).reshape(batch, length, self.local_dim)
            if kernel in disabled_scales:
                output = torch.zeros_like(output)
            values.append(output)
            if return_details:
                weights[str(kernel)] = scale_weights.permute(0, 2, 1, 3)
                scale_outputs[str(kernel)] = output
        result = self.output_projection(torch.cat(values, dim=-1)).masked_fill(padding[:, :, None], 0.0)
        if disable_local:
            result = torch.zeros_like(result)  # includes removing the output projection bias
        details = {"kernel_weights": weights, "scale_outputs": scale_outputs, "output": result} if return_details else None
        return result, details


class DisentangledSelfAttention(nn.Module):
    def __init__(self, original, dimension, heads, max_distance):
        super().__init__()
        self.in_proj_weight = original.in_proj_weight
        self.in_proj_bias = original.in_proj_bias
        self.out_proj = original.out_proj
        self.heads, self.head_dim, self.max_distance = heads, dimension // heads, max_distance
        self.query_position = nn.Linear(dimension, dimension, bias=False)
        self.key_position = nn.Linear(dimension, dimension, bias=False)
        self.dropout = nn.Dropout(original.dropout)

    def forward(self, value, padding, table, *, return_details=False):
        batch, length, dimension = value.shape
        q, k, v = F.linear(value, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1)
        q, k, v = [x.reshape(batch, length, self.heads, self.head_dim).transpose(1, 2) for x in (q, k, v)]
        qp = self.query_position(table).reshape(-1, self.heads, self.head_dim).permute(1, 0, 2)
        kp = self.key_position(table).reshape(-1, self.heads, self.head_dim).permute(1, 0, 2)
        positions = torch.arange(length, device=value.device)
        distances = positions[None, :] - positions[:, None]  # key j minus query i
        clipped = distances.clamp(-self.max_distance, self.max_distance)
        forward = clipped + self.max_distance
        reverse = -clipped + self.max_distance  # delta(j,i), not delta(i,j)
        cc = q @ k.transpose(-1, -2)
        cp = torch.einsum("bhid,hrd->bhir", q, kp).gather(
            -1, forward[None, None].expand(batch, self.heads, length, length))
        pc = torch.einsum("hrd,bhjd->bhrj", qp, k).gather(
            2, reverse[None, None].expand(batch, self.heads, length, length))
        scores = (cc + cp + pc) / math.sqrt(3 * self.head_dim)
        valid = ~padding[:, None, None, :]
        attention = masked_softmax(scores, valid).masked_fill(padding[:, None, :, None], 0.0)
        output = (self.dropout(attention) @ v).transpose(1, 2).reshape(batch, length, dimension)
        output = self.out_proj(output).masked_fill(padding[:, :, None], 0.0)
        details = {"S_cc": cc, "S_cp": cp, "S_pc": pc, "attention": attention,
                   "signed_distances": distances, "clipped_distances": clipped} if return_details else None
        return output, attention, details


class EnhancedEncoderLayer(nn.Module):
    def __init__(self, original, variant, dimension, heads, local_dim, local_heads, kernels, distance, index):
        super().__init__()
        # Adopt the actual initialized main-branch modules; do not register the
        # original layer or an unused parallel encoder.
        self.self_attn = original.self_attn
        for name in ("linear1", "linear2", "norm1", "norm2", "dropout", "dropout1", "dropout2"):
            setattr(self, name, getattr(original, name))
        self.activation = original.activation
        self.relative = "relative" in variant
        seed = torch.initial_seed()
        if self.relative:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed((seed + 2000 + index) % (2**63))
                self.self_attn = DisentangledSelfAttention(self.self_attn, dimension, heads, distance)
        self.local = None
        if "local" in variant:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed((seed + 3000 + index) % (2**63))
                self.local = DynamicLocalConvolution(dimension, local_dim, local_heads, kernels)

    def forward(self, value, padding, table=None, *, return_details=False, disable_local=False, disabled_scales=()):
        value = value.masked_fill(padding[:, :, None], 0.0)
        if self.relative:
            attended, heads, relative = self.self_attn(value, padding, table, return_details=return_details)
        else:
            # The same explicit MHA operation is used with/without diagnostics.
            safe_padding = padding.clone()
            safe_padding[:, 0] = safe_padding[:, 0] & ~padding.all(dim=-1)
            attended, heads = self.self_attn(value, value, value, key_padding_mask=safe_padding,
                                             need_weights=True, average_attn_weights=False)
            attended = attended.masked_fill(padding[:, :, None], 0.0)
            heads = heads.masked_fill(padding[:, None, :, None] | padding[:, None, None, :], 0.0)
            relative = None
        contribution, local = 0.0, None
        if self.local is not None:
            contribution, local = self.local(value, padding, return_details=return_details,
                                             disable_local=disable_local, disabled_scales=disabled_scales)
        result = self.norm1(value + self.dropout1(attended + contribution))
        result = self.norm2(result + self.dropout2(self.linear2(self.dropout(self.activation(self.linear1(result))))))
        result = result.masked_fill(padding[:, :, None], 0.0)
        details = None
        if return_details:
            details = {"attention": heads, "global_output": attended}
            if relative is not None:
                details.update(relative)
            if local is not None:
                details["local"] = local
        return result, details


class EnhancedEncoder(nn.Module):
    def __init__(self, original, variant, dimension, heads, local_dim, local_heads, kernels, distance):
        super().__init__()
        self.layers = nn.ModuleList([
            EnhancedEncoderLayer(layer, variant, dimension, heads, local_dim, local_heads, kernels, distance, index)
            for index, layer in enumerate(original.layers)
        ])
        self.norm = original.norm
        self.register_parameter("relative_positions", None)
        if "relative" in variant:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed((torch.initial_seed() + 1000) % (2**63))
                self.relative_positions = nn.Parameter(torch.empty(2 * distance + 1, dimension))
                nn.init.normal_(self.relative_positions, std=0.02)

    def forward(self, value, src_key_padding_mask, *, return_details=False, disable_local=False, disabled_scales=()):
        if (disable_local or disabled_scales) and self.layers[0].local is None:
            raise ValueError("This encoder has no local branch to disable.")
        padding = src_key_padding_mask
        value = value.masked_fill(padding[:, :, None], 0.0)
        details = [] if return_details else None
        for layer in self.layers:
            value, layer_details = layer(value, padding, self.relative_positions, return_details=return_details,
                                         disable_local=disable_local, disabled_scales=disabled_scales)
            if return_details:
                details.append(layer_details)
        if self.norm is not None:
            value = self.norm(value)
        value = value.masked_fill(padding[:, :, None], 0.0)
        return (value, details) if return_details else value
