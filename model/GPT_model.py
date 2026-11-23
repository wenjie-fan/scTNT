"""
The forecaster cellGPT: a GPT over cell latents, adapted from nanoGPT (github.com/karpathy/nanoGPT, MIT licence).

Causal self-attention with rotary position embeddings at explicit positions (the pseudotime bins).
No token or position embedding table, no final layer norm.
With `zero_init_residual` the residual projections start at zero, so the untrained model is the identity.
The rotary embedding adapts rotary-embedding-torch (MIT licence); both notices are in THIRD_PARTY_NOTICES.md.
"""

import math

from typing import Optional
import torch
import torch.nn as nn
from torch.nn import functional as F

from rotary_embedding_torch import RotaryEmbedding
from rotary_embedding_torch.rotary_embedding_torch import rotate_half


# ============================================================
# Rotary embedding at explicit positions
# ============================================================

def apply_rotary_emb_custom(freqs, t):
    """Rotate t (B, H, W, D) by the angles freqs (B, 1, W, D): [x, y] -> [x cos - y sin, x sin + y cos]."""
    return (t * freqs.cos()) + (rotate_half(t) * freqs.sin())

class CustomRotaryEmbedding(RotaryEmbedding):
    def custom_rotate_queries_or_keys(self, t, pos_ids=None):
        """
        Rotate t (B, H, T, D) at the explicit positions pos_ids (B, T), so the gaps between cells matter.
        Without pos_ids, the contiguous rotation of the parent class.
        """
        device, dtype, seq_len = t.device, t.dtype, t.shape[-2]
        if pos_ids is not None:
            seq = pos_ids.to(device).type(dtype)
            # Angles per position, (B, T, D), broadcast over the heads
            freqs = self.forward(seq, seq_len=seq_len)
            if freqs.dim() == 3:
                freqs = freqs.unsqueeze(1)
            return apply_rotary_emb_custom(freqs, t)
        else:
            return super().rotate_queries_or_keys(t)


# ============================================================
# GPT
# ============================================================

class LayerNorm(nn.Module):
    """LayerNorm with an optional bias."""

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.cyto_n_embd % config.cyto_n_head == 0
        self.head_dim = config.cyto_n_embd // config.cyto_n_head

        # Query, key and value projections for all heads at once
        self.c_attn = nn.Linear(config.cyto_n_embd, 3 * config.cyto_n_embd, bias=config.cyto_bias)
        # Output projection
        self.c_proj = nn.Linear(config.cyto_n_embd, config.cyto_n_embd, bias=config.cyto_bias)
        self.dropout_attn_prob = config.dropout_attn_prob
        self.dropout_attn = nn.Dropout(config.dropout_attn_prob)
        self.dropout_attn_proj = nn.Dropout(config.dropout_attn_proj_prob)

        self.n_head = config.cyto_n_head
        self.n_embd = config.cyto_n_embd

        # Rotary position embedding
        assert self.head_dim % 2 == 0, "RoPE needs even head_dim"
        self.rope = CustomRotaryEmbedding(dim = self.head_dim, cache_if_possible=False)

        # Fused attention (PyTorch >= 2.0)
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')

        # Causal mask for the explicit attention path (a pad mask given, or no fused attention)
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(config.cyto_block_size, config.cyto_block_size))
                .view(1, 1, config.cyto_block_size, config.cyto_block_size),
            persistent=False
        )

    def forward(
            self,
            x,
            pos_ids: Optional[torch.Tensor]=None,
            pad_mask: Optional[torch.Tensor]=None,
        ):
        """
        Causal attention over the cell sequence.

        pos_ids: (B, T) explicit positions for the rotary embedding, None for contiguous positions.
        pad_mask: (B, T), 1 where a cell is valid; padded cells receive no attention.
        """
        B, T, C = x.size() # (B, T, C)

        # Queries, keys and values per head
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2) # (B, nh, T, hs)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2) # (B, nh, T, hs)

        # Rotary positions
        q = self.rope.custom_rotate_queries_or_keys(q, pos_ids=pos_ids)
        k = self.rope.custom_rotate_queries_or_keys(k, pos_ids=pos_ids)

        # Causal mask, and the pad mask when given
        causal = self.bias[:, :, :T, :T].bool() # (1, 1, T, T)
        if pad_mask is not None:
            pad_mask_4d = pad_mask.unsqueeze(1).unsqueeze(2).bool() # (B, 1, 1, T)
            allow = causal & pad_mask_4d # (B, 1, T, T)
        else:
            allow = causal.expand(B, -1, -1, -1) # (B, 1, T, T)
        sdpa_mask = ~allow

        # Attention
        if self.flash and pad_mask is None:
            y = torch.nn.functional.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=float(self.dropout_attn_prob) if self.training else 0.0,
                is_causal=True,
            )
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(sdpa_mask, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.dropout_attn(att)
            y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.dropout_attn_proj(self.c_proj(y))

        return y


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.cyto_n_embd, 4 * config.cyto_n_embd, bias=config.cyto_bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * config.cyto_n_embd, config.cyto_n_embd, bias=config.cyto_bias)
        self.dropout = nn.Dropout(config.dropout_mlp_proj)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.cyto_n_embd, bias=config.cyto_bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.cyto_n_embd, bias=config.cyto_bias)
        self.mlp = MLP(config)

    def forward(self, x, pos_ids=None, pad_mask=None):
        attn_out = self.attn(self.ln_1(x), pos_ids=pos_ids, pad_mask=pad_mask)
        x = x + attn_out

        mlp_out = self.mlp(self.ln_2(x))
        x = x + mlp_out
        return x


class GPT(nn.Module):

    def __init__(self, config, zero_init_residual=True):
        super().__init__()
        assert config.cyto_block_size is not None
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            drop = nn.Dropout(config.dropout_embed),
            h = nn.ModuleList([Block(config) for _ in range(config.cyto_n_layer)]),
        ))

        # Base initialization
        self.apply(self._init_weights)

        # GPT-2 scaling of the residual projections
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.cyto_n_layer))

        # Zeroed residual projections: the untrained model is the identity
        if zero_init_residual:
            with torch.no_grad():
                for blk in self.transformer.h:
                    blk.attn.c_proj.weight.zero_()
                    if blk.attn.c_proj.bias is not None:
                        blk.attn.c_proj.bias.zero_()
                    blk.mlp.c_proj.weight.zero_()
                    if blk.mlp.c_proj.bias is not None:
                        blk.mlp.c_proj.bias.zero_()
                    print("zeroed attn.c_proj and mlp.c_proj weights and biases")

        print("number of parameters: %.2fM" % (self.get_num_params()/1e6,))


    def get_num_params(self):
        """The number of parameters."""
        n_params = sum(p.numel() for p in self.parameters())
        return n_params


    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)


    def forward(self, embs, pos_ids=None, pad_mask=None):
        _, t, _ = embs.size() # (B, T, C)
        assert t <= self.config.cyto_block_size, f"Cannot forward sequence of length {t}, block size is only {self.config.cyto_block_size}"

        # No position embedding is added; positions enter through the rotary embedding in attention
        tok_emb = embs
        x = self.transformer.drop(tok_emb)

        for block in self.transformer.h:
            x = block(x, pos_ids=pos_ids, pad_mask=pad_mask)

        # No final layer norm, so the zero-initialized model starts as the identity

        return x
