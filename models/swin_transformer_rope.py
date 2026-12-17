# --------------------------------------------------------
# Swin Transformer with 2D Rotary Position Embedding
# Based on Swin Transformer V2 (Microsoft)
# Copyright (c) 2022 Microsoft
# Licensed under The MIT License [see THIRD_PARTY_NOTICES for details]
# --------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import to_2tuple
from einops import rearrange

from models.swin_transformer_v2 import (
    SwinTransformerBlock,
    SwinTransformerV2,
)


class RotaryEmbedding2D(nn.Module):
    """2D Rotary Position Embedding for window-based attention.

    Encodes spatial position by rotating Q/K vectors. The head dimension is
    split in half: one half is rotated by H-axis positions, the other by
    W-axis positions. Each axis uses a geometric series of frequencies
    ``freq_i = 1 / theta^(2i / half_dim)`` so that different dimensions
    capture position at different spatial scales.

    Args:
        head_dim (int): Dimension per attention head. Must be even.
        window_size (int or tuple[int, int]): Spatial window size (Wh, Ww).
        theta (float): Frequency base. Controls how rapidly rotation angles
            vary across the head dimension. Lower values produce higher
            frequencies, making nearby positions more distinguishable.
            Use ~10 for small windows (8 positions); language models use
            ~10000 for sequences of thousands of tokens. Default: 10.0.
        mixed (bool): How H and W frequencies are arranged in head_dim.
            When False, H frequencies fill the first half and W the second
            (concatenation), so each half only encodes one spatial axis.
            When True, H and W frequencies alternate at each frequency band
            (interleaving), so every scale encodes both axes jointly.
            Interleaving follows the EVA-02 / NAVER RoPE-ViT convention and
            is generally preferred for 2D. Default: True.
    """

    def __init__(self, head_dim, window_size, theta=10.0, mixed=True):
        super().__init__()
        window_size = to_2tuple(window_size)
        half_dim = head_dim // 2

        # Frequencies per axis: theta^(-2i / half_dim)
        freqs = 1.0 / (
            theta
            ** (torch.arange(0, half_dim, 2, dtype=torch.float32) / half_dim)
        )

        # Grid positions
        h = torch.arange(window_size[0], dtype=torch.float32)
        w = torch.arange(window_size[1], dtype=torch.float32)

        # Position * frequency outer products
        freqs_h = torch.outer(h, freqs)  # (Wh, freq_dim)
        freqs_w = torch.outer(w, freqs)  # (Ww, freq_dim)

        # Expand to 2D grid
        freqs_h = freqs_h[:, None, :].expand(-1, window_size[1], -1)
        freqs_w = freqs_w[None, :, :].expand(window_size[0], -1, -1)

        if mixed:
            # Interleave H and W frequencies
            freqs_2d = torch.stack([freqs_h, freqs_w], dim=-1).flatten(-2)
        else:
            # Concatenate: first half for H, second half for W
            freqs_2d = torch.cat([freqs_h, freqs_w], dim=-1)

        # Flatten to (N, half_dim) where N = Wh * Ww
        freqs_2d = freqs_2d.reshape(
            window_size[0] * window_size[1], half_dim
        )

        self.register_buffer("cos_cached", freqs_2d.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs_2d.sin(), persistent=False)

    def forward(self, x):
        """Apply 2D rotary embedding.

        Args:
            x: (B, num_heads, N, head_dim) where N = Wh * Ww
        Returns:
            Rotated tensor of same shape.
        """
        x1 = x[..., ::2]  # (B, H, N, head_dim/2)
        x2 = x[..., 1::2]  # (B, H, N, head_dim/2)

        cos = self.cos_cached  # (N, head_dim/2)
        sin = self.sin_cached

        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos

        return torch.stack([out1, out2], dim=-1).flatten(-2)


class RoPEWindowAttention(nn.Module):
    """Window attention with 2D Rotary Position Embedding.

    Replaces the continuous position bias (CPB) MLP from Swin V2 with RoPE
    applied to Q and K.
    """

    def __init__(
        self,
        dim,
        window_size,
        num_heads,
        qkv_bias=True,
        attn_drop=0.0,
        proj_drop=0.0,
        rope_theta=10.0,
        rope_mixed=True,
        gated_attn=False,
        use_fused_attn=False,
    ):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.gated_attn = gated_attn
        self.use_fused_attn = use_fused_attn

        # Learnable temperature (Swin V2 style)
        self.logit_scale = nn.Parameter(
            torch.log(10 * torch.ones((num_heads, 1, 1))), requires_grad=True
        )
        self.register_buffer(
            "logit_scale_max",
            torch.log(torch.tensor(1.0 / 0.01)),
            persistent=False,
        )

        # 2D Rotary embedding
        self.rope = RotaryEmbedding2D(
            head_dim=self.head_dim,
            window_size=window_size,
            theta=rope_theta,
            mixed=rope_mixed,
        )

        # QKV projection
        qkv_mult = 4 if gated_attn else 3
        self.qkv = nn.Linear(dim, dim * qkv_mult, bias=False)

        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.v_bias = nn.Parameter(torch.zeros(dim))
            self.register_buffer("k_bias", torch.zeros(dim), persistent=False)
            if gated_attn:
                self.gate_bias = nn.Parameter(torch.zeros(dim))
        else:
            self.q_bias = None
            self.v_bias = None
            self.k_bias = None

        self.attn_drop = nn.Dropout(attn_drop, inplace=True)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop, inplace=True)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        B_, N, C = x.shape

        # Build QKV with bias
        if self.gated_attn:
            qkv_bias = None
            if self.q_bias is not None:
                qkv_bias = torch.cat(
                    (self.q_bias, self.k_bias, self.v_bias, self.gate_bias)
                )
            qkv_gate = F.linear(
                input=x, weight=self.qkv.weight, bias=qkv_bias
            )
            qkv = rearrange(
                qkv_gate,
                "B N (qkv H D) -> qkv B H N D",
                H=self.num_heads,
                qkv=4,
            )
            gate_score = qkv[3]
        else:
            qkv_bias = None
            if self.q_bias is not None:
                qkv_bias = torch.cat(
                    (self.q_bias, self.k_bias, self.v_bias)
                )
            qkv = F.linear(input=x, weight=self.qkv.weight, bias=qkv_bias)
            qkv = rearrange(
                qkv,
                "B N (qkv H D) -> qkv B H N D",
                H=self.num_heads,
                qkv=3,
            )

        q, k, v = qkv[0], qkv[1], qkv[2]

        # Cosine normalization (Swin V2 style)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        # Apply 2D RoPE to Q and K
        q = self.rope(q)
        k = self.rope(k)

        # Temperature scaling
        logit_scale = torch.clamp(
            self.logit_scale, max=self.logit_scale_max
        ).exp()

        if self.use_fused_attn:
            q = q * logit_scale

            if mask is not None:
                nW = mask.shape[0]
                attn_bias = mask.unsqueeze(1).unsqueeze(0).expand(
                    B_ // nW, -1, self.num_heads, -1, -1
                ).contiguous()
                attn_bias = attn_bias.view(B_, self.num_heads, N, N)
            else:
                attn_bias = None

            x = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_bias,
                dropout_p=self.attn_drop.p if self.training else 0.0,
                scale=1.0,
            )
        else:
            q = q * logit_scale
            attn = q @ k.transpose(-2, -1)

            if mask is not None:
                nW = mask.shape[0]
                attn = attn.view(
                    B_ // nW, nW, self.num_heads, N, N
                ) + mask.unsqueeze(1).unsqueeze(0)
                attn = attn.view(-1, self.num_heads, N, N)

            attn = self.softmax(attn)
            attn = self.attn_drop(attn)
            x = attn @ v

        if self.gated_attn:
            x = x * torch.sigmoid(gate_score)

        x = rearrange(x, "B H N C -> B N (H C)")
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class RoPESwinTransformerBlock(SwinTransformerBlock):
    """Swin Transformer Block with RoPE attention.

    Inherits forward() and mask computation from SwinTransformerBlock.
    Only overrides __init__ to replace WindowAttention with RoPEWindowAttention.
    """

    def __init__(
        self,
        dim,
        input_resolution,
        num_heads,
        rope_theta=10.0,
        rope_mixed=True,
        qkv_bias=True,
        attn_drop=0.0,
        drop=0.0,
        gated_attn=False,
        use_fused_attn=False,
        **kwargs,
    ):
        super().__init__(
            dim=dim,
            input_resolution=input_resolution,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            drop=drop,
            gated_attn=gated_attn,
            use_fused_attn=use_fused_attn,
            **kwargs,
        )
        # Replace WindowAttention with RoPEWindowAttention
        self.attn = RoPEWindowAttention(
            dim,
            window_size=to_2tuple(self.window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            rope_theta=rope_theta,
            rope_mixed=rope_mixed,
            gated_attn=gated_attn,
            use_fused_attn=use_fused_attn,
        )


class RoPESwinTransformer(SwinTransformerV2):
    """Swin Transformer with 2D Rotary Position Embedding.

    Inherits from SwinTransformerV2, replacing the continuous position bias
    (CPB) MLP in each attention block with 2D RoPE applied to Q and K.

    Args:
        rope_theta (float): Frequency base for RoPE. Lower values produce
            higher frequencies suited for small spatial windows; higher
            values spread frequencies over longer ranges. Use ~10 for
            window sizes around 8, as in NAVER RoPE-ViT. Default: 10.0.
        rope_mixed (bool): If True, interleave H- and W-axis frequencies
            across the head dimension so that each frequency band encodes
            both spatial axes jointly (EVA-02 / NAVER convention). If
            False, concatenate H then W frequencies so each half of the
            head dimension encodes a single axis. Default: True.
        **kwargs: All other arguments are forwarded to
            :class:`SwinTransformerV2`. ``ape`` defaults to False since
            RoPE handles position encoding. Patch embedding selection,
            including ``role_aware_patch_embed=True``, is inherited from
            :class:`SwinTransformerV2`.
    """

    def __init__(self, *, rope_theta=10.0, rope_mixed=True, **kwargs):
        kwargs.setdefault("ape", False)
        super().__init__(
            block_cls=RoPESwinTransformerBlock,
            rope_theta=rope_theta,
            rope_mixed=rope_mixed,
            **kwargs,
        )

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {"logit_scale"}
