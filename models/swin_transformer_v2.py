# --------------------------------------------------------
# Swin Transformer V2 (modified)
# This file incorporates work covered by the following copyright
# Copyright (c) 2022 Microsoft
# Licensed under The MIT License [see THIRD_PARTY_NOTICES for details]
# Written by Ze Liu
# --------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from timm.layers import DropPath, to_2tuple, trunc_normal_
import numpy as np
from einops import rearrange


class Mlp(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop, inplace=True)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size):
    """
    Args:
        x: (B, H, W, C)
        window_size (int): window size

    Returns:
        windows: (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = rearrange(x, "B H W1 W W2 C -> (B H W) W1 W2 C")
    return windows


def window_reverse(windows, window_size, H, W):
    """
    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size (int): Window size
        H (int): Height of image
        W (int): Width of image

    Returns:
        x: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(
        B, H // window_size, W // window_size, window_size, window_size, -1
    )
    x = rearrange(x, "B H W W1 W2 C -> B (H W1) (W W2) C")
    return x


class WindowAttention(nn.Module):
    r"""Window based multi-head self attention (W-MSA) module with relative position bias.
    It supports both of shifted and non-shifted window.

    Args:
        dim (int): Number of input channels.
        window_size (tuple[int]): The height and width of the window.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
        attn_drop (float, optional): Dropout ratio of attention weight. Default: 0.0
        proj_drop (float, optional): Dropout ratio of output. Default: 0.0
        pretrained_window_size (tuple[int]): The height and width of the window in pre-training.
        use_fused_attn (bool, optional): If True, use torch.nn.functional.scaled_dot_product_attention. Default: False
    """

    def __init__(
        self,
        dim,
        window_size,
        num_heads,
        qkv_bias=True,
        attn_drop=0.0,
        proj_drop=0.0,
        pretrained_window_size=[0, 0],
        gated_attn=False,
        use_fused_attn=False,
    ):

        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.pretrained_window_size = pretrained_window_size
        self.num_heads = num_heads
        self.gated_attn = gated_attn
        self.use_fused_attn = use_fused_attn
        self.head_dim = dim // num_heads

        self.logit_scale = nn.Parameter(
            torch.log(10 * torch.ones((num_heads, 1, 1))), requires_grad=True
        )
        # Cache the max logit scale value to avoid creating new tensor every forward pass
        self.register_buffer(
            "logit_scale_max", torch.log(torch.tensor(1.0 / 0.01)), persistent=False
        )

        # mlp to generate continuous relative position bias
        self.cpb_mlp = nn.Sequential(
            nn.Linear(2, 512, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_heads, bias=False),
        )

        # get relative_coords_table
        relative_coords_h = torch.arange(
            -(self.window_size[0] - 1),
            self.window_size[0],
            dtype=self.logit_scale.dtype,
        )
        relative_coords_w = torch.arange(
            -(self.window_size[1] - 1),
            self.window_size[1],
            dtype=self.logit_scale.dtype,
        )
        relative_coords_table = rearrange(
            torch.stack(
                torch.meshgrid([relative_coords_h, relative_coords_w], indexing="ij")
            ),
            "P H W -> 1 H W P",
        )  # 1, 2*Wh-1, 2*Ww-1, 2
        if pretrained_window_size[0] > 0:
            relative_coords_table[:, :, :, 0] /= pretrained_window_size[0] - 1
            relative_coords_table[:, :, :, 1] /= pretrained_window_size[1] - 1
        else:
            relative_coords_table[:, :, :, 0] /= self.window_size[0] - 1
            relative_coords_table[:, :, :, 1] /= self.window_size[1] - 1
        relative_coords_table *= 8  # normalize to -8, 8
        relative_coords_table = (
            torch.sign(relative_coords_table)
            * torch.log2(torch.abs(relative_coords_table) + 1.0)
            / np.log2(8)
        )

        self.register_buffer("relative_coords_table", relative_coords_table)

        # get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(
            torch.meshgrid([coords_h, coords_w], indexing="ij")
        )  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = (
            coords_flatten[:, :, None] - coords_flatten[:, None, :]
        )  # 2, Wh*Ww, Wh*Ww
        relative_coords = rearrange(
            relative_coords, "P H W -> H W P"
        )  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)

        if gated_attn:
            self.qkv = nn.Linear(dim, dim * 4, bias=False)  # plus dim for gate scores
        else:
            self.qkv = nn.Linear(dim, dim * 3, bias=False)

        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.v_bias = nn.Parameter(torch.zeros(dim))
            # Register a zero buffer for k_bias to avoid creating new tensor every forward pass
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

    def _get_rel_pos_bias(self) -> torch.Tensor:
        """Compute relative position bias."""
        relative_position_bias_table = self.cpb_mlp(self.relative_coords_table).view(
            -1, self.num_heads
        )
        relative_position_bias = relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1],
            -1,
        )  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = rearrange(
            relative_position_bias, "H W N -> N H W"
        )  # nH, Wh*Ww, Wh*Ww
        relative_position_bias = 16 * torch.sigmoid(relative_position_bias)
        return relative_position_bias

    def forward(self, x, mask=None):
        """
        Args:
            x: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """
        B_, N, C = x.shape
        qkv_bias = None
        if self.gated_attn:
            if self.q_bias is not None:
                qkv_bias = torch.cat(
                    (
                        self.q_bias,
                        self.k_bias,
                        self.v_bias,
                        self.gate_bias,
                    )
                )
            qkv_gate = F.linear(input=x, weight=self.qkv.weight, bias=qkv_bias)
            qkv = rearrange(
                qkv_gate, "B N (qkv H D) -> qkv B H N D", H=self.num_heads, qkv=4
            )
            gate_score = qkv[3]  # extract the gate score
        else:
            if self.q_bias is not None:
                qkv_bias = torch.cat(
                    (
                        self.q_bias,
                        self.k_bias,
                        self.v_bias,
                    )
                )
            qkv = F.linear(input=x, weight=self.qkv.weight, bias=qkv_bias)
            qkv = rearrange(
                qkv, "B N (qkv H D) -> qkv B H N D", H=self.num_heads, qkv=3
            )
        q, k, v = (
            qkv[0],
            qkv[1],
            qkv[2],
        )  # make torchscript happy (cannot use tensor as tuple)

        # Apply cosine normalization for Swin V2
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        # Get logit scale
        logit_scale = torch.clamp(self.logit_scale, max=self.logit_scale_max).exp()

        # Get relative position bias
        relative_position_bias = self._get_rel_pos_bias()  # nH, Wh*Ww, Wh*Ww

        if self.use_fused_attn:
            # Use fused attention with attn_mask for bias
            # Combine relative position bias and window mask
            # attn_bias shape: (B_, num_heads, N, N)
            attn_bias = relative_position_bias.unsqueeze(0).expand(B_, -1, -1, -1)

            if mask is not None:
                nW = mask.shape[0]
                # Reshape to (B_//nW, nW, num_heads, N, N) and add mask
                attn_bias = attn_bias.view(B_ // nW, nW, self.num_heads, N, N)
                attn_bias = attn_bias + mask.unsqueeze(1).unsqueeze(0)
                attn_bias = attn_bias.view(B_, self.num_heads, N, N)

            # Scale q by logit_scale (since we use cosine attention)
            q = q * logit_scale

            # Use scaled_dot_product_attention
            # Note: dropout is applied inside when training
            x = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_bias,
                dropout_p=self.attn_drop.p if self.training else 0.0,
                scale=1.0,  # We already scaled q
            )
        else:
            # Original implementation
            q = q * logit_scale
            attn = q @ k.transpose(-2, -1)
            attn = attn + relative_position_bias.unsqueeze(0)

            if mask is not None:
                nW = mask.shape[0]
                attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(
                    1
                ).unsqueeze(0)
                attn = attn.view(-1, self.num_heads, N, N)
                attn = self.softmax(attn)
            else:
                attn = self.softmax(attn)

            attn = self.attn_drop(attn)
            x = attn @ v

        if self.gated_attn:
            x = x * torch.sigmoid(gate_score)
        x = rearrange(x, "B H N C -> B N (H C)")
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, window_size={self.window_size}, "
            f"pretrained_window_size={self.pretrained_window_size}, num_heads={self.num_heads}"
        )

    def flops(self, N):
        # calculate flops for 1 window with token length of N
        flops = 0
        # qkv = self.qkv(x)
        flops += N * self.dim * 3 * self.dim
        # attn = (q @ k.transpose(-2, -1))
        flops += self.num_heads * N * (self.dim // self.num_heads) * N
        #  x = (attn @ v)
        flops += self.num_heads * N * N * (self.dim // self.num_heads)
        # x = self.proj(x)
        flops += N * self.dim * self.dim
        return flops


class SwinTransformerBlock(nn.Module):
    r"""Swin Transformer Block.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resulotion.
        num_heads (int): Number of attention heads.
        window_size (int): Window size.
        shift_size (int): Shift size for SW-MSA.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float, optional): Stochastic depth rate. Default: 0.0
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
        pretrained_window_size (int): Window size in pre-training.
        gated_attn (bool, optional): If True, use gated_attn attention. Default: False
        use_fused_attn (bool, optional): If True, use fused attention. Default: False
    """

    def __init__(
        self,
        dim,
        input_resolution,
        num_heads,
        window_size=7,
        shift_size=0,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        extra_norm=False,
        pretrained_window_size=0,
        gated_attn=False,
        use_fused_attn=False,
    ):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        if min(self.input_resolution) <= self.window_size:
            # if window size is larger than input resolution, we don't partition windows
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert (
            0 <= self.shift_size < self.window_size
        ), "shift_size must in 0-window_size"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim,
            window_size=to_2tuple(self.window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            pretrained_window_size=to_2tuple(pretrained_window_size),
            gated_attn=gated_attn,
            use_fused_attn=use_fused_attn,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

        self.extra_norm = extra_norm
        if self.extra_norm:
            self.norm3 = norm_layer(dim)

        if self.shift_size > 0:
            # calculate attention mask for SW-MSA
            H, W = self.input_resolution
            img_mask = torch.zeros((1, H, W, 1))  # 1 H W 1
            h_slices = (
                slice(0, -self.window_size),
                slice(-self.window_size, -self.shift_size),
                slice(-self.shift_size, None),
            )
            w_slices = (
                slice(0, -self.window_size),
                slice(-self.window_size, -self.shift_size),
                slice(-self.shift_size, None),
            )
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1

            mask_windows = window_partition(
                img_mask, self.window_size
            )  # nW, window_size, window_size, 1
            mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(
                attn_mask != 0, float(-100.0)
            ).masked_fill(attn_mask == 0, float(0.0))
        else:
            attn_mask = None

        self.register_buffer("attn_mask", attn_mask)

    def forward(self, x):
        H, W = self.input_resolution
        # B, L, C = x.shape
        # assert L == H * W, "input feature has wrong size"
        B, Hx, Wx, C = x.shape
        assert Hx * Wx == H * W, "input feature has wrong size"

        shortcut = x
        # x = x.view(B, H, W, C)
        # cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(
                x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2)
            )
        else:
            shifted_x = x

        # partition windows
        x_windows = window_partition(
            shifted_x, self.window_size
        )  # nW*B, window_size, window_size, C
        x_windows = x_windows.view(
            -1, self.window_size * self.window_size, C
        )  # nW*B, window_size*window_size, C

        # W-MSA/SW-MSA
        attn_windows = self.attn(
            x_windows, mask=self.attn_mask
        )  # nW*B, window_size*window_size, C

        # merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)  # B H' W' C

        # reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(
                shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2)
            )
        else:
            x = shifted_x
        # x = x.view(B, H * W, C)
        x = shortcut + self.drop_path(self.norm1(x))

        # FFN
        x = x + self.drop_path(self.norm2(self.mlp(x)))

        # extra norm layer for large models
        if self.extra_norm:
            x = self.norm3(x)
        return x

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, input_resolution={self.input_resolution}, num_heads={self.num_heads}, "
            f"window_size={self.window_size}, shift_size={self.shift_size}, mlp_ratio={self.mlp_ratio}"
        )

    def flops(self):
        flops = 0
        H, W = self.input_resolution
        # norm1
        flops += self.dim * H * W
        # W-MSA/SW-MSA
        nW = H * W / self.window_size / self.window_size
        flops += nW * self.attn.flops(self.window_size * self.window_size)
        # mlp
        flops += 2 * H * W * self.dim * self.dim * self.mlp_ratio
        # norm2
        flops += self.dim * H * W
        return flops


class PatchMerging(nn.Module):
    r"""Patch Merging Layer.

    Args:
        input_resolution (tuple[int]): Resolution of input feature.
        dim (int): Number of input channels.
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(2 * dim)

    def forward(self, x):
        """
        x: B, H*W, C
        """
        H, W = self.input_resolution
        # B, L, C = x.shape
        # assert L == H * W, "input feature has wrong size"
        B, Hx, Wx, C = x.shape
        assert Hx * Wx == H * W, "input feature has wrong size"
        assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."

        # x = x.view(B, H, W, C)

        # reduce memory usage
        x = x.reshape(B, Hx // 2, 2, Wx // 2, 2, C).permute(0, 1, 3, 4, 2, 5).flatten(3)
        # original impl
        # x0 = x[:, 0::2, 0::2, :]  # B H/2 W/2 C
        # x1 = x[:, 1::2, 0::2, :]  # B H/2 W/2 C
        # x2 = x[:, 0::2, 1::2, :]  # B H/2 W/2 C
        # x3 = x[:, 1::2, 1::2, :]  # B H/2 W/2 C
        # x = torch.cat([x0, x1, x2, x3], -1)  # B H/2 W/2 4*C

        # x = x.view(B, -1, 4 * C)  # B H/2*W/2 4*C

        x = self.reduction(x)
        x = self.norm(x)

        return x

    def extra_repr(self) -> str:
        return f"input_resolution={self.input_resolution}, dim={self.dim}"

    def flops(self):
        H, W = self.input_resolution
        flops = (H // 2) * (W // 2) * 4 * self.dim * 2 * self.dim
        flops += H * W * self.dim // 2
        return flops


class PatchUnmerge(nn.Module):
    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.expand = nn.Linear(dim, 2 * dim, bias=False)
        self.norm = norm_layer(dim // 2)

    def forward(self, x):
        """
        x: B, H, W, C
        """
        H, W = self.input_resolution
        B, Hx, Wx, C = x.shape
        assert 4 * Hx * Wx == H * W, "input feature has wrong size"
        x = self.expand(x)
        x = rearrange(x, "B Hx Wx (P Q C) -> B (Hx P) (Wx Q) C", P=2, Q=2)
        x = self.norm(x)

        return x

    def flops(self):
        H, W = self.input_resolution
        flops = H * W * self.dim * 2 * self.dim
        flops += H * W * self.dim * 2
        return flops


class BasicLayer(nn.Module):
    """A basic Swin Transformer layer for one stage.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        window_size (int): Local window size.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
        pretrained_window_size (int): Local window size in pre-training.
        gated_attn (bool, optional): If True, use gated_attn attention. Default: False
        use_fused_attn (bool, optional): If True, use fused attention. Default: False
    """

    def __init__(
        self,
        dim,
        input_resolution,
        depth,
        num_heads,
        window_size,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        downsample=None,
        use_checkpoint=False,
        gated_attn=False,
        use_fused_attn=False,
        block_cls=None,
        **block_kwargs,
    ):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        if block_cls is None:
            block_cls = SwinTransformerBlock

        # build blocks
        self.blocks = nn.ModuleList(
            [
                block_cls(
                    dim=dim,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=(
                        drop_path[i] if isinstance(drop_path, list) else drop_path
                    ),
                    norm_layer=norm_layer,
                    extra_norm=True if (depth >= 18 and (i + 1) % 6 == 0) else False,
                    gated_attn=gated_attn,
                    use_fused_attn=use_fused_attn,
                    **block_kwargs,
                )
                for i in range(depth)
            ]
        )

        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(
                input_resolution, dim=dim, norm_layer=norm_layer
            )
        else:
            self.downsample = None

    def forward(self, x):
        # `and self.training`: under no_grad there is nothing to recompute, so
        # checkpointing is pure overhead -- and it makes torch.compile warn
        # about recomputable ops in a graph with no backward region.
        for blk in self.blocks:
            if self.use_checkpoint and self.training:
                x = checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        if self.downsample is not None:
            if self.use_checkpoint and self.training:
                x = checkpoint.checkpoint(self.downsample, x, use_reentrant=False)
            else:
                x = self.downsample(x)
        return x

    def extra_repr(self) -> str:
        return f"dim={self.dim}, input_resolution={self.input_resolution}, depth={self.depth}"

    def flops(self):
        flops = 0
        for blk in self.blocks:
            flops += blk.flops()
        if self.downsample is not None:
            flops += self.downsample.flops()
        return flops

    def _init_respostnorm(self):
        for blk in self.blocks:
            if isinstance(blk.norm1, nn.LayerNorm):
                nn.init.constant_(blk.norm1.bias, 0)
                nn.init.constant_(blk.norm1.weight, 0)
                nn.init.constant_(blk.norm2.bias, 0)
                nn.init.constant_(blk.norm2.weight, 0)


class BasicLayer_up(nn.Module):
    """A basic Swin Transformer layer for one stage.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        window_size (int): Local window size.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        upsample (nn.Module | None, optional): upsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
        gated_attn (bool, optional): If True, use gated_attn attention. Default: False
        use_fused_attn (bool, optional): If True, use fused attention. Default: False
    """

    def __init__(
        self,
        dim,
        input_resolution,
        depth,
        num_heads,
        window_size,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        upsample=None,
        use_checkpoint=False,
        gated_attn=False,
        use_fused_attn=False,
        block_cls=None,
        **block_kwargs,
    ):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        if block_cls is None:
            block_cls = SwinTransformerBlock

        # build blocks
        self.blocks = nn.ModuleList(
            [
                block_cls(
                    dim=dim,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=(
                        drop_path[i] if isinstance(drop_path, list) else drop_path
                    ),
                    norm_layer=norm_layer,
                    gated_attn=gated_attn,
                    use_fused_attn=use_fused_attn,
                    **block_kwargs,
                )
                for i in range(depth)
            ]
        )

        # patch merging layer
        if upsample is not None:
            self.upsample = PatchUnmerge(
                input_resolution, dim=2 * dim, norm_layer=norm_layer
            )
        else:
            self.upsample = None

    def forward(self, x):
        if self.upsample is not None:
            if self.use_checkpoint and self.training:
                x = checkpoint.checkpoint(self.upsample, x, use_reentrant=False)
            else:
                x = self.upsample(x)
        for blk in self.blocks:
            if self.use_checkpoint and self.training:
                x = checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return x

    def flops(self):
        flops = 0
        for blk in self.blocks:
            flops += blk.flops()
        if self.upsample is not None:
            flops += self.upsample.flops()
        return flops

    def _init_respostnorm(self):
        for blk in self.blocks:
            if isinstance(blk.norm1, nn.LayerNorm):
                nn.init.constant_(blk.norm1.bias, 0)
                nn.init.constant_(blk.norm1.weight, 0)
                nn.init.constant_(blk.norm2.bias, 0)
                nn.init.constant_(blk.norm2.weight, 0)


class PatchEmbed(nn.Module):
    r"""Image to Patch Embedding

    Args:
        img_size (int): Image size.  Default: 224.
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(
        self,
        img_size=224,
        patch_size=4,
        in_chans=3,
        embed_dim=96,
        history_size=2,
        norm_layer=None,
    ):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [
            img_size[0] // patch_size[0],
            img_size[1] // patch_size[1],
        ]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.history_size = history_size
        self.proj = nn.Conv3d(
            in_chans,
            embed_dim,
            kernel_size=(history_size,) + patch_size,
            stride=(history_size,) + patch_size,
        )  # use conv3d instead of conv2d to compress the time dimension
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        B, T, C, H, W = x.shape
        # FIXME look at relaxing size constraints
        assert (
            H == self.img_size[0] and W == self.img_size[1]
        ), f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = rearrange(x, "B T C H W -> B C T H W")
        x = self.proj(x)  # B C T H W -> B C' 1 H/P W/P
        x = rearrange(x, "B C T H W -> B H W (C T)")
        if self.norm is not None:
            x = self.norm(x)
        return x

    def flops(self):
        Ho, Wo = self.patches_resolution
        flops = (
            Ho
            * Wo
            * self.embed_dim
            * self.in_chans
            * (self.patch_size[0] * self.patch_size[1])
        )
        if self.norm is not None:
            flops += Ho * Wo * self.embed_dim
        return flops


class RoleAwarePatchEmbed(nn.Module):
    """Role-aware patch embedding.

    Role-specific branches (prognostic / forcing / static) are encoded
    separately at patch resolution, then mixed through a small cross-role
    block before projection to the backbone width. This preserves more
    structure than immediate monolithic fusion while still returning a
    fixed-width latent grid to the backbone.
    """

    def __init__(
        self,
        img_size=224,
        patch_size=4,
        num_prognostic=1,
        num_forcing=0,
        num_static=0,
        embed_dim=96,
        history_size=2,
        norm_layer=None,
    ):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [
            img_size[0] // patch_size[0],
            img_size[1] // patch_size[1],
        ]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]
        self.num_prognostic = num_prognostic
        self.num_forcing = num_forcing
        self.num_static = num_static
        self.embed_dim = embed_dim
        self.history_size = history_size

        self.prog_proj = (
            nn.Conv3d(
                num_prognostic,
                embed_dim,
                kernel_size=(history_size,) + patch_size,
                stride=(history_size,) + patch_size,
            )
            if num_prognostic > 0
            else None
        )
        self.force_proj = (
            nn.Conv3d(
                num_forcing,
                embed_dim,
                kernel_size=(history_size,) + patch_size,
                stride=(history_size,) + patch_size,
            )
            if num_forcing > 0
            else None
        )
        self.static_proj = (
            nn.Conv2d(num_static, embed_dim, kernel_size=patch_size, stride=patch_size)
            if num_static > 0
            else None
        )
        self.cross_role_mixer = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim * 3, bias=False),
            nn.GELU(),
            nn.Linear(embed_dim * 3, embed_dim * 3, bias=False),
        )
        self.role_gate = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim, bias=False),
            nn.GELU(),
            nn.Linear(embed_dim, 3, bias=True),
        )
        self.fuse = nn.Linear(embed_dim, embed_dim, bias=False)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def _empty_group(self, batch_size, height, width, ref):
        return ref.new_zeros(batch_size, height, width, self.embed_dim)

    def forward(self, x):
        B, T, C, H, W = x.shape
        assert (
            H == self.img_size[0] and W == self.img_size[1]
        ), f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = rearrange(x, "B T C H W -> B C T H W")

        prog_input = x[:, : self.num_prognostic]
        if self.num_prognostic == 0:
            prog_feat = self._empty_group(B, self.patches_resolution[0], self.patches_resolution[1], x)
        else:
            prog_feat = self.prog_proj(prog_input)
            if prog_feat.shape[2] != 1:
                raise ValueError(
                    f"RoleAwarePatchEmbed expects the prognostic temporal projection to collapse to T=1, got T={prog_feat.shape[2]}."
                )
            prog_feat = rearrange(prog_feat, "B C T H W -> B H W (C T)")

        forcing_start = self.num_prognostic
        forcing_end = forcing_start + self.num_forcing
        forcing_input = x[:, forcing_start:forcing_end]
        if self.force_proj is None:
            force_feat = self._empty_group(B, self.patches_resolution[0], self.patches_resolution[1], x)
        else:
            force_feat = self.force_proj(forcing_input)
            if force_feat.shape[2] != 1:
                raise ValueError(
                    f"RoleAwarePatchEmbed expects the forcing temporal projection to collapse to T=1, got T={force_feat.shape[2]}."
                )
            force_feat = rearrange(force_feat, "B C T H W -> B H W (C T)")

        static_input = x[:, forcing_end : forcing_end + self.num_static]
        if self.static_proj is None:
            static_feat = self._empty_group(B, self.patches_resolution[0], self.patches_resolution[1], x)
        else:
            static_feat = static_input[:, :, -1]
            static_feat = self.static_proj(static_feat)
            static_feat = rearrange(static_feat, "B C H W -> B H W C")

        x = torch.cat([prog_feat, force_feat, static_feat], dim=-1)
        x = self.cross_role_mixer(x) + x
        gate = torch.softmax(self.role_gate(x), dim=-1)
        fused = (
            gate[..., 0:1] * prog_feat
            + gate[..., 1:2] * force_feat
            + gate[..., 2:3] * static_feat
        )
        x = self.fuse(fused)
        if self.norm is not None:
            x = self.norm(x)
        return x

    def flops(self):
        Ho, Wo = self.patches_resolution
        patch_area = self.patch_size[0] * self.patch_size[1]
        flops = 0
        if self.num_prognostic > 0:
            flops += Ho * Wo * self.embed_dim * self.num_prognostic * patch_area * self.history_size
        if self.num_forcing > 0:
            flops += Ho * Wo * self.embed_dim * self.num_forcing * patch_area * self.history_size
        if self.num_static > 0:
            flops += Ho * Wo * self.embed_dim * self.num_static * patch_area
        flops += Ho * Wo * (self.embed_dim * 3) * (self.embed_dim * 3)
        flops += Ho * Wo * (self.embed_dim * 3) * (self.embed_dim * 3)
        flops += Ho * Wo * (self.embed_dim * 3) * self.embed_dim
        flops += Ho * Wo * self.embed_dim * 3
        flops += Ho * Wo * self.embed_dim * 3
        flops += Ho * Wo * self.embed_dim * self.embed_dim
        if self.norm is not None:
            flops += Ho * Wo * self.embed_dim
        return flops


class HybridRoleAwarePatchEmbed(nn.Module):
    """Hybrid patch embedding with both role-aware and monolithic paths.

    The role-aware branch preserves prognostic / forcing / static structure,
    while the monolithic branch keeps the original unrestricted early
    cross-variable mixing. Their patch-resolution outputs are fused before the
    backbone.
    """

    def __init__(
        self,
        img_size=224,
        patch_size=4,
        in_chans=3,
        num_prognostic=1,
        num_forcing=0,
        num_static=0,
        embed_dim=96,
        history_size=2,
        norm_layer=None,
    ):
        super().__init__()
        self.role_aware = RoleAwarePatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            num_prognostic=num_prognostic,
            num_forcing=num_forcing,
            num_static=num_static,
            embed_dim=embed_dim,
            history_size=history_size,
            norm_layer=None,
        )
        self.monolithic = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            history_size=history_size,
            norm_layer=None,
        )
        self.img_size = self.role_aware.img_size
        self.patch_size = self.role_aware.patch_size
        self.patches_resolution = self.role_aware.patches_resolution
        self.num_patches = self.role_aware.num_patches
        self.embed_dim = embed_dim
        self.fuse = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim * 2, bias=False),
            nn.GELU(),
            nn.Linear(embed_dim * 2, embed_dim, bias=False),
        )
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        role_feat = self.role_aware(x)
        mono_feat = self.monolithic(x)
        x = torch.cat([role_feat, mono_feat], dim=-1)
        x = self.fuse(x)
        if self.norm is not None:
            x = self.norm(x)
        return x

    def flops(self):
        Ho, Wo = self.patches_resolution
        flops = self.role_aware.flops() + self.monolithic.flops()
        flops += Ho * Wo * (self.embed_dim * 2) * (self.embed_dim * 2)
        flops += Ho * Wo * (self.embed_dim * 2) * self.embed_dim
        if self.norm is not None:
            flops += Ho * Wo * self.embed_dim
        return flops


class PatchUnembed(nn.Module):
    r"""Image to Patch Unembedding

    Args:
        img_size (int): Image size.  Default: 224.
        patch_size (int): Patch token size. Default: 4.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        out_chans (int): Number of output image channels. Default: 3.
    """

    def __init__(
        self,
        img_size=224,
        patch_size=4,
        embed_dim=96,
        out_chans=3,
    ):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [
            img_size[0] // patch_size[0],
            img_size[1] // patch_size[1],
        ]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]
        self.out_chans = out_chans
        self.embed_dim = embed_dim
        self.expand = nn.Linear(
            embed_dim, patch_size[0] * patch_size[1] * embed_dim, bias=False
        )
        self.proj = nn.Conv2d(embed_dim, out_chans, 1, 1, bias=False)  # point-wise conv

    def forward(self, x):
        B, H, W, C = x.shape
        assert (
            H == self.patches_resolution[0] and W == self.patches_resolution[1]
        ), f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.expand(x)  # expand channels to num_patches * embed_dim
        x = rearrange(
            x,
            "B H W (P1 P2 C) -> B C (H P1) (W P2)",
            P1=self.patch_size[0],
            P2=self.patch_size[1],
        )
        x = self.proj(x)  # project from embeding dim to out_chans
        return x

    def flops(self):
        Ho, Wo = self.patches_resolution
        flops = (
            Ho
            * Wo
            * self.patch_size[0]
            * self.patch_size[1]
            * self.patch_size[0]
            * self.patch_size[1]
            * self.embed_dim
            * self.embed_dim
        )
        flops = (
            flops
            + Ho
            * Wo
            * self.patch_size[0]
            * self.patch_size[1]
            * self.embed_dim
            * self.out_chans
        )
        return flops


class SwinTransformerV2(nn.Module):
    r"""Swin Transformer
        A PyTorch impl of : `Swin Transformer: Hierarchical Vision Transformer using Shifted Windows`  -
          https://arxiv.org/pdf/2103.14030

    Args:
        img_size (int | tuple(int)): Input image size. Default 224
        patch_size (int | tuple(int)): Patch size. Default: 4
        in_chans (int): Number of input image channels. Default: 3
        out_chans (int): Number of output image channels for head. Default: 3
        embed_dim (int): Patch embedding dimension. Default: 96
        depths (tuple(int)): Depth of each Swin Transformer layer.
        num_heads (tuple(int)): Number of attention heads in different layers.
        window_size (int): Window size. Default: 7
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 4
        qkv_bias (bool): If True, add a learnable bias to query, key, value. Default: True
        drop_rate (float): Dropout rate. Default: 0
        attn_drop_rate (float): Attention dropout rate. Default: 0
        drop_path_rate (float): Stochastic depth rate. Default: 0.1
        norm_layer (nn.Module): Normalization layer. Default: nn.LayerNorm.
        ape (bool): If True, add absolute position embedding to the patch embedding. Default: False
        patch_norm (bool): If True, add normalization after patch embedding. Default: True
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False
        pretrained_window_sizes (tuple(int)): Pretrained window sizes of each layer.
        gated_attn (bool, optional): If True, use gated_attn attention. Default: False
        use_fused_attn (bool, optional): If True, use fused attention (requires PyTorch 2.0+). Default: False
    """

    def __init__(
        self,
        img_size=224,
        patch_size=4,
        in_chans=3,
        out_chans=3,
        history_size=2,
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=7,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        norm_layer=nn.LayerNorm,
        ape=False,
        patch_norm=True,
        use_checkpoint=False,
        pretrained_window_sizes=[0, 0, 0, 0],
        gated_attn=False,
        use_skip_connections=True,
        use_fused_attn=False,
        num_prognostic=None,
        num_forcing=0,
        num_static=0,
        role_aware_patch_embed=False,
        block_cls=None,
        **block_kwargs,
    ):
        super().__init__()
        self.img_size = to_2tuple(img_size)
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.mlp_ratio = mlp_ratio
        self.use_skip_connections = use_skip_connections

        # split image into non-overlapping patches
        if role_aware_patch_embed:
            self.patch_embed = HybridRoleAwarePatchEmbed(
                img_size=img_size,
                patch_size=patch_size,
                in_chans=in_chans,
                num_prognostic=num_prognostic if num_prognostic is not None else in_chans,
                num_forcing=num_forcing,
                num_static=num_static,
                embed_dim=embed_dim,
                history_size=history_size,
                norm_layer=norm_layer if self.patch_norm else None,
            )
        else:
            self.patch_embed = PatchEmbed(
                img_size=img_size,
                patch_size=patch_size,
                in_chans=in_chans,
                embed_dim=embed_dim,
                history_size=history_size,
                norm_layer=norm_layer if self.patch_norm else None,
            )
        # num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        # absolute position embedding
        if self.ape:
            self.absolute_pos_embed = nn.Parameter(
                # torch.zeros(1, num_patches, embed_dim)
                torch.zeros(1, patches_resolution[0], patches_resolution[1], embed_dim)
            )
            trunc_normal_(self.absolute_pos_embed, std=0.02)

        self.pos_drop = nn.Dropout(p=drop_rate, inplace=True)

        # stochastic depth
        dpr = [
            x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))
        ]  # stochastic depth decay rule

        # build layers
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = BasicLayer(
                dim=int(embed_dim * 2**i_layer),
                input_resolution=(
                    patches_resolution[0] // (2**i_layer),
                    patches_resolution[1] // (2**i_layer),
                ),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]) : sum(depths[: i_layer + 1])],
                norm_layer=norm_layer,
                downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                use_checkpoint=use_checkpoint,
                pretrained_window_size=pretrained_window_sizes[i_layer],
                gated_attn=gated_attn,
                use_fused_attn=use_fused_attn,
                block_cls=block_cls,
                **block_kwargs,
            )
            self.layers.append(layer)

        # recover from the embedded dimension to the image dimension
        # self.unproj = nn.ConvTranspose2d(
        #     in_channels=embed_dim,
        #     out_channels=self.out_chans,
        #     kernel_size=self.patch_size,
        #     stride=self.patch_size,
        #     padding=0,
        #     bias=False,
        # )
        self.unembed = PatchUnembed(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            out_chans=out_chans,
        )
        self.layers_up = nn.ModuleList()
        self.layers_concat_linear = nn.ModuleList() if use_skip_connections else None
        for i_layer in range(self.num_layers - 1):
            if use_skip_connections:
                concat_linear = nn.Linear(
                    2 * int(embed_dim * 2 ** (self.num_layers - 1 - i_layer)),
                    int(embed_dim * 2 ** (self.num_layers - 1 - i_layer)),
                    bias=False,
                )
                self.layers_concat_linear.append(concat_linear)
            layer_up = BasicLayer_up(
                dim=int(embed_dim * 2 ** (self.num_layers - 2 - i_layer)),
                input_resolution=(
                    patches_resolution[0] // (2 ** (self.num_layers - 2 - i_layer)),
                    patches_resolution[1] // (2 ** (self.num_layers - 2 - i_layer)),
                ),
                depth=depths[self.num_layers - 2 - i_layer],
                num_heads=num_heads[self.num_layers - 2 - i_layer],
                window_size=window_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[
                    sum(depths[: self.num_layers - 2 - i_layer]) : sum(
                        depths[: self.num_layers - 2 - i_layer + 1]
                    )
                ],
                norm_layer=norm_layer,
                upsample=PatchUnmerge,
                use_checkpoint=use_checkpoint,
                gated_attn=gated_attn,
                use_fused_attn=use_fused_attn,
                block_cls=block_cls,
                **block_kwargs,
            )
            self.layers_up.append(layer_up)

        self.apply(self._init_weights)
        for bly in self.layers:
            bly._init_respostnorm()
        for bly in self.layers_up:
            bly._init_respostnorm()

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"absolute_pos_embed"}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {"cpb_mlp", "logit_scale", "relative_position_bias_table"}

    def forward_features(self, x):
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)
        skips = [] if self.use_skip_connections else None
        for i, layer in enumerate(self.layers):
            if i < self.num_layers - 1:
                x = layer(x)
                if self.use_skip_connections:
                    skips.append(x)

        # x = self.norm(x)  # B L C
        # x = self.avgpool(x.transpose(1, 2))  # B C 1
        # x = torch.flatten(x, 1)
        return x, skips

    def forward_up(self, x: torch.Tensor, skips: list[torch.Tensor] | None) -> torch.Tensor:
        for i, layer in enumerate(self.layers_up):
            if self.use_skip_connections and skips is not None:
                x = torch.cat([x, skips[self.num_layers - 2 - i]], -1)
                x = self.layers_concat_linear[i](x)
            x = layer(x)
        # x = x.permute(0, 3, 1, 2)  # B H W C -> B C H W
        # x = self.unproj(x)
        x = self.unembed(x)
        x = x.unsqueeze(1)
        return x

    def forward(self, x):
        x, skips = self.forward_features(x)
        bottleneck = self.layers[-1]
        x = bottleneck(x)
        x = self.forward_up(x, skips)
        return x

    def flops(self):
        flops = 0
        flops += self.patch_embed.flops()
        for i, layer in enumerate(self.layers):
            flops += layer.flops()
        flops += (
            self.num_features
            * self.patches_resolution[0]
            * self.patches_resolution[1]
            // (2**self.num_layers)
        )
        flops += self.num_features * self.out_chans
        return flops
