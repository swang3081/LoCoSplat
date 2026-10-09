import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat

from .utils import split_feature, merge_splits

# Fused inference/training path (SDPA attention, per-view K/V projection with
# neighbor gathering, cached shifted-window masks). Math-identical to the
# legacy path; set MVT_LEGACY=1 to force the original implementation.
_USE_FUSED_ATTN = os.environ.get("MVT_LEGACY", "0") != "1"


def single_head_full_attention(q, k, v):
    # q, k, v: [B, L, C]
    assert q.dim() == k.dim() == v.dim() == 3

    scores = torch.matmul(q, k.permute(0, 2, 1)) / (q.size(2) ** 0.5)  # [B, L, L]
    attn = torch.softmax(scores, dim=2)  # [B, L, L]
    out = torch.matmul(attn, v)  # [B, L, C]

    return out


def generate_shift_window_attn_mask(
    input_resolution,
    window_size_h,
    window_size_w,
    shift_size_h,
    shift_size_w,
    device=torch.device("cuda"),
):
    # Ref: https://github.com/microsoft/Swin-Transformer/blob/main/models/swin_transformer.py
    # calculate attention mask for SW-MSA
    h, w = input_resolution
    img_mask = torch.zeros((1, h, w, 1)).to(device)  # 1 H W 1
    h_slices = (
        slice(0, -window_size_h),
        slice(-window_size_h, -shift_size_h),
        slice(-shift_size_h, None),
    )
    w_slices = (
        slice(0, -window_size_w),
        slice(-window_size_w, -shift_size_w),
        slice(-shift_size_w, None),
    )
    cnt = 0
    for h in h_slices:
        for w in w_slices:
            img_mask[:, h, w, :] = cnt
            cnt += 1

    mask_windows = split_feature(
        img_mask, num_splits=input_resolution[-1] // window_size_w, channel_last=True
    )

    mask_windows = mask_windows.view(-1, window_size_h * window_size_w)
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
    attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(
        attn_mask == 0, float(0.0)
    )

    return attn_mask


def sdpa_split_window_attention(
    q,
    k,
    v,
    num_splits=1,
    with_shift=False,
    h=None,
    w=None,
    attn_mask=None,
):
    """Math-identical replacement for `single_head_split_window_attention`
    built on F.scaled_dot_product_attention (no materialized score matrix).

    q: [B, L, C]; k, v: [B, L, C] (self-attention) or [B, M, L, C]
    (multi-view cross-attention). The K*K windows ride on SDPA's head
    dimension, so the shifted-window mask broadcasts over the batch instead of
    being replicated per batch row. For cross-attention the K/V sequence is
    interleaved (spatial, view) with the view index fastest, and the mask is
    tiled along the last axis, both exactly as in the legacy implementation
    (including its mask/interleave alignment), so trained checkpoints see the
    same function.
    """
    assert h is not None and w is not None
    assert q.size(1) == h * w

    b, _, c = q.size()
    ws_h, ws_w = h // num_splits, w // num_splits
    kk = num_splits * num_splits
    lw = ws_h * ws_w

    cross = k.dim() == 4
    m = k.size(1) if cross else 1

    q = q.view(b, h, w, c)
    k = k.view(b, m, h, w, c) if cross else k.view(b, h, w, c)
    v = v.view(b, m, h, w, c) if cross else v.view(b, h, w, c)

    if with_shift:
        assert attn_mask is not None  # computed once and cached by the caller
        sh, sw = ws_h // 2, ws_w // 2
        spatial = (2, 3) if cross else (1, 2)
        q = torch.roll(q, shifts=(-sh, -sw), dims=(1, 2))
        k = torch.roll(k, shifts=(-sh, -sw), dims=spatial)
        v = torch.roll(v, shifts=(-sh, -sw), dims=spatial)

    # window partition; windows ride on the head dim: [B, K*K, L_w, C]
    q = split_feature(q, num_splits=num_splits, channel_last=True).view(b, kk, lw, c)
    if cross:
        k = split_feature(
            k.reshape(b * m, h, w, c), num_splits=num_splits, channel_last=True
        )
        v = split_feature(
            v.reshape(b * m, h, w, c), num_splits=num_splits, channel_last=True
        )
        # [B, M, K*K, L_w, C] -> interleaved (spatial, view), view fastest
        k = k.view(b, m, kk, lw, c).permute(0, 2, 3, 1, 4).reshape(b, kk, lw * m, c)
        v = v.view(b, m, kk, lw, c).permute(0, 2, 3, 1, 4).reshape(b, kk, lw * m, c)
    else:
        k = split_feature(k, num_splits=num_splits, channel_last=True).view(b, kk, lw, c)
        v = split_feature(v, num_splits=num_splits, channel_last=True).view(b, kk, lw, c)

    mask = None
    if with_shift:
        # [1, K*K, L_w, L_w * M], broadcast over the batch dim (the legacy
        # code tiled with `.repeat(b, 1, m)`, i.e. column j uses mask column
        # j % L_w; reproduced here)
        mask = attn_mask.repeat(1, 1, m).unsqueeze(0) if cross else attn_mask.unsqueeze(0)

    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)  # [B, KK, L_w, C]

    out = merge_splits(
        out.reshape(b * kk, ws_h, ws_w, c), num_splits=num_splits, channel_last=True
    )  # [B, H, W, C]

    if with_shift:
        out = torch.roll(out, shifts=(sh, sw), dims=(1, 2))

    return out.view(b, -1, c)


def single_head_split_window_attention(
    q,
    k,
    v,
    num_splits=1,
    with_shift=False,
    h=None,
    w=None,
    attn_mask=None,
):
    # Ref: https://github.com/microsoft/Swin-Transformer/blob/main/models/swin_transformer.py
    # q, k, v: [B, L, C] for 2-view
    # for multi-view cross-attention, q: [B, L, C], k, v: [B, N-1, L, C]

    # multi(>2)-view corss-attention
    if not (q.dim() == k.dim() == v.dim() == 3):
        assert k.dim() == v.dim() == 4
        assert h is not None and w is not None
        assert q.size(1) == h * w

        m = k.size(1)  # m + 1 is num of views

        b, _, c = q.size()

        b_new = b * num_splits * num_splits

        window_size_h = h // num_splits
        window_size_w = w // num_splits

        q = q.view(b, h, w, c)  # [B, H, W, C]
        k = k.view(b, m, h, w, c)  # [B, N-1, H, W, C]
        v = v.view(b, m, h, w, c)

        scale_factor = c**0.5

        if with_shift:
            assert attn_mask is not None  # compute once
            shift_size_h = window_size_h // 2
            shift_size_w = window_size_w // 2

            q = torch.roll(q, shifts=(-shift_size_h, -shift_size_w), dims=(1, 2))
            k = torch.roll(k, shifts=(-shift_size_h, -shift_size_w), dims=(2, 3))
            v = torch.roll(v, shifts=(-shift_size_h, -shift_size_w), dims=(2, 3))

        q = split_feature(
            q, num_splits=num_splits, channel_last=True
        )  # [B*K*K, H/K, W/K, C]
        k = split_feature(
            k.permute(0, 2, 3, 4, 1).reshape(b, h, w, -1),
            num_splits=num_splits,
            channel_last=True,
        )  # [B*K*K, H/K, W/K, C*(N-1)]
        v = split_feature(
            v.permute(0, 2, 3, 4, 1).reshape(b, h, w, -1),
            num_splits=num_splits,
            channel_last=True,
        )  # [B*K*K, H/K, W/K, C*(N-1)]

        k = (
            k.view(b_new, h // num_splits, w // num_splits, c, m)
            .permute(0, 3, 1, 2, 4)
            .reshape(b_new, c, -1)
        )  # [B*K*K, C, H/K*W/K*(N-1)]
        v = (
            v.view(b_new, h // num_splits, w // num_splits, c, m)
            .permute(0, 1, 2, 4, 3)
            .reshape(b_new, -1, c)
        )  # [B*K*K, H/K*W/K*(N-1), C]

        scores = (
            torch.matmul(q.view(b_new, -1, c), k) / scale_factor
        )  # [B*K*K, H/K*W/K, H/K*W/K*(N-1)]

        if with_shift:
            scores += attn_mask.repeat(b, 1, m)

        attn = torch.softmax(scores, dim=-1)

        out = torch.matmul(attn, v)  # [B*K*K, H/K*W/K, C]

        out = merge_splits(
            out.view(b_new, h // num_splits, w // num_splits, c),
            num_splits=num_splits,
            channel_last=True,
        )  # [B, H, W, C]

        # shift back
        if with_shift:
            out = torch.roll(out, shifts=(shift_size_h, shift_size_w), dims=(1, 2))

        out = out.view(b, -1, c)
    else:
        # 2-view self-attention or cross-attention
        assert q.dim() == k.dim() == v.dim() == 3

        assert h is not None and w is not None
        assert q.size(1) == h * w

        b, _, c = q.size()

        b_new = b * num_splits * num_splits

        window_size_h = h // num_splits
        window_size_w = w // num_splits

        q = q.view(b, h, w, c)  # [B, H, W, C]
        k = k.view(b, h, w, c)
        v = v.view(b, h, w, c)

        scale_factor = c**0.5

        if with_shift:
            assert attn_mask is not None  # compute once
            shift_size_h = window_size_h // 2
            shift_size_w = window_size_w // 2

            q = torch.roll(q, shifts=(-shift_size_h, -shift_size_w), dims=(1, 2))
            k = torch.roll(k, shifts=(-shift_size_h, -shift_size_w), dims=(1, 2))
            v = torch.roll(v, shifts=(-shift_size_h, -shift_size_w), dims=(1, 2))

        q = split_feature(
            q, num_splits=num_splits, channel_last=True
        )  # [B*K*K, H/K, W/K, C]
        k = split_feature(k, num_splits=num_splits, channel_last=True)
        v = split_feature(v, num_splits=num_splits, channel_last=True)

        scores = (
            torch.matmul(q.view(b_new, -1, c), k.view(b_new, -1, c).permute(0, 2, 1))
            / scale_factor
        )  # [B*K*K, H/K*W/K, H/K*W/K]

        if with_shift:
            scores += attn_mask.repeat(b, 1, 1)

        attn = torch.softmax(scores, dim=-1)

        out = torch.matmul(attn, v.view(b_new, -1, c))  # [B*K*K, H/K*W/K, C]

        out = merge_splits(
            out.view(b_new, h // num_splits, w // num_splits, c),
            num_splits=num_splits,
            channel_last=True,
        )  # [B, H, W, C]

        # shift back
        if with_shift:
            out = torch.roll(out, shifts=(shift_size_h, shift_size_w), dims=(1, 2))

        out = out.view(b, -1, c)

    return out


def multi_head_split_window_attention(
    q,
    k,
    v,
    num_splits=1,
    with_shift=False,
    h=None,
    w=None,
    attn_mask=None,
    num_head=1,
):
    """Multi-head scaled dot-product attention
    Args:
        q: [N, L, D]
        k: [N, S, D]
        v: [N, S, D]
    Returns:
        out: (N, L, D)
    """

    assert h is not None and w is not None
    assert q.size(1) == h * w

    b, _, c = q.size()

    b_new = b * num_splits * num_splits

    window_size_h = h // num_splits
    window_size_w = w // num_splits

    q = q.view(b, h, w, c)  # [B, H, W, C]
    k = k.view(b, h, w, c)
    v = v.view(b, h, w, c)

    assert c % num_head == 0

    scale_factor = (c // num_head) ** 0.5

    if with_shift:
        assert attn_mask is not None  # compute once
        shift_size_h = window_size_h // 2
        shift_size_w = window_size_w // 2

        q = torch.roll(q, shifts=(-shift_size_h, -shift_size_w), dims=(1, 2))
        k = torch.roll(k, shifts=(-shift_size_h, -shift_size_w), dims=(1, 2))
        v = torch.roll(v, shifts=(-shift_size_h, -shift_size_w), dims=(1, 2))

    q = split_feature(q, num_splits=num_splits)  # [B*K*K, H/K, W/K, C]
    k = split_feature(k, num_splits=num_splits)
    v = split_feature(v, num_splits=num_splits)

    # multi-head attn
    q = q.view(b_new, -1, num_head, c // num_head).permute(0, 2, 1, 3)  # [B, N, H*W, C]
    k = k.view(b_new, -1, num_head, c // num_head).permute(0, 2, 3, 1)  # [B, N, C, H*W]
    scores = torch.matmul(q, k) / scale_factor  # [B*K*K, N, H/K*W/K, H/K*W/K]

    if with_shift:
        scores += attn_mask.unsqueeze(1).repeat(b, num_head, 1, 1)

    attn = torch.softmax(scores, dim=-1)  # [B*K*K, N, H/K*W/K, H/K*W/K]

    out = torch.matmul(
        attn, v.view(b_new, -1, num_head, c // num_head).permute(0, 2, 1, 3)
    )  # [B*K*K, N, H/K*W/K, C]

    out = merge_splits(
        out.permute(0, 2, 1, 3).reshape(b_new, h // num_splits, w // num_splits, c),
        num_splits=num_splits,
    )  # [B, H, W, C]

    # shift back
    if with_shift:
        out = torch.roll(out, shifts=(shift_size_h, shift_size_w), dims=(1, 2))

    out = out.view(b, -1, c)

    return out


class TransformerLayer(nn.Module):
    def __init__(
        self,
        d_model=256,
        nhead=1,
        attention_type="swin",
        no_ffn=False,
        ffn_dim_expansion=4,
        with_shift=False,
        add_per_view_attn=False,
        slim_ffn=False,
        **kwargs,
    ):
        super(TransformerLayer, self).__init__()

        self.dim = d_model
        self.nhead = nhead
        self.attention_type = attention_type
        self.no_ffn = no_ffn
        self.add_per_view_attn = add_per_view_attn
        self.slim_ffn = slim_ffn

        self.with_shift = with_shift

        # multi-head attention
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)

        self.merge = nn.Linear(d_model, d_model, bias=False)

        self.norm1 = nn.LayerNorm(d_model)

        # no ffn after self-attn, with ffn after cross-attn
        if not self.no_ffn:
            if slim_ffn:
                # standard pre-norm residual FFN (C -> 4C -> C); ~1/3 of the
                # legacy concat FFN's MACs (retrain-required variant)
                self.mlp = nn.Sequential(
                    nn.Linear(d_model, d_model * ffn_dim_expansion, bias=False),
                    nn.GELU(),
                    nn.Linear(d_model * ffn_dim_expansion, d_model, bias=False),
                )
            else:
                in_channels = d_model * 2
                self.mlp = nn.Sequential(
                    nn.Linear(in_channels, in_channels * ffn_dim_expansion, bias=False),
                    nn.GELU(),
                    nn.Linear(in_channels * ffn_dim_expansion, d_model, bias=False),
                )

            self.norm2 = nn.LayerNorm(d_model)

    def forward(
        self,
        source,
        target,
        height=None,
        width=None,
        shifted_window_attn_mask=None,
        attn_num_splits=None,
        **kwargs,
    ):
        if "attn_type" in kwargs:
            attn_type = kwargs["attn_type"]
        else:
            attn_type = self.attention_type

        # fused path: target is [B, L, C] (one row per view) and kv_gather_idx
        # [B, M] selects each row's neighbor views AFTER projection, so each
        # view's K/V projection is computed once instead of once per neighbor
        # slot (linear layers commute with row gathering; same math).
        kv_gather_idx = kwargs.pop("kv_gather_idx", None)

        # source, target: [B, L, C] for 2-view
        # for multi-view cross-attention, source: [B, L, C], target: [B, N-1, L, C]
        query, key, value = source, target, target

        # single-head attention
        query = self.q_proj(query)  # [B, L, C]
        key = self.k_proj(key)  # [B, L, C] or [B, N-1, L, C]
        value = self.v_proj(value)  # [B, L, C] or [B, N-1, L, C]

        if kv_gather_idx is not None:
            key = key[kv_gather_idx]  # [B, M, L, C]
            value = value[kv_gather_idx]

        use_fused = (
            _USE_FUSED_ATTN
            and attn_type == "swin"
            and attn_num_splits is not None
            and attn_num_splits > 1
            and self.nhead == 1
            and not self.add_per_view_attn
        )
        if use_fused:
            message = sdpa_split_window_attention(
                query,
                key,
                value,
                num_splits=attn_num_splits,
                with_shift=self.with_shift,
                h=height,
                w=width,
                attn_mask=shifted_window_attn_mask,
            )
        elif attn_type == "swin" and attn_num_splits > 1:
            if self.nhead > 1:
                message = multi_head_split_window_attention(
                    query,
                    key,
                    value,
                    num_splits=attn_num_splits,
                    with_shift=self.with_shift,
                    h=height,
                    w=width,
                    attn_mask=shifted_window_attn_mask,
                    num_head=self.nhead,
                )
            else:
                if self.add_per_view_attn:
                    assert query.dim() == 3 and key.dim() == 4 and value.dim() == 4
                    b, l, c = query.size()
                    query = query.unsqueeze(1).repeat(
                        1, key.size(1), 1, 1
                    )  # [B, N-1, L, C]
                    query = query.view(-1, l, c)  # [B*(N-1), L, C]
                    key = key.view(-1, l, c)
                    value = value.view(-1, l, c)
                    message = single_head_split_window_attention(
                        query,
                        key,
                        value,
                        num_splits=attn_num_splits,
                        with_shift=self.with_shift,
                        h=height,
                        w=width,
                        attn_mask=shifted_window_attn_mask,
                    )
                    # [B, L, C]  # add per view attn
                    message = message.view(b, -1, l, c).sum(1)
                else:
                    message = single_head_split_window_attention(
                        query,
                        key,
                        value,
                        num_splits=attn_num_splits,
                        with_shift=self.with_shift,
                        h=height,
                        w=width,
                        attn_mask=shifted_window_attn_mask,
                    )
        else:
            message = single_head_full_attention(query, key, value)  # [B, L, C]

        message = self.merge(message)  # [B, L, C]
        message = self.norm1(message)

        if not self.no_ffn:
            if self.slim_ffn:
                x = source + message
                return x + self.mlp(self.norm2(x))
            message = self.mlp(torch.cat([source, message], dim=-1))
            message = self.norm2(message)

        return source + message


class TransformerBlock(nn.Module):
    """self attention + cross attention + FFN"""

    def __init__(
        self,
        d_model=256,
        nhead=1,
        attention_type="swin",
        ffn_dim_expansion=4,
        with_shift=False,
        add_per_view_attn=False,
        no_cross_attn=False,
        slim_ffn=False,
        **kwargs,
    ):
        super(TransformerBlock, self).__init__()

        self.no_cross_attn = no_cross_attn

        if no_cross_attn:
            self.self_attn = TransformerLayer(
                d_model=d_model,
                nhead=nhead,
                attention_type=attention_type,
                ffn_dim_expansion=ffn_dim_expansion,
                with_shift=with_shift,
                add_per_view_attn=add_per_view_attn,
                slim_ffn=slim_ffn,
            )
        else:
            self.self_attn = TransformerLayer(
                d_model=d_model,
                nhead=nhead,
                attention_type=attention_type,
                no_ffn=True,
                ffn_dim_expansion=ffn_dim_expansion,
                with_shift=with_shift,
            )

            self.cross_attn_ffn = TransformerLayer(
                d_model=d_model,
                nhead=nhead,
                attention_type=attention_type,
                ffn_dim_expansion=ffn_dim_expansion,
                with_shift=with_shift,
                add_per_view_attn=add_per_view_attn,
                slim_ffn=slim_ffn,
            )

    def forward(
        self,
        source,
        target,
        height=None,
        width=None,
        shifted_window_attn_mask=None,
        attn_num_splits=None,
        **kwargs,
    ):
        # fused path: `target` is the shared [B, L, C] view tensor; cross
        # K/V must come from the PRE-self-attention features (the legacy loop
        # gathered neighbors before running the layer), so capture them here.
        kv_gather_idx = kwargs.pop("kv_gather_idx", None)
        kv_source = source if kv_gather_idx is not None else target

        # source, target: [B, L, C]
        # self attention
        source = self.self_attn(
            source,
            source,
            height=height,
            width=width,
            shifted_window_attn_mask=shifted_window_attn_mask,
            attn_num_splits=attn_num_splits,
            **kwargs,
        )

        if self.no_cross_attn:
            return source

        # cross attention and ffn
        source = self.cross_attn_ffn(
            source,
            kv_source,
            height=height,
            width=width,
            shifted_window_attn_mask=shifted_window_attn_mask,
            attn_num_splits=attn_num_splits,
            kv_gather_idx=kv_gather_idx,
            **kwargs,
        )

        return source


def batch_features(features, nn_matrix=None):
    # construct inputs to multi-view transformer in batch
    # features: list of [B, C, H, W] or [B, H*W, C]

    # query, key and value for transformer
    q = []
    kv = []

    num_views = len(features)
    if nn_matrix is not None:
        # (b v c h w) or (b v hw c)
        features_tensor = torch.stack(features, dim=1)

    for i in range(num_views):
        x = features.copy()
        q.append(x.pop(i))  # [B, C, H, W] or [B, H*W, C]

        # [B, N-1, C, H, W] or [B, N-1, H*W, C]
        if nn_matrix is not None:
            # select views based on the provided nn matrix
            if features_tensor.dim() == 5:
                c, h, w = features_tensor.shape[-3:]
                index = repeat(nn_matrix[:, i, 1:], "b v -> b v c h w", c=c, h=h, w=w)
            elif features_tensor.dim() == 4:
                hw, c = features_tensor.shape[-2:]
                index = repeat(nn_matrix[:, i, 1:], "b v -> b v hw c", hw=hw, c=c)

            kv_x = torch.gather(features_tensor, dim=1, index=index)
        else:
            kv_x = torch.stack(x, dim=1)
        kv.append(kv_x)

    q = torch.cat(q, dim=0)  # [N*B, C, H, W] or [N*B, H*W, C]
    kv = torch.cat(kv, dim=0)  # [N*B, N-1, C, H, W] or [N*B, N-1, H*W, C]

    return q, kv


class MultiViewFeatureTransformer(nn.Module):
    def __init__(
        self,
        num_layers=6,
        d_model=128,
        nhead=1,
        attention_type="swin",
        ffn_dim_expansion=4,
        add_per_view_attn=False,
        no_cross_attn=False,
        use_shift=True,
        slim_ffn=False,
        window_mix_dwconv=False,
        **kwargs,
    ):
        super(MultiViewFeatureTransformer, self).__init__()

        self.attention_type = attention_type

        self.d_model = d_model
        self.nhead = nhead
        self.use_shift = use_shift

        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    nhead=nhead,
                    attention_type=attention_type,
                    ffn_dim_expansion=ffn_dim_expansion,
                    with_shift=(
                        True
                        if attention_type == "swin" and i % 2 == 1 and use_shift
                        else False
                    ),
                    add_per_view_attn=add_per_view_attn,
                    no_cross_attn=no_cross_attn,
                    slim_ffn=slim_ffn,
                )
                for i in range(num_layers)
            ]
        )

        # cross-window mixing via zero-initialized residual depthwise convs
        # (replaces shifted-window masks; graph/Flash-friendly)
        if window_mix_dwconv:
            self.window_mix = nn.ModuleList(
                [
                    nn.Conv2d(d_model, d_model, 3, padding=1, groups=d_model)
                    for _ in range(num_layers - 1)
                ]
            )
            for m in self.window_mix:
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
        else:
            self.window_mix = None

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

        # zero init layers beyond 6
        if num_layers > 6:
            for i in range(6, num_layers):
                self.layers[i].self_attn.norm1.weight.data.zero_()
                self.layers[i].self_attn.norm1.bias.data.zero_()
                self.layers[i].cross_attn_ffn.norm2.weight.data.zero_()
                self.layers[i].cross_attn_ffn.norm2.bias.data.zero_()

        # (re-)zero the window-mix convs: the xavier loop above touches them
        if self.window_mix is not None:
            for m in self.window_mix:
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        multi_view_features,
        attn_num_splits=None,
        **kwargs,
    ):
        nn_matrix = kwargs.pop("nn_matrix", None)
        use_grad_ckpt = kwargs.pop("use_grad_ckpt", False)

        # multi_view_features: list of [B, C, H, W]
        b, c, h, w = multi_view_features[0].shape
        assert self.d_model == c

        num_views = len(multi_view_features)

        if self.attention_type == "swin" and attn_num_splits > 1 and self.use_shift:
            # global and refine use different number of splits
            window_size_h = h // attn_num_splits
            window_size_w = w // attn_num_splits

            # compute attn mask once per (resolution, splits, device) and
            # cache it across forward passes (it is input-independent)
            device = multi_view_features[0].device
            cache_key = (h, w, attn_num_splits, device)
            if not hasattr(self, "_mask_cache"):
                self._mask_cache = {}
            shifted_window_attn_mask = self._mask_cache.get(cache_key)
            if shifted_window_attn_mask is None:
                shifted_window_attn_mask = generate_shift_window_attn_mask(
                    input_resolution=(h, w),
                    window_size_h=window_size_h,
                    window_size_w=window_size_w,
                    shift_size_h=window_size_h // 2,
                    shift_size_w=window_size_w // 2,
                    device=device,
                )  # [K*K, H/K*W/K, H/K*W/K]
                self._mask_cache[cache_key] = shifted_window_attn_mask
        else:
            shifted_window_attn_mask = None

        if _USE_FUSED_ATTN:
            # keep one [V*B, L, C] tensor (view-major, same row order as the
            # legacy torch.cat) across all layers; each layer projects K/V
            # once per view and gathers its neighbors, instead of rebuilding
            # the [V*B, M, L, C] neighbor stack in Python every layer.
            concat0 = torch.cat(multi_view_features, dim=0)  # [V*B, C, H, W]
            concat0 = concat0.reshape(num_views * b, c, -1).permute(
                0, 2, 1
            )  # [V*B, L, C]
            device = concat0.device
            if nn_matrix is not None:
                nb = nn_matrix[:, :, 1:].permute(1, 0, 2).long()  # [V, B, M]
            else:
                ar = torch.arange(num_views, device=device)
                nb = ar.view(1, -1).expand(num_views, -1)
                nb = nb[~torch.eye(num_views, dtype=torch.bool, device=device)]
                nb = (
                    nb.view(num_views, num_views - 1)
                    .unsqueeze(1)
                    .expand(-1, b, -1)
                )  # [V, B, V-1], neighbors in ascending view order (legacy)
            kv_gather_idx = (
                nb * b + torch.arange(b, device=device).view(1, b, 1)
            ).reshape(num_views * b, -1)  # [V*B, M] rows into concat0

            for li, layer in enumerate(self.layers):
                if use_grad_ckpt and torch.is_grad_enabled():

                    def _run_layer(c0, mask, layer=layer):
                        return layer(
                            c0,
                            c0,
                            height=h,
                            width=w,
                            shifted_window_attn_mask=mask,
                            attn_num_splits=attn_num_splits,
                            kv_gather_idx=kv_gather_idx,
                        )

                    concat0 = torch.utils.checkpoint.checkpoint(
                        _run_layer,
                        concat0,
                        shifted_window_attn_mask,
                        use_reentrant=False,
                    )
                else:
                    concat0 = layer(
                        concat0,
                        concat0,
                        height=h,
                        width=w,
                        shifted_window_attn_mask=shifted_window_attn_mask,
                        attn_num_splits=attn_num_splits,
                        kv_gather_idx=kv_gather_idx,
                    )

                if self.window_mix is not None and li < len(self.layers) - 1:
                    fm = concat0.permute(0, 2, 1).reshape(num_views * b, c, h, w)
                    fm = fm + self.window_mix[li](fm)
                    concat0 = fm.reshape(num_views * b, c, -1).permute(0, 2, 1)

            features = concat0.chunk(chunks=num_views, dim=0)
            features = [
                f.view(b, h, w, c).permute(0, 3, 1, 2).contiguous()
                for f in features
            ]
            return features

        # [N*B, C, H, W], [N*B, N-1, C, H, W]
        concat0, concat1 = batch_features(multi_view_features, nn_matrix=nn_matrix)
        concat0 = concat0.reshape(num_views * b, c, -1).permute(
            0, 2, 1
        )  # [N*B, H*W, C]
        c1_v = num_views - 1 if nn_matrix is None else nn_matrix.shape[-1] - 1
        concat1 = concat1.reshape(num_views * b, c1_v, c, -1).permute(
            0, 1, 3, 2
        )  # [N*B, N-1, H*W, C]

        for i, layer in enumerate(self.layers):
            if use_grad_ckpt and torch.is_grad_enabled():
                # checkpoint each transformer layer (identical math,
                # activations recomputed in backward)
                def _run_layer(c0, c1, mask, layer=layer):
                    return layer(
                        c0,
                        c1,
                        height=h,
                        width=w,
                        shifted_window_attn_mask=mask,
                        attn_num_splits=attn_num_splits,
                    )

                concat0 = torch.utils.checkpoint.checkpoint(
                    _run_layer,
                    concat0,
                    concat1,
                    shifted_window_attn_mask,
                    use_reentrant=False,
                )
            else:
                concat0 = layer(
                    concat0,
                    concat1,
                    height=h,
                    width=w,
                    shifted_window_attn_mask=shifted_window_attn_mask,
                    attn_num_splits=attn_num_splits,
                )

            if self.window_mix is not None and i < len(self.layers) - 1:
                fm = concat0.permute(0, 2, 1).reshape(num_views * b, c, h, w)
                fm = fm + self.window_mix[i](fm)
                concat0 = fm.reshape(num_views * b, c, -1).permute(0, 2, 1)

            if i < len(self.layers) - 1:
                # list of features
                features = list(concat0.chunk(chunks=num_views, dim=0))
                # [N*B, H*W, C], [N*B, N-1, H*W, C]
                concat0, concat1 = batch_features(features, nn_matrix=nn_matrix)

        features = concat0.chunk(chunks=num_views, dim=0)
        features = [
            f.view(b, h, w, c).permute(0, 3, 1, 2).contiguous() for f in features
        ]

        return features


def batch_features_camera_parameters(
    features,
    intrinsics,
    extrinsics,
    nn_matrix=None,
    no_batch=False,
):
    # construct inputs for warping with plane-sweep stereo
    # features: list of [B, C, H, W]
    # intrinsics: list of [B, 3, 3]
    # extrinsics: list of [B, 4, 4]

    assert (
        features[0].dim() == 4 and intrinsics[0].dim() == 3 and extrinsics[0].dim() == 3
    )
    assert intrinsics[0].size(-1) == intrinsics[0].size(-2) == 3
    assert extrinsics[0].size(-1) == extrinsics[0].size(-2) == 4

    # query, key and value for transformer
    q = []
    q_intrinsics = []
    q_extrinsics = []
    kv = []
    kv_intrinsics = []
    kv_extrinsics = []

    num_views = len(features)
    if nn_matrix is not None:
        features_tensor = torch.stack(features, dim=1)  # [B, V, C, H, W]
        intrinsics_tensor = torch.stack(intrinsics, dim=1)  # [B, V, 3, 3]
        extrinsics_tensor = torch.stack(extrinsics, dim=1)  # [B, V, 4, 4]

        num_selected_views = nn_matrix.size(-1) - 1
    else:
        num_selected_views = num_views - 1

    for i in range(num_views):
        # features
        x = features.copy()
        q.append(x.pop(i))  # [B, C, H, W]

        # camera
        y = intrinsics.copy()
        q_intrinsics.append(y.pop(i))
        z = extrinsics.copy()
        q_extrinsics.append(z.pop(i))

        # [B, V-1, C, H, W]
        if nn_matrix is not None:
            # select views based on the provided nn matrix
            if features_tensor.dim() == 5:
                c, h, w = features_tensor.shape[-3:]
                index = repeat(nn_matrix[:, i, 1:], "b v -> b v c h w", c=c, h=h, w=w)
            elif features_tensor.dim() == 4:
                hw, c = features_tensor.shape[-2:]
                index = repeat(nn_matrix[:, i, 1:], "b v -> b v hw c", hw=hw, c=c)

            kv_x = torch.gather(features_tensor, dim=1, index=index)

            # select intrinsics and extrinsics
            index = repeat(nn_matrix[:, i, 1:], "b v -> b v 3 3")
            kv_y_intrinsics = torch.gather(intrinsics_tensor, dim=1, index=index)

            index = repeat(nn_matrix[:, i, 1:], "b v -> b v 4 4")
            kv_z_extrinsics = torch.gather(extrinsics_tensor, dim=1, index=index)

        else:
            kv_x = torch.stack(x, dim=1)
            kv_y_intrinsics = torch.stack(y, dim=1)
            kv_z_extrinsics = torch.stack(z, dim=1)

        kv.append(kv_x)
        kv_intrinsics.append(kv_y_intrinsics)
        kv_extrinsics.append(kv_z_extrinsics)

    if no_batch:
        # list of [B, C, H, W]
        return q, q_intrinsics, q_extrinsics, kv, kv_intrinsics, kv_extrinsics

    c, h, w = q[0].shape[1:]

    q = torch.stack(q, dim=1).view(-1, c, h, w)  # [BV, C, H, W]
    q_intrinsics = torch.stack(q_intrinsics, dim=1).view(-1, 3, 3)  # [BV, 3, 3]
    q_extrinsics = torch.stack(q_extrinsics, dim=1).view(-1, 4, 4)  # [BV, 4, 4]
    kv = torch.stack(kv, dim=1).view(
        -1, num_selected_views, c, h, w
    )  # [BV, V-1, C, H, W]
    kv_intrinsics = torch.stack(kv_intrinsics, dim=1).view(
        -1, num_selected_views, 3, 3
    )  # [BV, V-1, 3, 3]
    kv_extrinsics = torch.stack(kv_extrinsics, dim=1).view(
        -1, num_selected_views, 4, 4
    )  # [BV, V-1, 4, 4]

    return q, q_intrinsics, q_extrinsics, kv, kv_intrinsics, kv_extrinsics
