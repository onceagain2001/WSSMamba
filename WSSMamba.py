# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
# �²�����ffn
import os
import torch
import torch.nn as nn
from functools import partial
from torch import Tensor
from typing import Optional
import torch.utils.checkpoint as checkpoint
from einops import rearrange, repeat

from einops import rearrange
from timm.models.vision_transformer import _cfg
from timm.models.registry import register_model
from timm.models.layers import trunc_normal_

from timm.models.layers import DropPath, to_2tuple
from timm.models.vision_transformer import _load_weights
from skimage.transform import resize

import math
import pywt
import itertools
import torch.nn.functional as F
import numpy as np

from mamba_ssm.modules.mamba_simple import Mamba
from models.csms6s import SelectiveScanMamba, SelectiveScanCore, SelectiveScanOflex

try:
    from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None

MODEL_PATH = 'your_model_path'
_MODELS = {
    "videomamba_t16_in1k": os.path.join(MODEL_PATH, "videomamba_t16_in1k_res224.pth"),
    "videomamba_s16_in1k": os.path.join(MODEL_PATH, "videomamba_s16_in1k_res224.pth"),
    "videomamba_m16_in1k": os.path.join(MODEL_PATH, "videomamba_m16_in1k_res224.pth"),
}


class mamba_init:
    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4,
                **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)

        # Initialize special dt projection to preserve variance at initialization
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        # Our initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
        # dt_proj.bias._no_reinit = True

        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=-1, device=None, merge=True):
        # S4D real initialization
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)  # Keep A_log in fp32
        if copies > 0:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=-1, device=None, merge=True):
        # D "skip" parameter
        D = torch.ones(d_inner, device=device)
        if copies > 0:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)  # Keep in fp32
        D._no_weight_decay = True
        return D


class WaveletFeatureEnhancement(nn.Module):
    def __init__(self, channels):
        super(WaveletFeatureEnhancement, self).__init__()

        # ͨ��ע����ģ�� - ���ڵ�Ƶ������ǿ
        self.ca_low = ChannelAttentionModule(channels)

        # �ռ�ע����ģ�� - ���ڸ�Ƶ������ǿ
        self.sa_high = SpatialAttentionModule()

        # ��Ƶ������ǿ�����
        self.low_enhance = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm3d(channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(channels)
        )

        # ��Ƶ������ǿ�����
        self.high_enhance = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm3d(channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(channels)
        )

        # ����Ӧ��������ƽ��ԭʼ��������ǿ����
        self.alpha_low = nn.Parameter(torch.zeros(1))
        self.alpha_high = nn.Parameter(torch.zeros(1))

        # �����ںϼ����
        self.act = nn.ReLU(inplace=True)

    def forward(self, cA, cHVD):
        # ��Ƶ������ǿ
        ca_weight = self.ca_low(cA)
        low_refined = self.low_enhance(cA)
        enhanced_cA = cA + self.alpha_low * ca_weight * low_refined

        # ��Ƶ������ǿ
        sa_weight = self.sa_high(cHVD)
        high_refined = self.high_enhance(cHVD)
        enhanced_cHVD = cHVD + self.alpha_high * sa_weight * high_refined

        return enhanced_cA, enhanced_cHVD


class ChannelAttentionModule(nn.Module):
    def __init__(self, channels, reduction_ratio=16):
        super(ChannelAttentionModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)

        # ����MLP
        self.mlp = nn.Sequential(
            nn.Conv3d(channels, channels // reduction_ratio, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels // reduction_ratio, channels, kernel_size=1, bias=False)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # ƽ���ػ���֧
        avg_out = self.mlp(self.avg_pool(x))
        # ���ػ���֧
        max_out = self.mlp(self.max_pool(x))
        # �ںϲ�ͨ��sigmoid����
        out = self.sigmoid(avg_out + max_out)
        return out


class SpatialAttentionModule(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttentionModule, self).__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv3d(2, 1, kernel_size=(1, kernel_size, kernel_size), padding=(0, padding, padding),
                              bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # ����ͨ��ά���ϵ�ƽ��ֵ�����ֵ
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        # ƴ��ƽ��ֵ�����ֵ
        out = torch.cat([avg_out, max_out], dim=1)
        # ͨ�������sigmoid��ÿռ�ע����ͼ
        out = self.sigmoid(self.conv(out))
        return out


class Block(nn.Module, mamba_init):
    def __init__(self,
                 scan_type=None,
                 group_type=None,
                 k_group=None,
                 dim=None,
                 dt_rank=None,
                 d_inner=None,
                 d_state=None,
                 bimamba=None,
                 seq=False,
                 force_fp32=True,
                 wavelet_levels=2,
                 dropout=0.0,
                 **kwargs):
        super().__init__()



        # Ϊ��߶������ں���Ӳ���
        self.level_weights = nn.Parameter(torch.ones(wavelet_levels))
        self.feature_enhancement = WaveletFeatureEnhancement(d_inner)

        act_layer = nn.SiLU
        dt_min = 0.001
        dt_max = 0.1
        dt_init = "random"
        dt_scale = 1.0
        dt_init_floor = 1e-4
        bias = False
        self.force_fp32 = force_fp32
        self.seq = seq
        self.k_group = k_group
        self.group_type = group_type
        self.scan_type = scan_type

        # in proj ============================
        self.in_proj = nn.Linear(dim, d_inner * 2, bias=bias, **kwargs)
        self.act: nn.Module = act_layer()
        self.conv3d = nn.Conv3d(
            in_channels=d_inner, out_channels=d_inner, groups=d_inner,
            bias=True, kernel_size=(1, 1, 1), **kwargs,
        )

        # x proj ============================
        self.x_proj = [
            nn.Linear(d_inner, (dt_rank + d_state * 2), bias=False, **kwargs)
            for _ in range(k_group)
        ]
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))  # (K, N, inner)
        del self.x_proj

        # dt proj ============================
        self.dt_projs = [
            self.dt_init(dt_rank, d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **kwargs)
            for _ in range(k_group)
        ]
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))  # (K, inner, rank)
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))  # (K, inner)
        del self.dt_projs

        # A, D =======================================
        self.A_logs = self.A_log_init(d_state, d_inner, copies=k_group, merge=True)  # (K * D, N)
        self.Ds = self.D_init(d_inner, copies=k_group, merge=True)  # (K * D)

        # out proj =======================================
        self.out_norm = nn.LayerNorm(d_inner)
        self.out_proj = nn.Linear(d_inner, dim, bias=bias, **kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else nn.Identity()

    def flatten_spectral_spatial(self, x):
        x = rearrange(x, 'b c t h w -> b c (h w) t')  # [10, 192, 64, 28]
        x = rearrange(x, 'b c n m -> b c (n m)')  # [10, 192, 1792]
        return x

    def flatten_spatial_spectral(self, x):
        x = rearrange(x, 'b c t h w -> b c t (h w)')  # [10, 192, 28, 64]
        x = rearrange(x, 'b c n m -> b c (n m)')  # [10, 192, 1792]
        return x

    def reshape_spectral_spatial(self, y, B, H, W, T):
        y = y.transpose(dim0=1, dim1=2).contiguous()
        y = y.view(B, H * W, T, -1)
        y = rearrange(y, 'b o t c -> b t o c')
        y = y.view(B, T, H, W, -1)
        return y

    def reshape_spatial_spectral(self, y, B, H, W, T):
        y = y.transpose(dim0=1, dim1=2).contiguous()
        y = y.view(B, T, H, W, -1)
        return y



    def scan(self, x, scan_type=None, group_type=None):
        B, C, T, H, W = x.shape

        # Use the optimized wavelet decomposition
        cA, cHVD = self.optimized_wavelet_decomposition(x)

        # Parallel processing of both low and high frequency components
        # Spectral-first flattening (along time dimension first)
        low_spe = rearrange(cA, 'b c t h w -> b c (h w) t')
        low_spe = rearrange(low_spe, 'b c n m -> b c (n m)')

        high_spa = rearrange(cHVD, 'b c t h w -> b c t (h w)')
        high_spa = rearrange(high_spa, 'b c n m -> b c (n m)')

        cA_flipped = torch.flip(cA, dims=[3])  # Flip along height dimension (index 3)
        # Then rearrange as before
        relow_spe = rearrange(cA_flipped, 'b c t h w -> b c (h w) t')
        relow_spe = rearrange(relow_spe, 'b c n m -> b c (n m)')


        cHVD_flipped = torch.flip(cHVD, dims=[4])  # Flip along width dimension (index 4)
        rehigh_spa = rearrange(cHVD_flipped, 'b c t h w -> b c t (h w)')
        rehigh_spa = rearrange(rehigh_spa, 'b c n m -> b c (n m)')

        # Stack all scanning patterns with flipping for bidirectional processing
        xs = torch.stack([
            low_spe,
            relow_spe,
            high_spa,
            rehigh_spa
        ], dim=1)

        return xs

    def forward(self, x: Tensor, SelectiveScan=SelectiveScanMamba):

        x = self.in_proj(x)  # d_inner=192  [10, 64, 96] -> [10, 64, 384]    [10, 8, 8, 96]->[10, 8, 8, 384]
        x, z = x.chunk(2, dim=-1)  # [10, 64, 192]  [10, 8, 8, 192]
        z = self.act(z)  # [10, 64, 192]   [10, 8, 8, 192]

        # forward con1d
        x = x.permute(0, 4, 1, 2, 3).contiguous()  # [64, 192, 28, 8, 8]
        x = self.conv3d(x)  # [64, 192, 28, 8, 8]
        x = self.act(x)

        def selective_scan(u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=True, nrows=1):
            return SelectiveScan.apply(u, delta, A, B, C, D, delta_bias, delta_softplus, nrows, False)

        B, D, T, H, W = x.shape
        L = T * H * W
        D, N = self.A_logs.shape  # D 768   N 16
        K, D, R = self.dt_projs_weight.shape  # 4   192    6
        # print(f"x shape: {x.shape}")

        # scan
        xs = self.scan(x, scan_type=self.scan_type, group_type=self.group_type)
        # print(f"xs shape: {xs.shape}, x_proj_weight shape: {self.x_proj_weight.shape}")
        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs,
                             self.x_proj_weight)  # [10, 2, 64, 64] einsumָ�������������������֮���ά�ȹ�ϵ������Զ���������������
        # x_dbl = x_dbl + self.x_proj_bias.view(1, K, -1, 1)
        dts, Bs, Cs = torch.split(x_dbl, [R, N, N], dim=2)  # [10, 2, 32, 64]  [10, 2, 16, 64]  [10, 2, 16, 64]
        dts = torch.einsum("b k r l, k d r -> b k d l", dts, self.dt_projs_weight)  # [10, 2, 192, 64]

        xs = xs.view(B, -1, L)  # [10, 384, 64]  [10, 768, 64]
        dts = dts.contiguous().view(B, -1, L)  # [10, 768, 64] .contiguous()��һ������ȷ�������洢������
        Bs = Bs.contiguous()  # [10, 2, 16, 64]   [10, 4, 16, 64]
        Cs = Cs.contiguous()  # [10, 2, 16, 64]   [10, 4, 16, 64]

        As = -torch.exp(self.A_logs.float())  # [384, 16]  [768, 16]
        Ds = self.Ds.float()  # (k * d)  [384]  [768]
        dt_projs_bias = self.dt_projs_bias.float().view(-1)  # [384]  [768]

        # assert len(xs.shape) == 3 and len(dts.shape) == 3 and len(Bs.shape) == 4 and len(Cs.shape) == 4
        # assert len(As.shape) == 2 and len(Ds.shape) == 1 and len(dt_projs_bias.shape) == 1
        to_fp32 = lambda *args: (_a.to(torch.float32) for _a in args)

        if self.force_fp32:
            xs, dts, Bs, Cs = to_fp32(xs, dts, Bs, Cs)

        out_y = selective_scan(
            xs, dts,
            As, Bs, Cs, Ds,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
        ).view(B, K, -1, L)  # [10, 384, 64]->[10, 2, 192, 64]    [10, 4, 192, 64]
        assert out_y.dtype == torch.float

        y = y * z  # [10, 64, 192]   [10, 8, 8, 192]
        out = self.dropout(self.out_proj(y))  # [10, 64, 96]   [10, 8, 8, 96]

        return out
            

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return self.mixer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)


class MLP_Block(nn.Module):
    def __init__(self, in_features, hidden_features, dropout=0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0. else nn.Identity(),
            nn.Linear(hidden_features, in_features)
        )

    def forward(self, x):
        return self.mlp(x)


class VisionMamba(nn.Module):
    def __init__(
            self,
            group_type=None,
            k_group=None,
            depth=None,
            embed_dim=None,
            dt_rank: int = None,
            d_inner: int = None,
            d_state: int = None,
            num_classes: int = None,
            drop_rate=0.,
            drop_path_rate=0.1,
            fused_add_norm=False,
            residual_in_fp32=True,
            bimamba=True,
            # video
            fc_drop_rate=0.,
            # checkpoint
            use_checkpoint=False,
            checkpoint_num=0,
            Pos_Cls=False,
            scan_type=None,
            pos: str = None,
            cls: str = None,
            conv3D_channel: int = None,
            conv3D_kernel: int = None,
            dim_patch: int = None,
            dim_linear: int = None,
            spa_downks=[2, 1],
            **kwargs,
    ):
        super().__init__()
        self.path_controller = nn.LSTM(input_size=embed_dim, hidden_size=64, num_layers=2)
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.use_checkpoint = use_checkpoint
        self.checkpoint_num = checkpoint_num
        self.Pos_Cls = Pos_Cls
        self.scan_type = scan_type
        self.num_classes = num_classes
        self.d_model = self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        self.k_group = k_group
        self.group_type = group_type
        self.depth = depth
        self.spa_downks = spa_downks

        self.conv3d_features = nn.Sequential(
            nn.Conv3d(1, out_channels=conv3D_channel, kernel_size=conv3D_kernel),
            nn.BatchNorm3d(conv3D_channel),
            nn.ReLU(),
        )

        self.embedding_spatial_spectral = nn.Sequential(nn.Linear(conv3D_channel, embed_dim))
        self.embedding_spatial = nn.Sequential(nn.Linear(conv3D_channel * dim_linear, embed_dim))
        self.embedding_spectral = nn.Sequential(nn.Linear(dim_patch * dim_patch, embed_dim))

        self.norm = nn.LayerNorm(embed_dim)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten(1)

        self.pos_drop = nn.Dropout(p=drop_rate)

        self.head_drop = nn.Dropout(fc_drop_rate) if fc_drop_rate > 0 else nn.Identity()
        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        inter_dpr = [0.0] + dpr
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()

        self.proj = nn.Linear(embed_dim, embed_dim, bias=False)

        # mamba blocks
        self.layers = nn.ModuleList(
            [
                Block(
                    scan_type=scan_type,
                    group_type=group_type,
                    k_group=k_group,
                    dim=embed_dim,
                    d_state=d_state,
                    d_inner=d_inner,
                    dt_rank=dt_rank,
                    bimamba=bimamba,
                    **kwargs,
                )
                for i in range(depth)
            ]
        )

        self.FFNs = nn.ModuleList([MLP_Block(
            in_features=embed_dim,
            hidden_features=embed_dim * 1, )
            for i in range(depth)])

        def get_num_layers(self):
            return len(self.layers)

    def Downsample(self, p):

        # ��ȡ������������״
        b, t, h, w, c = p.shape

        # ��p��[b, t, h, w, c]����Ϊ[b*t*c, 1, h, w]�Ա�ʹ��avg_pool2d
        p = rearrange(p, 'b t h w c -> (b t c) 1 h w')

        # ʹ��avg_pool2d�����²���
        p = F.avg_pool2d(p, kernel_size=self.spa_downks[0], stride=self.spa_downks[1])

        # ���ܻ�[b, t, new_h, new_w, c]
        new_h = ((h - self.spa_downks[0]) // self.spa_downks[1]) + 1
        new_w = ((w - self.spa_downks[0]) // self.spa_downks[1]) + 1
        p = rearrange(p, '(b t c) 1 h w -> b t h w c', b=b, t=t, c=c)

        return p

    def forward_features(self, x, inference_params=None):

        x = self.conv3d_features(x)  # [10, 1, 30, 15, 15]->[10, 32, 28, 8, 8]
        # scan
        x = rearrange(x, 'b c t h w -> b t h w c')  # [64, 28, 8, 8, 32]
        x = self.embedding_spatial_spectral(x)  # [10, 8, 8, 96]
        # cls_token = self.cls_token.expand(x.shape[0], -1, -1)  # [1, 1, 64]  stole cls_tokens impl from Phil Wang, thanks
        # x = torch.cat((cls_token, x), dim=1)  ##[10, 1793, 64]
        # x = x + self.pos_embed
        x = self.pos_drop(x)

        # mamba impl
        for i in range(self.depth):
            x = x + self.drop_path(self.layers[i](self.norm(x)))
            x = x + self.drop_path(self.FFNs[i](self.norm(x)))
            if i != self.depth - 1:
                x = self.Downsample(x)

        return self.flatten(
            self.avgpool(x.permute(0, 4, 1, 2, 3)).mean(dim=2))  # [64, 28, 8, 8, 32]->[64, 32, 28, 8, 8]->[10, 32]

    def forward(self, x, inference_params=None):
        feature = self.forward_features(x, inference_params)  ##[10, 192]
        x = self.head(self.head_drop(feature))  # [10, 9]
        return x, feature




