"""Pure-PyTorch MedViT V2 architecture (KAN-integrated hybrid LFP/GFP + Dilated Neighborhood Attention).

Works across CPU, Apple MPS, and CUDA without requiring external CUDA-only `natten` extensions.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

MEDVIT_V2_VARIANTS: dict[str, dict[str, Any]] = {
    "tiny": {
        "dims": (64, 128, 256, 512),
        "depths": (2, 2, 4, 2),
        "num_heads": (2, 4, 8, 16),
        "dilations": (1, 2, 2, 1),
    },
    "small": {
        "dims": (64, 128, 256, 512),
        "depths": (2, 2, 6, 2),
        "num_heads": (2, 4, 8, 16),
        "dilations": (1, 2, 2, 1),
    },
    "base": {
        "dims": (96, 192, 384, 768),
        "depths": (2, 2, 6, 2),
        "num_heads": (3, 6, 12, 24),
        "dilations": (1, 2, 2, 1),
    },
}


class DropPath(nn.Module):
    """Stochastic depth per sample."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * rand


class KANLinear(nn.Module):
    """Kolmogorov-Arnold Network linear layer with SiLU residual base + learnable B-spline basis."""

    grid: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        scale_noise: float = 0.1,
        scale_base: float = 1.0,
        scale_spline: float = 1.0,
        grid_range: tuple[float, float] = (-1.0, 1.0),
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.grid_size = int(grid_size)
        self.spline_order = int(spline_order)
        self.scale_noise = float(scale_noise)
        self.scale_base = float(scale_base)
        self.scale_spline = float(scale_spline)

        h = (grid_range[1] - grid_range[0]) / self.grid_size
        grid = (
            torch.arange(-self.spline_order, self.grid_size + self.spline_order + 1, dtype=torch.float32) * h
            + grid_range[0]
        )
        # Shape: (in_features, grid_size + 2 * spline_order + 1)
        self.register_buffer("grid", grid.unsqueeze(0).expand(self.in_features, -1).contiguous())

        self.base_weight = nn.Parameter(torch.empty(self.out_features, self.in_features))
        self.base_bias = nn.Parameter(torch.zeros(self.out_features))
        self.spline_weight = nn.Parameter(
            torch.empty(self.out_features, self.in_features, self.grid_size + self.spline_order)
        )
        self.spline_scaler = nn.Parameter(torch.ones(self.out_features, self.in_features))
        self.base_act = nn.SiLU()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        nn.init.zeros_(self.base_bias)
        with torch.no_grad():
            noise = (
                (torch.rand(self.grid_size + 1, self.in_features, self.out_features) - 0.5)
                * (self.scale_noise / self.grid_size)
            )
            # Initialize small spline weights cleanly around zero
            nn.init.normal_(self.spline_weight, mean=0.0, std=self.scale_noise / math.sqrt(self.in_features))
            nn.init.constant_(self.spline_scaler, self.scale_spline)
            _ = noise  # keep deterministic generator advance consistent

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate B-spline bases via Cox-de Boor recursion for input `(N, in_features)`."""
        grid = self.grid  # (in_features, G)
        x_exp = x.unsqueeze(-1)  # (N, in_features, 1)
        bases = ((x_exp >= grid[:, :-1]) & (x_exp < grid[:, 1:])).to(x.dtype)

        for k in range(1, self.spline_order + 1):
            left_num = x_exp - grid[:, : -(k + 1)]
            left_den = (grid[:, k:-1] - grid[:, : -(k + 1)]).clamp(min=1e-6)
            right_num = grid[:, k + 1 :] - x_exp
            right_den = (grid[:, k + 1 :] - grid[:, 1:-k]).clamp(min=1e-6)
            bases = (left_num / left_den) * bases[:, :, :-1] + (right_num / right_den) * bases[:, :, 1:]

        return bases.contiguous()  # (N, in_features, grid_size + spline_order)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.in_features)
        base_out = F.linear(self.base_act(x_flat), self.base_weight, self.base_bias)

        # Bound inputs into grid range smoothly via tanh for stable spline evaluation
        x_bounded = torch.tanh(x_flat)
        bases = self.b_splines(x_bounded)  # (N, in_features, coef)
        scaled_weight = self.spline_weight * self.spline_scaler.unsqueeze(-1)
        spline_out = torch.einsum("nic,oic->no", bases, scaled_weight)
        out = base_out + spline_out
        return out.reshape(*orig_shape[:-1], self.out_features)


class KANFFN(nn.Module):
    """2D spatial KAN Feed-Forward block with depthwise conv mixing on `(B, C, H, W)`."""

    def __init__(self, dim: int, mlp_ratio: float = 2.0, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = max(dim, int(dim * mlp_ratio))
        self.norm = nn.GroupNorm(1, dim)
        self.kan1 = KANLinear(dim, hidden)
        self.dwconv = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=True)
        self.act = nn.GELU()
        self.kan2 = KANLinear(hidden, dim)
        self.drop = nn.Dropout(p=float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(x)
        y = y.permute(0, 2, 3, 1)  # (B, H, W, C)
        y = self.kan1(y)
        y = y.permute(0, 3, 1, 2).contiguous()  # (B, hidden, H, W)
        y = self.act(self.dwconv(y))
        y = y.permute(0, 2, 3, 1)  # (B, H, W, hidden)
        y = self.drop(self.kan2(y))
        return y.permute(0, 3, 1, 2).contiguous()


class MHCA(nn.Module):
    """Multi-Head Convolutional Attention for Local Feature Perception (LFP)."""

    def __init__(self, dim: int, groups: int | None = None) -> None:
        super().__init__()
        g = groups if groups is not None else max(1, dim // 16)
        while dim % g != 0 and g > 1:
            g -= 1
        self.group_conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=g, bias=False)
        self.norm = nn.BatchNorm2d(dim)
        self.act = nn.ReLU(inplace=True)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.act(self.norm(self.group_conv(x))))


class DilatedNeighborhoodAttention2d(nn.Module):
    """Pure-PyTorch 2D Dilated Neighborhood Multi-Head Self-Attention (DiNA)."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        kernel_size: int = 3,
        dilation: int = 1,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        self.scale = self.head_dim**-0.5

        self.norm = nn.GroupNorm(1, dim)
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=True)
        self.rpb = nn.Parameter(torch.zeros(self.num_heads, self.kernel_size * self.kernel_size))
        self.attn_drop = nn.Dropout(p=float(attn_drop))
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.proj_drop = nn.Dropout(p=float(proj_drop))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, ch, height, width = x.shape
        x_norm = self.norm(x)
        qkv = self.qkv(x_norm)
        q, k, v = torch.chunk(qkv, 3, dim=1)

        pad = (self.dilation * (self.kernel_size - 1)) // 2
        kk = self.kernel_size * self.kernel_size
        n_tokens = height * width

        # Unfold K and V neighborhoods: (B, C * K*K, H*W)
        k_unf = F.unfold(k, kernel_size=self.kernel_size, dilation=self.dilation, padding=pad, stride=1)
        v_unf = F.unfold(v, kernel_size=self.kernel_size, dilation=self.dilation, padding=pad, stride=1)

        q_heads = q.reshape(bsz, self.num_heads, self.head_dim, n_tokens).permute(0, 1, 3, 2)  # (B, nh, N, hd)
        k_heads = (
            k_unf.reshape(bsz, self.num_heads, self.head_dim, kk, n_tokens)
            .permute(0, 1, 4, 3, 2)
        )  # (B, nh, N, KK, hd)
        v_heads = (
            v_unf.reshape(bsz, self.num_heads, self.head_dim, kk, n_tokens)
            .permute(0, 1, 4, 3, 2)
        )  # (B, nh, N, KK, hd)

        attn = torch.einsum("bhnd,bhnkd->bhnk", q_heads, k_heads) * self.scale
        attn = attn + self.rpb.view(1, self.num_heads, 1, kk)
        attn = self.attn_drop(F.softmax(attn, dim=-1))

        out = torch.einsum("bhnk,bhnkd->bhnd", attn, v_heads)  # (B, nh, N, hd)
        out = out.permute(0, 1, 3, 2).reshape(bsz, ch, height, width)
        return self.proj_drop(self.proj(out))


class LFPBlock(nn.Module):
    """Local Feature Perception (LFP) block combining MHCA + KAN-FFN."""

    def __init__(self, dim: int, mlp_ratio: float = 2.0, drop_path: float = 0.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.mhca = MHCA(dim)
        self.drop_path1 = DropPath(drop_path)
        self.kan_ffn = KANFFN(dim, mlp_ratio=mlp_ratio, dropout=dropout)
        self.drop_path2 = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path1(self.mhca(x))
        x = x + self.drop_path2(self.kan_ffn(x))
        return x


class GFPBlock(nn.Module):
    """Global Feature Perception (GFP) hybrid block combining MHCA, DiNA, and KAN-FFN."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        dilation: int = 1,
        mlp_ratio: float = 2.0,
        drop_path: float = 0.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.local_branch = MHCA(dim)
        self.global_branch = DilatedNeighborhoodAttention2d(
            dim=dim,
            num_heads=num_heads,
            kernel_size=3,
            dilation=dilation,
            attn_drop=dropout,
            proj_drop=dropout,
        )
        self.fusion = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False)
        self.norm = nn.BatchNorm2d(dim)
        self.drop_path1 = DropPath(drop_path)
        self.kan_ffn = KANFFN(dim, mlp_ratio=mlp_ratio, dropout=dropout)
        self.drop_path2 = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local_feat = self.local_branch(x)
        global_feat = self.global_branch(x)
        fused = self.norm(self.fusion(torch.cat([local_feat, global_feat], dim=1)))
        x = x + self.drop_path1(fused)
        x = x + self.drop_path2(self.kan_ffn(x))
        return x


class PatchDownsample(nn.Module):
    """Spatial downsampling stage transition."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class MedViTV2(nn.Module):
    """MedViT V2 hierarchical hybrid architecture with KAN blocks and Dilated Neighborhood Attention."""

    def __init__(
        self,
        num_classes: int = 4,
        in_channels: int = 3,
        dims: tuple[int, ...] = (64, 128, 256, 512),
        depths: tuple[int, ...] = (2, 2, 4, 2),
        num_heads: tuple[int, ...] = (2, 4, 8, 16),
        dilations: tuple[int, ...] = (1, 2, 2, 1),
        mlp_ratio: float = 2.0,
        dropout: float = 0.2,
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, dims[0] // 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(dims[0] // 2),
            nn.GELU(),
            nn.Conv2d(dims[0] // 2, dims[0], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(dims[0]),
            nn.GELU(),
        )

        total_blocks = sum(depths)
        dpr = torch.linspace(0.0, drop_path_rate, total_blocks).tolist() if total_blocks > 1 else [0.0]

        stages: list[nn.Module] = []
        downsamples: list[nn.Module] = []
        block_idx = 0
        for stage_i, (dim, depth, heads, dil) in enumerate(zip(dims, depths, num_heads, dilations)):
            if stage_i > 0:
                downsamples.append(PatchDownsample(dims[stage_i - 1], dim))
            blocks: list[nn.Module] = []
            for j in range(depth):
                dp = float(dpr[block_idx])
                block_idx += 1
                # Alternate Local Feature Perception (LFP) and Global Feature Perception (GFP + DiNA)
                if j % 2 == 0:
                    blocks.append(LFPBlock(dim, mlp_ratio=mlp_ratio, drop_path=dp, dropout=dropout))
                else:
                    blocks.append(
                        GFPBlock(
                            dim,
                            num_heads=heads,
                            dilation=dil,
                            mlp_ratio=mlp_ratio,
                            drop_path=dp,
                            dropout=dropout,
                        )
                    )
            stages.append(nn.Sequential(*blocks))

        self.downsamples = nn.ModuleList(downsamples)
        self.stages = nn.ModuleList(stages)

        # Exposed 4D spatial feature layer for MedCAM gradient/activation hooking
        self.last_feature_layer = nn.Sequential(
            nn.Conv2d(dims[-1], dims[-1], kernel_size=1, bias=False),
            nn.BatchNorm2d(dims[-1]),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(dims[-1], self.num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for i, stage in enumerate(self.stages):
            if i > 0:
                x = self.downsamples[i - 1](x)
            x = stage(x)
        return self.last_feature_layer(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.forward_features(x)
        pooled = self.pool(feat)
        return self.head(pooled)


def build_medvit_v2(
    variant: str = "tiny",
    num_classes: int = 4,
    in_channels: int = 3,
    dropout: float = 0.2,
    checkpoint_path: str | Path | None = None,
) -> MedViTV2:
    """Construct a MedViT V2 model and optionally load pretrained checkpoint weights."""
    key = variant.lower().strip()
    if key not in MEDVIT_V2_VARIANTS:
        raise ValueError(f"Unknown MedViT V2 variant '{variant}'. Expected one of {sorted(MEDVIT_V2_VARIANTS)}")
    spec = MEDVIT_V2_VARIANTS[key]
    model = MedViTV2(
        num_classes=num_classes,
        in_channels=in_channels,
        dims=spec["dims"],
        depths=spec["depths"],
        num_heads=spec["num_heads"],
        dilations=spec["dilations"],
        dropout=dropout,
    )
    if checkpoint_path is not None:
        ckpt_file = Path(checkpoint_path)
        state = torch.load(ckpt_file, map_location="cpu")
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        elif isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if not isinstance(state, dict):
            raise ValueError(f"Unsupported checkpoint format at {ckpt_file}")
        # Drop classifier head weights if shape differs from num_classes
        filtered = {
            k: v
            for k, v in state.items()
            if not (k.startswith("head.") and k in model.state_dict() and model.state_dict()[k].shape != v.shape)
        }
        model.load_state_dict(filtered, strict=False)
    return model
