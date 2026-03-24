"""UNETR++ v2 Transformer Block with Depthwise Separable FFN and Gated EPA Fusion.

Modified from the original UNETR++ architecture:
  - TransformerBlock: Replaced dual UnetResBlock FFN with lightweight
    Depthwise Separable Convolution to reduce FLOPs.
  - EPA: Replaced naive concatenation fusion with a learned gating
    mechanism for adaptive Spatial/Channel attention weighting.
"""

import torch
import torch.nn as nn


class DepthwiseSeparableFFN(nn.Module):
    """Lightweight Feed-Forward Network using Depthwise Separable Conv3D.

    Replaces the heavy dual-UnetResBlock (conv51 + conv52) with:
      1. Depthwise Conv3d (spatial mixing, groups=channels)
      2. Pointwise Conv3d (channel mixing, kernel=1)
    Reduces FFN FLOPs by ~98% while retaining local inductive bias.
    """

    def __init__(self, channels: int, dropout_rate: float = 0.1) -> None:
        """Initialize DepthwiseSeparableFFN.

        Args:
            channels: Number of input/output channels.
            dropout_rate: Dropout probability for regularization.
        """
        super().__init__()
        self.depthwise_conv = nn.Conv3d(
            channels, channels, kernel_size=3, padding=1, groups=channels
        )
        self.norm1 = nn.BatchNorm3d(channels)
        self.activation = nn.GELU()
        self.pointwise_conv = nn.Conv3d(channels, channels, kernel_size=1)
        self.norm2 = nn.BatchNorm3d(channels)
        self.dropout = nn.Dropout3d(dropout_rate, inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through depthwise separable FFN.

        Args:
            x: Input tensor of shape (B, C, H, W, D).

        Returns:
            Output tensor of shape (B, C, H, W, D).
        """
        out = self.depthwise_conv(x)
        out = self.norm1(out)
        out = self.activation(out)
        out = self.pointwise_conv(out)
        out = self.norm2(out)
        out = self.dropout(out)
        return out


class TransformerBlock(nn.Module):
    """UNETR++ v2 Transformer block with Depthwise Separable FFN.

    Architecture: LayerNorm -> EPA (Gated) -> Depthwise Separable FFN
    with residual connections at both the attention and FFN stages.
    """

    def __init__(
            self,
            input_size: int,
            hidden_size: int,
            proj_size: int,
            num_heads: int,
            dropout_rate: float = 0.0,
            pos_embed: bool = False,
    ) -> None:
        """Initialize TransformerBlock.

        Args:
            input_size: Spatial sequence length (H*W*D) for this stage.
            hidden_size: Channel dimension of hidden layer.
            proj_size: Projection size for spatial attention (P).
            num_heads: Number of attention heads.
            dropout_rate: Dropout probability.
            pos_embed: Whether to use positional embedding.
        """
        super().__init__()

        if not (0 <= dropout_rate <= 1):
            raise ValueError("dropout_rate should be between 0 and 1.")
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size should be divisible by num_heads.")

        self.norm = nn.LayerNorm(hidden_size)
        self.gamma = nn.Parameter(
            1e-6 * torch.ones(hidden_size), requires_grad=True
        )
        self.epa_block = EPA(
            input_size=input_size,
            hidden_size=hidden_size,
            proj_size=proj_size,
            num_heads=num_heads,
            channel_attn_drop=dropout_rate,
            spatial_attn_drop=dropout_rate,
        )
        self.ffn = DepthwiseSeparableFFN(hidden_size, dropout_rate=0.1)

        self.pos_embed = None
        if pos_embed:
            self.pos_embed = nn.Parameter(
                torch.zeros(1, input_size, hidden_size)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through transformer block.

        Args:
            x: Input tensor of shape (B, C, H, W, D).

        Returns:
            Output tensor of shape (B, C, H, W, D).
        """
        B, C, H, W, D = x.shape

        x = x.reshape(B, C, H * W * D).permute(0, 2, 1)

        if self.pos_embed is not None:
            x = x + self.pos_embed
        attn = x + self.gamma * self.epa_block(self.norm(x))

        attn_skip = attn.reshape(B, H, W, D, C).permute(0, 4, 1, 2, 3)
        x = attn_skip + self.ffn(attn_skip)
        return x


class EPA(nn.Module):
    """Efficient Paired Attention with Gated Fusion.

    Modification from original: replaces naive concat fusion of Spatial
    and Channel attention outputs with a learned sigmoid gating mechanism,
    allowing the model to dynamically weight which branch is more
    informative for each spatial location and channel.
    """

    def __init__(
            self,
            input_size: int,
            hidden_size: int,
            proj_size: int,
            num_heads: int = 4,
            qkv_bias: bool = False,
            channel_attn_drop: float = 0.1,
            spatial_attn_drop: float = 0.1,
    ) -> None:
        """Initialize EPA block with Gated Fusion.

        Args:
            input_size: Spatial sequence length (H*W*D).
            hidden_size: Channel dimension.
            proj_size: Projection dimension P for spatial attention.
            num_heads: Number of attention heads.
            qkv_bias: Whether to use bias in QKV projection.
            channel_attn_drop: Dropout rate for channel attention.
            spatial_attn_drop: Dropout rate for spatial attention.
        """
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.temperature2 = nn.Parameter(torch.ones(num_heads, 1, 1))

        # Shared Q/K + separate V_spatial and V_channel
        self.qkvv = nn.Linear(hidden_size, hidden_size * 4, bias=qkv_bias)

        # Spatial projection matrices (E, F project from N to P)
        self.E = nn.Linear(input_size, proj_size)
        self.F = nn.Linear(input_size, proj_size)

        self.attn_drop = nn.Dropout(channel_attn_drop)
        self.attn_drop_2 = nn.Dropout(spatial_attn_drop)

        # Gated Fusion: each branch projects to full C, then gate merges
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj2 = nn.Linear(hidden_size, hidden_size)
        self.gate = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with gated spatial-channel fusion.

        Args:
            x: Input tensor of shape (B, N, C).

        Returns:
            Fused output tensor of shape (B, N, C).
        """
        B, N, C = x.shape

        qkvv = self.qkvv(x).reshape(
            B, N, 4, self.num_heads, C // self.num_heads
        )
        qkvv = qkvv.permute(2, 0, 3, 1, 4)

        q_shared, k_shared, v_CA, v_SA = (
            qkvv[0], qkvv[1], qkvv[2], qkvv[3]
        )

        q_shared = q_shared.transpose(-2, -1)
        k_shared = k_shared.transpose(-2, -1)
        v_CA = v_CA.transpose(-2, -1)
        v_SA = v_SA.transpose(-2, -1)

        # Spatial attention projections (N -> P)
        k_shared_projected = self.E(k_shared)
        v_SA_projected = self.F(v_SA)

        q_shared = torch.nn.functional.normalize(q_shared, dim=-1)
        k_shared = torch.nn.functional.normalize(k_shared, dim=-1)

        # Channel Attention: (d, d) @ (d, N) = (d, N)
        attn_CA = (q_shared @ k_shared.transpose(-2, -1)) * self.temperature
        attn_CA = attn_CA.softmax(dim=-1)
        attn_CA = self.attn_drop(attn_CA)
        x_CA = (attn_CA @ v_CA).permute(0, 3, 1, 2).reshape(B, N, C)

        # Spatial Attention: (N, d) @ (d, P) = (N, P)
        attn_SA = (
            q_shared.permute(0, 1, 3, 2) @ k_shared_projected
        ) * self.temperature2
        attn_SA = attn_SA.softmax(dim=-1)
        attn_SA = self.attn_drop_2(attn_SA)
        x_SA = (
            attn_SA @ v_SA_projected.transpose(-2, -1)
        ).permute(0, 3, 1, 2).reshape(B, N, C)

        # Gated Fusion (replaces naive concat)
        x_SA = self.out_proj(x_SA)
        x_CA = self.out_proj2(x_CA)
        gate_weight = self.gate(torch.cat((x_SA, x_CA), dim=-1))
        x = gate_weight * x_SA + (1 - gate_weight) * x_CA
        return x

    @torch.jit.ignore
    def no_weight_decay(self):
        """Exclude temperature parameters from weight decay."""
        return {'temperature', 'temperature2'}
