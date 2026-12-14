"""Conformer-энкодер для компактной фонемной модели.

Реализация намеренно без внешних слоёв: только операции, которые переносятся в
ONNX/LiteRT (Conv1d/Conv2d, MatMul, LayerNorm, GroupNorm, Softmax, SiLU, Add).
Относительной позиции нет: синусоидальная таблица не добавляет параметров и
фиксируется на ``max_frames``, что упрощает экспорт и мобильный бюджет.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from stress_audio_qa.mobile.config import EncoderConfig


class AudioTooLongError(ValueError):
    """Запись длиннее таблицы позиций: целиком кодировщик её не примет."""


def sinusoidal_positions(max_frames: int, d_model: int) -> torch.Tensor:
    """Таблица ``[max_frames, d_model]``; чётные каналы — sin, нечётные — cos."""
    if max_frames <= 0 or d_model <= 0:
        raise ValueError("max_frames и d_model должны быть положительными")
    position = torch.arange(max_frames, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10_000.0) / d_model))
    table = torch.zeros(max_frames, d_model, dtype=torch.float32)
    table[:, 0::2] = torch.sin(position * div_term)
    if d_model > 1:
        table[:, 1::2] = torch.cos(position * div_term[: table[:, 1::2].shape[1]])
    return table


class Conv2dSubsampling(nn.Module):
    """Свёрточный фронтенд: ``subsampling`` × по времени, частота сжимается вдвое за шаг.

    После свёрток частота не разворачивается в большой Linear: каждая размерность
    канала получает обучаемый вес по частоте, затем частота суммируется. Это
    ~20k параметров вместо ~1,3M и те же формы для экспорта.
    """

    def __init__(self, n_mels: int, d_model: int, subsampling: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        if subsampling not in (2, 4):
            raise ValueError("subsampling: 2 | 4")
        self.subsampling = subsampling
        self.conv1 = nn.Conv2d(1, d_model, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(d_model, d_model, kernel_size=3, stride=2, padding=1) if subsampling == 4 else None
        self.dropout = nn.Dropout(dropout)
        # После одной/двух свёрток частота: ceil(n_mels/2) или ceil(n_mels/4).
        frequency = (n_mels + (1 if subsampling == 2 else 3)) // (2 if subsampling == 2 else 4)
        self.frequency = frequency
        self.freq_weight = nn.Parameter(torch.randn(d_model, frequency) / math.sqrt(frequency))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, mel: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``mel`` [B,T,F] → hidden [B,T/sub, d], длины кадров."""
        if mel.ndim != 3:
            raise ValueError("Ожидается mel [B, T, F]")
        x = mel.unsqueeze(1)  # [B,1,T,F]
        x = F.gelu(self.conv1(x))
        if self.conv2 is not None:
            x = F.gelu(self.conv2(x))
        # [B,d,T',F']; взвешенная сумма по частоте.
        if x.shape[-1] != self.frequency:
            raise ValueError(f"Частота после свёрток {x.shape[-1]} != ожидаемой {self.frequency}")
        x = (x * self.freq_weight[None, :, None, :]).sum(dim=-1)  # [B,d,T']
        x = x.transpose(1, 2)  # [B,T',d]
        x = self.norm(x)
        x = self.dropout(x)
        frames = (lengths + self.subsampling - 1) // self.subsampling
        return x, frames


class FeedForward(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiHeadSelfAttention(nn.Module):
    """Обычное внимание; для обучения используется fused SDPA, для экспорта — MatMul+Softmax."""

    def __init__(self, d_model: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        if d_model % num_heads:
            raise ValueError("d_model должен делиться на num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, frames, _ = x.shape
        qkv = self.qkv(x).reshape(batch, frames, 3, self.num_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B,H,T,D]
        attention_mask = None
        if mask is not None:
            # mask [B,T] bool: True — валидный кадр. SDPA принимает [B,1,1,T].
            attention_mask = mask[:, None, None, :]
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attention_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attended = attended.transpose(1, 2).reshape(batch, frames, self.d_model)
        return self.out(attended)


class ConvolutionModule(nn.Module):
    def __init__(self, d_model: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("Ядро свёртки должно быть нечётным")
        self.norm = nn.LayerNorm(d_model)
        self.pointwise1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.depthwise = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2, groups=d_model)
        # GroupNorm вместо BatchNorm: не зависит от паддинга и одинаково работает в батче из одной реплики.
        self.norm_conv = nn.GroupNorm(4, d_model)
        self.pointwise2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(x).transpose(1, 2)  # [B,d,T]
        y = self.pointwise1(y)
        y = F.glu(y, dim=1)
        y = self.depthwise(y)
        y = self.norm_conv(y)
        y = F.silu(y)
        y = self.pointwise2(y)
        return self.dropout(y.transpose(1, 2))


class ConformerBlock(nn.Module):
    def __init__(self, config: EncoderConfig) -> None:
        super().__init__()
        d = config.d_model
        self.ffn1 = FeedForward(d, config.ffn_dim, config.dropout)
        self.attention = MultiHeadSelfAttention(d, config.num_heads, config.dropout)
        self.conv = ConvolutionModule(d, config.conv_kernel, config.dropout)
        self.ffn2 = FeedForward(d, config.ffn_dim, config.dropout)
        self.norm_ffn1 = nn.LayerNorm(d)
        self.norm_attn = nn.LayerNorm(d)
        self.norm_conv = nn.LayerNorm(d)
        self.norm_ffn2 = nn.LayerNorm(d)
        self.norm_out = nn.LayerNorm(d)
        self.stochastic_depth = config.stochastic_depth

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.training and self.stochastic_depth > 0:
            keep = torch.rand((), device=x.device) >= self.stochastic_depth
            if not bool(keep):
                return x
        x = x + 0.5 * self.ffn1(self.norm_ffn1(x))
        x = x + self.attention(self.norm_attn(x), mask)
        x = x + self.conv(self.norm_conv(x))
        x = x + 0.5 * self.ffn2(self.norm_ffn2(x))
        return self.norm_out(x)


class ConformerEncoder(nn.Module):
    def __init__(self, config: EncoderConfig, n_mels: int, max_frames: int = 4_000) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.subsampling = Conv2dSubsampling(n_mels, config.d_model, config.subsampling, config.dropout)
        self.blocks = nn.ModuleList(ConformerBlock(config) for _ in range(config.num_layers))
        if config.pos_encoding == "sinusoidal":
            self.register_buffer("positions", sinusoidal_positions(max_frames, config.d_model), persistent=False)
        else:
            self.positions = None
        self.max_frames = max_frames

    def frame_lengths(self, mel_lengths: torch.Tensor) -> torch.Tensor:
        return (mel_lengths + self.config.subsampling - 1) // self.config.subsampling

    def forward(self, mel: torch.Tensor, mel_lengths: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        x, frames = self.subsampling(mel, mel_lengths)
        if self.positions is not None:
            if x.shape[1] > self.positions.shape[0]:
                raise AudioTooLongError(f"Реплика длиннее таблицы позиций: {x.shape[1]} > {self.positions.shape[0]}")
            x = x + self.positions[: x.shape[1]].to(dtype=x.dtype, device=x.device)[None]
        if mask is not None:
            # Маска для внимания: [B, T] bool, True — валидный кадр.
            mask = mask[:, : x.shape[1]]
        for block in self.blocks:
            x = block(x, mask)
        return x, frames
