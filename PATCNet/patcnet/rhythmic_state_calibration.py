import torch
import torch.nn.functional as F
from torch import nn


def _init_avg_lowpass(conv: nn.Conv1d):
    kernel_size = conv.kernel_size[0]
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[:, :, :] = 1.0 / kernel_size


class RhythmicBandDecomposition(nn.Module):
    """Paper module: rhythmic state decomposition into low/high components."""

    def __init__(self, emb_size, low_kernel=9):
        super().__init__()
        self.low_pass = nn.Conv1d(
            emb_size,
            emb_size,
            kernel_size=low_kernel,
            padding=low_kernel // 2,
            groups=emb_size,
            bias=False,
        )
        _init_avg_lowpass(self.low_pass)

    def forward(self, x):
        x_seq = x.transpose(1, 2)
        low = self.low_pass(x_seq)
        high = x_seq - low
        return low, high


class TimeDomainRhythmicCalibration(nn.Module):
    """Legacy time-domain rhythmic calibration kept for controlled ablation."""

    def __init__(self, emb_size, low_kernels=(5, 9, 13), high_kernels=(3, 5, 7), freq_branch_mode="full"):
        super().__init__()
        self.freq_branch_mode = freq_branch_mode
        self.decompose = RhythmicBandDecomposition(emb_size, low_kernel=9)
        self.low_convs = nn.ModuleList(
            [
                nn.Conv1d(emb_size, emb_size, kernel_size=k, padding=k // 2, groups=emb_size, bias=False)
                for k in low_kernels
            ]
        )
        self.high_convs = nn.ModuleList(
            [
                nn.Conv1d(emb_size, emb_size, kernel_size=k, padding=k // 2, groups=emb_size, bias=False)
                for k in high_kernels
            ]
        )
        self.low_fuse = nn.Sequential(
            nn.Conv1d(emb_size * len(low_kernels), emb_size, kernel_size=1, bias=False),
            nn.BatchNorm1d(emb_size),
            nn.SiLU(),
        )
        self.high_fuse = nn.Sequential(
            nn.Conv1d(emb_size * len(high_kernels), emb_size, kernel_size=1, bias=False),
            nn.BatchNorm1d(emb_size),
            nn.SiLU(),
        )
        self.context_proj = nn.Sequential(
            nn.Conv1d(emb_size * 2, emb_size * 2, kernel_size=1, bias=False),
            nn.BatchNorm1d(emb_size * 2),
            nn.SiLU(),
            nn.Conv1d(emb_size * 2, emb_size, kernel_size=1, bias=False),
        )
        self.context_norm = nn.LayerNorm(emb_size)

    def forward(self, x):
        low, high = self.decompose(x)
        low_ms = torch.cat([conv(low) for conv in self.low_convs], dim=1)
        high_ms = torch.cat([conv(high) for conv in self.high_convs], dim=1)
        low_fused = self.low_fuse(low_ms) + low
        high_fused = self.high_fuse(high_ms) + high

        if self.freq_branch_mode == "low_only":
            low_used = low_fused
            high_used = torch.zeros_like(high_fused)
            residual = low_fused
        elif self.freq_branch_mode == "high_only":
            low_used = torch.zeros_like(low_fused)
            high_used = high_fused
            residual = high_fused
        else:
            low_used = low_fused
            high_used = high_fused
            residual = 0.5 * (low_fused + high_fused)

        context = self.context_proj(torch.cat([low_used, high_used], dim=1))
        context = context + residual
        context = self.context_norm(context.transpose(1, 2))
        return low_fused.transpose(1, 2), high_fused.transpose(1, 2), context


class FourierRhythmicCalibration(nn.Module):
    """FourierSR-inspired 1D rhythmic calibration for Mamba token streams."""

    def __init__(
        self,
        emb_size,
        low_kernels=(5, 9, 13),
        high_kernels=(3, 5, 7),
        freq_branch_mode="full",
        num_blocks=None,
        sparsity_threshold=0.01,
        low_freq_ratio=0.5,
    ):
        super().__init__()
        del low_kernels, high_kernels
        self.freq_branch_mode = freq_branch_mode
        self.emb_size = emb_size
        self.sparsity_threshold = sparsity_threshold
        self.low_freq_ratio = low_freq_ratio
        self.num_blocks = self._resolve_num_blocks(emb_size, preferred=num_blocks)
        self.block_size = emb_size // self.num_blocks
        self.scale = 0.02

        self.w = nn.Parameter(self.scale * torch.randn(self.num_blocks, self.block_size, self.block_size, 2))
        self.w1 = nn.Parameter(self.scale * torch.randn(2, self.num_blocks, self.block_size, 1))
        self.w2 = nn.Parameter(self.scale * torch.randn(2, self.num_blocks, self.block_size, 1))
        self.b = nn.Parameter(self.scale * torch.randn(2, self.num_blocks, self.block_size))
        self.freq_filter = nn.Parameter(torch.ones(1, emb_size, 1))
        self.context_proj = nn.Sequential(
            nn.Conv1d(emb_size * 2, emb_size * 2, kernel_size=1, bias=False),
            nn.BatchNorm1d(emb_size * 2),
            nn.SiLU(),
            nn.Conv1d(emb_size * 2, emb_size, kernel_size=1, bias=False),
        )
        self.context_norm = nn.LayerNorm(emb_size)

    @staticmethod
    def _resolve_num_blocks(channels: int, preferred=None) -> int:
        if preferred is not None:
            candidates = [preferred]
        else:
            candidates = [8, 6, 5, 4, 3, 2, 1]
        for candidate in candidates:
            if channels % candidate == 0:
                return candidate
        return 1

    def _fourier_mix(self, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dtype = x_seq.dtype
        x_freq = torch.fft.rfft(x_seq.float(), dim=-1, norm="ortho")
        origin_freq = x_freq
        batch_size, channels, freq_bins = x_freq.shape
        x_freq = x_freq.reshape(batch_size, self.num_blocks, self.block_size, freq_bins)

        weight = torch.view_as_complex(self.w.contiguous())
        mixed = torch.einsum("bkif,kio->bkof", x_freq, weight)
        o_real = F.silu(
            mixed.real * self.w1[0].unsqueeze(0)
            - mixed.imag * self.w1[1].unsqueeze(0)
            + self.b[0, :, :, None]
        )
        o_imag = F.silu(
            mixed.imag * self.w2[0].unsqueeze(0)
            + mixed.real * self.w2[1].unsqueeze(0)
            + self.b[1, :, :, None]
        )
        mixed = torch.stack([o_real, o_imag], dim=-1)
        mixed = F.softshrink(mixed, lambd=self.sparsity_threshold)
        mixed = torch.view_as_complex(mixed).reshape(batch_size, channels, freq_bins)
        mixed = mixed * self.freq_filter + origin_freq
        enhanced = torch.fft.irfft(mixed, n=x_seq.shape[-1], dim=-1, norm="ortho").type(dtype)
        return enhanced + x_seq, mixed

    def _split_low_high(self, mixed_freq: torch.Tensor, sequence_length: int) -> tuple[torch.Tensor, torch.Tensor]:
        freq_bins = mixed_freq.shape[-1]
        low_bins = max(1, min(freq_bins - 1, int(round(freq_bins * self.low_freq_ratio))))
        low_mask = torch.zeros_like(mixed_freq)
        low_mask[..., :low_bins] = 1.0
        high_mask = 1.0 - low_mask
        low = torch.fft.irfft(mixed_freq * low_mask, n=sequence_length, dim=-1, norm="ortho")
        high = torch.fft.irfft(mixed_freq * high_mask, n=sequence_length, dim=-1, norm="ortho")
        return low, high

    def forward(self, x):
        x_seq = x.transpose(1, 2)
        enhanced, mixed_freq = self._fourier_mix(x_seq)
        low_fused, high_fused = self._split_low_high(mixed_freq, x_seq.shape[-1])
        low_fused = low_fused + x_seq
        high_fused = high_fused + x_seq

        if self.freq_branch_mode == "low_only":
            low_used = low_fused
            high_used = torch.zeros_like(high_fused)
            residual = low_fused
        elif self.freq_branch_mode == "high_only":
            low_used = torch.zeros_like(low_fused)
            high_used = high_fused
            residual = high_fused
        else:
            low_used = low_fused
            high_used = high_fused
            residual = enhanced

        context = self.context_proj(torch.cat([low_used, high_used], dim=1))
        context = context + residual
        context = self.context_norm(context.transpose(1, 2))
        return low_fused.transpose(1, 2), high_fused.transpose(1, 2), context


class RhythmicCalibrationSwitch(nn.Module):
    """Switchable rhythmic calibration block for controlled tuning and ablation."""

    def __init__(
        self,
        emb_size,
        low_kernels=(5, 9, 13),
        high_kernels=(3, 5, 7),
        freq_branch_mode="full",
        freq_impl="fourier",
        num_blocks=None,
        sparsity_threshold=0.01,
        low_freq_ratio=0.5,
    ):
        super().__init__()
        self.freq_impl = freq_impl
        if freq_impl == "fourier":
            self.impl = FourierRhythmicCalibration(
                emb_size=emb_size,
                low_kernels=low_kernels,
                high_kernels=high_kernels,
                freq_branch_mode=freq_branch_mode,
                num_blocks=num_blocks,
                sparsity_threshold=sparsity_threshold,
                low_freq_ratio=low_freq_ratio,
            )
        elif freq_impl == "conv":
            self.impl = TimeDomainRhythmicCalibration(
                emb_size=emb_size,
                low_kernels=low_kernels,
                high_kernels=high_kernels,
                freq_branch_mode=freq_branch_mode,
            )
        else:
            raise ValueError(f"Unsupported freq_impl: {freq_impl}")

    def forward(self, x):
        return self.impl(x)


class RhythmicGuidanceGate(nn.Module):
    """Paper module: frequency-guided token modulation."""

    def __init__(self, d_model, d_inner):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.token_gate = nn.Linear(d_model, d_inner)
        self.residual_gate = nn.Linear(d_model, d_inner)

    def forward(self, freq_context):
        context = self.norm(freq_context)
        token_scale = torch.sigmoid(self.token_gate(context))
        residual_bias = self.residual_gate(context)
        return token_scale, residual_bias
