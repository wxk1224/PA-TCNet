import math

import torch
import torch.nn.functional as F
from einops import einsum, rearrange, repeat
from torch import nn

from .rhythmic_state_calibration import RhythmicGuidanceGate, RhythmicCalibrationSwitch


class StateSpaceTemporalMixer(nn.Module):
    """Paper module: temporal state-space mixer."""

    def __init__(self, input_channels, use_freq_guide=True, freq_branch_mode="full"):
        super().__init__()
        self.d_model = input_channels
        self.d_inner = self.d_model * 2
        self.dt_rank = math.ceil(self.d_model / 16)
        self.d_state = 16
        self.use_freq_guide = use_freq_guide
        self.freq_branch_mode = freq_branch_mode

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=3,
            groups=self.d_inner,
            padding=2,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        a = repeat(torch.arange(1, self.d_state + 1), "n -> d n", d=self.d_inner)
        self.A_log = nn.Parameter(torch.log(a))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, self.d_model)
        self.freq_gate = RhythmicGuidanceGate(self.d_model, self.d_inner) if use_freq_guide else None

    

    def ssm(self, x):
        _, n = self.A_log.shape
        a = -torch.exp(self.A_log.float())
        d = self.D.float()
        x_dbl = self.x_proj(x)
        delta, b, c = x_dbl.split(split_size=[self.dt_rank, n, n], dim=-1)
        delta = F.softplus(self.dt_proj(delta))
        return self.selective_scan(x, delta, a, b, c, d)

    def selective_scan(self, u, delta, a, b, c, d):
        batch_size, sequence_length, inner_dim = u.shape
        state_dim = a.shape[1]
        delta_a = torch.exp(einsum(delta, a, "b l d, d n -> b l d n"))
        delta_b_u = einsum(delta, b, u, "b l d, b l n, b l d -> b l d n")

        state = torch.zeros((batch_size, inner_dim, state_dim), device=delta_a.device, dtype=delta_a.dtype)
        outputs = []
        for index in range(sequence_length):
            state = delta_a[:, index] * state + delta_b_u[:, index]
            y = einsum(state, c[:, index, :], "b d n, b n -> b d")
            outputs.append(y)
        y = torch.stack(outputs, dim=1)
        return y + u * d
    
    def forward(self, x, freq_context=None, return_details=False):
        _, sequence_length, _ = x.shape
        x_and_res = self.in_proj(x)
        x, res = x_and_res.split(split_size=[self.d_inner, self.d_inner], dim=-1)

        token_scale = None
        residual_bias = None
        if self.use_freq_guide and self.freq_branch_mode != "none" and freq_context is not None:
            token_scale, residual_bias = self.freq_gate(freq_context)
            x = x * (1.0 + token_scale)
            res = res + residual_bias
 
        x = rearrange(x, "b l d -> b d l")
        x = self.conv1d(x)[:, :, :sequence_length]
        x = rearrange(x, "b d l -> b l d")

        x = F.silu(x)
        y = self.ssm(x)
        y = y * F.silu(res)
        out = self.out_proj(y)
        if not return_details:
            return out
        return out, {
            "token_scale": token_scale,
            "residual_bias": residual_bias,
        }


class RhythmicStateSpaceBlock(nn.Module):
    """Paper module: rhythmic calibration + frequency-guided temporal encoding."""

    def __init__(
        self,
        emb_size,
        drop_p=0.3,
        use_freq_guide=True,
        freq_branch_mode="full",
        freq_impl="fourier",
        freq_num_blocks=None,
        freq_sparsity_threshold=0.01,
        freq_low_ratio=0.5,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(emb_size)
        self.use_freq_guide = use_freq_guide
        self.freq_branch_mode = freq_branch_mode
        self.freq_impl = freq_impl
        self.freq_fusion = (
            RhythmicCalibrationSwitch(
                emb_size,
                freq_branch_mode=freq_branch_mode,
                freq_impl=freq_impl,
                num_blocks=freq_num_blocks,
                sparsity_threshold=freq_sparsity_threshold,
                low_freq_ratio=freq_low_ratio,
            )
            if use_freq_guide
            else None
        )
        self.mamba = StateSpaceTemporalMixer(input_channels=emb_size, use_freq_guide=use_freq_guide, freq_branch_mode=freq_branch_mode)
        self.drop = nn.Dropout(drop_p)

    @property
    def rhythmic_state_calibration(self):
        return self.freq_fusion

    @property
    def temporal_mixer(self):
        return self.mamba

    def forward(self, x, return_details=False):
        x_norm = self.norm(x)
        freq_context = None
        low_fused = None
        high_fused = None
        
        if self.use_freq_guide and self.freq_branch_mode != "none":
            low_fused, high_fused, freq_context = self.freq_fusion(x_norm)
        if return_details:
            out, mamba_details = self.mamba(x_norm, freq_context, return_details=True)
        else:
            out = self.mamba(x_norm, freq_context)
            mamba_details = None
        residual_out = x + self.drop(out)
        if not return_details:
            return residual_out
        return residual_out, {
            "block_input": x,
            "normalized_tokens": x_norm,
            "low_fused": low_fused,
            "high_fused": high_fused,
            "freq_context": freq_context,
            "token_scale": None if mamba_details is None else mamba_details["token_scale"],
            "residual_bias": None if mamba_details is None else mamba_details["residual_bias"],
            "block_output": residual_out,
        }
