import math

from torch import nn

from .prediction_head import PredictionHead
from .multi_scale_patch_embedding import MultiScalePatchEmbedding
from .position_encoding import LearnablePositionEncoding
from .state_space_temporal_encoder import RhythmicStateSpaceBlock


class PATCNet(nn.Module):
    """
    Top-level model arranged to match the paper figure hierarchy:
    1. Patch embedding
    2. Positional encoding
    3. Rhythmic-state-aware temporal backbone
    4. Classification head

    Internal attribute names (`cnn`, `position`, `mamba_encoder`, `classifier`) are
    intentionally kept for checkpoint compatibility.
    """

    def __init__(
        self,
        emb_size=64,
        depth=2,
        eeg1_f1=10,
        eeg1_kernel_size=64,
        eeg1_D=3,
        eeg1_pooling_size1=8,
        eeg1_pooling_size2=8,
        eeg1_dropout_rate=0.3,
        eeg1_number_channel=22,
        number_class=2,
        flatten_eeg1=600,
        use_freq_guide=True,
        use_mamba_encoder=True,
        freq_branch_mode="full",
        freq_impl="fourier",
        freq_num_blocks=None,
        freq_sparsity_threshold=0.01,
        freq_low_ratio=0.5,
        **kwargs,
    ):
        super().__init__()
        self.emb_size = emb_size
        self.use_mamba_encoder = use_mamba_encoder
        self.freq_branch_mode = freq_branch_mode

        self.cnn = MultiScalePatchEmbedding(
            f1=eeg1_f1,
            kernel_size=eeg1_kernel_size,
            D=eeg1_D,
            pooling_size1=eeg1_pooling_size1,
            pooling_size2=eeg1_pooling_size2,
            dropout_rate=eeg1_dropout_rate,
            number_channel=eeg1_number_channel,
            emb_size=emb_size,
        )
        self.position = LearnablePositionEncoding(emb_size, dropout=0.1) if use_mamba_encoder else nn.Identity()
        
        self.mamba_encoder = (
            nn.Sequential(
                *[
                    RhythmicStateSpaceBlock(
                        emb_size,
                        drop_p=eeg1_dropout_rate,
                        use_freq_guide=use_freq_guide,
                        freq_branch_mode=freq_branch_mode,
                        freq_impl=freq_impl,
                        freq_num_blocks=freq_num_blocks,
                        freq_sparsity_threshold=freq_sparsity_threshold,
                        freq_low_ratio=freq_low_ratio,
                    )
                    for _ in range(depth)
                ]
            )
            if use_mamba_encoder
            else nn.Identity()
        )
        self.final_norm = nn.LayerNorm(emb_size)
        self.flatten = nn.Flatten()
        self.classifier = PredictionHead(flatten_eeg1, number_class)

    @property
    def patch_embedding(self):
        return self.cnn

    @property
    def positional_encoding(self):
        return self.position

    @property
    def temporal_backbone(self):
        return self.mamba_encoder

    @property
    def classification_head(self):
        return self.classifier

    def forward_features(self, x, return_block_details=False):
        if x.dim() == 3:
            x = x.unsqueeze(1)

        cnn_out = self.cnn(x)
        export = {
            "cnn_tokens": cnn_out,
        }
        if not self.use_mamba_encoder:
            features = self.final_norm(cnn_out)
            flatten_features = self.flatten(features)
            logits = self.classifier(flatten_features)
            export.update(
                {
                    "positioned_tokens": cnn_out,
                    "encoder_features": features,
                    "flatten_features": flatten_features,
                    "logits": logits,
                }
            )
            return export

        scaled_tokens = cnn_out * math.sqrt(self.emb_size)
        positioned_tokens = self.position(scaled_tokens)
        hidden = positioned_tokens
        
        block_details = []
        for block_idx, block in enumerate(self.mamba_encoder):
            if return_block_details:
                hidden, details = block(hidden, return_details=True)
                details["block_index"] = block_idx
                block_details.append(details)
            else:
                hidden = block(hidden)
        features = self.final_norm(hidden)
        flatten_features = self.flatten(features)
        logits = self.classifier(flatten_features)

        export.update(
            {
                "positioned_tokens": positioned_tokens,
                "encoder_features": features,
                "flatten_features": flatten_features,
                "logits": logits,
            }
        )

        if return_block_details and block_details:
            export["encoder_block_details"] = block_details
            export.update(
                {
                    "low_fused": block_details[-1]["low_fused"],
                    "high_fused": block_details[-1]["high_fused"],
                    "freq_context": block_details[-1]["freq_context"],
                    "token_scale": block_details[-1]["token_scale"],
                    "residual_bias": block_details[-1]["residual_bias"],
                }
            )
        return export

    def forward(self, x, return_features=False, return_block_details=False):
        export = self.forward_features(x, return_block_details=return_block_details)
        if return_features:
            return export
        return export["logits"]



def _normalized_config(config: dict) -> dict:
    """Normalize historical config keys to the PATCNet/CMamba key namespace."""
    cfg = dict(config)
    alias_pairs = {
        "rhythm_branch_mode": "freq_branch_mode",
        "rhythm_impl": "freq_impl",
        "rhythm_num_blocks": "freq_num_blocks",
        "rhythm_sparsity_threshold": "freq_sparsity_threshold",
        "rhythm_low_ratio": "freq_low_ratio",
        "use_rhythmic_calibration": "use_freq_guide",
        "use_temporal_encoder": "use_mamba_encoder",
    }
    for old_key, new_key in alias_pairs.items():
        if old_key in cfg and new_key not in cfg:
            cfg[new_key] = cfg[old_key]
    return cfg


def build_patcnet_from_config(config: dict) -> PATCNet:
    config = _normalized_config(config)
    return PATCNet(
        emb_size=int(config["emb_size"]),
        depth=int(config["depth"]),
        eeg1_f1=int(config["f1"]),
        eeg1_kernel_size=int(config.get("kernel_size", 64)),
        eeg1_D=int(config.get("D", 3)),
        eeg1_pooling_size1=int(config.get("pooling_size1", 8)),
        eeg1_pooling_size2=int(config.get("pooling_size2", 8)),
        eeg1_dropout_rate=float(config.get("dropout", 0.5)),
        eeg1_number_channel=int(config["n_channels"]),
        number_class=int(config.get("n_classes", 2)),
        flatten_eeg1=int(config["flatten"]),
        use_freq_guide=bool(config.get("use_freq_guide", True)),
        use_mamba_encoder=bool(config.get("use_mamba_encoder", True)),
        freq_branch_mode=config.get("freq_branch_mode", "full"),
        freq_impl=config.get("freq_impl", "fourier"),
        freq_num_blocks=config.get("freq_num_blocks", None),
        freq_sparsity_threshold=float(config.get("freq_sparsity_threshold", 0.01)),
        freq_low_ratio=float(config.get("freq_low_ratio", 0.5)),
    )


# Backward-compatible aliases for scripts or notebooks that still use the
# previous paper-code name.
CFSPMNet = PATCNet
build_cfspmnet_from_config = build_patcnet_from_config
