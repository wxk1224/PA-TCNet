from __future__ import annotations

from pathlib import Path
from typing import Mapping

import torch


CFSPMNET_TO_PATCNET_REPLACEMENTS = (
    ("patch_embedding.", "cnn."),
    ("position_encoding.", "position."),
    ("temporal_encoder.", "mamba_encoder."),
    ("prediction_head.", "classifier."),
    (".rhythmic_calibration.", ".freq_fusion."),
    (".temporal_mixer.", ".mamba."),
    (".rhythmic_gate.", ".freq_gate."),
    (".rhythm_filter", ".freq_filter"),
    ("rhythmic_calibration.", "freq_fusion."),
    ("temporal_mixer.", "mamba."),
    ("rhythmic_gate.", "freq_gate."),
    ("rhythm_filter", "freq_filter"),
)


def unwrap_checkpoint_state(payload):
    """Return a raw state_dict from common checkpoint payload formats."""
    if isinstance(payload, Mapping) and "model_state_dict" in payload:
        return payload["model_state_dict"]
    return payload


def map_cfspmnet_state_dict_to_patcnet(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Map the CFSPMNet paper namespace to the PATCNet/CMamba checkpoint namespace."""
    mapped = {}
    for key, value in state_dict.items():
        mapped_key = key
        for old, new in CFSPMNET_TO_PATCNET_REPLACEMENTS:
            mapped_key = mapped_key.replace(old, new)
        mapped[mapped_key] = value
    return mapped


def normalize_checkpoint_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    *,
    source_namespace: str = "auto",
) -> dict[str, torch.Tensor]:
    """Normalize historical checkpoint key names for PATCNet.

    Parameters
    ----------
    state_dict:
        Raw model state_dict.
    source_namespace:
        `auto`, `patcnet`, `cmamba`, or `cfspmnet`.
        `cmamba` and `patcnet` already match the internal module names.
    """
    if source_namespace not in {"auto", "patcnet", "cmamba", "cfspmnet"}:
        raise ValueError(f"Unsupported source_namespace: {source_namespace}")

    if source_namespace in {"patcnet", "cmamba"}:
        return dict(state_dict)

    if source_namespace == "cfspmnet":
        return map_cfspmnet_state_dict_to_patcnet(state_dict)

    keys = tuple(state_dict.keys())
    if any(key.startswith("patch_embedding.") or key.startswith("temporal_encoder.") for key in keys):
        return map_cfspmnet_state_dict_to_patcnet(state_dict)
    return dict(state_dict)


def load_patcnet_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
    source_namespace: str = "auto",
    strict: bool = True,
):
    """Load a PATCNet checkpoint, with optional historical key-name normalization."""
    checkpoint_path = Path(checkpoint_path)
    payload = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    state_dict = unwrap_checkpoint_state(payload)
    state_dict = normalize_checkpoint_state_dict(state_dict, source_namespace=source_namespace)
    return model.load_state_dict(state_dict, strict=strict)
