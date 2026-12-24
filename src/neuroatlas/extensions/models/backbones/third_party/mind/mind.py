"""MIND-EEG inference on preprocessed EEG windows."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from .config import VARIANTS
from .coordinates import resolve_geometry
from .encoder import MINDEncoder


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _geometry(channels: tuple[str, ...], channel_system: str | None):
    # Reuse CPU coordinates across batches, including calls outside inference mode.
    return resolve_geometry(channels, channel_system)


class MIND(nn.Module):
    """Encode EEG as patch tokens or pool it into one feature vector per window.

    Inputs are float32 [batch, channels, samples] at 200 Hz. Pass the channel
    names in signal order, e.g. ["C3", "Cz", "C4"] or ["C3-A2", "C4-A1"].
    Windows need at least 200 samples. Only complete patches are encoded.
    """

    def __init__(self, variant: str = "base"):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}. Choose from {', '.join(VARIANTS)}.")
        self.variant = variant
        self.config = VARIANTS[variant]
        self.encoder = MINDEncoder(**asdict(self.config))
        self.embed_dim = self.encoder.embed_dim
        self.cls_query_token = nn.Parameter(torch.randn(1, 1, self.embed_dim))

    @classmethod
    def from_pretrained(cls, checkpoint: str | Path, variant: str = "base") -> MIND:
        """Load a local safetensors checkpoint and return an eval-mode CPU model."""
        path = Path(checkpoint).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"MIND checkpoint not found: {path}")
        model = cls(variant)
        state = {}
        with safe_open(path, framework="pt", device="cpu") as weights:
            # Full pretraining checkpoints also contain the decoder and mask token.
            keys = {k.removeprefix("module."): k for k in weights.keys()}
            if "cls_query_token" not in keys:
                raise ValueError("Missing cls_query_token required for attention pooling.")
            state["cls_query_token"] = weights.get_tensor(keys["cls_query_token"])
            if state["cls_query_token"].shape != model.cls_query_token.shape:
                raise ValueError(f"Checkpoint query dimension does not match MIND-{variant}.")
            if any(k.startswith("encoder.") for k in keys):
                for name, key in keys.items():
                    if name.startswith("encoder."):
                        state[name] = weights.get_tensor(key)
            else:
                for name in model.encoder.state_dict():
                    if name in keys:
                        state["encoder." + name] = weights.get_tensor(keys[name])
        model.load_state_dict(state, strict=True)
        return model.eval()

    def forward(
        self,
        eeg: torch.Tensor,
        channels: Sequence[str],
        *,
        channel_system: str | None = "10-5",
    ) -> torch.Tensor:
        """Return [batch, channels * patches, embed_dim] in channel-major order."""
        if eeg.ndim != 3:
            raise ValueError(f"Expected EEG [batch, channels, samples], got {tuple(eeg.shape)}")
        if isinstance(channels, str) or len(channels) != eeg.shape[1]:
            raise ValueError(f"Provide one channel name per input channel ({eeg.shape[1]}).")
        geo = _geometry(tuple(channels), channel_system)
        return self.encoder(
            eeg=eeg,
            electrode_a_xyz=geo.electrode_a_xyz.to(eeg.device),
            electrode_b_xyz=geo.electrode_b_xyz.to(eeg.device),
            endpoint_b_valid=geo.endpoint_b_valid.to(eeg.device),
            region_a_membership=geo.region_a_membership.to(eeg.device),
            region_b_membership=geo.region_b_membership.to(eeg.device),
        )

    def extract_features(
        self,
        eeg: torch.Tensor,
        channels: Sequence[str],
        *,
        channel_system: str | None = "10-5",
        pooling: str = "last",
    ) -> torch.Tensor:
        """Return [batch, embed_dim] via learned query (last) or mean (last_avg)."""
        if pooling not in ("last", "last_avg"):
            raise ValueError("pooling must be 'last' or 'last_avg'")
        tokens = self(eeg, channels, channel_system=channel_system)
        if pooling == "last_avg":
            return tokens.mean(dim=1)
        query = self.cls_query_token.expand(tokens.shape[0], -1, -1)
        scores = torch.matmul(query, tokens.transpose(-1, -2)) / (self.embed_dim**0.5)
        return torch.matmul(torch.softmax(scores, dim=-1), tokens).squeeze(1)
