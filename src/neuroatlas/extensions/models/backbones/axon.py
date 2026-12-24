"""AXON frozen embeddings using the released encoder checkpoint."""
from __future__ import annotations

import json
import logging
import math
import re
import warnings
from functools import lru_cache

import numpy as np
import torch

from ._checkpoint_download import (
    AXON_REPO,
    AXON_REVISION,
    ensure_checkpoint,
)
from ._preproc import (
    assert_batch_homogeneity,
    assert_finite,
    read_sampling_rate,
    resample_poly_with_fallback,
    unit_to_uv,
)
from .base import BenchmarkBackbone
from .third_party.axon import AXONEncoder

logger = logging.getLogger(__name__)

_ARCHITECTURE_FIELDS = (
    "patch_size",
    "patch_stride",
    "embed_dim",
    "depth",
    "num_heads",
    "ffn_expansion",
    "temporal_window",
    "gate_reduction",
    "att_drop_prob",
)
_ALIASES = {"t3": "t7", "t4": "t8", "t5": "p7", "t6": "p8"}


@lru_cache(maxsize=1)
def _position_bank():
    """Electrode positions in MNE head coordinates, in centimetres."""
    import mne

    available = set(mne.channels.get_builtin_montages())
    standard = (
        "standard_1005"
        if "standard_1005" in available
        else "colin27_1005"
    )
    bank = {}
    for name in (standard, "GSN-HydroCel-129"):
        montage = mne.channels.make_standard_montage(name)
        montage.apply_trans(mne.channels.compute_native_head_t(montage))
        for label, position in montage.get_positions()["ch_pos"].items():
            bank.setdefault(
                label.lower(),
                np.asarray(position, dtype=np.float32) * 100.0,
            )
    return bank


def _clean_label(label):
    return re.sub(
        r"^eeg\s+|-(ref|le|ar)$",
        "",
        str(label).strip(),
        flags=re.IGNORECASE,
    ).lower()


def _lookup_position(label, bank):
    name = _clean_label(label)
    for key in (name, _ALIASES.get(name)):
        if key is not None and key in bank:
            return bank[key]

    ends = name.split("-")
    if len(ends) == 2 and all(ends):
        left = _lookup_position(ends[0], bank)
        right = _lookup_position(ends[1], bank)
        if left is not None and right is not None:
            return (left + right) / 2.0
    return None


def _resolve_channels(labels):
    """Return retained indices, positions in cm, and dropped-channel records."""
    bank = _position_bank()
    kept, positions, dropped = [], [], []
    for index, label in enumerate(labels):
        position = _lookup_position(label, bank)
        if position is None:
            dropped.append(
                {"label": str(label), "reason": "unknown_electrode_position"}
            )
        else:
            kept.append(index)
            positions.append(position)

    if not kept:
        raise ValueError(
            "AXON: no channels have a known electrode position. "
            "Provide anatomical channel names through the dataset channel map."
        )
    return kept, np.stack(positions).astype(np.float32), dropped


def describe_channel_mapping(channels):
    """Use the inference resolver to describe channel placement."""
    from neuroatlas.benchmarking_helpers.channels.channel_provenance import (
        ChannelMapping,
        ChannelSlot,
    )

    labels = list(channels)
    kept, _, dropped = _resolve_channels(labels)
    slots = []
    for index in kept:
        label = str(labels[index])
        bipolar = "-" in _clean_label(label)
        slots.append(
            ChannelSlot(
                target=label,
                source=label,
                status="approx" if bipolar else "filled",
                note="bipolar electrode midpoint" if bipolar else "",
            )
        )
    return ChannelMapping(
        model_family="axon",
        layout_kind="variable",
        slots=slots,
        dropped=[
            ChannelSlot(
                target=item["label"],
                source=item["label"],
                status="dropped",
                note=item["reason"],
            )
            for item in dropped
        ],
    )


def _load_encoder_state(model, state):
    """Require every encoder tensor; only the unused task head may be ignored."""
    unexpected = [
        key for key in state
        if not key.startswith(("encoder.", "final_layer."))
    ]
    if unexpected:
        raise RuntimeError(
            f"AXON: unexpected checkpoint keys: {unexpected[:10]}"
        )

    encoder_state = {
        key.removeprefix("encoder."): value
        for key, value in state.items()
        if key.startswith("encoder.")
    }
    model.load_state_dict(encoder_state, strict=True)
    return {
        "encoder_tensors_loaded": len(encoder_state),
        "ignored_head_keys": [
            key for key in state if key.startswith("final_layer.")
        ],
    }


class AXONBackbone(BenchmarkBackbone):
    """Mean-pooled AXON tokens, supporting variable EEG montages."""

    def __init__(self, spec):
        super().__init__(spec)
        from safetensors.torch import load_file

        if spec.source_type == "random_init":
            # The released architecture (its defaults equal the checkpoint's
            # config.json) with seeded random weights: the pretraining control.
            torch.manual_seed(33)
            self.model = AXONEncoder()
            self._load_report = {"encoder_tensors_loaded": 0, "weight_source": "random_init"}
        else:
            folder = ensure_checkpoint(
                spec.checkpoint_path,
                spec.source_type,
                spec.source_reference,
                identifier=spec.identifier,
            )
            config = json.loads((folder / "config.json").read_text())
            if float(config.get("sfreq", 200.0)) != 200.0:
                raise ValueError("AXON: this wrapper requires a 200 Hz checkpoint.")
            if config.get("normalize_input", True) is not True:
                raise ValueError("AXON: expected the released normalized-input model.")
            if config.get("activation", "torch.nn.modules.activation.GELU") not in (
                "torch.nn.modules.activation.GELU",
                "torch.nn.GELU",
            ):
                raise ValueError("AXON: the vendored encoder requires GELU activation.")

            kwargs = {
                name: config[name]
                for name in _ARCHITECTURE_FIELDS
                if name in config
            }
            self.model = AXONEncoder(**kwargs)
            if self.model.embed_dim != spec.embedding_dim:
                raise ValueError(
                    "AXON: checkpoint embedding width differs from the model spec."
                )

            state = load_file(str(folder / "model.safetensors"), device="cpu")
            self._load_report = _load_encoder_state(self.model, state)
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device).eval()

        self._unit_warned = False
        self._warned_channel_sets = set()
        self._last_channel_report = {}

    @staticmethod
    def _epoch_seconds(item, x):
        """The window's length: meta['epoch_seconds'] when the dataset gives it, else the
        signal's own length (HMC and HomePAP give none; their windows are 30 s, not the 10 s
        AXON was pretrained on, and AXON's patching takes any length)."""
        if item.get("epoch_seconds"):
            return item["epoch_seconds"]
        rate = read_sampling_rate(item)
        return x.shape[-1] / float(rate) if rate else None

    def _prepare_input(self, batch):
        self.validate_batch(batch)
        x = self.require_signal(batch, "eeg", "full_signal").float()
        if x.ndim == 2:
            x = x.unsqueeze(1)
        if x.ndim != 3 or any(size == 0 for size in x.shape):
            raise ValueError("AXON expects a nonempty (B, C, T) signal tensor.")

        meta = batch["meta"]
        if len(meta) not in (1, x.shape[0]):
            raise ValueError("AXON requires batch-aligned metadata.")
        for item in meta:
            if not isinstance(item, dict) or not {"channels", "sampling_rate"} <= item.keys():
                raise ValueError("AXON requires channels and sampling_rate for every sample.")
        assert_batch_homogeneity(
            [
                {**item, "sampling_rate": read_sampling_rate(item),
                 "unit": item.get("unit") or "uV",
                 "epoch_seconds": self._epoch_seconds(item, x)}
                for item in meta
            ],
            keys=("sampling_rate", "unit", "channels", "epoch_seconds"),
            where="axon:input",
        )
        first = meta[0]
        labels = list(first.get("channels") or [])
        if len(labels) != x.shape[1]:
            raise ValueError("AXON requires one channel label per signal channel.")

        rate = read_sampling_rate(first)
        if rate is None or not math.isfinite(rate) or rate <= 0:
            raise ValueError("AXON requires a positive meta['sampling_rate'].")

        seconds = float(self._epoch_seconds(first, x))
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("AXON requires a positive epoch duration.")
        if abs(x.shape[-1] - round(rate * seconds)) > 1:
            raise ValueError(
                "AXON: signal length disagrees with sampling_rate "
                "and epoch_seconds."
            )
        assert_finite(x, "axon:input")

        unit = first.get("unit")
        if not unit:
            unit = "uV"
            if not self._unit_warned:
                warnings.warn(
                    "AXON: missing input unit; assuming uV.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                self._unit_warned = True
        x = unit_to_uv(x, str(unit))
        assert_finite(x, "axon:unit_conversion")

        # Channels that are all zero in a window (absent from its recording)
        # are left out of that window only, so a window's embedding does not
        # depend on the other windows in its batch.
        present = x.ne(0).any(dim=-1)
        zero_dropped = [
            {"label": str(label), "reason": "all_zero"}
            for index, label in enumerate(labels)
            if not present[:, index].any().item()
        ]

        kept, positions, dropped = _resolve_channels(labels)
        x = x[:, kept, :]
        present = present[:, kept]
        used = [labels[index] for index in kept]
        if dropped:
            key = tuple(item["label"] for item in dropped)
            if key not in self._warned_channel_sets:
                logger.warning("AXON: dropping unpositioned channels: %s", key)
                self._warned_channel_sets.add(key)

        x, method = resample_poly_with_fallback(
            x, rate, 200.0, backend="scipy"
        )
        if x.shape[-1] < self.model.patch_size:
            raise ValueError("AXON needs at least one second of EEG at 200 Hz.")
        assert_finite(x, "axon:resampled")

        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, unbiased=True).clamp_min(1e-12)
        x = (x - mean) / std
        assert_finite(x, "axon:normalized")

        self._last_channel_report = {
            "input_channels_used": used,
            "dropped_channels": zero_dropped + dropped,
            "input_sfreq_observed": rate,
            "input_resample_method": method,
            "input_unit": str(unit),
            "input_target_length": x.shape[-1],
            "position_frame": "MNE_head_cm",
        }
        return (
            x.to(self.device),
            torch.as_tensor(positions, device=self.device, dtype=x.dtype),
            present,
        )

    def _tokens(self, batch):
        x, positions, _ = self._prepare_input(batch)
        tokens = self.model(x, positions)
        assert_finite(tokens, "axon:tokens")
        return tokens

    def forward_features(self, batch):
        """Mean of each window's tokens over the channels present in it.

        Windows are grouped by which channels they carry; a window with no
        signal at all keeps every channel (its z-scored input is zero).
        """
        x, positions, present = self._prepare_input(batch)
        out = torch.empty(x.shape[0], self.model.embed_dim, device=x.device, dtype=x.dtype)
        patterns, group = torch.unique(present, dim=0, return_inverse=True)
        for g, pattern in enumerate(patterns):
            rows = (group == g).nonzero(as_tuple=True)[0].to(x.device)
            cols = pattern.nonzero(as_tuple=True)[0]
            if cols.numel() == 0:
                cols = torch.arange(x.shape[1])
            cols = cols.to(x.device)
            tokens = self.model(x[rows][:, cols], positions[cols])
            assert_finite(tokens, "axon:tokens")
            out[rows] = tokens.mean(dim=(1, 2))
        return out

    def extract_embeddings(self, batch):
        with torch.inference_mode():
            return self.forward_features(batch).float().cpu().numpy()

    def extract_embeddings_perpatch(self, batch):
        with torch.inference_mode():
            tokens = self._tokens(batch)
            return tokens.flatten(1, 2).float().cpu().numpy()

    def metadata(self):
        return {
            **super().metadata(),
            "device": self.device,
            "weight_source": str(self.spec.checkpoint_path),
            "hub_repository": AXON_REPO,
            "requested_hub_revision": AXON_REVISION,
            "weight_load_report": self._load_report,
            "pretrain_sfreq": 200.0,
            "embedding_reduction": "mean_over_channels_and_patches",
            **self._last_channel_report,
        }
