"""MIND-EEG frozen encoder (Chen et al., "MIND-EEG: Scaling EEG Foundation
Models with 800k Hours of Heterogeneous Data", arXiv 2612.24072).

Model code: ``third_party/mind``, the authors' ``models/`` package
(github.com/OrangeP0P/mind-eeg, MIT) copied unchanged. Weights: one
safetensors file per size on OrangeJuicy/mind-eeg (CC BY-NC 4.0), fetched at
a pinned revision and checked by SHA-256.

Input. The authors evaluate MIND-EEG with REVE's preprocessing: their
benchmark (EEG-Arena, ``configs/mind-eeg/*.json``) runs it through the REVE
preset -- 200 Hz, 0.5-99.5 Hz band-pass, per-channel z-score over the
recording, clip at +-15 -- and the repository's feature-extraction example
names the same steps. So this wrapper takes REVE's input preparation
unchanged (``REVEBackbone._prepare_input``): the declared unit to uV,
resampling to 200 Hz, the per-recording z-score from the dataset's recording
statistics (each window z-scored on its own where a dataset has none, as for
BCI trials), and the +-15 clip. The band-pass is the dataset preprocessor's,
as for every model here.

Windows. Any length of at least 200 samples at 200 Hz; the encoder cuts 1 s
patches every 0.9 s and keeps complete patches only, so no window is padded or
stretched. Sleep and epilepsy windows must match the checkpoint's epoch length,
as for REVE.

Channels. Each name -- a single electrode ("C3", "T3") or a bipolar pair
("C4-M1", "Fpz-Cz") -- resolves to its electrode endpoint(s) on MIND-EEG's
common head sphere, looking it up in the 10-05 system first and then in the
registry's other montages, case-insensitively. A bipolar pair keeps both
endpoints and its direction, which is how the model was pretrained. A name
that does not resolve is an error, except in BCI trials, where it is dropped
and logged (as REVE does).

Embedding. ``extract_embeddings`` pools the patch tokens with the learned
attention query (``cls_query_token``), MIND-EEG's own pooling and the one its
authors probe; ``extract_embeddings_perpatch`` returns the tokens
(B, channels x patches, D), channel-major.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from ._preproc import _PAPER_PREPROC_DATASETS, is_bci_batch, strip_zero_channels
from .base import BenchmarkBackbone
from .reve import REVEBackbone
from neuroatlas.benchmarking_helpers import CheckpointSpec

logger = logging.getLogger(__name__)

_TARGET_SFREQ = 200.0
_CHANNEL_SYSTEM = "10-5"


@lru_cache(maxsize=256)
def _resolvable(names: Tuple[str, ...]) -> Tuple[List[str], List[str]]:
    from .third_party.mind.coordinates import partition_resolvable_channels

    return partition_resolvable_channels(list(names), _CHANNEL_SYSTEM)


def resolves(name: str) -> bool:
    """Whether MIND-EEG places *name* (an electrode or an "A-B" pair)."""
    return not _resolvable((str(name),))[1]


class MINDBackbone(REVEBackbone):
    """MIND-EEG embeddings, with REVE's input preparation (see the module docstring).

    Subclasses :class:`REVEBackbone` for ``_prepare_input`` only: it does not run
    REVE's constructor or load anything of REVE's.
    """

    def __init__(self, spec: CheckpointSpec):
        BenchmarkBackbone.__init__(self, spec)
        from .third_party.mind import MIND, VARIANTS

        variant = str((getattr(spec, "runtime_overrides", None) or {}).get("variant", "base"))
        if variant not in VARIANTS:
            raise ValueError(f"MIND-EEG: unknown variant {variant!r} (one of {', '.join(VARIANTS)})")
        if VARIANTS[variant].embed_dim != spec.embedding_dim:
            raise ValueError(f"MIND-EEG {variant}: hidden size {VARIANTS[variant].embed_dim}, "
                             f"but the spec says embedding_dim={spec.embedding_dim}")
        self.variant = variant

        if getattr(spec, "source_type", "") == "random_init":
            model = MIND(variant).eval()
            self._weight_source = "random_init"
            self._checkpoint_file = None
        else:
            from ._checkpoint_download import ensure_checkpoint

            path = ensure_checkpoint(spec.checkpoint_path or "", spec.source_type,
                                     spec.source_reference, identifier=spec.identifier)
            # strict load of the encoder and the attention-pooling query; the
            # decoder and mask token of the pretraining checkpoint are not used
            model = MIND.from_pretrained(path, variant=variant)
            self._weight_source = "pretrained"
            self._checkpoint_file = Path(path).name

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()

        # what REVEBackbone._prepare_input reads
        self.epoch_seconds = float(spec.expected_epoch_seconds)
        self.target_sfreq = _TARGET_SFREQ
        self.target_len = int(round(self.epoch_seconds * self.target_sfreq))
        self._warned_missing_unit = False
        self._warned_missing_stats = False
        self._warned_norm_disabled = False
        self._last_norm_source = "uninitialized"
        self._last_unit_declared = None

        self._banner_logged = False
        self._last_channels: Dict[str, object] = {}

    # -- channels ----------------------------------------------------------

    def _channel_names(self, batch) -> list:
        meta = batch.get("meta") or [{}]
        names = meta[0].get("channels") if meta else None
        if not names:
            raise ValueError("MIND-EEG needs the channel names in meta[0]['channels'] "
                             "(it places each channel by its electrode position)")
        return [str(n) for n in names]

    def _filter_bci_channels(self, x, ch_names, batch):
        """BCI: drop the channels MIND-EEG cannot place. Elsewhere every channel
        must resolve (the channel map's job); the encoder raises naming the rest."""
        if not is_bci_batch(batch.get("meta")):
            return x, ch_names
        _, unknown = _resolvable(tuple(ch_names))
        if not unknown:
            return x, ch_names
        keep = [i for i, n in enumerate(ch_names) if n not in set(unknown)]
        if not keep:
            raise ValueError(f"MIND-EEG: no BCI channel has a known electrode position: {ch_names}")
        logger.info("MIND-EEG BCI: dropped %d channel(s) with no electrode position: %s",
                    len(unknown), unknown[:10])
        return x[:, keep, :], [ch_names[i] for i in keep]

    def _inputs(self, batch):
        x = self._prepare_input(batch)
        names = self._channel_names(batch)
        meta = batch.get("meta") or [{}]
        dataset = meta[0].get("dataset", "") if meta else ""
        dropped: List[str] = []
        if dataset in _PAPER_PREPROC_DATASETS and names:
            before = list(names)
            x, names, _ = strip_zero_channels(x, names)
            dropped = [n for n in before if n not in names]
        x, kept = self._filter_bci_channels(x, names, batch)
        dropped += [n for n in names if n not in kept]
        self._last_channels = {"channels_used": list(kept), "channels_dropped": dropped,
                               "samples": int(x.shape[-1])}
        if not self._banner_logged:
            self._banner_logged = True
            logger.info("MIND-EEG %s: %d channels at %g Hz, %d samples (%d patches), "
                        "normalisation %s", self.variant, len(kept), self.target_sfreq,
                        x.shape[-1], 1 + (x.shape[-1] - 200) // 180, self._last_norm_source)
        return x, kept

    # -- embeddings --------------------------------------------------------

    def forward_features(self, batch) -> torch.Tensor:
        x, names = self._inputs(batch)
        return self.model.extract_features(x, names, channel_system=_CHANNEL_SYSTEM)

    def extract_embeddings(self, batch) -> np.ndarray:
        x, names = self._inputs(batch)
        with torch.inference_mode():
            out = self.model.extract_features(x, names, channel_system=_CHANNEL_SYSTEM)
        return out.float().cpu().numpy()

    def extract_embeddings_perpatch(self, batch) -> np.ndarray:
        x, names = self._inputs(batch)
        with torch.inference_mode():
            tokens = self.model(x, names, channel_system=_CHANNEL_SYSTEM)
        return tokens.float().cpu().numpy()

    def metadata(self):
        return {
            **BenchmarkBackbone.metadata(self),
            "device": self.device,
            "variant": self.variant,
            "weight_source": self._weight_source,
            "checkpoint_file": self._checkpoint_file,
            "target_sfreq": self.target_sfreq,
            "normalization": self._last_norm_source,
            "unit_declared": self._last_unit_declared,
            "pooling": "attention_query",
            **self._last_channels,
        }
