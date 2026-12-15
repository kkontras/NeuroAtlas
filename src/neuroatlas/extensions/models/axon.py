"""AXON's public frozen encoder checkpoint."""
from __future__ import annotations

from neuroatlas.benchmarking_helpers import CheckpointSpec, ModelSpec

from .backbones._checkpoint_download import AXON_REPO, AXON_REVISION


def _load_axon(spec: CheckpointSpec):
    from .backbones.axon import AXONBackbone

    return AXONBackbone(spec)


MODEL_SPECS = [
    ModelSpec(
        slug="axon",
        description="AXON geometry-aware EEG foundation encoder.",
        loader=_load_axon,
        checkpoints=[
            CheckpointSpec(
                identifier="axon_pretrained",
                model_family="axon",
                variant="pretrained",
                source_type="huggingface",
                source_reference=AXON_REPO,
                checkpoint_path="artifacts/models/foundation/axon",
                input_kind="raw_timeseries",
                expected_channels=("eeg",),
                expected_sampling_rate=200.0,
                expected_epoch_seconds=10.0,
                pretraining_datasets=("tueg", "icare", "private_clinical"),
                has_classifier_head=False,
                embedding_key="mean_channel_patch_tokens",
                embedding_dim=512,
                wrapper_name="axon",
                status="ready",
                notes=(
                    "AXON: 22 layers, width 512, 8 heads; approximately 118.6M encoder "
                    "parameters. Per-window channel z-score, 200-sample patches with "
                    "180-sample stride, mean pooling over channels and patches. "
                    f"Weights pinned to {AXON_REPO}@{AXON_REVISION}. "
                    "Additional contribution; not evaluated in the NeuroAtlas paper. "
                    "Pretraining includes TUEG; consider possible overlap on TUH tasks."
                ),
            ),
        ],
    ),
]
