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
                    "Per-channel z-score; mean pooling over channels and patches. "
                    f"Weights pinned to {AXON_REPO}@{AXON_REVISION}. "
                    "TUEG pretraining may overlap with TUH evaluation tasks."
                ),
            ),
            CheckpointSpec(
                identifier="axon_random_init",
                model_family="axon",
                variant="random_init",
                source_type="random_init",
                source_reference="random_init",
                checkpoint_path="artifacts/models/foundation/axon",
                input_kind="raw_timeseries",
                expected_channels=("eeg",),
                expected_sampling_rate=200.0,
                expected_epoch_seconds=10.0,
                pretraining_datasets=(),
                has_classifier_head=False,
                embedding_key="mean_channel_patch_tokens",
                embedding_dim=512,
                wrapper_name="axon",
                status="ready",
                notes="AXON architecture with seeded random weights (pretraining control).",
            ),
        ],
    ),
]
