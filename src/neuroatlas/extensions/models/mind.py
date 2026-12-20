from __future__ import annotations

from neuroatlas.benchmarking_helpers import CheckpointSpec, ModelSpec


def _load_mind(spec: CheckpointSpec):
    from .backbones.mind import MINDBackbone

    return MINDBackbone(spec)


# Hidden size of each released variant (the vendored config.VARIANTS).
_DIMS = {"tiny": 384, "small": 384, "base": 512, "large": 640}
_PARAMS = {"tiny": "18M", "small": "39M", "base": "69M", "large": "108M"}
_REPO = "OrangeJuicy/mind-eeg"


def _pretrained(variant: str) -> CheckpointSpec:
    return CheckpointSpec(
        identifier=f"mind_{variant}_pretrained",
        model_family="mind",
        variant="pretrained",
        source_type="huggingface",
        source_reference=_REPO,
        checkpoint_path=f"artifacts/models/foundation/mind/mind-{variant}.safetensors",
        input_kind="raw_timeseries",
        expected_channels=("eeg",),
        expected_sampling_rate=200.0,
        expected_epoch_seconds=30.0,
        # The NeuroAtlas cohorts among its 353 pretraining datasets (paper Table 9),
        # plus the rest of the TUH corpus and an in-house clinical set.
        pretraining_datasets=("tueg", "tuab", "tusz", "tuar", "tuep", "chbmit", "mass",
                              "sleep_edf", "openneuro_340", "clinical_private"),
        has_classifier_head=False,
        embedding_dim=_DIMS[variant],
        wrapper_name="mind",
        status="ready",
        runtime_overrides={"variant": variant},
        notes=(f"MIND-EEG {variant} ({_PARAMS[variant]} parameters) from {_REPO}, pinned revision "
               "(weights CC BY-NC 4.0: non-commercial use; code MIT). Input at 200 Hz with "
               "REVE's recording z-score and clip; embedding from the learned attention query."),
    )


MODEL_SPECS = [
    ModelSpec(
        slug="mind",
        description="MIND-EEG foundation encoder wrapper.",
        loader=_load_mind,
        checkpoints=[_pretrained(v) for v in ("tiny", "small", "base", "large")] + [
            CheckpointSpec(
                identifier="mind_base_random_init",
                model_family="mind",
                variant="random_init",
                source_type="random_init",
                source_reference="random_init",
                checkpoint_path=None,
                input_kind="raw_timeseries",
                expected_channels=("eeg",),
                expected_sampling_rate=200.0,
                expected_epoch_seconds=30.0,
                has_classifier_head=False,
                embedding_dim=_DIMS["base"],
                wrapper_name="mind",
                status="ready",
                runtime_overrides={"variant": "base"},
                notes="Random-init baseline: the MIND-EEG base architecture with no pretraining.",
            ),
        ],
    )
]
