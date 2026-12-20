"""Universal Brain Model (facebookresearch/universal-brain), EEG encoder.

The encoder runs in a separate Python environment with ``universal-brain``
installed (``ubm_python``; see ``backbones/ubm.py``). Its channel maps are
REVE's: both place each electrode by its 10-05 name.
"""
from __future__ import annotations

from neuroatlas.benchmarking_helpers import CheckpointSpec, ModelSpec

_DIMS = {"xtiny": 128, "tiny": 192, "small": 384, "base": 768}
_PARAMS = {"xtiny": "1.8M", "tiny": "5.6M", "small": "22M", "base": "85M"}


def _load_ubm(spec: CheckpointSpec):
    from .backbones.ubm import UBMBackbone

    return UBMBackbone(spec)


def _spec(size: str, random_init: bool = False) -> CheckpointSpec:
    repo = f"facebook/universal-brain-{size}"
    if random_init:
        notes = (f"Random-init baseline: the UBM {size} architecture without pretraining. Needs "
                 f"{repo}'s config.json (not its weights).")
    else:
        notes = (f"UBM {size} ({_PARAMS[size]} parameters) from {repo} (weights CC BY-NC 4.0). "
                 f"Runs in the Python environment named by ubm_python.")
    return CheckpointSpec(
        identifier=f"ubm_{size}_{'random_init' if random_init else 'pretrained'}",
        model_family="ubm",
        variant="random_init" if random_init else "pretrained",
        source_type="random_init" if random_init else "huggingface",
        source_reference=repo,
        checkpoint_path=repo,
        input_kind="raw_timeseries",
        expected_channels=("eeg",),
        expected_sampling_rate=200.0,
        expected_epoch_seconds=30.0,
        has_classifier_head=False,
        embedding_dim=_DIMS[size],
        wrapper_name="ubm",
        status="ready",
        recording_statistics="robust_quartiles",
        notes=notes,
    )


MODEL_SPECS = [
    ModelSpec(
        slug="ubm",
        description="Universal Brain Model EEG encoder.",
        loader=_load_ubm,
        checkpoints=[_spec(s) for s in ("xtiny", "tiny", "small", "base")]
        + [_spec("base", random_init=True)],
    )
]
