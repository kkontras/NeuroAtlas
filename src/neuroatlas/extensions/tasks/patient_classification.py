from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from neuroatlas.benchmarking_helpers import BenchmarkResult, TaskSpec
from neuroatlas.benchmarking_helpers.probes.probe import train_probe
from neuroatlas.benchmarking_helpers.runtime.cache import (
    cache_exists,
    load_embedding_payload,
    merge_embedding_chunks,
)
from neuroatlas.extensions.tasks.linear_probe import (
    _embedding_cache_dir,
    _extract_only_result,
    _extract_or_load_embeddings,
)


def _aggregate_subjects(payload, aggregation: str):
    features = np.asarray(payload.features)
    labels = np.asarray(payload.labels)
    metadata = list(payload.metadata)
    grouped: Dict[str, Dict[str, Any]] = {}
    for idx, item in enumerate(metadata):
        subject_id = str(item.get("subject_id"))
        grouped.setdefault(subject_id, {"features": [], "label": int(labels[idx]), "stages": []})
        grouped[subject_id]["features"].append(features[idx])
        grouped[subject_id]["stages"].append(item.get("sleep_stage"))

    rows: List[np.ndarray] = []
    y: List[int] = []
    subjects: List[str] = []
    for subject_id in sorted(grouped):
        subject = grouped[subject_id]
        subject_features = np.asarray(subject["features"], dtype=np.float32)
        if aggregation == "mean_std":
            row = np.concatenate([subject_features.mean(axis=0), subject_features.std(axis=0)], axis=0)
        else:
            row = subject_features.mean(axis=0)
        rows.append(row.astype(np.float32))
        y.append(int(subject["label"]))
        subjects.append(subject_id)
    return np.stack(rows, axis=0), np.asarray(y, dtype=np.int64), subjects


def _split_payloads(dataset_name: str, checkpoint_spec, datamodule, backbone, cache_root,
                    *, extract_only: bool = False):
    """This fold's train, val and test embeddings, each ``(payload, cache paths)``;
    with *extract_only*, the result of the extraction instead.

    A dataset with a global embedding cache (DOD, ISRUC, PhysioNet 2026) is
    read from it, cut into this fold's splits and relabelled for the task by
    the reader: the cache ``neuroatlas embed`` writes, so a run's embed step
    serves the diagnosis probe. Embeddings cached per split earlier are still
    read when the global cache is absent.
    """
    splits = ("train", "val", "test")
    use_global = (datamodule.supports_global_embedding_cache()
                  and getattr(datamodule, "limit_windows_per_split", None) is None)
    if use_global:
        global_dir = _embedding_cache_dir(cache_root, dataset_name, checkpoint_spec, "all",
                                          datamodule, purpose="global_embeddings")
        per_split = [_embedding_cache_dir(cache_root, dataset_name, checkpoint_spec, name, datamodule)
                     for name in splits]
        if not cache_exists(global_dir) and not merge_embedding_chunks(global_dir) \
                and all(cache_exists(d) for d in per_split):
            use_global = False
    if not use_global:
        loaders = (datamodule.train_dataloader, datamodule.val_dataloader, datamodule.test_dataloader)
        out = [_extract_or_load_embeddings(cache_root, dataset_name, name, checkpoint_spec,
                                           backbone, loader(), datamodule)
               for name, loader in zip(splits, loaders)]
        if extract_only:
            paths = {f"{name}_{k}": v for name, (_, p) in zip(splits, out) for k, v in p.items()}
            return _extract_only_result(dataset_name, checkpoint_spec, datamodule, backbone,
                                        "extracted", paths)
        return out

    if cache_exists(global_dir):
        if extract_only:
            return _extract_only_result(dataset_name, checkpoint_spec, datamodule, backbone,
                                        "already_cached", {"global_cache_dir": str(global_dir)})
        full_payload = load_embedding_payload(global_dir, mmap_mode="r")
        full_paths = {"cache_dir": str(global_dir), "cache_hit": True}
    else:
        full_payload, full_paths = _extract_or_load_embeddings(
            cache_root, dataset_name, "all", checkpoint_spec, backbone,
            datamodule.full_embedding_dataloader(), datamodule,
            cache_purpose="global_embeddings",
        )
        if extract_only:
            return _extract_only_result(dataset_name, checkpoint_spec, datamodule, backbone,
                                        "extracted", {"global_cache_dir": str(global_dir)})
    paths = {f"global_{k}": v for k, v in full_paths.items()}
    split = datamodule.split_global_embedding_payload(full_payload)
    return [(split[name], paths) for name in splits]


def evaluate_patient_classification(
    *,
    dataset_name: str,
    checkpoint_spec,
    datamodule,
    backbone,
    probe_config,
    task_config,
    seeds,
    cache_root,
    probe_dir: Optional[Path] = None,
    extract_only: bool = False,
    **_,
) -> BenchmarkResult:
    aggregation = str(task_config.get("aggregation", "mean"))
    payloads = _split_payloads(dataset_name, checkpoint_spec, datamodule, backbone, cache_root,
                               extract_only=extract_only)
    if isinstance(payloads, BenchmarkResult):
        return payloads
    (train_payload, train_paths), (val_payload, val_paths), (test_payload, test_paths) = payloads

    train_x, train_y, train_subjects = _aggregate_subjects(train_payload, aggregation)
    val_x, val_y, val_subjects = _aggregate_subjects(val_payload, aggregation)
    test_x, test_y, test_subjects = _aggregate_subjects(test_payload, aggregation)

    probe_type = str(probe_config.get("type", "linear"))
    selection_metric = str(probe_config.get("selection_metric", "macro_f1"))
    probe_result = train_probe(
        train_x,
        train_y,
        val_x,
        val_y,
        test_x,
        test_y,
        seeds=list(seeds),
        probe_type=probe_type,
        max_iter=int(probe_config.get("max_iter", 1000)),
        hidden_dims=probe_config.get("hidden_dims"),
        selection_metric=selection_metric,
    )
    if train_paths is val_paths is test_paths:  # the three splits of one global cache
        cache_paths = dict(train_paths)
    else:
        cache_paths = {
            **{f"train_{key}": value for key, value in train_paths.items()},
            **{f"val_{key}": value for key, value in val_paths.items()},
            **{f"test_{key}": value for key, value in test_paths.items()},
        }
    # One row per test subject; the metrics recorded are score() of the
    # fold's saved predictions, which `neuroatlas rescore` recomputes.
    from neuroatlas import predictions as preds
    from neuroatlas.benchmarking_helpers.probes.probe import _higher_is_better

    kept = [s for s, keep in zip(test_subjects, probe_result.test_keep) if keep]
    record = preds.new(
        "patient_classification", dataset_name=dataset_name, checkpoint_spec=checkpoint_spec,
        datamodule=datamodule,
        columns={**preds.probe_columns(probe_result),
                 "subject_id": np.asarray([str(s) for s in kept], dtype=str)},
        info=preds.make_info(
            datamodule=datamodule, checkpoint_spec=checkpoint_spec, probe_config=probe_config,
            task_config=task_config, seeds=seeds, cache_paths=cache_paths,
            fit=preds.probe_fit(probe_result, selection_metric=selection_metric,
                                probe_type=probe_type,
                                higher_is_better=_higher_is_better(selection_metric),
                                hidden_dims=probe_config.get("hidden_dims")),
            score={"aggregation": aggregation, "unit": "subject_id"}))
    metrics, _saved, path = preds.finalize(record, probe_dir, score)
    if path is not None:
        cache_paths["predictions"] = str(path)
    return BenchmarkResult(
        checkpoint_id=checkpoint_spec.identifier,
        dataset_name=dataset_name,
        evaluation_mode="patient_classification_eval",
        metrics=metrics,
        cache_paths=cache_paths,
        metadata={
            **backbone.metadata(),
            **dict(getattr(datamodule, "metadata", {})),
            "task_name": "patient_classification",
            "aggregation": aggregation,
            "mode": getattr(datamodule, "metadata", {}).get("mode", ""),
            "subject_counts": {
                "train": len(train_subjects),
                "val": len(val_subjects),
                "test": len(test_subjects),
            },
        },
    )


def score(pred) -> Dict[str, Any]:
    """Subject-level classification metrics from a fold's saved predictions
    (one row per test subject)."""
    from neuroatlas import predictions as preds

    return preds.score_probe(pred.group(""), pred.fit)[0]


TASK_SPECS = [
    TaskSpec(
        slug="patient_classification",
        description="Subject-level classification from each subject's averaged embeddings "
                    "(diagnosis).",
        evaluator=evaluate_patient_classification,
        score=score,
    )
]
