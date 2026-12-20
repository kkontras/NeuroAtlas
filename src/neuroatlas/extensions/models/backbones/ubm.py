"""Universal Brain Model (facebookresearch/universal-brain), EEG encoder.

The ``universal-brain`` package needs Python >= 3.12, numpy >= 2.1 and torch >=
2.10, while NeuroAtlas runs on numpy < 2. So the encoder runs in its own
environment: this backbone starts :mod:`ubm_worker` with that environment's
Python (the ``ubm_python`` setting, see :func:`neuroatlas.config.ubm_python`)
and sends it each batch through a pipe. The worker does the encoder's own
preprocessing and places the channels by their 10-05 names.

The encoder expects every channel scaled by its whole recording's median and
interquartile range. The runner collects those quartiles in a first pass over
the dataset (``CheckpointSpec.recording_statistics``) and hands the file to the
backbone through ``runtime_overrides``:

``recording_statistics_out``
    collect: no model is loaded; the worker samples each recording's filtered
    signal and writes the quartiles to this path when the backbone is closed.
    The embeddings it returns are zeros.
``recording_statistics_file``
    the quartiles to scale each window by.

Without either (``neuroatlas check``, or the backbone loaded by hand), each
window is scaled by its own quartiles.
"""
from __future__ import annotations

import atexit
import collections
import io
import json
import logging
import os
import struct
import subprocess
import threading
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from .base import BenchmarkBackbone
from ._preproc import assert_batch_homogeneity, assert_finite
from neuroatlas.benchmarking_helpers import CheckpointSpec

logger = logging.getLogger(__name__)

WORKER = Path(__file__).with_name("ubm_worker.py")


def _pack(**arrays) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    payload = buf.getvalue()
    return struct.pack("<Q", len(payload)) + payload


class WorkerStopped(RuntimeError):
    pass


def _read_exact(stream, n: int) -> bytes:
    chunks, got = [], 0
    while got < n:
        chunk = stream.read(n - got)
        if not chunk:
            raise WorkerStopped("the UBM worker stopped")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def _unpack(stream) -> dict:
    (n,) = struct.unpack("<Q", _read_exact(stream, 8))
    with np.load(io.BytesIO(_read_exact(stream, n)), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def recording_key(meta: dict) -> str:
    """The recording a window comes from, which its scaling statistics belong
    to: the dataset's recording id where it gives one, else a Bonn clip, else
    the subject (with its session, night, visit or run); "" when none."""
    rid = meta.get("recording_id")
    if rid not in (None, ""):
        return f"r:{rid}"
    if meta.get("clip_idx") is not None:
        return f"c:{meta.get('subset', '')}/{meta['clip_idx']}"
    parts = [str(meta[k]) for k in ("subject_id", "session_id", "night", "visit", "run_id", "run")
             if meta.get(k) not in (None, "")]
    return "s:" + "/".join(parts) if parts else ""


def worker_command(spec: CheckpointSpec) -> List[str]:
    """The command that starts the worker for *spec*."""
    from neuroatlas import config

    python = config.ubm_python()
    if python is None:
        raise FileNotFoundError(
            "the UBM models run in their own Python environment, and none is set: "
            "python3.12 -m venv ~/ubm-env && ~/ubm-env/bin/pip install universal-brain, "
            "then neuroatlas config set ubm_python ~/ubm-env/bin/python")
    if not Path(python).is_file():
        raise FileNotFoundError(f"ubm_python is {python}, which does not exist: "
                                f"neuroatlas config set ubm_python <python of the UBM environment>")
    size = spec.source_reference.rsplit("-", 1)[-1]
    cmd = [str(python), "-I", str(WORKER), "--size", size]
    if spec.source_type == "random_init":
        cmd.append("--random-init")
    overrides = spec.runtime_overrides or {}
    if overrides.get("recording_statistics_out"):
        cmd += ["--collect", str(overrides["recording_statistics_out"])]
    elif overrides.get("recording_statistics_file"):
        cmd += ["--statistics", str(overrides["recording_statistics_file"])]
    return cmd


class UBMBackbone(BenchmarkBackbone):
    # The backbones that load a model, newest last. A run builds a new backbone
    # per fold: the previous one's worker (and its GPU memory) is closed then.
    _live: List["UBMBackbone"] = []

    def __init__(self, spec: CheckpointSpec):
        super().__init__(spec)
        self._spec = spec
        self._cmd = worker_command(spec)
        self.collecting = "--collect" in self._cmd
        # the worker runs with -I; these would point it at this environment
        self._env = {k: v for k, v in os.environ.items()
                     if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
        if not self.collecting:
            for previous in list(UBMBackbone._live):
                previous.close()
            UBMBackbone._live[:] = [self]
        self._proc: Optional[subprocess.Popen] = None
        self._scaling: Optional[str] = None
        atexit.register(self.close)
        self._spawn()

    def _spawn(self) -> None:
        self._proc = subprocess.Popen(self._cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, env=self._env)
        # what the worker prints becomes log lines (-v, --log); the last ones
        # also go into the error when it stops
        self._stderr_tail: collections.deque = collections.deque(maxlen=30)
        threading.Thread(target=self._forward_stderr, args=(self._proc.stderr, self._stderr_tail),
                         daemon=True).start()
        hello = self._receive()
        self.device = str(hello["device"])
        self._worker_info = json.loads(str(hello["info"]))
        logger.info("UBM worker started: %s on %s", self._worker_info, self.device)

    @staticmethod
    def _forward_stderr(stream, tail) -> None:
        for raw in iter(stream.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip()
            if line:
                tail.append(line)
                logger.info("ubm worker: %s", line)

    def _receive(self) -> dict:
        try:
            return _unpack(self._proc.stdout)
        except WorkerStopped:
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            tail = "\n".join(self._stderr_tail)
            raise RuntimeError(f"the UBM worker stopped (exit status {self._proc.returncode})"
                               + (f"; its last messages:\n{tail}" if tail else "")) from None

    def close(self) -> None:
        """Stop the worker. When collecting, it writes the statistics first, which
        can take minutes on a large multichannel cohort."""
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.stdin.close()
            proc.wait(timeout=None if self.collecting else 60)
        except Exception:
            proc.kill()
        if self.collecting and proc.returncode:
            raise RuntimeError(f"the UBM worker failed while writing the statistics "
                               f"(exit status {proc.returncode})")

    def _request(self, batch, pooling: str) -> np.ndarray:
        x = self.require_signal(batch, "eeg", "full_signal")
        if x.ndim == 2:
            x = x.unsqueeze(1)
        x = x.detach().to("cpu", dtype=torch.float32)
        assert_finite(x, where="ubm:input")
        meta = batch.get("meta") or [{}]
        assert_batch_homogeneity(meta, keys=("sampling_rate", "channels"), where="ubm:input")
        m0 = meta[0]
        channels = list(m0.get("channels") or [])
        if len(channels) != x.shape[1]:
            raise ValueError(f"UBM: {len(channels)} channel names for {x.shape[1]} channels")
        sfreq = m0.get("sampling_rate") or m0.get("sfreq")
        if sfreq is None:
            # a window of known length gives the rate, as for REVE
            seconds = m0.get("epoch_seconds") or getattr(self._spec, "expected_epoch_seconds", None)
            if seconds:
                sfreq = x.shape[-1] / float(seconds)
        if sfreq is None:
            raise ValueError("UBM: the batch gives no sampling rate")
        keys = np.array([recording_key(meta[i] if i < len(meta) else {})
                         for i in range(x.shape[0])], dtype=str)

        if self._proc is None or self._proc.poll() is not None:
            self._spawn()
        self._proc.stdin.write(_pack(
            x=x.numpy(),
            sfreq=np.float64(sfreq),
            channels=np.array(channels, dtype=str),
            keys=keys,
            pooling=np.array(pooling),
        ))
        self._proc.stdin.flush()
        out = self._receive()
        if "error" in out:
            raise RuntimeError(f"UBM: {out['error']}")
        self._scaling = str(out.get("norm", ""))
        return out["emb"]

    def extract_embeddings(self, batch) -> np.ndarray:
        return self._request(batch, "mean")

    def extract_embeddings_perpatch(self, batch) -> np.ndarray:
        return self._request(batch, "per_patch")

    def metadata(self):
        return {
            **super().metadata(),
            "device": self.device,
            "weight_source": self.spec.source_type,
            "worker": self._worker_info,
            "scaling": self._scaling,
            "embedding_reduction": "mean_over_tokens",
        }
