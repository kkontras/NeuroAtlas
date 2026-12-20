"""The Universal Brain Model's EEG encoder, served over a pipe.

This module runs in the environment where ``universal-brain`` is installed
(Python >= 3.12, numpy >= 2.1, torch >= 2.10), which cannot share NeuroAtlas's
own. It imports nothing from NeuroAtlas: ``backbones/ubm.py`` starts it as
``<ubm python> -I ubm_worker.py --size SIZE [...]`` and exchanges ``.npz``
frames with it (an 8-byte little-endian length, then the bytes). Log lines go to
stderr.

First frame out: ``{device, info}``. Then, per request::

    in : x (B, C, T) float32, sfreq, channels (C,), keys (B,), pooling
    out: emb (B, D) for pooling "mean", (B, N, D) for "per_patch", and norm;
         or error

``keys`` names the recording each window comes from.

Preprocessing follows the encoder's own EEG recipe (universal_brain
``configs/eeg.yaml``): a 50 and 60 Hz notch with harmonics, a 0.1-75 Hz band,
200 Hz, then scikit-learn's RobustScaler per channel over the whole recording
(median and interquartile range), clamped to +-20. The filters run on each
window (notch and a 75 Hz low-pass with MNE's default FIR filters, the window's
mean removed in place of the 0.1 Hz high-pass, then resampling), and the
recording's quartiles come from a first pass over the dataset:

``--collect PATH``
    loads no model. For each recording and channel it keeps a uniform random
    sample of up to 40,000 filtered values (400 per window) and, when its input
    closes, writes their 25th, 50th and 75th percentiles to PATH (JSON). The
    embeddings it returns are zeros.
``--statistics PATH``
    scales each window by its recording's ``(x - median) / IQR`` from such a
    file. A window whose recording is not in the file is an error.
neither
    scales each window by its own quartiles.

Electrode positions: MNE's colin27_1005 montage in the head frame, moved to
MNI305 (metres) as neuralset's ``ChannelPositions(coord_frame="mni")`` does. A
bipolar name takes its first electrode; T3/T4/T5/T6 are read as T7/T8/P7/P8.
Channels without a position are left out. A channel that is all zero in a
window (absent from its recording) gets the invalid position, which the
encoder masks, and the mean pools the valid tokens only.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import struct
import sys
import traceback

import numpy as np


def log(*a):
    print("[ubm]", *a, file=sys.stderr, flush=True)


def read_frame(stream):
    head = stream.read(8)
    if len(head) < 8:
        return None
    (n,) = struct.unpack("<Q", head)
    data = stream.read(n)
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def write_frame(stream, **arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    payload = buf.getvalue()
    stream.write(struct.pack("<Q", len(payload)) + payload)
    stream.flush()


_ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
INVALID = -0.1  # neuralset's ChannelPositions.INVALID_VALUE: the encoder masks it
RESERVOIR = 40000
SAMPLES_PER_WINDOW = 400
DIMS = {"xtiny": 128, "tiny": 192, "small": 384, "base": 768}


def position_table():
    import mne
    from neuralset.extractors.channels import fsaverage_head_to_mni

    names = mne.channels.get_builtin_montages()
    montage = mne.channels.make_standard_montage("colin27_1005" if "colin27_1005" in names else "standard_1005")
    trans = fsaverage_head_to_mni() @ mne.channels.compute_native_head_t(montage)["trans"]
    table = {}
    for name, pos in montage.get_positions()["ch_pos"].items():
        if not np.all(pos == 0):
            table[name.upper()] = mne.transforms.apply_trans(trans, pos)
    return table


def lookup(table, name: str):
    n = name.strip()
    for prefix in ("EEG ", "EEG"):
        if n.upper().startswith(prefix) and n[len(prefix):].strip():
            n = n[len(prefix):].strip()
            break
    first = n.split("-")[0].strip().upper()
    for cand in (n.upper(), first, _ALIASES.get(first, "")):
        if cand and cand in table:
            return table[cand]
    return None


def _notch(x, fs):
    import mne

    nyq = fs / 2.0
    # neuralset's rule: every 50 and 60 Hz harmonic whose stop band lies below Nyquist
    freqs = sorted({float(f) for base in (50.0, 60.0) for f in np.arange(base, min(nyq, 301.0), base)
                    if f * 1.0025 + 0.5 < nyq})
    return mne.filter.notch_filter(x, fs, freqs, verbose=False) if freqs else x


def _resample(x, fs):
    import mne

    return x if abs(fs - 200.0) <= 1e-6 else mne.filter.resample(x, up=200.0, down=fs, verbose=False)


def filter_window(x: np.ndarray, fs: float) -> np.ndarray:
    """Notch, 75 Hz low-pass, the window's mean removed, 200 Hz."""
    import mne

    x = _notch(x, fs)
    if 75.0 < fs / 2.0 - 1.0:
        x = mne.filter.filter_data(x, fs, None, 75.0, verbose=False)
    x = x - x.mean(axis=-1, keepdims=True)
    return _resample(x, fs)


class Collector:
    """A uniform random sample (reservoir sampling) of each recording's filtered
    values, per channel."""

    def __init__(self, path: str, seed: int = 0):
        self.path = path
        self.rng = np.random.default_rng(seed)
        self.pool: dict[str, dict[str, np.ndarray]] = {}
        self.seen: dict[str, dict[str, int]] = {}
        self.windows = 0

    def add(self, key: str, ch: str, values: np.ndarray):
        pool = self.pool.setdefault(key, {})
        seen = self.seen.setdefault(key, {})
        n0 = seen.get(ch, 0)
        buf = pool.get(ch, np.empty(0, dtype=np.float32))
        values = values.astype(np.float32)
        room = RESERVOIR - buf.size
        if room > 0:
            take = values[:room]
            buf = np.concatenate([buf, take])
            values = values[room:]
            n0 += take.size
        if values.size:
            idx = n0 + np.arange(values.size)  # position of each new value in the stream
            j = (self.rng.random(values.size) * (idx + 1)).astype(np.int64)
            keep = j < RESERVOIR
            buf[j[keep]] = values[keep]
            n0 += values.size
        pool[ch] = buf
        seen[ch] = n0

    def write(self):
        out = {}
        for key, chans in self.pool.items():
            out[key] = {}
            for ch, buf in chans.items():
                q25, q50, q75 = np.percentile(buf.astype(np.float64), [25, 50, 75])
                out[key][ch] = [float(q25), float(q50), float(q75), int(self.seen[key][ch])]
        tmp = self.path + ".part"
        with open(tmp, "w") as f:
            json.dump({"version": 1, "reservoir": RESERVOIR, "windows": self.windows, "stats": out}, f)
        os.replace(tmp, self.path)
        log(f"wrote the statistics of {len(out)} recordings ({self.windows} windows) to {self.path}")


def _scale_by_statistics(x, valid, keys, names, stats):
    for b in range(x.shape[0]):
        rec = stats.get(keys[b]) if keys[b] else None
        if rec is None and keys[b] and not valid[b].any():
            # a recording with no signal at all has no statistics: every channel is absent
            x[b] = 0.0
            continue
        if rec is None:
            raise KeyError(f"no statistics for recording {keys[b]!r}")
        for c, name in enumerate(names):
            if not valid[b, c]:
                x[b, c] = 0.0
                continue
            s = rec.get(name)
            if s is None:
                # two readers of one dataset may order its channels differently:
                # match by name when exactly one entry has it
                bare = name.split(":", 1)[-1]
                hits = [v for k2, v in rec.items() if k2.split(":", 1)[-1] == bare]
                s = hits[0] if len(hits) == 1 else None
            if s is None:
                raise KeyError(f"no statistics for channel {name!r} of recording {keys[b]!r}")
            q25, q50, q75 = s[0], s[1], s[2]
            if not q75 > q25:  # flat over the whole recording: absent
                valid[b, c] = False
                x[b, c] = 0.0
                continue
            x[b, c] = (x[b, c] - q50) / (q75 - q25)


def _scale_by_window(x, valid):
    q25, q50, q75 = np.percentile(x, [25, 50, 75], axis=-1, keepdims=True)
    iqr = q75 - q25
    flat = (iqr[..., 0] <= 0)
    valid &= ~flat
    x = (x - q50) / np.where(iqr > 0, iqr, 1.0)
    x[~valid] = 0.0
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True, choices=sorted(DIMS))
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--seed", type=int, default=33)
    ap.add_argument("--collect", metavar="PATH")
    ap.add_argument("--statistics", metavar="PATH")
    args = ap.parse_args()

    collector, stats = None, None
    if args.collect:
        collector = Collector(args.collect)
        mode = "collect"
    elif args.statistics:
        with open(args.statistics) as f:
            stats = json.load(f)["stats"]
        mode = "recording"
    else:
        mode = "window"

    import torch

    table = position_table()
    if collector is not None:  # no model: only the filters run
        enc, dev = None, "cpu"
        info = {"size": args.size, "scaling": mode}
    else:
        from importlib.metadata import version as _version

        from universal_brain.checkpoints import on_device, resolve
        from neuraltrain.pretrain import encoder as E

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        ckpt, _ = resolve(args.size)
        enc = E.load_encoder(ckpt, None, load_weights=not args.random_init,
                             random_init_seed=args.seed, device="eeg")
        enc = on_device(enc, progress=False)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        enc.to(dev).eval()
        info = {"size": args.size, "random_init": args.random_init, "checkpoint": str(ckpt),
                "scaling": mode, "torch": torch.__version__,
                "universal_brain": _version("universal-brain"),
                "params": int(sum(p.numel() for p in enc.parameters()))}
    log("ready", info, "device", dev)

    out = sys.stdout.buffer
    write_frame(out, device=np.array(dev), info=np.array(json.dumps(info)))
    logged = False
    try:
        while True:
            req = read_frame(sys.stdin.buffer)
            if req is None:
                break
            try:
                x = req["x"].astype(np.float64)
                fs = float(req["sfreq"])
                channels = [str(c) for c in req["channels"]]
                keys = [str(k) for k in req["keys"]]
                placed = [(i, lookup(table, n)) for i, n in enumerate(channels)]
                keep = [i for i, p in placed if p is not None]
                dropped = [channels[i] for i, p in placed if p is None]
                per_patch = str(req["pooling"]) == "per_patch"

                if keep:
                    base_pos = np.stack([placed[i][1] for i in keep])
                else:  # no channel placed: every channel "unknown" (0), as neuralset does
                    keep = list(range(len(channels)))
                    base_pos = np.zeros((len(keep), 3))
                names = [f"{i}:{channels[i]}" for i in keep]
                x = x[:, keep]
                valid = np.abs(x).max(axis=-1) > 0  # (B, C): all zero = absent from the recording
                x = filter_window(x, fs)
                if collector is not None:
                    T = x.shape[-1]
                    for b in range(x.shape[0]):
                        if not keys[b]:
                            raise ValueError("a window without a recording key")
                        idx = collector.rng.choice(T, size=min(T, SAMPLES_PER_WINDOW), replace=False)
                        for c, name in enumerate(names):
                            if valid[b, c]:
                                collector.add(keys[b], name, x[b, c, idx])
                    collector.windows += x.shape[0]
                elif stats is not None:
                    _scale_by_statistics(x, valid, keys, names, stats)
                    x = np.clip(x, -20.0, 20.0)
                else:
                    x = np.clip(_scale_by_window(x, valid), -20.0, 20.0)
                known = 0.0 if np.all(base_pos == 0) else 1.0  # unknown montage: zeros, not invalid
                pos = np.where(valid[..., None], base_pos[None] * known, INVALID)

                if collector is not None:
                    D = DIMS[args.size]
                    n_tok = x.shape[1] * -(-x.shape[-1] // 100)
                    emb = np.zeros((x.shape[0], n_tok, D) if per_patch else (x.shape[0], D), dtype=np.float32)
                else:
                    xt = torch.from_numpy(x.astype(np.float32))
                    pt = torch.from_numpy(pos.astype(np.float32))
                    with torch.no_grad():
                        tokens = enc(x=xt.to(dev), channel_positions=pt.to(dev)).float().cpu()
                    if per_patch:
                        emb = tokens.numpy()
                    else:
                        ok = tokens.abs().sum(-1) > 0  # masked channels give zero tokens
                        emb = ((tokens * ok[..., None]).sum(1) / ok.sum(1, keepdim=True).clamp(min=1)).numpy()
                if not logged:
                    logged = True
                    log(f"first batch: x_in={tuple(req['x'].shape)} fs={fs} -> x={tuple(x.shape)} "
                        f"scaling={mode} kept={[channels[i] for i in keep]} dropped={dropped} "
                        f"key0={keys[0]!r} valid_frac={valid.mean():.3f} emb={emb.shape}")
                write_frame(out, emb=emb, norm=np.array(mode))
            except Exception as exc:  # report it and keep serving
                log(traceback.format_exc())
                write_frame(out, error=np.array(f"{type(exc).__name__}: {exc}"))
    finally:
        if collector is not None:
            collector.write()


if __name__ == "__main__":
    main()
