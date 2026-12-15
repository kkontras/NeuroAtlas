"""Offline AXON integration checks; no pytest or downloaded data required.

    PYTHONPATH=src python run/check_axon.py
    PYTHONPATH=src python run/check_axon.py --checkpoint /path/to/axon

The optional checkpoint folder must already contain config.json and
model.safetensors. All tests use CPU and at most two PyTorch threads.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

os.environ["NEUROATLAS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
from safetensors.torch import save_file

from neuroatlas import _paths
from neuroatlas.benchmarking_helpers.channels.channel_map import load_channel_map
from neuroatlas.extensions.models.axon import MODEL_SPECS
from neuroatlas.extensions.models.backbones import _checkpoint_download as downloads
from neuroatlas.extensions.models.backbones.axon import (
    AXONBackbone, _load_encoder_state, _resolve_channels,
    describe_channel_mapping,
)
from neuroatlas.extensions.models.backbones.third_party.axon import AXONEncoder
from neuroatlas.selectors import group_of, resolve_models

CONFIG = dict(patch_size=200, patch_stride=180, embed_dim=16, depth=2,
              num_heads=2, ffn_expansion=2, temporal_window=5,
              gate_reduction=4, att_drop_prob=0.0)
REAL_CHECKPOINT = None


def batch(seconds=2.0, rate=100.0, labels=("EEG C3-REF", "C4", "Cz", "EOG")):
    signal = torch.randn(2, len(labels), round(seconds * rate))
    meta = dict(channels=list(labels), sampling_rate=rate,
                epoch_seconds=seconds, unit="uV")
    return dict(signals={"eeg": signal}, label=torch.tensor([0, 1]),
                meta=[copy.deepcopy(meta) for _ in range(2)])


class AXONChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        cls.directory = tempfile.TemporaryDirectory(prefix="axon-check-")
        cls.folder = Path(cls.directory.name)
        cls.state = {f"encoder.{key}": value.contiguous()
                     for key, value in AXONEncoder(**CONFIG).state_dict().items()}
        save_file(cls.state, str(cls.folder / "model.safetensors"))
        (cls.folder / "config.json").write_text(json.dumps({
            **CONFIG, "sfreq": 200.0, "normalize_input": True}))
        cls.spec = replace(MODEL_SPECS[0].checkpoints[0],
                           checkpoint_path=str(cls.folder), embedding_dim=16,
                           expected_epoch_seconds=2.0)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def setUp(self):
        self.wrapper = AXONBackbone(self.spec)

    def test_pooling_resampling_and_units(self):
        data = batch()
        data["signals"]["eeg"][:, 2] = 0
        x, positions = self.wrapper._prepare_input(data)
        self.assertEqual(tuple(x.shape), (2, 2, 400))
        self.assertEqual(tuple(positions.shape), (2, 3))
        torch.testing.assert_close(x.mean(-1), torch.zeros(2, 2), atol=1e-6, rtol=0)
        torch.testing.assert_close(x.std(-1), torch.ones(2, 2), atol=1e-6, rtol=0)
        pooled = self.wrapper.extract_embeddings(data)
        tokens = self.wrapper.extract_embeddings_perpatch(data)
        self.assertEqual(tokens.shape, (2, 4, 16))
        self.assertEqual(pooled.shape, (2, 16))
        self.assertTrue(np.isfinite(pooled).all())
        np.testing.assert_allclose(pooled, tokens.mean(1), atol=1e-6, rtol=1e-5)
        volts = copy.deepcopy(data)
        volts["signals"]["eeg"] *= 1e-6
        for item in volts["meta"]:
            item["unit"] = "V"
        np.testing.assert_allclose(pooled, self.wrapper.extract_embeddings(volts),
                                   atol=2e-5, rtol=2e-5)

    def test_positions_aliases_and_bipolar(self):
        import mne
        names = mne.channels.get_builtin_montages()
        standard = "standard_1005" if "standard_1005" in names else "colin27_1005"
        montage = mne.channels.make_standard_montage(standard)
        montage.apply_trans(mne.channels.compute_native_head_t(montage))
        expected = np.asarray(montage.get_positions()["ch_pos"]["C3"], np.float32) * 100
        kept, positions, dropped = _resolve_channels(["EEG c3-REF", "C4", "C3-C4", "EOG"])
        self.assertEqual(kept, [0, 1, 2])
        self.assertEqual(len(dropped), 1)
        np.testing.assert_array_equal(positions[0], expected)
        np.testing.assert_allclose(positions[2], positions[:2].mean(0))
        _, aliases, _ = _resolve_channels(["T3", "T7", "E1"])
        np.testing.assert_allclose(aliases[0], aliases[1], atol=1e-5)
        mapping = describe_channel_mapping(["C3", "C3-C4", "EOG"])
        self.assertEqual([s.status for s in mapping.slots], ["filled", "approx"])
        with self.assertRaises(ValueError):
            _resolve_channels(["unknown", "EOG"])

    def test_channel_permutation(self):
        data = batch(seconds=8.0, rate=200.0, labels=("C3", "C4", "Fz"))
        expected = self.wrapper.extract_embeddings(data)
        data["signals"]["eeg"] = data["signals"]["eeg"][:, [2, 0, 1]]
        for item in data["meta"]:
            item["channels"] = ["Fz", "C3", "C4"]
        np.testing.assert_allclose(expected, self.wrapper.extract_embeddings(data),
                                   atol=2e-5, rtol=2e-5)

    def test_short_and_long_windows(self):
        for seconds in (1.0, 3.5, 10.0, 30.0):
            with self.subTest(seconds=seconds):
                data = batch(seconds=seconds, rate=200.0, labels=("C3",))
                tokens = self.wrapper.extract_embeddings_perpatch(data)
                patches = (round(seconds * 200) - 200) // 180 + 1
                self.assertEqual(tokens.shape, (2, patches, 16))
                self.assertTrue(np.isfinite(tokens).all())

    def test_gradient_path(self):
        features = self.wrapper.forward_features(batch(labels=("C3", "C4")))
        features.square().sum().backward()
        gradient = self.wrapper.model.patch_embed.weight.grad
        self.assertIsNotNone(gradient)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(), 0)

    def test_bad_inputs_fail(self):
        for kind in ("nan", "inf", "zero", "short", "duration", "channels",
                     "rate", "mixed_unit", "missing_rate", "missing_channels"):
            with self.subTest(kind=kind):
                data = batch(labels=("C3", "C4"))
                if kind in ("nan", "inf"):
                    data["signals"]["eeg"][0, 0, 0] = float(kind)
                elif kind == "zero":
                    data["signals"]["eeg"].zero_()
                elif kind == "short":
                    data = batch(seconds=0.5, labels=("C3",))
                elif kind == "duration":
                    data["signals"]["eeg"] = data["signals"]["eeg"][..., :-10]
                elif kind == "channels":
                    data["meta"][1]["channels"] = ["C4", "C3"]
                elif kind == "rate":
                    data["meta"][0]["sampling_rate"] = 0
                elif kind == "mixed_unit":
                    del data["meta"][0]["unit"]
                    data["meta"][1]["unit"] = "V"
                elif kind == "missing_rate":
                    del data["meta"][1]["sampling_rate"]
                elif kind == "missing_channels":
                    del data["meta"][1]["channels"]
                with self.assertRaises(ValueError):
                    self.wrapper.extract_embeddings(data)

    def test_strict_loading(self):
        model = AXONEncoder(**CONFIG)
        missing = dict(self.state)
        del missing["encoder.patch_embed.weight"]
        with self.assertRaises(RuntimeError):
            _load_encoder_state(model, missing)
        with self.assertRaises(RuntimeError):
            _load_encoder_state(model, {**self.state, "unexpected": torch.zeros(1)})
        report = _load_encoder_state(model, {**self.state, "final_layer.weight": torch.zeros(1)})
        self.assertEqual(report["ignored_head_keys"], ["final_layer.weight"])

    def test_registry_and_all_channel_maps(self):
        self.assertEqual(resolve_models("axon"), ["axon_pretrained"])
        self.assertEqual(group_of("axon"), "other")
        self.assertNotIn("axon_pretrained", resolve_models("all_fm"))
        self.assertIn("axon_pretrained", resolve_models("all"))
        for path in _paths.configs_dir("channel_maps").glob("*.yaml"):
            with self.subTest(dataset=path.stem):
                cmap = load_channel_map(path.stem)
                self.assertTrue(cmap.has_entry("axon"))
                if cmap.is_skip("axon"):
                    self.assertEqual(path.stem, "bonn")
                else:
                    names = list(cmap.mapping_for("axon").values())
                    _, _, dropped = _resolve_channels(names)
                    self.assertEqual(dropped, [])

    def test_download_pin_and_offline_failure(self):
        settings = downloads.HUB_FOLDERS[downloads.AXON_REPO]
        self.assertEqual(settings.max_workers, 1)
        with patch("huggingface_hub.snapshot_download") as fetch:
            downloads._download_hub_checkpoint_folder(
                self.folder, downloads.AXON_REPO, settings, None)
        self.assertEqual(fetch.call_args.kwargs["revision"], downloads.AXON_REVISION)
        self.assertEqual(fetch.call_args.kwargs["max_workers"], 1)
        with self.assertRaises(FileNotFoundError):
            downloads.ensure_checkpoint(self.folder / "missing", "huggingface",
                                        downloads.AXON_REPO, "axon_pretrained")

    def test_real_checkpoint(self):
        if REAL_CHECKPOINT is None:
            self.skipTest("pass --checkpoint to check existing released weights")
        spec = replace(MODEL_SPECS[0].checkpoints[0], checkpoint_path=str(REAL_CHECKPOINT))
        wrapper = AXONBackbone(spec)
        for seconds, labels in ((1.0, ("C3",)), (4.0, ("C3", "C4", "Cz")),
                                (10.0, ("Fp1-F7", "F7-T3")), (30.0, ("C3-A2", "C4-A1"))):
            with self.subTest(seconds=seconds):
                data = batch(seconds=seconds, rate=200.0, labels=labels)
                result = wrapper.extract_embeddings(data)
                self.assertEqual(result.shape, (2, 512))
                self.assertTrue(np.isfinite(result).all())
        print("Real checkpoint:", wrapper._load_report,
              "parameters:", sum(p.numel() for p in wrapper.model.parameters()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    REAL_CHECKPOINT = args.checkpoint
    unittest.main(argv=[__file__], verbosity=2)
