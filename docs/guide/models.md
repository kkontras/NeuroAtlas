# 3. Models

A model enters a benchmark as a checkpoint, one set of weights. It is never fine-tuned: the
benchmark extracts embeddings with the frozen model and fits a linear probe on them. This chapter
describes the 44 checkpoints from the paper and additional contributions, how to select them, and how to get their
weights.

## 3.1 Groups

The paper's checkpoints fall into four groups. Additional contributions are in `other`.
The selectors below choose each group:

| Alias | Group | Checkpoints | Models |
|---|---|---|---|
| `all_fm` | `eeg_fm` | 12 EEG foundation models | BIOT, CBraMod, EEGPT, LaBraM, Neuro-GPT, NeuroLM, NeuroRVQ, REVE, SleepFM, ST-EEGFormer (S/B/L) |
| `all_ts` | `ts_fm` | 10 general time-series foundation models | Chronos-T5 (T/S/B/L), Moirai (S/B/L), MOMENT (S/B/L) |
| `all_supervised` | `supervised` | 20 models trained with labels on other EEG data | CoRe-Sleep, SleepTransformer, SleePyCo, DeepSOZ-HEM, Seizure-Transformer, EEGNet (12 checkpoints) |
| `all_random` | `baseline` | 2 untrained baselines | CBraMod, REVE |
| `other` | `other` | 1 additional contribution | AXON |
| `all` | | every checkpoint (45) | |

`neuroatlas list models` lists every checkpoint, and `neuroatlas list models all_fm` one group.
For each checkpoint it shows the family and group, where the weights come from, the sampling rate
and window the model was built for, and the size of its embedding. A benchmark cuts its own
windows (30 s epochs for sleep, 10 s windows for epilepsy, the trial for BCI) and resamples them
to each model's rate. `neuroatlas list aliases` lists the aliases.

## 3.2 Selecting checkpoints

`-m` works the same in `run`, `check`, `submit`, `list models` and `models`. Give an alias, a
group, a family, a checkpoint id, or a comma list of them. Prefix a term with `-` to remove it:

```bash
neuroatlas run sleep_stage -m all_fm,-reve
```

A family selects its trained checkpoints, not its untrained baseline. Unknown names are refused
with exit status 2.

## 3.3 Models a benchmark leaves out

Each benchmark declares excluded model families. Those exclusions apply to both the paper's
checkpoints and additional contributions: excluded families are left out of `-m all` and every
alias, and naming one is refused. AXON can be selected explicitly with `-m axon`.

| Benchmark | Left out | Why |
|---|---|---|
| `epilepsy` | `sleep_transformer`, `sleepyco`, `core_sleep` | sleep-staging sequence models that take sequences of 30 s epochs, not 10 s windows |
| `epilepsy` | `eegnetv4` | motor-imagery checkpoints, evaluated on motor imagery only |
| sleep benchmarks and `brain_age` | `eegnetv4` | the same |
| sleep benchmarks and `brain_age` | `deepsoz_hem`, `seizure_transformer` | seizure-detection models, evaluated on epilepsy only |
| BCI benchmarks | `sleep_transformer`, `sleepyco`, `core_sleep` | sleep-staging sequence models |
| BCI benchmarks | `deepsoz_hem`, `seizure_transformer` | seizure-detection models |

`list benchmarks` and `show` list the same exclusions.
`neuroatlas list models --benchmark epilepsy` lists the 26 checkpoints epilepsy evaluates. Naming
a left-out checkpoint fails like this:

```text
$ neuroatlas run epilepsy -m sleepyco_shhs_fold0 --dry-run
error: sleepyco_shhs_fold0 is not part of the epilepsy benchmark (sleepyco: sleep-staging sequence models that take sequences of 30 s epochs, not the benchmark's 10 s windows)
  fix: neuroatlas list models --benchmark epilepsy
```

`embed` and `probe` know nothing about benchmarks. They run whatever `--models` names, which is
why `show` writes the exclusions into each command it prints.

## 3.4 Getting the weights

`models status` shows where each checkpoint's weights come from and whether they are here, and
`models download` fetches the ones that are missing:

```bash
neuroatlas models status all_fm
neuroatlas models download all_fm
```

```text
$ neuroatlas models status all_fm
checkpoint               weights from    state
biot_pretrained          GitHub release  found
cbramod_pretrained       Hugging Face    in Hugging Face cache
...
steegformer_base         GitHub release  downloadable
...
note: 3 checkpoints not here can be downloaded
  fix: neuroatlas models download steegformer_base,steegformer_large,steegformer_small
```

| State | Meaning |
|---|---|
| `found` | The weights are on this machine. |
| `downloadable` | `models download` fetches them. A half-finished download is noted under the row. |
| `in Hugging Face cache` | Already in Hugging Face's local cache. Nothing to download. |
| `manual` | Fetch them by hand. The line under the row says from where. |
| `no weights needed` | An untrained baseline. |
| `package missing` | A Python package the model needs is not installed. The line under the row gives the install command. |

`models status -v` adds the path where each checkpoint is expected.

`models download` shows the bytes as they arrive. It exits with status 1 unless every checkpoint
ends up ready.

```text
$ neuroatlas models download biot_pretrained,cbramod_pretrained,deepsoz_hem_pretrained
downloading 3 checkpoints
[1/3] biot_pretrained: downloading from GitHub release
[1/3] biot_pretrained: downloaded, 14 MB (2s)
[2/3] cbramod_pretrained: downloading from Hugging Face
[2/3] cbramod_pretrained: downloaded, 39 MB (3s)
[3/3] deepsoz_hem_pretrained: downloading from GitHub repository
  GPL-3.0: code and weights are not part of neuroatlas; `models download` fetches them from github.com/amruth-sn/deepsoz-hem at commit a7c13bd
[3/3] deepsoz_hem_pretrained: downloaded, 5.6 MB (1s)
3 checkpoints: 3 ready
```

## 3.5 Notes on some checkpoints

Downloading REVE accepts the REVE Responsible Use License.

EEGPT's upstream share on Figshare works only in a browser, so the weights come from a
bit-identical copy on Hugging Face.

Seizure-Transformer's weights are pulled from the authors' Docker image, without Docker. The
download streams up to 3.4 GB of image layers and keeps the 168 MB model.

DeepSOZ-HEM's code and checkpoint are GPL-3.0, so the package does not include them.
`models download deepsoz_hem_pretrained` fetches `baselines.py`, `deepsoz_fold4.pth_4.tar` and
the upstream `LICENSE` from [github.com/amruth-sn/deepsoz-hem](https://github.com/amruth-sn/deepsoz-hem)
at commit a7c13bd. Each file is checked against its recorded SHA-256 and stored in
`<models root>/foundation/deepsoz_hem/`.

CoRe-Sleep and SleepTransformer are release assets of this repository.


### AXON

[AXON](https://arxiv.org/abs/2609.08788) is an additional EEG foundation-model contribution;
it was not evaluated in the NeuroAtlas paper. Select `axon` or `axon_pretrained` explicitly.
It belongs to `other`, preserving the paper's `all_fm` selection. `all` includes it.

```bash
# On shared proxies: disable Xet's parallel transfers. AXON fetches one file at a time.
export HF_HUB_DISABLE_XET=1
neuroatlas models download axon_pretrained
neuroatlas check sleep_stage -m axon
neuroatlas run sleep_stage -m axon --debug
```

The commands require the benchmark's dataset to be configured and available, as for other
models. No NeuroAtlas performance scores are supplied with this integration.

Weights come from [MannasAI/pratibha-axon](https://huggingface.co/MannasAI/pratibha-axon)
(formerly `MannasAI/axon-eeg`), pinned to revision
`88d3fb40f14b6987b29dda14abcc8a774463f7cd`. The downloader fetches `config.json`,
`model.safetensors` and the model card, with one worker. All encoder tensors must load
strictly; only the unused classification head is discarded. There is no remote code execution.
The encoder implementation is vendored from Braindecode under Apache-2.0 so AXON can run
with NeuroAtlas's existing Braindecode 1.4 dependency. See the bundled `NOTICE` and licenses.

| Input / output | Contract |
|---|---|
| Signal | `(batch, channels, time)`; canonical sampling rate and channel labels in metadata |
| Sampling | Resampled to 200 Hz; windows must contain at least 200 resampled samples |
| Normalization | Per-channel, per-window z-score using sample standard deviation |
| Patches | 200 samples, stride 180; an incomplete trailing patch is discarded |
| Positions | MNE `standard_1005` and `GSN-HydroCel-129`, transformed to head coordinates, in centimetres |
| Channels | Case-insensitive names, EEG prefix, REF/LE/AR suffixes, legacy temporal aliases; bipolar pairs use electrode midpoints |
| Missing channels | All-zero padded channels and channels with unknown positions are dropped and recorded; an empty usable montage raises |
| Tokens | `(batch, channels × patches, 512)` from `extract_embeddings_perpatch` |
| Embedding | Mean over channels and patches, `(batch, 512)` |

Dataset preprocessing supplies bandpass/notch filtering and referencing. The wrapper preserves
that preprocessing and adds unit conversion, resampling, normalization and channel placement.
The existing BCI `labram` format is used (200 Hz, 0.1–75 Hz); this is NeuroAtlas's preprocessing,
not a reproduction of AXON's NeuralBench fine-tuning recipe. Sleep uses the 200 Hz pipeline.
Bonn is skipped because its electrode is unspecified and its nominal `FZ` label is not a
measured anatomical location. Pretraining includes TUEG; potential overlap on TUH-derived
benchmarks must be considered when interpreting scores.

From a source checkout, run the offline integration checks without pytest:

```bash
PYTHONPATH=src python run/check_axon.py
# Also check a previously downloaded checkpoint; this command never downloads:
PYTHONPATH=src python run/check_axon.py --checkpoint /path/to/models/foundation/axon
```

The checks cover channel positions, aliases and bipolar pairs; zero padding; sampling-rate
conversion; unit invariance; pooling; variable durations; gradients; invalid inputs; strict
loading; all shipped channel maps; selector membership; and the pinned serial downloader.
The optional real-checkpoint check exercises 1, 4, 10 and 30 second synthetic windows.

For an encoder parity comparison against a local Braindecode checkout containing
commit `5e9cf693205ec97476f9ec3bc8918178c54966b1`:

```bash
PYTHONPATH=src python run/check_axon_parity.py \
  --checkpoint /path/to/models/foundation/axon \
  --braindecode-source /path/to/braindecode \
  --report axon-parity.json
```

This reads the encoder and its attention/position helpers from that git revision, without
importing or upgrading the installed Braindecode package. On CPU float32, the released
checkpoint matched every token exactly (maximum absolute error 0) on the four synthetic
1/4/10/30-second windows checked with PyTorch 2.12.0, NumPy 1.26.4 and MNE 1.12.1.
This establishes numerical agreement on those inputs, not downstream benchmark accuracy.
