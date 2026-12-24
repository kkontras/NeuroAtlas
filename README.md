<h1 align="center">NeuroAtlas: Benchmarking Foundation Models for<br>Clinical EEG and Brain-Computer Interfaces</h1>

<p align="center">
Konstantinos Kontras<sup>1,2,*</sup>, Trui Osselaer<sup>1,*</sup>, Stylianos G. Mouslech<sup>1,*</sup>,
Angeliki-Ilektra Karaiskou<sup>1,*</sup>, Guido Gagliardi<sup>1,*</sup>, Thomas Strypsteen<sup>1,*</sup>,
Mohammad Hossein Badiei<sup>1</sup>, Anku Rani<sup>2</sup>, Maarten Vanmarcke<sup>1</sup>,
Miguel Bhagubai<sup>1</sup>, Chanakya Ekbote<sup>2</sup>, Jaedong Hwang<sup>2</sup>,
Christos Chatzichristos<sup>1</sup>, Paul Pu Liang<sup>2</sup>, Maarten De Vos<sup>1</sup>
<br>
<sup>1</sup>KU Leuven &nbsp; <sup>2</sup>MIT &nbsp; <sup>*</sup>Equal contribution
</p>

<p align="center"><b>NeurIPS 2026, Evaluations & Datasets Track</b></p>

<p align="center">
<a href="https://arxiv.org/abs/2605.14698"><img src="https://img.shields.io/badge/arXiv-2605.14698-b31b1b.svg" alt="arXiv"></a>
<a href="https://pypi.org/project/neuroatlas-bench/"><img src="https://img.shields.io/pypi/v/neuroatlas-bench.svg" alt="PyPI"></a>
<a href="https://pypi.org/project/neuroatlas-bench/"><img src="https://img.shields.io/pypi/pyversions/neuroatlas-bench.svg" alt="Python"></a>
<a href="https://kkontras.github.io/NeuroAtlas/"><img src="https://img.shields.io/badge/docs-online-blue.svg" alt="Documentation"></a>
<a href="https://github.com/kkontras/NeuroAtlas/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
</p>

<p align="center">
<a href="https://arxiv.org/abs/2605.14698">Paper</a> |
<a href="https://kkontras.github.io/NeuroAtlas/">Documentation</a> |
<a href="https://kkontras.github.io/writing/neuroatlas-ubm/">Blog: UBM on NeuroAtlas</a> |
<a href="#citation">Citation</a>
</p>

![NeuroAtlas overview](https://raw.githubusercontent.com/kkontras/NeuroAtlas/main/docs/figures/neuroatlas_overview.png)

## Updates

- **2026-12-24, blog post:** [How universal is the Universal Brain Model?](https://kkontras.github.io/writing/neuroatlas-ubm/) runs Meta's UBM through NeuroAtlas next to the models from the paper and MIND-EEG.
- **2026-12-24, v0.2.0:** three more EEG foundation models, each with a random-weight copy: Meta's Universal Brain Model (UBM; xtiny, tiny, small, base), MIND-EEG (tiny, small, base, large) and AXON. Also eleven dataset reader and cache fixes.
- **2026-10-09, v0.1.1:** first release on PyPI (`pip install neuroatlas-bench`).

## Abstract

Foundation models (FMs) promise to extract unified representations that generalize across
downstream tasks. They have emerged across fields including electroencephalography (EEG), but it
is less clear how effective they are in this particular field. Published evaluations differ in
datasets, in the EEG-specific preprocessing that might influence reported results, and in the
reported metrics frequently obscuring the clinical relevance in EEG. We introduce NeuroAtlas, the
largest EEG benchmark to date: 42 datasets and ∼260k hours covering clinical EEG (epilepsy, sleep
medicine, brain age estimation) and brain-computer interfaces, and include multiple datasets per
task along with bespoke clinical evaluation metrics. Besides evaluating EEG-FMs with respect to
supervised baselines, we present results from generic time-series FMs. We report three findings.
First, EEG-specific FMs do not consistently outperform time-series FMs which have neither
EEG-focused architectures nor been pretrained on EEG. Second, standard machine learning metrics
are insufficient to assess clinical utility: Thus, we thoroughly evaluate more appropriate
measures such as the quality of event-level decision-making, hypnogram-derived features, and the
brain-age gap in the domains of epilepsy, sleep and brain age respectively. Third, model rankings
and performance can vary substantially within domains. We conclude that pretrained models perform
largely on par, with only narrow advantages for a few, and that current FMs do not yet deliver on
the promise of an out-of-the-box unified EEG model. NeuroAtlas exposes this gap and provides the
datasets and metrics for the next generation of unified EEG-FMs.

## Overview

This repository contains the code to run the NeuroAtlas benchmark. It is installed as a Python
package that provides the `neuroatlas` command. The command downloads datasets and model weights,
extracts embeddings with a frozen backbone, trains the probes on the paper's folds and reports
the results.

The benchmark has 12 tasks across four domains, 42 datasets and 49 model checkpoints. The models
fall into four groups: EEG foundation models, time-series foundation models, supervised
baselines, and randomly initialized baselines.

## Installation

```bash
pip install neuroatlas-bench
```

NeuroAtlas requires Python 3.10 or newer and runs on Linux. The install takes about 5 minutes and
6.5 GB of disk space. The command and the Python import are both `neuroatlas`. To install exactly
the package versions used in the paper, add
`-c https://raw.githubusercontent.com/kkontras/NeuroAtlas/v0.2.0/requirements-fm.txt`.

Some models and datasets need extra packages:

```bash
# BCI datasets (MOABB)
pip install "neuroatlas-bench[bci]"
pip install --no-deps "moabb==1.2.0"

# Chronos and MOMENT
pip install "neuroatlas-bench[ts]"
pip install --no-deps "momentfm==0.1.4"
```

Moirai needs an older PyTorch and has its own environment, described in `requirements-tsfm.txt`.
The Universal Brain Model (UBM) needs Python 3.12 and also runs from an environment of its own:
install `universal-brain` there and point `neuroatlas config set ubm_python` at its Python.

The default PyTorch build needs a GPU with compute capability 7.5 or higher and a CUDA 13 driver.
On older hardware, install a CUDA 12 build of PyTorch first. The probes themselves run on the CPU.

To work on the code, or to run `run/default_runs.sh` and the notebook in `reproduction/`, install
from a clone instead:

```bash
git clone https://github.com/kkontras/NeuroAtlas.git
cd NeuroAtlas
pip install -e . -c requirements-fm.txt
```

Note that the package on PyPI called `neuroatlas` is unrelated to this project.

## Quick start

Choose a project folder. Data, cache, results and model weights go into sub-folders of it:

```bash
neuroatlas config init ~/neuroatlas
```

To keep one of them elsewhere, add for example `--data-root /path/to/datasets`.

Download Sleep-EDF and the BIOT weights, then run sleep staging:

```bash
neuroatlas data download sleep_edf_expanded --mirror aws
neuroatlas models download biot_pretrained

neuroatlas check sleep_stage -m biot_pretrained          # quick test on one batch
neuroatlas run sleep_stage -m biot_pretrained --debug    # fold 0 only
neuroatlas run sleep_stage -m biot_pretrained            # all folds
neuroatlas results sleep_stage
```

See the [walkthrough](https://kkontras.github.io/NeuroAtlas/getting-started/walkthrough/) for a full example with the expected output.

## Running a benchmark

Every benchmark runs the same way:

```bash
neuroatlas show epilepsy                          # description, datasets and commands
neuroatlas run epilepsy -m cbramod_pretrained     # its default dataset (Siena)
neuroatlas run epilepsy -m all_fm --dataset full  # all EEG FMs on all datasets you have
neuroatlas results epilepsy
```

`neuroatlas list benchmarks` lists all twelve, and `neuroatlas show <benchmark>` describes one.

To run many jobs on a cluster, `neuroatlas submit` writes one HTCondor or SLURM job per dataset
and model. `run/default_runs.sh` lists every experiment in the paper.

## Data

Each dataset has its own folder in the data folder (`~/neuroatlas/data/<dataset>` with the setup
above). Run `neuroatlas data status` to see which datasets you have and how to get the others.

| Access | Datasets |
|---|---|
| Open, downloaded with `neuroatlas data download` | Sleep-EDF Expanded, HMC, UCDDB, DOD, Siena, CHB-MIT, Helsinki Neonatal, Bonn, EEGMat, ArithmeticTask, 14 MOABB BCI datasets |
| [NSRR](https://sleepdata.org) account, then `neuroatlas config token nsrr` | CFS, HomePAP, MESA, MrOS, SHHS, STAGES, WSC |
| Request from the data owners | DCSM, ISRUC, MASS, PhysioNet 2026, NMT, EPILEPSIAE, TUSZ, TUAB, DREAMER |
| Available from the authors | SeizeIT1, SeizeIT2 |

If you already have a dataset, point to it with `neuroatlas config set <dataset>.data_root DIR`.
To test the setup before a large download, `neuroatlas data download <dataset> --first 5`
downloads only the first five recordings.

## Models

| Group | Selector | Models |
|---|---|---|
| EEG foundation models | `all_fm` | BIOT, CBraMod, EEGPT, LaBraM, Neuro-GPT, NeuroLM, NeuroRVQ, REVE, SleepFM, ST-EEGFormer (S/B/L), UBM (xtiny/tiny/small/base) |
| Time-series foundation models | `all_ts` | Chronos-T5 (T/S/B/L), Moirai (S/B/L), MOMENT (S/B/L) |
| Supervised baselines | `all_supervised` | CoRe-Sleep, SleepTransformer, SleePyCo, DeepSOZ-HEM, Seizure-Transformer, EEGNet (12 checkpoints) |
| Other models (not in the paper) | `other` | MIND-EEG (T/S/B/L), AXON |
| Random initialization | `all_random` | AXON, CBraMod, MIND-EEG base, REVE, UBM base |

Download weights with `neuroatlas models download <model>` and list all checkpoints with
`neuroatlas list models`. Each benchmark leaves out the models that do not apply to it.

## Repository structure

```
src/neuroatlas/
├── cli/                    command-line interface
├── benchmarking_helpers/   runner, embedding cache, probes, channel maps
├── entrypoints/            embed, probe and hypnogram steps
├── extensions/
│   ├── datasets/           dataset readers
│   ├── models/backbones/   model wrappers
│   └── tasks/              probe tasks
└── configs/                benchmarks, datasets, channel maps, folds, task settings
run/default_runs.sh         all experiments in the paper
docs/                       user guide, walkthrough, command reference
reproduction/               step-by-step notebook of the pipeline
```

## License

The code is released under the MIT license (see [LICENSE](https://github.com/kkontras/NeuroAtlas/blob/main/LICENSE)). The vendored
Seizure-Transformer code (MIT) and MOABB readers (BSD-3-Clause) keep their original licenses.
DeepSOZ-HEM is GPL-3.0 and is not included; `neuroatlas models download deepsoz_hem_pretrained`
fetches it from the [original repository](https://github.com/amruth-sn/deepsoz-hem). Each dataset
is subject to its own license and terms of use.

## Citation

```bibtex
@inproceedings{kontras2026neuroatlas,
  title   = {NeuroAtlas: Benchmarking Foundation Models for Clinical EEG and Brain-Computer Interfaces},
  author  = {Kontras, Konstantinos and Osselaer, Trui and Mouslech, Stylianos G. and
             Karaiskou, Angeliki-Ilektra and Gagliardi, Guido and Strypsteen, Thomas and
             Badiei, Mohammad Hossein and Rani, Anku and Vanmarcke, Maarten and
             Bhagubai, Miguel and Ekbote, Chanakya and Hwang, Jaedong and
             Chatzichristos, Christos and Liang, Paul Pu and De Vos, Maarten},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS), Evaluations \& Datasets Track},
  year    = {2026},
  eprint  = {2605.14698},
  archivePrefix = {arXiv}
}
```

## Contact

For questions, contact Konstantinos Kontras (konstantinos.kontras@kuleuven.be) or open an
[issue](https://github.com/kkontras/NeuroAtlas/issues).
