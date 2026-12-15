"""Compare real AXON tokens with the pinned Braindecode source, offline.

Requires an existing checkpoint folder and a local Braindecode git checkout
containing the pinned source revision. Only the encoder and its two attention/position
helpers are evaluated, avoiding a dependency upgrade in NeuroAtlas.
"""
import argparse
import ast
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["NEUROATLAS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"
import json
import math
import subprocess
from pathlib import Path
from typing import Optional
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from dataclasses import replace
from neuroatlas.extensions.models.axon import MODEL_SPECS
from neuroatlas.extensions.models.backbones.axon import AXONBackbone

revision = '5e9cf693205ec97476f9ec3bc8918178c54966b1'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--braindecode-source", type=Path, required=True)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--report", type=Path)
args = parser.parse_args()
repo = str(args.braindecode_source)

def definitions(path, names, namespace):
    source = subprocess.check_output(['git', '-C', repo, 'show', f'{revision}:{path}'], text=True)
    tree = ast.parse(source)
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, 'exec'), namespace)

namespace = dict(torch=torch, F=F, nn=nn, math=math, Tensor=Tensor, Optional=Optional)
definitions('braindecode/functional/attention.py', ['_sdpa_math_dropout', 'scaled_dot_product_attention'], namespace)
definitions('braindecode/functional/functions.py', ['sinusoidal_positional_encoding'], namespace)
definitions('braindecode/models/axon.py', ['_AXONEncoder', '_TokenGate', '_GatedFeedForward', '_AxisAttention', '_AXONBlock'], namespace)

torch.set_num_threads(2)
torch.manual_seed(17)
spec = replace(MODEL_SPECS[0].checkpoints[0], checkpoint_path=str(args.checkpoint))
wrapper = AXONBackbone(spec)
config = json.loads((args.checkpoint / "config.json").read_text())
fields = ('patch_size', 'patch_stride', 'embed_dim', 'depth', 'num_heads', 'ffn_expansion', 'temporal_window', 'gate_reduction', 'att_drop_prob')
results=[]
for seconds, labels in [(1., ['C3']), (4., ['C3','C4','Fz']), (10., ['Fp1-F7', 'F7-T3']), (30., ['C3-A2','C4-A1'])]:
    x = torch.randn(1,len(labels),round(200*seconds))
    batch = dict(signals={'eeg': x},label=torch.zeros(1,dtype=torch.long),meta=[dict(channels=labels,sampling_rate=200.,epoch_seconds=seconds,unit='uV')])
    normalized, positions = wrapper._prepare_input(batch)
    reference = namespace['_AXONEncoder'](channel_positions=positions, normalize_input=True, activation=nn.GELU, **{k: config[k] for k in fields}).eval()
    reference.load_state_dict(wrapper.model.state_dict(), strict=True)
    with torch.inference_mode():
        expected = reference(x)
        actual = wrapper.model(normalized,positions)
    diff = float((actual-expected).abs().max())
    torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-5)
    row=dict(seconds=seconds, channels=labels, token_shape=list(actual.shape), max_absolute_error=diff)
    results.append(row)
    print(json.dumps(row),flush=True)
    del reference
report=dict(reference_commit=revision, torch=torch.__version__, numpy=np.__version__, tests=results)
if args.report:
    args.report.write_text(json.dumps(report, indent=2) + '\n')
print('All real-checkpoint token comparisons passed.')
