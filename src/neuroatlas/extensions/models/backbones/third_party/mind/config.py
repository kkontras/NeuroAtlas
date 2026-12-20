"""Encoder sizes from the MIND-EEG model configuration table."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MINDConfig:
    embed_dim: int
    heads: int
    depth: int


VARIANTS = {
    "tiny": MINDConfig(embed_dim=384, heads=6, depth=10),
    "small": MINDConfig(embed_dim=384, heads=6, depth=22),
    "base": MINDConfig(embed_dim=512, heads=8, depth=22),
    "large": MINDConfig(embed_dim=640, heads=10, depth=22),
}
