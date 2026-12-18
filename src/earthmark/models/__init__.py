"""Trainable foundation models for Earthmark v2."""

from earthmark.models.device import resolve_device
from earthmark.models.dino_cv import (
    DinoCVModel,
    DinoCVTrainer,
    TerrainEncoder,
    make_terrain_cross_views,
)
from earthmark.models.proposer import (
    CLASS_NAMES,
    DINOV3_SAT493M_BACKBONE,
    DualStreamProposer,
    ProposerBox,
    ProposerOutput,
    decode_enclosures,
    proposer_loss,
)
from earthmark.models.train import (
    HardNegativeBank,
    SiteTileSample,
    TopographyMatchedSampler,
    assert_site_disjoint,
    train_proposer,
)

__all__ = [
    "CLASS_NAMES",
    "DINOV3_SAT493M_BACKBONE",
    "DinoCVModel",
    "DinoCVTrainer",
    "DualStreamProposer",
    "HardNegativeBank",
    "ProposerBox",
    "ProposerOutput",
    "SiteTileSample",
    "TerrainEncoder",
    "TopographyMatchedSampler",
    "assert_site_disjoint",
    "decode_enclosures",
    "make_terrain_cross_views",
    "proposer_loss",
    "resolve_device",
    "train_proposer",
]
