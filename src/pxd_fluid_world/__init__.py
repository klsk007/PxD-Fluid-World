"""Conditioned 2D fluid world models with differentiable MAC projection."""

from .cfdbench import CFDBenchCase, CFDBenchDataset, SyntheticCFDBenchDataset
from .elliptic_scf import MaskedEllipticSCF, XLSCFState
from .geometry import (
    MAC,
    DomainMask,
    MaskedMACGrid,
    collocated_to_mac,
    condition_vector,
    mac_to_collocated,
    make_cavity_domain,
    make_cylinder_domain,
    make_dam_domain,
    make_tube_domain,
)
from .inverse_sensors import (
    InversionResult,
    ObstacleInversionResult,
    SparseSensorSpec,
    differentiable_obstacle_alpha,
    invert_hidden_obstacle,
    invert_operating_conditions,
    obstacle_rollout,
)
from .oracle_ns2d import NS2DConfig, NS2DOracle
from .world_model import (
    ConditionEncoder,
    FNO2dFluidBaseline,
    MaskedLatentAutoencoder,
    PxDFluidWorldModel,
    PxDFluidWorldModelV2,
    UnconstrainedFluidBaseline,
    UnconstrainedFluidBaselineV2,
)

__version__ = "0.2.0"

__all__ = [
    "MAC",
    "CFDBenchCase",
    "CFDBenchDataset",
    "ConditionEncoder",
    "DomainMask",
    "FNO2dFluidBaseline",
    "InversionResult",
    "MaskedEllipticSCF",
    "MaskedLatentAutoencoder",
    "MaskedMACGrid",
    "NS2DConfig",
    "NS2DOracle",
    "ObstacleInversionResult",
    "PxDFluidWorldModel",
    "PxDFluidWorldModelV2",
    "SparseSensorSpec",
    "SyntheticCFDBenchDataset",
    "UnconstrainedFluidBaseline",
    "UnconstrainedFluidBaselineV2",
    "XLSCFState",
    "collocated_to_mac",
    "condition_vector",
    "differentiable_obstacle_alpha",
    "invert_hidden_obstacle",
    "invert_operating_conditions",
    "mac_to_collocated",
    "make_cavity_domain",
    "make_cylinder_domain",
    "make_dam_domain",
    "make_tube_domain",
    "obstacle_rollout",
]
