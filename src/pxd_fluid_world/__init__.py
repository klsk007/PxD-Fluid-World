"""Conditioned 2D fluid world models with differentiable MAC projection."""

from .cfdbench import CFDBenchCase, CFDBenchDataset, SyntheticCFDBenchDataset
from .elliptic_scf import MaskedEllipticSCF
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
from .inverse_sensors import InversionResult, SparseSensorSpec, invert_operating_conditions
from .oracle_ns2d import NS2DConfig, NS2DOracle
from .world_model import (
    ConditionEncoder,
    MaskedLatentAutoencoder,
    PxDFluidWorldModel,
    UnconstrainedFluidBaseline,
)

__version__ = "0.1.0"

__all__ = [
    "MAC",
    "CFDBenchCase",
    "CFDBenchDataset",
    "ConditionEncoder",
    "DomainMask",
    "InversionResult",
    "MaskedEllipticSCF",
    "MaskedLatentAutoencoder",
    "MaskedMACGrid",
    "NS2DConfig",
    "NS2DOracle",
    "PxDFluidWorldModel",
    "SparseSensorSpec",
    "SyntheticCFDBenchDataset",
    "UnconstrainedFluidBaseline",
    "collocated_to_mac",
    "condition_vector",
    "invert_operating_conditions",
    "mac_to_collocated",
    "make_cavity_domain",
    "make_cylinder_domain",
    "make_dam_domain",
    "make_tube_domain",
]
