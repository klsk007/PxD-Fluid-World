"""Three-dimensional turbulence solvers and pure-latent world models."""

from .dns_channel3d import ChannelDNS, compute_channel_statistics, mkm_reference
from .dns_hit3d import HIT3D, cbc_spectrum, inertial_slope
from .latent_world_3d import (
    Channel3DLatentAutoencoder,
    Hit3DLatentAutoencoder,
    PxD3DLatentWorldModel,
    Unconstrained3DLatentBaseline,
)

__all__ = [
    "Channel3DLatentAutoencoder",
    "ChannelDNS",
    "HIT3D",
    "Hit3DLatentAutoencoder",
    "PxD3DLatentWorldModel",
    "Unconstrained3DLatentBaseline",
    "cbc_spectrum",
    "compute_channel_statistics",
    "inertial_slope",
    "mkm_reference",
]
