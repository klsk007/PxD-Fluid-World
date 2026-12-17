"""Three-dimensional turbulence solvers and pure-latent world models."""

from .dns_channel3d import ChannelDNS, compute_channel_statistics, mkm_reference
from .dns_hit3d import HIT3D, cbc_spectrum, inertial_slope
from .elliptic_scf_3d import MaskedEllipticSCF3D, ProjectionPlan3D
from .geom3d import Obstacle3DDNS, cell_velocity, geometry_features, sdf3d
from .geom_latent_world_3d import (
    Geometry3DContext,
    PxD3DGeomLatentWorldModel,
    Unconstrained3DGeomBaseline,
    invert_freeform_3d_obstacle,
)
from .latent_world_3d import (
    Channel3DLatentAutoencoder,
    Hit3DLatentAutoencoder,
    PxD3DLatentWorldModel,
    Unconstrained3DLatentBaseline,
)

__all__ = [
    "Channel3DLatentAutoencoder",
    "ChannelDNS",
    "Geometry3DContext",
    "HIT3D",
    "Hit3DLatentAutoencoder",
    "MaskedEllipticSCF3D",
    "Obstacle3DDNS",
    "ProjectionPlan3D",
    "PxD3DGeomLatentWorldModel",
    "PxD3DLatentWorldModel",
    "Unconstrained3DGeomBaseline",
    "Unconstrained3DLatentBaseline",
    "cbc_spectrum",
    "cell_velocity",
    "compute_channel_statistics",
    "geometry_features",
    "inertial_slope",
    "invert_freeform_3d_obstacle",
    "mkm_reference",
    "sdf3d",
]
