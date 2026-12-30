"""Core-shell geometry, polydispersity, heterogeneity and dose-metric descriptors."""

from nanotox_workbench.geometry.core_shell import (
    DOSE_UNITS,
    ParticleDoseBasis,
    SAVResult,
    compute_exposed_core_fraction,
    compute_sav_polydisperse,
    compute_surface_atom_fraction,
    convert_dose_metrics,
)

__all__ = [
    "DOSE_UNITS",
    "ParticleDoseBasis",
    "SAVResult",
    "compute_exposed_core_fraction",
    "compute_sav_polydisperse",
    "compute_surface_atom_fraction",
    "convert_dose_metrics",
]
