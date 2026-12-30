"""Core-shell geometry: polydisperse SA/V, surface atoms, exposed core and dose metrics.

All lengths are in nanometres unless a name says otherwise. Every function is
deterministic: polydisperse moments use closed-form truncated log-normal integrals,
and the only numerical integration (thickness variability over an eccentric shell)
uses fixed Gauss-Legendre nodes.
"""

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr

from nanotox_workbench.schemas.nanoparticle import (
    CoreDistribution,
    DistributionKind,
    LayerSpec,
    NanoparticleSpec,
)

_NM3_TO_CM3: Final = 1e-21
_GAUSS_LEGENDRE_NODES: Final = 256
_GL_X, _GL_W = np.polynomial.legendre.leggauss(_GAUSS_LEGENDRE_NODES)


# --------------------------------------------------------------------------- helpers


def _require_positive_finite(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        msg = f"{name} must be a finite positive number, got {value!r}"
        raise ValueError(msg)
    return value


def _normal_interval(a: float, b: float) -> float:
    """Standard-normal probability mass on [a, b], accurate in either tail."""
    if a > 0.0:
        return float(ndtr(-a) - ndtr(-b))
    return float(ndtr(b) - ndtr(a))


def _truncated_lognormal_moments(core: CoreDistribution) -> tuple[float, float, float, float]:
    """Raw number-weighted moments <r^k>, k = 1..4, of a truncated log-normal.

    ``radius_nm`` is the median exp(mu) of the parent (untruncated) log-normal and
    ``sigma_ln`` its log-space standard deviation. For x = ln r ~ N(mu, sigma^2)
    truncated to [ln r_min, ln r_max]:

        <r^k> = exp(k mu + k^2 sigma^2 / 2)
                * [Phi(beta - k sigma) - Phi(alpha - k sigma)] / [Phi(beta) - Phi(alpha)]
    """
    mu = math.log(core.radius_nm)
    sigma = core.sigma_ln
    alpha = (math.log(core.min_radius_nm) - mu) / sigma
    beta = (math.log(core.max_radius_nm) - mu) / sigma
    norm = _normal_interval(alpha, beta)
    if norm <= 0.0:
        msg = "truncation bounds carry no probability mass for this log-normal"
        raise ValueError(msg)
    moments = []
    for k in (1, 2, 3, 4):
        scale = math.exp(k * mu + 0.5 * (k * sigma) ** 2)
        moments.append(scale * _normal_interval(alpha - k * sigma, beta - k * sigma) / norm)
    return moments[0], moments[1], moments[2], moments[3]


def _sample_moments(
    radii_nm: ArrayLike, weights: ArrayLike | None
) -> tuple[float, float, float, float]:
    radii = np.asarray(radii_nm, dtype=float)
    if radii.ndim != 1 or radii.size == 0:
        msg = "radii_nm must be a non-empty one-dimensional array"
        raise ValueError(msg)
    if not np.all(np.isfinite(radii)) or np.any(radii <= 0.0):
        msg = "radii_nm must contain only finite positive values"
        raise ValueError(msg)
    if weights is None:
        w = np.ones_like(radii)
    else:
        w = np.asarray(weights, dtype=float)
        if w.shape != radii.shape:
            msg = "weights must have the same shape as radii_nm"
            raise ValueError(msg)
        if not np.all(np.isfinite(w)) or np.any(w < 0.0):
            msg = "weights must be finite and non-negative"
            raise ValueError(msg)
    total = float(w.sum())
    if total <= 0.0:
        msg = "weights must have a positive sum"
        raise ValueError(msg)
    w = w / total
    m1 = float(np.dot(w, radii))
    m2 = float(np.dot(w, radii**2))
    m3 = float(np.dot(w, radii**3))
    m4 = float(np.dot(w, radii**4))
    return m1, m2, m3, m4


def _radius_moments(
    radii: CoreDistribution | ArrayLike, weights: ArrayLike | None
) -> tuple[float, float, float, float]:
    if isinstance(radii, CoreDistribution):
        if weights is not None:
            msg = "weights are only accepted with an explicit radius array"
            raise ValueError(msg)
        if radii.distribution is DistributionKind.MONODISPERSE:
            r = radii.radius_nm
            return r, r**2, r**3, r**4
        return _truncated_lognormal_moments(radii)
    return _sample_moments(radii, weights)


# ---------------------------------------------------------------------------- SA/V


@dataclass(frozen=True, slots=True)
class SAVResult:
    """Number-weighted radius moments and the derived surface-to-volume descriptors.

    Attributes:
        number_mean_radius_nm: <r>, the arithmetic (number-weighted) mean radius.
        surface_weighted_radius_nm: <r^3>/<r^2> (Sauter, D[3,2]/2). The only mean
            radius for which A/V = 3/r holds for a polydisperse ensemble.
        volume_weighted_radius_nm: <r^4>/<r^3> (De Brouckere, D[4,3]/2).
        volume_equivalent_radius_nm: <r^3>^(1/3), radius of the mean-volume sphere.
        mean_r2_nm2: <r^2>.
        mean_r3_nm3: <r^3>.
        sa_to_volume_per_nm: ensemble A/V = 3 <r^2>/<r^3> in nm^-1.
        naive_sa_to_volume_per_nm: 3/<r>, the biased estimate obtained by plugging
            the number-mean radius into the monodisperse formula. Kept for audit.
        ssa_m2_per_g: specific surface area A/m in m^2/g, or None without density.
    """

    number_mean_radius_nm: float
    surface_weighted_radius_nm: float
    volume_weighted_radius_nm: float
    volume_equivalent_radius_nm: float
    mean_r2_nm2: float
    mean_r3_nm3: float
    sa_to_volume_per_nm: float
    naive_sa_to_volume_per_nm: float
    ssa_m2_per_g: float | None


def compute_sav_polydisperse(
    radii: CoreDistribution | ArrayLike,
    *,
    weights: ArrayLike | None = None,
    density_g_cm3: float | None = None,
) -> SAVResult:
    """Surface-area-to-volume ratio of a polydisperse sphere ensemble.

    Uses A/V = 3 <r^2>/<r^3> over the number distribution. Plugging a mean diameter
    into 6/(rho d) is not done; the naive value is reported separately so the bias
    can be audited.

    Args:
        radii: a ``CoreDistribution`` (monodisperse or truncated log-normal, moments
            in closed form) or a one-dimensional array of radii in nm.
        weights: optional non-negative number weights (counts) for an array input.
        density_g_cm3: optional material density; if given, SSA in m^2/g is returned.
    """
    m1, m2, m3, m4 = _radius_moments(radii, weights)
    sav = 3.0 * m2 / m3
    ssa: float | None = None
    if density_g_cm3 is not None:
        rho = _require_positive_finite("density_g_cm3", density_g_cm3)
        # (A/V in nm^-1 -> m^-1: x1e9) / (rho in g/cm^3 -> g/m^3: x1e6) = 1e3 * sav / rho
        ssa = 1e3 * sav / rho
    return SAVResult(
        number_mean_radius_nm=m1,
        surface_weighted_radius_nm=m3 / m2,
        volume_weighted_radius_nm=m4 / m3,
        volume_equivalent_radius_nm=m3 ** (1.0 / 3.0),
        mean_r2_nm2=m2,
        mean_r3_nm3=m3,
        sa_to_volume_per_nm=sav,
        naive_sa_to_volume_per_nm=3.0 / m1,
        ssa_m2_per_g=ssa,
    )


# ----------------------------------------------------------- surface atom fraction


def compute_surface_atom_fraction(
    diameter_nm: ArrayLike,
    surface_lattice_density_per_nm2: float,
    bulk_atom_density_per_nm3: float,
) -> float | NDArray[np.float64]:
    """Fraction of atoms in the outermost atomic layer of a crystalline sphere.

    The surface layer thickness is delta = sigma_s / n_bulk (atoms per nm^2 of the
    exposed facet divided by atoms per nm^3 of the bulk lattice). Shell counting
    gives

        F = 1 - max(0, 1 - 2 delta / d)^3,

    which tends to 6 sigma_s / (n_bulk d) for d >> delta and to 1 for clusters no
    larger than two atomic layers.

    Returns a float for scalar input and an array for array input.
    """
    sigma_s = _require_positive_finite(
        "surface_lattice_density_per_nm2", surface_lattice_density_per_nm2
    )
    n_bulk = _require_positive_finite("bulk_atom_density_per_nm3", bulk_atom_density_per_nm3)
    d = np.asarray(diameter_nm, dtype=float)
    if not np.all(np.isfinite(d)) or np.any(d <= 0.0):
        msg = "diameter_nm must contain only finite positive values"
        raise ValueError(msg)
    delta = sigma_s / n_bulk
    inner = np.clip(1.0 - 2.0 * delta / d, 0.0, 1.0)
    fraction = 1.0 - inner**3
    if fraction.ndim == 0:
        return float(fraction)
    return fraction


# ----------------------------------------------------------- exposed core fraction


def _local_thickness(
    u: NDArray[np.float64], inner_radius: float, outer_radius: float, offset: float
) -> NDArray[np.float64]:
    """Shell thickness along the inner-surface normal at polar cosine ``u``.

    The inner sphere (radius r) is displaced by ``offset`` e from the centre of the
    outer sphere (radius R); u = cos(theta) is measured from the displacement
    direction. Exactly: t(u) = sqrt(R^2 - e^2 (1 - u^2)) - r - e u, which is
    monotonically decreasing in u, from t + e at u = -1 to t - e at u = +1.
    """
    return np.sqrt(outer_radius**2 - offset**2 * (1.0 - u**2)) - inner_radius - offset * u


def _threshold_cosine(
    inner_radius: float, outer_radius: float, offset: float, threshold: float
) -> float:
    """Polar cosine u* where t(u*) = threshold (closed form; may lie outside [-1, 1])."""
    a = inner_radius + threshold
    return (outer_radius**2 - offset**2 - a**2) / (2.0 * a * offset)


def _thinned_fraction(
    inner_radius: float, thickness: float, thickness_sd: float, offset: float, threshold: float
) -> float:
    """Inner-surface area fraction where the local shell is thinner than ``threshold``."""
    outer_radius = inner_radius + thickness
    if offset > outer_radius:
        msg = (
            f"eccentricity offset {offset:.6g} nm exceeds the outer shell radius "
            f"{outer_radius:.6g} nm"
        )
        raise ValueError(msg)
    if thickness == 0.0 and thickness_sd == 0.0:
        # A zero-thickness shell is no shell: every core point is exposed.
        return 1.0
    if thickness_sd == 0.0:
        if offset == 0.0:
            return 1.0 if thickness < threshold else 0.0
        u_star = _threshold_cosine(inner_radius, outer_radius, offset, threshold)
        return min(1.0, max(0.0, 0.5 * (1.0 - u_star)))

    # Local thickness ~ Normal(t(u), sd); integrate P(thickness < threshold) over the
    # inner surface (uniform in u), splitting at u* where the integrand changes fastest.
    breaks = [-1.0, 1.0]
    if offset > 0.0:
        u_star = _threshold_cosine(inner_radius, outer_radius, offset, threshold)
        if -1.0 < u_star < 1.0:
            breaks = [-1.0, u_star, 1.0]
    total = 0.0
    for lo, hi in itertools.pairwise(breaks):
        half = 0.5 * (hi - lo)
        u = lo + half * (_GL_X + 1.0)
        t_local = _local_thickness(u, inner_radius, outer_radius, offset)
        prob = ndtr((threshold - t_local) / thickness_sd)
        total += half * float(np.dot(_GL_W, prob))
    return min(1.0, max(0.0, 0.5 * total))


def _layer_exposure(
    layer: LayerSpec, inner_radius: float, threshold: float, open_porosity_fraction: float
) -> float:
    """Fraction of the inner surface of one layer left without a sealing path."""
    offset = float(np.linalg.norm(np.asarray(layer.eccentricity_offset_nm, dtype=float)))
    thinned = _thinned_fraction(
        inner_radius, layer.thickness_nm, layer.thickness_sd_nm, offset, threshold
    )
    open_pores = layer.porosity * open_porosity_fraction
    sealed = layer.coverage_fraction * (1.0 - thinned) * (1.0 - open_pores)
    return min(1.0, max(0.0, 1.0 - sealed))


def compute_exposed_core_fraction(
    layers: NanoparticleSpec | LayerSpec | Sequence[LayerSpec],
    *,
    pinhole_threshold_nm: float,
    core_radius_nm: float | None = None,
    open_porosity_fraction: float = 1.0,
) -> float:
    """Fraction of the core surface with an open path to the surrounding medium.

    Each layer seals a point of its inner surface only if all three hold there:

    * the point lies under a coated patch (probability ``coverage_fraction``);
    * the local shell is at least ``pinhole_threshold_nm`` thick, where eccentricity
      thins the shell on the side the core is displaced towards and
      ``thickness_sd_nm`` adds Gaussian thickness noise;
    * the point is not under an open pore. By the Delesse principle, the area
      fraction of pores on an isotropic section equals the volume porosity, scaled
      here by ``open_porosity_fraction`` (the share of porosity that is connected
      through the layer; 1.0 is the conservative default).

    These mechanisms are treated as independent, so a layer's exposure is
    1 - f_cov (1 - f_thin) (1 - phi_open). Defects in successive layers are also
    treated as uncorrelated, so the core is exposed with probability equal to the
    product of the per-layer exposures. A bare core returns 1.0.

    Args:
        layers: a ``NanoparticleSpec``, a single ``LayerSpec`` or an ordered stack
            (innermost first).
        pinhole_threshold_nm: critical local thickness below which a shell is
            treated as permeable. No default: it is material- and assay-specific.
        core_radius_nm: core radius used for the eccentric-thinning geometry.
            Defaults to the median ``core.radius_nm`` of a ``NanoparticleSpec``.
        open_porosity_fraction: share of each layer's porosity that is open.

    Returns:
        f_exposed in [0, 1].
    """
    threshold = _require_positive_finite("pinhole_threshold_nm", pinhole_threshold_nm)
    open_fraction = float(open_porosity_fraction)
    if not math.isfinite(open_fraction) or not 0.0 <= open_fraction <= 1.0:
        msg = f"open_porosity_fraction must lie in [0, 1], got {open_porosity_fraction!r}"
        raise ValueError(msg)

    if isinstance(layers, NanoparticleSpec):
        stack: tuple[LayerSpec, ...] = layers.layers
        if core_radius_nm is None:
            core_radius_nm = layers.core.radius_nm
    elif isinstance(layers, LayerSpec):
        stack = (layers,)
    else:
        stack = tuple(layers)
    if core_radius_nm is None:
        msg = "core_radius_nm is required unless a NanoparticleSpec is given"
        raise ValueError(msg)
    inner_radius = _require_positive_finite("core_radius_nm", core_radius_nm)

    exposed = 1.0
    for layer in stack:
        exposed *= _layer_exposure(layer, inner_radius, threshold, open_fraction)
        inner_radius += layer.thickness_nm
    return min(1.0, max(0.0, exposed))


# ------------------------------------------------------------------- dose metrics

DOSE_UNITS: Final[dict[str, str]] = {
    "g": "mass",
    "mg": "mass",
    "ug": "mass",
    "ng": "mass",
    "m2": "surface_area",
    "cm2": "surface_area",
    "mm2": "surface_area",
    "um2": "surface_area",
    "nm2": "surface_area",
    "particles": "particle_number",
}
"""Supported dose units mapped to their physical dimension."""

# Scale to the base unit of each dimension: grams, square nanometres, particles.
_TO_BASE: Final[dict[str, float]] = {
    "g": 1.0,
    "mg": 1e-3,
    "ug": 1e-6,
    "ng": 1e-9,
    "m2": 1e18,
    "cm2": 1e14,
    "mm2": 1e12,
    "um2": 1e6,
    "nm2": 1.0,
    "particles": 1.0,
}


@dataclass(frozen=True, slots=True)
class ParticleDoseBasis:
    """Mean per-particle mass and surface area linking the three dose metrics."""

    mass_per_particle_g: float
    surface_area_per_particle_nm2: float

    def __post_init__(self) -> None:
        _require_positive_finite("mass_per_particle_g", self.mass_per_particle_g)
        _require_positive_finite(
            "surface_area_per_particle_nm2", self.surface_area_per_particle_nm2
        )

    @property
    def specific_surface_area_m2_per_g(self) -> float:
        """Surface area per unit mass in m^2/g."""
        return self.surface_area_per_particle_nm2 * 1e-18 / self.mass_per_particle_g

    @classmethod
    def from_core(
        cls,
        radii: CoreDistribution | ArrayLike,
        *,
        density_g_cm3: float,
        weights: ArrayLike | None = None,
    ) -> "ParticleDoseBasis":
        """Number-mean per-particle mass and area of solid spheres.

        Mean mass is rho * (4/3) pi <r^3> and mean area 4 pi <r^2>, so totals over a
        particle count stay exact for a polydisperse ensemble.
        """
        rho = _require_positive_finite("density_g_cm3", density_g_cm3)
        _, m2, m3, _ = _radius_moments(radii, weights)
        return cls(
            mass_per_particle_g=rho * (4.0 / 3.0) * math.pi * m3 * _NM3_TO_CM3,
            surface_area_per_particle_nm2=4.0 * math.pi * m2,
        )


def convert_dose_metrics(
    value: float,
    from_unit: str,
    to_unit: str,
    *,
    basis: ParticleDoseBasis | None = None,
) -> float:
    """Convert a dose between mass, surface-area and particle-number units.

    Units are checked against ``DOSE_UNITS``. Conversions within one dimension need
    no basis; conversions across dimensions need a ``ParticleDoseBasis``.
    """
    for unit in (from_unit, to_unit):
        if unit not in DOSE_UNITS:
            msg = f"unknown dose unit {unit!r}; supported: {sorted(DOSE_UNITS)}"
            raise ValueError(msg)
    amount = float(value)
    if not math.isfinite(amount) or amount < 0.0:
        msg = f"dose value must be finite and non-negative, got {value!r}"
        raise ValueError(msg)

    src_dim, dst_dim = DOSE_UNITS[from_unit], DOSE_UNITS[to_unit]
    base = amount * _TO_BASE[from_unit]
    if src_dim != dst_dim:
        if basis is None:
            msg = f"converting {src_dim} to {dst_dim} requires a ParticleDoseBasis basis"
            raise ValueError(msg)
        per_particle = {
            "mass": basis.mass_per_particle_g,
            "surface_area": basis.surface_area_per_particle_nm2,
            "particle_number": 1.0,
        }
        base = base / per_particle[src_dim] * per_particle[dst_dim]
    return base / _TO_BASE[to_unit]


__all__ = [
    "DOSE_UNITS",
    "ParticleDoseBasis",
    "SAVResult",
    "compute_exposed_core_fraction",
    "compute_sav_polydisperse",
    "compute_surface_atom_fraction",
    "convert_dose_metrics",
]
