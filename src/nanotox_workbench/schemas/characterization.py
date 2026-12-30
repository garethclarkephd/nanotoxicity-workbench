"""FAIR characterization schemas for the v0.1 core modalities and the Phase 2 registry.

Core v0.1 modalities: DLS/zeta potential, TEM, XRD/TXRD, and bioassay.
Phase 2 modalities are reserved as registry keys only; no loaders are defined here.
"""

import math
from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Any, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    computed_field,
    model_validator,
)

from nanotox_workbench.schemas.verification import DataOrigin

NonEmptyStr = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]


class _FairRecord(BaseModel):
    """Shared base: strict fields, immutable records, mandatory data origin."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    data_origin: DataOrigin


class DLSAnalysisMethod(StrEnum):
    """Correlation-function analysis method reported by the instrument."""

    CUMULANT = "cumulant"
    NNLS = "nnls"


class DLSZetaRecord(_FairRecord):
    """DLS hydrodynamic size and zeta potential measurement with its dispersion context."""

    solvent: NonEmptyStr
    viscosity_mPa_s: float = Field(gt=0, allow_inf_nan=False)
    refractive_index: float = Field(gt=0, allow_inf_nan=False)
    temperature_C: float = Field(gt=-273.15, allow_inf_nan=False)
    pH: float = Field(ge=0, le=14, allow_inf_nan=False)
    ionic_strength_mM: float = Field(ge=0, allow_inf_nan=False)
    scattering_angle_deg: float = Field(gt=0, lt=180, allow_inf_nan=False)
    analysis_method: DLSAnalysisMethod
    Dh_nm: float = Field(gt=0, allow_inf_nan=False)
    PDI: float = Field(ge=0, le=1, allow_inf_nan=False)
    zeta_mV: float = Field(allow_inf_nan=False)
    instrument_metadata: dict[str, str | float | int | bool | None] = Field(default_factory=dict)
    units: dict[str, str] = Field(default_factory=dict)
    uncertainty: dict[str, float] = Field(default_factory=dict)
    qc_flags: list[str] = Field(default_factory=list)


class TEMRecord(_FairRecord):
    """TEM core-size measurement; ``shell_thickness_nm`` is None for core-only particles."""

    accelerating_voltage_kV: float = Field(gt=0, allow_inf_nan=False)
    pixel_calibration_nm_per_px: float = Field(gt=0, allow_inf_nan=False)
    stained: bool
    n_particles_counted: int = Field(gt=0)
    d_TEM_nm: float = Field(gt=0, allow_inf_nan=False)
    shell_thickness_nm: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    aspect_ratio: float | None = Field(default=None, ge=1, allow_inf_nan=False)


class RadiationSource(StrEnum):
    """X-ray source for XRD; the source must always be declared explicitly."""

    CO_KALPHA = "co_kalpha"
    CU_KALPHA = "cu_kalpha"


# K-alpha1 wavelengths (angstrom); the 0.05 A d-spacing QC tolerance absorbs unresolved K-alpha1,2 doublets.
XRD_WAVELENGTH_ANGSTROM: dict[RadiationSource, float] = {
    RadiationSource.CO_KALPHA: 1.78897,
    RadiationSource.CU_KALPHA: 1.5406,
}


class XRDRecord(_FairRecord):
    """XRD / TXRD pattern metadata; the wavelength is derived from ``radiation_source``.

    An explicit ``wavelength_angstrom`` input is accepted only if it matches the
    wavelength implied by ``radiation_source``, so the two can never disagree.
    """

    radiation_source: RadiationSource
    two_theta_min_deg: float = Field(gt=0, lt=180)
    two_theta_max_deg: float = Field(gt=0, lt=180)
    step_size_deg: float = Field(gt=0)

    @model_validator(mode="before")
    @classmethod
    def _check_wavelength_consistency(cls, data: Any) -> Any:
        """Verify a supplied wavelength against the declared source, then drop it."""
        if not isinstance(data, Mapping) or "wavelength_angstrom" not in data:
            return data
        checked = dict(data)
        supplied = checked.pop("wavelength_angstrom")
        if "radiation_source" in checked:
            expected = XRD_WAVELENGTH_ANGSTROM[RadiationSource(checked["radiation_source"])]
            if isinstance(supplied, bool) or not isinstance(supplied, int | float):
                msg = "wavelength_angstrom must be a number"
                raise ValueError(msg)
            if not math.isclose(supplied, expected, rel_tol=0.0, abs_tol=1e-9):
                msg = (
                    f"wavelength_angstrom {supplied} does not match radiation_source "
                    f"{checked['radiation_source']} (expected {expected})"
                )
                raise ValueError(msg)
        return checked

    @model_validator(mode="after")
    def _check_two_theta_order(self) -> Self:
        """Require a non-empty 2-theta scan window."""
        if self.two_theta_min_deg >= self.two_theta_max_deg:
            msg = "two_theta_min_deg must be below two_theta_max_deg"
            raise ValueError(msg)
        return self

    @computed_field
    @property
    def wavelength_angstrom(self) -> float:
        """X-ray wavelength in Angstrom implied by ``radiation_source``."""
        return XRD_WAVELENGTH_ANGSTROM[self.radiation_source]


class AssayType(StrEnum):
    """Cell-based or haemolysis readout used in the bioassay."""

    MTT = "MTT"
    LDH = "LDH"
    ATP = "ATP"
    DCFH_DA = "DCFH-DA"
    HEMOLYSIS = "hemolysis"


class DoseMetric(StrEnum):
    """Unit in which the nanoparticle dose is expressed."""

    MASS = "mass"
    SURFACE_AREA = "surface_area"
    PARTICLE_NUMBER = "particle_number"


class BioassayRecord(_FairRecord):
    """Bioassay / ROS measurement with mandatory replicate grouping for leakage-safe splits."""

    cell_line: NonEmptyStr
    serum_percent: float = Field(ge=0, le=100)
    assay_type: AssayType
    dose_metric: DoseMetric
    exposure_time_h: float = Field(gt=0)
    replicate_group_id: NonEmptyStr
    biological_replicate_id: NonEmptyStr | None = None
    technical_replicate_id: NonEmptyStr | None = None


PHASE2_MODALITY_REGISTRY: dict[str, str] = {
    "nta": "Placeholder: nanoparticle tracking analysis (no loader in v0.1)",
    "sem": "Placeholder: scanning electron microscopy (no loader in v0.1)",
    "hrs": "Placeholder: hyper-Rayleigh scattering (no loader in v0.1)",
    "tpm": "Placeholder: two-photon microscopy (no loader in v0.1)",
    "hplc": "Placeholder: high-performance liquid chromatography (no loader in v0.1)",
    "flow_cytometry": "Placeholder: flow cytometry (no loader in v0.1)",
    "confocal_zstack": "Placeholder: confocal Z-stack imaging (no loader in v0.1)",
    "mri": "Placeholder: magnetic resonance imaging (no loader in v0.1)",
    "magnetic_hyperthermia": "Placeholder: magnetic hyperthermia curves (no loader in v0.1)",
}


__all__ = [
    "PHASE2_MODALITY_REGISTRY",
    "XRD_WAVELENGTH_ANGSTROM",
    "AssayType",
    "BioassayRecord",
    "DLSAnalysisMethod",
    "DLSZetaRecord",
    "DoseMetric",
    "RadiationSource",
    "TEMRecord",
    "XRDRecord",
]
