"""Surface-spectroscopy schemas: X-ray photoelectron (XPS) and infrared (FTIR) records.

XPS binding energies are referenced to adventitious carbon C 1s at 284.8 eV.
FTIR records declare their sampling geometry (ATR or KBr transmission pellet).
"""

import math
from enum import StrEnum
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from nanotox_workbench.schemas.verification import DataOrigin

NonEmptyStr = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]

# Adventitious hydrocarbon C 1s (C-C/C-H) charge-reference binding energy.
C1S_ADVENTITIOUS_REFERENCE_EV: float = 284.8

# Monochromatic Al K-alpha photon energy (eV).
AL_KALPHA_PHOTON_ENERGY_EV: float = 1486.6

# Information-depth multiple of the attenuation length lambda * cos(theta): a dimensionless
# multiple, not a signal fraction. 1 - exp(-3) ~ 95% of the photoelectron signal originates
# within 3 * lambda * cos(theta) of the surface.
SAMPLING_DEPTH_IMFP_MULTIPLE: float = 3.0

# Relative tolerance between a stated sampling depth and 3 * IMFP * cos(theta), allowing
# for values reported to two or three significant figures.
SAMPLING_DEPTH_REL_TOLERANCE: float = 0.05


class _SurfaceRecord(BaseModel):
    """Shared base: strict fields, immutable records, mandatory data origin."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    data_origin: DataOrigin


class XPSRecord(_SurfaceRecord):
    """XPS acquisition metadata plus the peak areas consumed by surface QC checks.

    ``emission_angle_deg`` is measured from the surface normal (0 = normal emission).
    ``sampling_depth_nm`` is the information depth, conventionally 3 * IMFP * cos(theta).
    When ``imfp_nm`` is also given, the two must agree within ``SAMPLING_DEPTH_REL_TOLERANCE``.
    The effective attenuation length (EAL) is approximated by the IMFP, neglecting elastic
    scattering, which typically shortens the EAL by roughly 10-30%.
    ``c1s_observed_eV`` is the adventitious C 1s position on the reported (charge-corrected)
    energy scale; it should coincide with ``c1s_reference_eV``.
    """

    excitation_source: NonEmptyStr = "Al K-alpha (monochromatic)"
    photon_energy_eV: float = Field(default=AL_KALPHA_PHOTON_ENERGY_EV, gt=0, allow_inf_nan=False)
    pass_energy_eV: float = Field(gt=0, allow_inf_nan=False)
    c1s_reference_eV: float = Field(
        default=C1S_ADVENTITIOUS_REFERENCE_EV, gt=0, allow_inf_nan=False
    )
    c1s_observed_eV: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    sampling_depth_nm: float = Field(gt=0, allow_inf_nan=False)
    emission_angle_deg: float = Field(default=0.0, ge=0, lt=90, allow_inf_nan=False)
    imfp_nm: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    core_peak_area: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    core_reference_peak_area: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    fe2_peak_area: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    fe3_peak_area: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _check_energy_scale(self) -> Self:
        """Pin the C 1s reference to 284.8 eV and keep binding energies below hv."""
        if not math.isclose(
            self.c1s_reference_eV, C1S_ADVENTITIOUS_REFERENCE_EV, rel_tol=0.0, abs_tol=1e-9
        ):
            msg = (
                f"c1s_reference_eV must be {C1S_ADVENTITIOUS_REFERENCE_EV} eV "
                f"(adventitious C 1s), got {self.c1s_reference_eV}"
            )
            raise ValueError(msg)
        if self.c1s_observed_eV is not None and self.c1s_observed_eV >= self.photon_energy_eV:
            msg = "c1s_observed_eV must be below photon_energy_eV"
            raise ValueError(msg)
        if self.c1s_reference_eV >= self.photon_energy_eV:
            msg = "c1s_reference_eV must be below photon_energy_eV"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _check_sampling_depth_consistency(self) -> Self:
        """Require ``sampling_depth_nm`` to match 3 * IMFP * cos(theta) when IMFP is stated."""
        if self.imfp_nm is None:
            return self
        cos_theta = math.cos(math.radians(self.emission_angle_deg))
        expected = SAMPLING_DEPTH_IMFP_MULTIPLE * self.imfp_nm * cos_theta
        if not math.isclose(
            self.sampling_depth_nm, expected, rel_tol=SAMPLING_DEPTH_REL_TOLERANCE, abs_tol=0.0
        ):
            msg = (
                f"sampling_depth_nm {self.sampling_depth_nm} is inconsistent with "
                f"{SAMPLING_DEPTH_IMFP_MULTIPLE:g} * imfp_nm * cos(emission_angle_deg) = "
                f"{expected:.4g} nm (imfp_nm={self.imfp_nm}, "
                f"emission_angle_deg={self.emission_angle_deg})"
            )
            raise ValueError(msg)
        return self

    @property
    def effective_imfp_nm(self) -> float:
        """IMFP in nm; derived from ``sampling_depth_nm`` when not stated explicitly."""
        if self.imfp_nm is not None:
            return self.imfp_nm
        cos_theta = math.cos(math.radians(self.emission_angle_deg))
        return self.sampling_depth_nm / (SAMPLING_DEPTH_IMFP_MULTIPLE * cos_theta)


class FTIRMode(StrEnum):
    """FTIR sampling geometry."""

    ATR = "ATR"
    KBR = "KBr"


class FTIRRecord(_SurfaceRecord):
    """FTIR spectrum metadata with one ligand band tracked in free and bound states.

    ``free_ligand_band_cm1`` is the band position of the neat (unbound) ligand;
    ``bound_ligand_band_cm1`` is the same vibrational mode on the nanoparticle surface.
    """

    mode: FTIRMode
    wavenumber_min_cm1: float = Field(gt=0, allow_inf_nan=False)
    wavenumber_max_cm1: float = Field(gt=0, allow_inf_nan=False)
    resolution_cm1: float = Field(gt=0, allow_inf_nan=False)
    n_scans: int = Field(gt=0)
    atr_crystal: NonEmptyStr | None = None
    ligand_name: NonEmptyStr
    band_assignment: NonEmptyStr
    free_ligand_band_cm1: float = Field(gt=0, allow_inf_nan=False)
    bound_ligand_band_cm1: float = Field(gt=0, allow_inf_nan=False)
    free_ligand_reference_mode: FTIRMode | None = None

    @model_validator(mode="after")
    def _check_window_and_geometry(self) -> Self:
        """Require an ordered window containing both bands and ATR-only crystal metadata."""
        if self.wavenumber_min_cm1 >= self.wavenumber_max_cm1:
            msg = "wavenumber_min_cm1 must be below wavenumber_max_cm1"
            raise ValueError(msg)
        for name in ("free_ligand_band_cm1", "bound_ligand_band_cm1"):
            value = getattr(self, name)
            if not (self.wavenumber_min_cm1 <= value <= self.wavenumber_max_cm1):
                msg = (
                    f"{name}={value} lies outside the acquisition window "
                    f"[{self.wavenumber_min_cm1}, {self.wavenumber_max_cm1}] cm-1"
                )
                raise ValueError(msg)
        if self.atr_crystal is not None and self.mode is not FTIRMode.ATR:
            msg = "atr_crystal is only valid for ATR mode"
            raise ValueError(msg)
        return self


__all__ = [
    "AL_KALPHA_PHOTON_ENERGY_EV",
    "C1S_ADVENTITIOUS_REFERENCE_EV",
    "SAMPLING_DEPTH_IMFP_MULTIPLE",
    "SAMPLING_DEPTH_REL_TOLERANCE",
    "FTIRMode",
    "FTIRRecord",
    "XPSRecord",
]
