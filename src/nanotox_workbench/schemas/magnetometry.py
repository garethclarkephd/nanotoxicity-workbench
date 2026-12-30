"""Vibrating-sample magnetometry (VSM) hysteresis schema.

Units follow CGS-emu conventions common in VSM reporting:
mass magnetization in emu/g (numerically equal to A m^2/kg), coercive field in Oe
(1 Oe = 1000 / (4 pi) A/m), and maximum applied field in tesla (1 T = 10 kOe in free space).
"""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from nanotox_workbench.schemas.verification import DataOrigin

# Free-space conversion: 1 T corresponds to 10 kOe of applied field.
OERSTED_PER_TESLA: float = 10_000.0


class MassNormalizationBasis(StrEnum):
    """Mass used to normalize the measured magnetic moment to emu/g."""

    TOTAL_NP_MASS = "total_np_mass"
    MAGNETIC_CORE_MASS = "magnetic_core_mass"


class VSMRecord(BaseModel):
    """Room- or variable-temperature M(H) hysteresis loop summary from a VSM measurement."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    data_origin: DataOrigin
    temperature_K: float = Field(gt=0, allow_inf_nan=False)
    max_field_T: float = Field(gt=0, allow_inf_nan=False)
    mass_normalization_basis: MassNormalizationBasis
    Ms_emu_per_g: float = Field(gt=0, allow_inf_nan=False)
    Mr_emu_per_g: float = Field(ge=0, allow_inf_nan=False)
    Hc_Oe: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _check_loop_consistency(self) -> Self:
        """Require Mr <= Ms and a coercive field reachable within the applied field sweep."""
        if self.Mr_emu_per_g > self.Ms_emu_per_g:
            msg = (
                "remanent magnetization cannot exceed saturation magnetization: "
                f"Mr_emu_per_g={self.Mr_emu_per_g} > Ms_emu_per_g={self.Ms_emu_per_g}"
            )
            raise ValueError(msg)
        max_field_Oe = self.max_field_T * OERSTED_PER_TESLA
        if self.Hc_Oe > max_field_Oe:
            msg = (
                "coercive field cannot exceed the maximum applied field: "
                f"Hc_Oe={self.Hc_Oe} > max_field_T * {OERSTED_PER_TESLA:g} = {max_field_Oe} Oe"
            )
            raise ValueError(msg)
        return self


__all__ = ["OERSTED_PER_TESLA", "MassNormalizationBasis", "VSMRecord"]
