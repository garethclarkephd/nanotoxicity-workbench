"""Core-shell nanoparticle geometry, heterogeneity, and ligand coating schemas."""

import math
from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from nanotox_workbench.schemas.verification import DataOrigin

NonEmptyStr = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]
PositiveFloat = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
NonNegativeFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


class DistributionKind(StrEnum):
    """Supported analytical core radius distribution families."""

    MONODISPERSE = "monodisperse"
    LOGNORMAL = "lognormal"


class AnchorType(StrEnum):
    """Surface chemical attachment chemistry for grafted ligands and spacers."""

    SILANE = "silane"
    THIOL = "thiol"
    CATECHOL = "catechol"
    PHOSPHONATE = "phosphonate"
    CARBOXYLATE = "carboxylate"
    AMINE = "amine"
    COVALENT_CONJUGATE = "covalent_conjugate"
    PHYSISORBED = "physisorbed"


class CoreDistribution(BaseModel):
    """Monodisperse or truncated log-normal core radius distribution in nm."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    distribution: DistributionKind = DistributionKind.MONODISPERSE
    radius_nm: PositiveFloat
    sigma_ln: Annotated[float, Field(default=0.0, ge=0.0, le=5.0, allow_inf_nan=False)]
    min_radius_nm: PositiveFloat
    max_radius_nm: PositiveFloat

    @model_validator(mode="before")
    @classmethod
    def _populate_default_truncation_bounds(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        radius = data.get("radius_nm")
        if (
            isinstance(radius, int | float)
            and not isinstance(radius, bool)
            and math.isfinite(radius)
            and radius > 0.0
        ):
            needs_min = "min_radius_nm" not in data
            needs_max = "max_radius_nm" not in data
            if needs_min or needs_max:
                dist = data.get("distribution", DistributionKind.MONODISPERSE)
                sigma = data.get("sigma_ln", 0.0)
                is_lognormal = dist in (DistributionKind.LOGNORMAL, "lognormal")
                valid_sigma = (
                    isinstance(sigma, int | float)
                    and not isinstance(sigma, bool)
                    and math.isfinite(sigma)
                    and 0.0 < sigma <= 5.0
                )
                updated = dict(data)
                if is_lognormal and valid_sigma:
                    half_span = math.exp(3.0 * float(sigma))
                    if needs_min:
                        updated["min_radius_nm"] = float(radius) / half_span
                    if needs_max:
                        updated["max_radius_nm"] = float(radius) * half_span
                else:
                    if needs_min:
                        updated["min_radius_nm"] = float(radius)
                    if needs_max:
                        updated["max_radius_nm"] = float(radius)
                return updated
        return data

    @model_validator(mode="after")
    def _validate_physical_bounds(self) -> "CoreDistribution":
        if not (self.min_radius_nm <= self.radius_nm <= self.max_radius_nm):
            msg = "truncation bounds must satisfy min_radius_nm <= radius_nm <= max_radius_nm"
            raise ValueError(msg)
        if self.distribution is DistributionKind.MONODISPERSE and self.sigma_ln != 0.0:
            msg = "monodisperse core distribution requires sigma_ln == 0.0"
            raise ValueError(msg)
        if self.distribution is DistributionKind.LOGNORMAL:
            if self.sigma_ln <= 0.0:
                msg = "lognormal core distribution requires sigma_ln > 0.0"
                raise ValueError(msg)
            if self.min_radius_nm >= self.max_radius_nm:
                msg = "lognormal core distribution requires min_radius_nm < max_radius_nm"
                raise ValueError(msg)
        return self


class LayerSpec(BaseModel):
    """Concentric or heterogeneous shell layer around a nanoparticle core."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    material: NonEmptyStr
    density_g_cm3: PositiveFloat
    thickness_nm: NonNegativeFloat
    thickness_sd_nm: NonNegativeFloat = 0.0
    porosity: Annotated[float, Field(default=0.0, ge=0.0, lt=1.0, allow_inf_nan=False)]
    eccentricity_offset_nm: tuple[FiniteFloat, FiniteFloat, FiniteFloat] = (
        0.0,
        0.0,
        0.0,
    )
    coverage_fraction: Annotated[
        float, Field(default=1.0, gt=0.0, le=1.0, allow_inf_nan=False)
    ]
    data_origin: DataOrigin
    source_id: NonEmptyStr | None = None

    @model_validator(mode="after")
    def _validate_zero_thickness_sd(self) -> "LayerSpec":
        if self.thickness_nm == 0.0 and self.thickness_sd_nm > 0.0:
            msg = "zero-thickness layer requires thickness_sd_nm == 0.0"
            raise ValueError(msg)
        return self


class LigandSpec(BaseModel):
    """Surface-grafted anchor, polymer spacer, or bio-functional targeting ligand."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: NonEmptyStr
    smiles: NonEmptyStr
    mw_da: PositiveFloat
    anchor_type: AnchorType
    grafting_density_per_nm2: PositiveFloat
    source_id: NonEmptyStr | None = None


class NanoparticleSpec(BaseModel):
    """Canonical multiscale specification of a layered, functionalized nanoparticle."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: NonEmptyStr
    core_material: NonEmptyStr
    core_density_g_cm3: PositiveFloat
    core: CoreDistribution
    layers: tuple[LayerSpec, ...] = ()
    ligands: tuple[LigandSpec, ...] = ()
    data_origin: DataOrigin
    source_ids: tuple[NonEmptyStr, ...] = ()

    @model_validator(mode="after")
    def _validate_layer_data_origins(self) -> "NanoparticleSpec":
        if self.data_origin is not DataOrigin.UNIT_TEST_SYNTHETIC:
            for layer in self.layers:
                if layer.data_origin is DataOrigin.UNIT_TEST_SYNTHETIC:
                    msg = (
                        "unit_test_synthetic layer cannot be embedded in a "
                        f"{self.data_origin.value} NanoparticleSpec"
                    )
                    raise ValueError(msg)
        return self


def fe3o4_sio2_peg_rgd_fixture() -> NanoparticleSpec:
    """Return the v0.1 Fe3O4@SiO2@PEG-RGD benchmark NanoparticleSpec.

    All ligand SMILES correspond verbatim to verified PubChem entries pinned in
    data/manifests/v01_sources.yaml under real_public provenance.
    """
    return NanoparticleSpec(
        name="Fe3O4@SiO2@PEG-RGD",
        core_material="Fe3O4",
        core_density_g_cm3=5.20,
        core=CoreDistribution(
            distribution=DistributionKind.LOGNORMAL,
            radius_nm=6.0,
            sigma_ln=0.22,
            min_radius_nm=2.5,
            max_radius_nm=15.0,
        ),
        layers=(
            LayerSpec(
                material="SiO2",
                density_g_cm3=2.20,
                thickness_nm=4.0,
                thickness_sd_nm=0.4,
                porosity=0.08,
                eccentricity_offset_nm=(0.3, 0.0, 0.0),
                coverage_fraction=0.96,
                data_origin=DataOrigin.REAL_PUBLIC,
                source_id="cod_1011097_quartz_sio2",
            ),
        ),
        ligands=(
            LigandSpec(
                name="(3-Aminopropyl)triethoxysilane (APTES)",
                smiles="CCO[Si](CCCN)(OCC)OCC",
                mw_da=221.37,
                anchor_type=AnchorType.SILANE,
                grafting_density_per_nm2=2.0,
                source_id="pubchem_cid_13521_aptes",
            ),
            LigandSpec(
                name="Octaethylene glycol monomethyl ether (mPEG8-OH)",
                smiles="COCCOCCOCCOCCOCCOCCOCCOCCO",
                mw_da=384.46,
                anchor_type=AnchorType.COVALENT_CONJUGATE,
                grafting_density_per_nm2=1.2,
                source_id="pubchem_cid_526558_mpeg8",
            ),
            LigandSpec(
                name="L-Arginyl-glycyl-L-aspartic acid (linear RGD tripeptide)",
                smiles="C(C[C@@H](C(=O)NCC(=O)N[C@@H](CC(=O)O)C(=O)O)N)CN=C(N)N",
                mw_da=346.34,
                anchor_type=AnchorType.COVALENT_CONJUGATE,
                grafting_density_per_nm2=0.15,
                source_id="pubchem_cid_3328704_linear_rgd",
            ),
        ),
        data_origin=DataOrigin.REAL_PUBLIC,
        source_ids=(
            "cod_9007644_magnetite_fe3o4",
            "cod_1011097_quartz_sio2",
            "pubchem_cid_13521_aptes",
            "pubchem_cid_526558_mpeg8",
            "pubchem_cid_3328704_linear_rgd",
        ),
    )


def fe3o4_au_thiol_peg_fixture() -> NanoparticleSpec:
    """Return the v1.0 Fe3O4@Au@thiol-PEG-cRGDfK benchmark NanoparticleSpec.

    Combines a magnetite core (COD:9007644), an fcc gold shell (COD:9008463),
    a thiol-anchored oligo-PEG spacer (HS-PEG4-OH, PubChem CID:10465720), and
    a cyclic RGDfK targeting peptide (PubChem CID:10196873), with all SMILES
    verified verbatim against data/manifests/v01_sources.yaml.
    """
    return NanoparticleSpec(
        name="Fe3O4@Au@thiol-PEG-cRGDfK",
        core_material="Fe3O4",
        core_density_g_cm3=5.20,
        core=CoreDistribution(
            distribution=DistributionKind.LOGNORMAL,
            radius_nm=6.0,
            sigma_ln=0.20,
            min_radius_nm=2.5,
            max_radius_nm=15.0,
        ),
        layers=(
            LayerSpec(
                material="Au",
                density_g_cm3=19.32,
                thickness_nm=3.0,
                thickness_sd_nm=0.3,
                porosity=0.02,
                eccentricity_offset_nm=(0.2, 0.0, 0.0),
                coverage_fraction=0.94,
                data_origin=DataOrigin.REAL_PUBLIC,
                source_id="cod_9008463_gold_au",
            ),
        ),
        ligands=(
            LigandSpec(
                name="2-[2-[2-(2-Sulfanylethoxy)ethoxy]ethoxy]ethanol (HS-PEG4-OH)",
                smiles="C(COCCOCCOCCS)O",
                mw_da=210.29,
                anchor_type=AnchorType.THIOL,
                grafting_density_per_nm2=2.5,
                source_id="pubchem_cid_10465720_thiol_peg4",
            ),
            LigandSpec(
                name="Cyclo(-Arg-Gly-Asp-D-Phe-Lys-) (c(RGDfK))",
                smiles=(
                    "C1C(=O)N[C@H](C(=O)N[C@@H](C(=O)N[C@H](C(=O)N[C@H](C(=O)N1)"
                    "CCCN=C(N)N)CCCCN)CC2=CC=CC=C2)CC(=O)O"
                ),
                mw_da=603.68,
                anchor_type=AnchorType.COVALENT_CONJUGATE,
                grafting_density_per_nm2=0.20,
                source_id="pubchem_cid_10196873_cyclic_rgdfk",
            ),
        ),
        data_origin=DataOrigin.REAL_PUBLIC,
        source_ids=(
            "cod_9007644_magnetite_fe3o4",
            "cod_9008463_gold_au",
            "pubchem_cid_10465720_thiol_peg4",
            "pubchem_cid_10196873_cyclic_rgdfk",
        ),
    )


__all__ = [
    "AnchorType",
    "CoreDistribution",
    "DataOrigin",
    "DistributionKind",
    "LayerSpec",
    "LigandSpec",
    "NanoparticleSpec",
    "fe3o4_au_thiol_peg_fixture",
    "fe3o4_sio2_peg_rgd_fixture",
]
