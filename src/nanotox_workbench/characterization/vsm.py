"""Deterministic VSM hysteresis QC: remanence regime and core-shell mass-dilution checks.

Physics references used for defaults:

* Bulk magnetite Fe3O4 saturation magnetization: ~92 emu/g near 300 K, ~98 emu/g as T -> 0 K.
  The default core reference is a two-step approximation: 98 emu/g below 250 K and 92 emu/g
  at or above 250 K. It is not interpolated and is only meaningful below the magnetite Curie
  temperature (~858 K), above which Fe3O4 is paramagnetic.
* Stoner-Wohlfarth remanence ratio Mr/Ms for randomly oriented, non-interacting single-domain
  particles: 0.5 (uniaxial anisotropy), 0.832 (cubic, K1 > 0), 0.866 (cubic, K1 < 0).
* Densities (g/cm^3): Fe3O4 5.18, amorphous SiO2 2.20, Au 19.32.
"""

import math
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from nanotox_workbench.schemas.magnetometry import MassNormalizationBasis, VSMRecord
from nanotox_workbench.schemas.verification import CheckStatus, VerificationCheck

MAGNETITE_MS_300K_EMU_PER_G: float = 92.0
MAGNETITE_MS_0K_EMU_PER_G: float = 98.0
MAGNETITE_DENSITY_G_PER_CM3: float = 5.18
ROOM_TEMPERATURE_REFERENCE_MIN_K: float = 250.0
# Ferrimagnetic-to-paramagnetic transition of bulk magnetite.
MAGNETITE_CURIE_TEMPERATURE_K: float = 858.0
# Lower bound of the temperature range in which the bulk Ms reference is applied.
MIN_REFERENCE_TEMPERATURE_K: float = 1.0

# Upper Stoner-Wohlfarth bound for randomly oriented non-interacting particles (cubic, K1 < 0).
STONER_WOHLFARTH_MAX_REMANENCE_RATIO: float = 0.866

DEFAULT_SPM_MAX_REMANENCE_RATIO: float = 0.05
DEFAULT_SPM_MAX_COERCIVITY_OE: float = 20.0
DEFAULT_SATURATION_FIELD_T: float = 1.0
DEFAULT_DILUTION_UPPER_TOLERANCE: float = 0.10
DEFAULT_DILUTION_MIN_RATIO: float = 0.50


class ShellMaterial(StrEnum):
    """Non-magnetic shell material of a core-shell Fe3O4 particle."""

    SIO2 = "SiO2"
    AU = "Au"


SHELL_DENSITY_G_PER_CM3: dict[ShellMaterial, float] = {
    ShellMaterial.SIO2: 2.20,
    ShellMaterial.AU: 19.32,
}


class VSMHysteresisAnalysis(BaseModel):
    """Derived hysteresis descriptors with the verification check that summarizes them."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    remanence_ratio: float = Field(ge=0, le=1, allow_inf_nan=False)
    superparamagnetic: bool
    check: VerificationCheck


def _require_positive_finite(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        msg = f"{name} must be finite and > 0, got {value!r}"
        raise ValueError(msg)


def analyze_vsm_hysteresis(
    record: VSMRecord,
    *,
    spm_max_remanence_ratio: float = DEFAULT_SPM_MAX_REMANENCE_RATIO,
    spm_max_coercivity_Oe: float = DEFAULT_SPM_MAX_COERCIVITY_OE,
    saturation_field_T: float = DEFAULT_SATURATION_FIELD_T,
) -> VSMHysteresisAnalysis:
    """Compute Mr/Ms, flag the superparamagnetic regime, and audit loop self-consistency.

    The superparamagnetic flag requires both a negligible remanence ratio and a coercive field
    within the instrument residual-field band. Mixed signatures, remanence ratios above the
    Stoner-Wohlfarth random-ensemble limit, or a maximum field below the saturation field all
    produce a WARN.
    """
    _require_positive_finite("spm_max_remanence_ratio", spm_max_remanence_ratio)
    if spm_max_remanence_ratio >= 1.0:
        msg = f"spm_max_remanence_ratio must be < 1, got {spm_max_remanence_ratio!r}"
        raise ValueError(msg)
    _require_positive_finite("spm_max_coercivity_Oe", spm_max_coercivity_Oe)
    _require_positive_finite("saturation_field_T", saturation_field_T)

    ratio = record.Mr_emu_per_g / record.Ms_emu_per_g
    low_remanence = ratio <= spm_max_remanence_ratio
    low_coercivity = record.Hc_Oe <= spm_max_coercivity_Oe
    superparamagnetic = low_remanence and low_coercivity

    notes: list[str] = []
    if low_remanence != low_coercivity:
        notes.append(
            "mixed signature: remanence and coercivity disagree on regime "
            "(residual-field offset, broad size distribution, or interparticle interactions)"
        )
    if ratio > STONER_WOHLFARTH_MAX_REMANENCE_RATIO:
        notes.append(
            f"Mr/Ms above Stoner-Wohlfarth random-ensemble limit "
            f"{STONER_WOHLFARTH_MAX_REMANENCE_RATIO:.3f} (cubic K1 < 0; "
            "texture, alignment, or loop artefact)"
        )
    if record.max_field_T < saturation_field_T:
        notes.append(
            f"max field {record.max_field_T:.2f} T below saturation field "
            f"{saturation_field_T:.2f} T; Ms may be underestimated"
        )

    regime = "superparamagnetic" if superparamagnetic else "blocked/ferrimagnetic"
    note_text = f"; {'; '.join(notes)}" if notes else ""
    check = VerificationCheck(
        check_name="vsm_hysteresis_regime",
        status=CheckStatus.WARN if notes else CheckStatus.PASS,
        mechanism=(
            "Remanence ratio Mr/Ms and coercive field Hc compared against superparamagnetic "
            "thresholds, the Stoner-Wohlfarth random-ensemble limit, and saturation field"
        ),
        trigger_condition=(
            f"(Mr/Ms <= {spm_max_remanence_ratio:.3f}) != (Hc <= {spm_max_coercivity_Oe:.1f} Oe) "
            f"or Mr/Ms > {STONER_WOHLFARTH_MAX_REMANENCE_RATIO:.3f} "
            f"or max_field < {saturation_field_T:.2f} T"
        ),
        scientific_rationale=(
            "Above the blocking temperature, thermally activated Neel relaxation drives both "
            "Mr and Hc to ~0 on the VSM timescale; a blocked single-domain ensemble shows "
            "Mr/Ms up to 0.5 (uniaxial) or 0.832-0.866 (cubic). An unsaturated loop biases Ms "
            "and therefore Mr/Ms."
        ),
        measured_vs_threshold=(
            f"T={record.temperature_K:.1f} K, Mr/Ms={ratio:.4f} "
            f"(SPM limit <= {spm_max_remanence_ratio:.3f}), Hc={record.Hc_Oe:.1f} Oe "
            f"(SPM limit <= {spm_max_coercivity_Oe:.1f} Oe), max_field={record.max_field_T:.2f} T "
            f"-> {regime}{note_text}"
        ),
    )
    return VSMHysteresisAnalysis(
        remanence_ratio=ratio, superparamagnetic=superparamagnetic, check=check
    )


def core_mass_fraction(
    core_diameter_nm: float,
    shell_thickness_nm: float,
    shell_material: ShellMaterial | str,
    *,
    core_density_g_per_cm3: float = MAGNETITE_DENSITY_G_PER_CM3,
    shell_density_g_per_cm3: float | None = None,
) -> float:
    """Return the Fe3O4 core mass fraction of a concentric spherical core-shell particle."""
    _require_positive_finite("core_diameter_nm", core_diameter_nm)
    if not math.isfinite(shell_thickness_nm) or shell_thickness_nm < 0.0:
        msg = f"shell_thickness_nm must be finite and >= 0, got {shell_thickness_nm!r}"
        raise ValueError(msg)
    _require_positive_finite("core_density_g_per_cm3", core_density_g_per_cm3)
    material = ShellMaterial(shell_material)
    rho_shell = (
        SHELL_DENSITY_G_PER_CM3[material]
        if shell_density_g_per_cm3 is None
        else shell_density_g_per_cm3
    )
    _require_positive_finite("shell_density_g_per_cm3", rho_shell)

    r_core = core_diameter_nm / 2.0
    r_total = r_core + shell_thickness_nm
    # The common 4/3 pi factor cancels in the mass ratio.
    core_mass = core_density_g_per_cm3 * r_core**3
    shell_mass = rho_shell * (r_total**3 - r_core**3)
    return core_mass / (core_mass + shell_mass)


def check_vsm_core_mass_dilution(
    record: VSMRecord,
    *,
    core_diameter_nm: float,
    shell_thickness_nm: float,
    shell_material: ShellMaterial | str,
    core_reference_Ms_emu_per_g: float | None = None,
    shell_density_g_per_cm3: float | None = None,
    upper_tolerance: float = DEFAULT_DILUTION_UPPER_TOLERANCE,
    min_ratio: float = DEFAULT_DILUTION_MIN_RATIO,
) -> VerificationCheck:
    """Compare apparent total-particle Ms against the core-mass-diluted Fe3O4 upper bound.

    Expected total-mass Ms is ``w_core * Ms_core``, where ``w_core`` is the Fe3O4 mass
    fraction of a concentric Fe3O4@SiO2 or Fe3O4@Au sphere. A total-mass Ms above this bound
    (beyond ``upper_tolerance``) is unphysical and FAILs, typically because the moment was
    normalized by core mass only. A value below ``min_ratio`` of the bound WARNs.
    For records normalized by magnetic core mass, the reported Ms is checked against the
    undiluted core reference and the implied total-mass Ms is reported.

    Unless ``core_reference_Ms_emu_per_g`` is given, ``Ms_core`` is the bulk Fe3O4 value:
    98 emu/g below 250 K and 92 emu/g at or above 250 K. A measurement temperature outside
    [1 K, 858 K) WARNs (a PASS is downgraded; a FAIL is kept): at or above the magnetite
    Curie temperature the ferrimagnetic reference no longer applies.
    """
    if not math.isfinite(upper_tolerance) or upper_tolerance < 0.0:
        msg = f"upper_tolerance must be finite and >= 0, got {upper_tolerance!r}"
        raise ValueError(msg)
    if not math.isfinite(min_ratio) or not (0.0 < min_ratio < 1.0):
        msg = f"min_ratio must be finite and in (0, 1), got {min_ratio!r}"
        raise ValueError(msg)
    temperature = record.temperature_K
    if core_reference_Ms_emu_per_g is None:
        if temperature >= ROOM_TEMPERATURE_REFERENCE_MIN_K:
            ms_core_ref = MAGNETITE_MS_300K_EMU_PER_G
            ref_source = (
                f"bulk Fe3O4 at T >= {ROOM_TEMPERATURE_REFERENCE_MIN_K:.0f} K "
                f"({MAGNETITE_MS_300K_EMU_PER_G:.0f} emu/g)"
            )
        else:
            ms_core_ref = MAGNETITE_MS_0K_EMU_PER_G
            ref_source = (
                f"bulk Fe3O4 at T < {ROOM_TEMPERATURE_REFERENCE_MIN_K:.0f} K "
                f"({MAGNETITE_MS_0K_EMU_PER_G:.0f} emu/g)"
            )
    else:
        ms_core_ref = core_reference_Ms_emu_per_g
        ref_source = "user-supplied"
    _require_positive_finite("core_reference_Ms_emu_per_g", ms_core_ref)

    material = ShellMaterial(shell_material)
    w_core = core_mass_fraction(
        core_diameter_nm,
        shell_thickness_nm,
        material,
        shell_density_g_per_cm3=shell_density_g_per_cm3,
    )
    expected_total = w_core * ms_core_ref
    basis = record.mass_normalization_basis

    if basis is MassNormalizationBasis.TOTAL_NP_MASS:
        apparent_total = record.Ms_emu_per_g
        apparent_core = apparent_total / w_core
    else:
        apparent_core = record.Ms_emu_per_g
        apparent_total = apparent_core * w_core
    ratio = apparent_total / expected_total

    if ratio > 1.0 + upper_tolerance:
        status = CheckStatus.FAIL
        if (
            basis is MassNormalizationBasis.TOTAL_NP_MASS
            and abs(apparent_total - ms_core_ref) <= upper_tolerance * ms_core_ref
        ):
            note = (
                " (exceeds diluted bound; value matches undiluted core Ms, "
                "consistent with core-mass normalization labelled as total-particle mass)"
            )
        else:
            note = " (exceeds physical upper bound for the declared core-shell geometry)"
    elif ratio < min_ratio:
        status = CheckStatus.WARN
        note = (
            " (well below diluted bound: magnetic dead layer/spin canting, partial oxidation, "
            "non-magnetic phases, or shell thicker than declared)"
        )
    else:
        status = CheckStatus.PASS
        note = ""

    if temperature >= MAGNETITE_CURIE_TEMPERATURE_K:
        if status is CheckStatus.PASS:
            status = CheckStatus.WARN
        note += (
            f" (T at or above magnetite Curie temperature {MAGNETITE_CURIE_TEMPERATURE_K:.0f} K: "
            "Fe3O4 is paramagnetic and the ferrimagnetic Ms reference does not apply)"
        )
    elif temperature < MIN_REFERENCE_TEMPERATURE_K:
        if status is CheckStatus.PASS:
            status = CheckStatus.WARN
        note += (
            f" (T below {MIN_REFERENCE_TEMPERATURE_K:.0f} K: outside the range in which the "
            "bulk Ms reference is applied)"
        )

    d_total = core_diameter_nm + 2.0 * shell_thickness_nm
    return VerificationCheck(
        check_name="vsm_core_mass_dilution",
        status=status,
        mechanism=(
            "Concentric-sphere core mass fraction w_core = rho_c r_c^3 / "
            "(rho_c r_c^3 + rho_s (r_t^3 - r_c^3)) scaling the Fe3O4 reference Ms to the "
            "expected total-particle Ms"
        ),
        trigger_condition=(
            f"Ms_total / (w_core * Ms_core_ref) > {1.0 + upper_tolerance:.2f} (FAIL) "
            f"or < {min_ratio:.2f} (WARN), or T outside "
            f"[{MIN_REFERENCE_TEMPERATURE_K:.0f}, {MAGNETITE_CURIE_TEMPERATURE_K:.0f}) K (WARN)"
        ),
        scientific_rationale=(
            "A non-magnetic shell adds mass but no moment, so total-mass Ms is diluted by the "
            "core mass fraction; dense Au shells dilute far more strongly than SiO2 at equal "
            "thickness. Bulk Fe3O4 Ms is an upper bound for nanoscale cores, so a total-mass Ms "
            "above w_core * Ms_core signals a normalization-basis error. The default bulk "
            f"Fe3O4 reference is {MAGNETITE_MS_0K_EMU_PER_G:.0f} emu/g below "
            f"{ROOM_TEMPERATURE_REFERENCE_MIN_K:.0f} K and {MAGNETITE_MS_300K_EMU_PER_G:.0f} "
            f"emu/g at or above it, valid only below the {MAGNETITE_CURIE_TEMPERATURE_K:.0f} K "
            "Curie temperature."
        ),
        measured_vs_threshold=(
            f"Fe3O4@{material.value}: d_core={core_diameter_nm:.2f} nm, "
            f"t_shell={shell_thickness_nm:.2f} nm, d_total={d_total:.2f} nm, "
            f"w_core={w_core:.4f}; basis={basis.value}, "
            f"Ms_total={apparent_total:.2f} emu/g, Ms_core={apparent_core:.2f} emu/g vs "
            f"expected Ms_total={expected_total:.2f} emu/g "
            f"(Ms_core_ref={ms_core_ref:.1f} emu/g, {ref_source}, at T={temperature:.1f} K); "
            f"ratio={ratio:.3f} (pass window [{min_ratio:.2f}, {1.0 + upper_tolerance:.2f}])"
            f"{note}"
        ),
    )
