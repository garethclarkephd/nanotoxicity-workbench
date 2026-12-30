"""Deterministic XPS and FTIR surface QC checks emitting structured ``VerificationCheck``s."""

import math

from nanotox_workbench.schemas.surface_spectroscopy import (
    C1S_ADVENTITIOUS_REFERENCE_EV,
    SAMPLING_DEPTH_IMFP_MULTIPLE,
    FTIRMode,
    FTIRRecord,
    XPSRecord,
)
from nanotox_workbench.schemas.verification import CheckStatus, VerificationCheck

DEFAULT_SHELL_THICKNESS_REL_TOLERANCE: float = 0.3
# Unvalidated default: a heuristic split between patchy (WARN) and largely uncovered (FAIL)
# shells, not calibrated against reference coverage measurements.
DEFAULT_MIN_SHELL_COVERAGE_FRACTION: float = 0.5

# Stoichiometric magnetite Fe3O4 = Fe2+ Fe3+_2 O4 -> Fe2+/Fe3+ = 0.5.
MAGNETITE_FE2_FE3_RATIO: float = 0.5
DEFAULT_FE2_FE3_TOLERANCE: float = 0.1

DEFAULT_C1S_WARN_DRIFT_EV: float = 0.1
DEFAULT_C1S_FAIL_DRIFT_EV: float = 0.5
# Absolute slack on drift thresholds so binary floating-point error in observed - reference
# does not make equal-magnitude drifts (e.g. 284.7 and 284.9 eV) classify differently.
C1S_DRIFT_COMPARISON_EPSILON_EV: float = 1e-9

DEFAULT_FTIR_MIN_SHIFT_CM1: float = 10.0
# ATR band positions sit a few cm-1 below transmission positions (anomalous dispersion).
ATR_TRANSMISSION_OFFSET_ALLOWANCE_CM1: float = 5.0
# H-O-H bending of water adsorbed by hygroscopic KBr pellets.
KBR_WATER_BEND_WINDOW_CM1: tuple[float, float] = (1590.0, 1670.0)


def _require_finite_positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        msg = f"{name} must be finite and > 0, got {value!r}"
        raise ValueError(msg)


def beer_lambert_overlayer_thickness_nm(
    intensity_ratio: float, imfp_nm: float, emission_angle_deg: float = 0.0
) -> float:
    """Overlayer thickness ``t = -lambda cos(theta) ln(I / I0)`` for a uniform planar shell."""
    if not math.isfinite(intensity_ratio) or not (0.0 < intensity_ratio <= 1.0):
        msg = f"intensity_ratio must be finite and in (0, 1], got {intensity_ratio!r}"
        raise ValueError(msg)
    _require_finite_positive("imfp_nm", imfp_nm)
    if not math.isfinite(emission_angle_deg) or not (0.0 <= emission_angle_deg < 90.0):
        msg = f"emission_angle_deg must be finite and in [0, 90), got {emission_angle_deg!r}"
        raise ValueError(msg)
    if intensity_ratio == 1.0:
        return 0.0
    attenuation_length = imfp_nm * math.cos(math.radians(emission_angle_deg))
    return -attenuation_length * math.log(intensity_ratio)


def check_xps_shell_attenuation(
    record: XPSRecord,
    reference_shell_thickness_nm: float,
    *,
    rel_tolerance: float = DEFAULT_SHELL_THICKNESS_REL_TOLERANCE,
    min_coverage_fraction: float = DEFAULT_MIN_SHELL_COVERAGE_FRACTION,
    reference_label: str = "TEM shell thickness",
) -> VerificationCheck:
    """Cross-check core-level attenuation thickness against an independent shell thickness.

    A uniform shell of thickness ``t`` attenuates the core photoelectron signal as
    ``I / I0 = exp(-t / (lambda cos(theta)))``. A patchy shell with coverage ``f`` gives
    ``I / I0 = (1 - f) + f exp(-t / (lambda cos(theta)))``, so an XPS thickness well below
    the reference thickness indicates pinholes or incomplete coverage. An estimated coverage
    below ``min_coverage_fraction`` FAILs even when ``t_XPS`` lies inside the tolerance window.
    The default ``min_coverage_fraction`` of 0.5 is an unvalidated heuristic.

    The planar model ignores spherical curvature: photoelectrons leaving a curved core-shell
    particle traverse, on average, a longer path through the shell than the radial thickness,
    so the planar ``t_XPS`` is biased high for particles comparable in size to lambda.
    """
    _require_finite_positive("reference_shell_thickness_nm", reference_shell_thickness_nm)
    _require_finite_positive("rel_tolerance", rel_tolerance)
    if rel_tolerance >= 1.0:
        msg = f"rel_tolerance must be < 1, got {rel_tolerance!r}"
        raise ValueError(msg)
    if not math.isfinite(min_coverage_fraction) or not (0.0 <= min_coverage_fraction <= 1.0):
        msg = f"min_coverage_fraction must be finite and in [0, 1], got {min_coverage_fraction!r}"
        raise ValueError(msg)
    if record.core_peak_area is None or record.core_reference_peak_area is None:
        msg = "core_peak_area and core_reference_peak_area are required for shell attenuation"
        raise ValueError(msg)

    imfp = record.effective_imfp_nm
    cos_theta = math.cos(math.radians(record.emission_angle_deg))
    attenuation_length = imfp * cos_theta
    probe_depth = SAMPLING_DEPTH_IMFP_MULTIPLE * attenuation_length
    ratio = record.core_peak_area / record.core_reference_peak_area
    ratio_floor = math.exp(-SAMPLING_DEPTH_IMFP_MULTIPLE)
    t_ref = reference_shell_thickness_nm
    expected_ratio = math.exp(-t_ref / attenuation_length)
    lower = t_ref * (1.0 - rel_tolerance)
    upper = t_ref * (1.0 + rel_tolerance)

    if ratio >= 1.0:
        t_xps_text = "0.00 nm (no attenuation)"
        coverage = 0.0
        status = CheckStatus.FAIL
        note = " (core signal unattenuated: shell absent or reference intensity mismatched)"
    elif ratio <= ratio_floor:
        t_xps_text = f">= {probe_depth:.2f} nm (beyond sampling depth)"
        coverage = 1.0
        if upper >= probe_depth:
            status = CheckStatus.PASS
            note = " (reference shell beyond XPS sampling depth; only a lower bound is testable)"
        else:
            status = CheckStatus.WARN
            note = " (excess overlayer: shell thicker than reference or adventitious/ligand layer)"
    else:
        t_xps = -attenuation_length * math.log(ratio)
        t_xps_text = f"{t_xps:.2f} nm"
        # 1 - exp(-x) via expm1 keeps precision (and a non-zero value) for tiny t_ref/lambda.
        uniform_attenuation = -math.expm1(-t_ref / attenuation_length)
        coverage = (
            1.0 if uniform_attenuation <= 0.0 else min(1.0, (1.0 - ratio) / uniform_attenuation)
        )
        if coverage < min_coverage_fraction:
            status = CheckStatus.FAIL
            note = f" (patchy/incomplete shell: estimated coverage f={coverage:.2f})"
        elif lower <= t_xps <= upper:
            status = CheckStatus.PASS
            note = ""
        elif t_xps < lower:
            status = CheckStatus.WARN
            note = f" (patchy/incomplete shell: estimated coverage f={coverage:.2f})"
        else:
            status = CheckStatus.WARN
            note = " (excess overlayer: shell thicker than reference or adventitious/ligand layer)"

    return VerificationCheck(
        check_name="xps_shell_attenuation",
        status=status,
        mechanism=(
            "Beer-Lambert core photoelectron attenuation t = -lambda cos(theta) ln(I/I0) "
            "cross-checked against an independent shell thickness, with patchy-overlayer "
            "coverage f = (1 - I/I0) / (1 - exp(-t_ref / (lambda cos(theta))))"
        ),
        trigger_condition=(
            f"t_XPS outside [{lower:.2f}, {upper:.2f}] nm (+/-{rel_tolerance:.0%} of "
            f"{reference_label}) or coverage f < {min_coverage_fraction:.2f} or I/I0 >= 1"
        ),
        scientific_rationale=(
            "Core-level intensity decays exponentially with overlayer thickness on the scale "
            "of the inelastic mean free path, so XPS probes only ~3 lambda cos(theta). An "
            "attenuation thickness below the microscopy shell thickness indicates pinholes or "
            "islands exposing the core; above it indicates an extra carbonaceous or ligand "
            "overlayer. Spherical curvature lengthens the mean photoelectron exit path through "
            "the shell, so the planar t_XPS is biased high for particles comparable in size to "
            "lambda, hence the relative tolerance. The effective attenuation length is "
            "approximated by the IMFP."
        ),
        measured_vs_threshold=(
            f"I/I0={ratio:.4f} (uniform-shell expectation {expected_ratio:.4f}), "
            f"lambda={imfp:.2f} nm, theta={record.emission_angle_deg:.1f} deg, "
            f"sampling depth={probe_depth:.2f} nm, t_XPS={t_xps_text} vs "
            f"t_ref={t_ref:.2f} nm, coverage f={coverage:.2f}{note}"
        ),
    )


def check_xps_fe_oxidation_ratio(
    record: XPSRecord,
    *,
    expected_ratio: float = MAGNETITE_FE2_FE3_RATIO,
    tolerance: float = DEFAULT_FE2_FE3_TOLERANCE,
    phase_label: str = "magnetite Fe3O4",
) -> VerificationCheck:
    """Compare the Fe 2p Fe2+/Fe3+ area ratio with the expected iron-oxide stoichiometry."""
    if not math.isfinite(expected_ratio) or expected_ratio < 0.0:
        msg = f"expected_ratio must be finite and >= 0, got {expected_ratio!r}"
        raise ValueError(msg)
    _require_finite_positive("tolerance", tolerance)
    if record.fe2_peak_area is None or record.fe3_peak_area is None:
        msg = "fe2_peak_area and fe3_peak_area are required for the Fe oxidation ratio check"
        raise ValueError(msg)

    ratio = record.fe2_peak_area / record.fe3_peak_area
    delta = ratio - expected_ratio
    if abs(delta) <= tolerance:
        status = CheckStatus.PASS
        note = ""
    elif delta < 0.0:
        status = CheckStatus.WARN
        note = " (Fe2+ depleted: surface oxidation toward maghemite gamma-Fe2O3)"
    else:
        status = CheckStatus.WARN
        note = " (Fe2+ excess: wustite-like FeO or reduced surface)"

    return VerificationCheck(
        check_name="xps_fe_oxidation_ratio",
        status=status,
        mechanism=(
            "Fe 2p3/2 multiplet/satellite deconvolution area ratio Fe2+/Fe3+ compared with "
            "the stoichiometric ratio of the declared iron-oxide phase"
        ),
        trigger_condition=(
            f"|Fe2+/Fe3+ - {expected_ratio:.2f}| > {tolerance:.2f} for {phase_label}"
        ),
        scientific_rationale=(
            "Magnetite has Fe2+/Fe3+ = 0.5 while maghemite has no Fe2+; both share the "
            "spinel lattice, so XRD alone cannot separate them. XPS samples only the outer "
            "few nm, so a depleted ratio flags surface oxidation that changes magnetic and "
            "redox behaviour even when the bulk phase assignment is correct."
        ),
        measured_vs_threshold=(
            f"Fe2+ area={record.fe2_peak_area:.4g}, Fe3+ area={record.fe3_peak_area:.4g}, "
            f"ratio={ratio:.3f} vs expected {expected_ratio:.3f} "
            f"(|delta|={abs(delta):.3f}, limit <= {tolerance:.3f}){note}"
        ),
    )


def check_xps_c1s_calibration(
    record: XPSRecord,
    *,
    warn_drift_eV: float = DEFAULT_C1S_WARN_DRIFT_EV,
    fail_drift_eV: float = DEFAULT_C1S_FAIL_DRIFT_EV,
) -> VerificationCheck:
    """Flag drift of the adventitious C 1s peak from the 284.8 eV charge reference."""
    _require_finite_positive("warn_drift_eV", warn_drift_eV)
    _require_finite_positive("fail_drift_eV", fail_drift_eV)
    if fail_drift_eV <= warn_drift_eV:
        msg = "fail_drift_eV must exceed warn_drift_eV"
        raise ValueError(msg)
    if record.c1s_observed_eV is None:
        msg = "c1s_observed_eV is required for the C 1s calibration check"
        raise ValueError(msg)

    drift = record.c1s_observed_eV - record.c1s_reference_eV
    magnitude = abs(drift)
    eps = C1S_DRIFT_COMPARISON_EPSILON_EV
    if magnitude <= warn_drift_eV + eps:
        status = CheckStatus.PASS
        note = ""
    elif magnitude <= fail_drift_eV + eps:
        status = CheckStatus.WARN
        note = " (residual charging: shift all binding energies by -drift)"
    else:
        status = CheckStatus.FAIL
        note = " (uncorrected/differential charging or misassigned C 1s component)"

    return VerificationCheck(
        check_name="xps_c1s_calibration",
        status=status,
        mechanism=(
            "Binding-energy scale drift = observed adventitious C 1s (C-C/C-H) position "
            f"minus the {C1S_ADVENTITIOUS_REFERENCE_EV} eV charge reference"
        ),
        trigger_condition=(
            f"|drift| > {warn_drift_eV:.2f} eV (warn) or > {fail_drift_eV:.2f} eV (fail)"
        ),
        scientific_rationale=(
            "Insulating or poorly grounded nanoparticle powders charge under X-ray "
            "irradiation, rigidly shifting every peak. Residual drift comparable to the "
            "~1 eV Fe2+/Fe3+ or ligand chemical-state separations causes oxidation-state "
            "and bonding misassignments."
        ),
        measured_vs_threshold=(
            f"C 1s observed={record.c1s_observed_eV:.2f} eV vs reference "
            f"{record.c1s_reference_eV:.2f} eV, drift={drift:+.2f} eV "
            f"(warn > {warn_drift_eV:.2f} eV, fail > {fail_drift_eV:.2f} eV){note}"
        ),
    )


def check_ftir_ligand_binding(
    record: FTIRRecord,
    *,
    min_shift_cm1: float = DEFAULT_FTIR_MIN_SHIFT_CM1,
) -> VerificationCheck:
    """Verify a resolvable bound-vs-free ligand band shift as evidence of surface binding.

    The shift is ``nu_bound - nu_free``: negative is a red shift (lower wavenumber on
    binding), positive a blue shift. The required shift is the larger of ``min_shift_cm1``
    and twice the spectral resolution, plus an ATR/transmission allowance when the
    free-ligand reference was recorded in a different (or unstated) sampling mode. Each band
    is screened for the KBr adsorbed-water bend only if its own spectrum was a KBr pellet.
    """
    _require_finite_positive("min_shift_cm1", min_shift_cm1)

    shift = record.bound_ligand_band_cm1 - record.free_ligand_band_cm1
    magnitude = abs(shift)
    required = max(min_shift_cm1, 2.0 * record.resolution_cm1)
    ref_mode = record.free_ligand_reference_mode
    mode_mismatch = ref_mode is None or ref_mode is not record.mode
    if mode_mismatch:
        required += ATR_TRANSMISSION_OFFSET_ALLOWANCE_CM1
    ref_mode_text = ref_mode.value if ref_mode is not None else "unstated"

    water_lo, water_hi = KBR_WATER_BEND_WINDOW_CM1
    bands_with_mode = (
        (record.bound_ligand_band_cm1, record.mode),
        (record.free_ligand_band_cm1, ref_mode),
    )
    water_overlap = any(
        band_mode is FTIRMode.KBR and water_lo <= band <= water_hi
        for band, band_mode in bands_with_mode
    )

    notes: list[str] = []
    if magnitude < required:
        status = CheckStatus.WARN
        notes.append("no resolvable shift: unbound/physisorbed excess ligand or poor washing")
    else:
        status = CheckStatus.PASS
    if water_overlap:
        status = CheckStatus.WARN
        notes.append(
            f"band within KBr adsorbed-water bend window {water_lo:.0f}-{water_hi:.0f} cm-1"
        )
    note = f" ({'; '.join(notes)})" if notes else ""

    direction = "red shift" if shift < 0 else "blue shift" if shift > 0 else "no shift"
    return VerificationCheck(
        check_name="ftir_ligand_binding",
        status=status,
        mechanism=(
            "Band-position shift between free ligand and nanoparticle-bound ligand for the "
            "same vibrational mode, compared with spectral resolution and sampling-mode offsets"
        ),
        trigger_condition=(
            f"|nu_bound - nu_free| < {required:.1f} cm-1 or a band recorded in a KBr pellet "
            "overlaps the adsorbed-water bend"
        ),
        scientific_rationale=(
            "Coordination or covalent attachment perturbs the force constant of the anchoring "
            "group (e.g. carboxylic C=O at ~1700 cm-1 shifting to carboxylate stretches near "
            "1550-1600 cm-1), so an unshifted band indicates free or physisorbed ligand. ATR "
            "band positions are offset from transmission values by anomalous dispersion, and "
            "hygroscopic KBr adds an H-O-H bend that masks bands near 1640 cm-1."
        ),
        measured_vs_threshold=(
            f"ligand={record.ligand_name}, band={record.band_assignment}, "
            f"nu_free={record.free_ligand_band_cm1:.1f} cm-1 ({ref_mode_text}), "
            f"nu_bound={record.bound_ligand_band_cm1:.1f} cm-1 ({record.mode.value}), "
            f"shift={shift:+.1f} cm-1 {direction} (|shift| {'>=' if magnitude >= required else '<'} "
            f"{required:.1f} cm-1, resolution={record.resolution_cm1:.1f} cm-1){note}"
        ),
    )


__all__ = [
    "ATR_TRANSMISSION_OFFSET_ALLOWANCE_CM1",
    "C1S_DRIFT_COMPARISON_EPSILON_EV",
    "DEFAULT_C1S_FAIL_DRIFT_EV",
    "DEFAULT_C1S_WARN_DRIFT_EV",
    "DEFAULT_FE2_FE3_TOLERANCE",
    "DEFAULT_FTIR_MIN_SHIFT_CM1",
    "DEFAULT_MIN_SHELL_COVERAGE_FRACTION",
    "DEFAULT_SHELL_THICKNESS_REL_TOLERANCE",
    "KBR_WATER_BEND_WINDOW_CM1",
    "MAGNETITE_FE2_FE3_RATIO",
    "beer_lambert_overlayer_thickness_nm",
    "check_ftir_ligand_binding",
    "check_xps_c1s_calibration",
    "check_xps_fe_oxidation_ratio",
    "check_xps_shell_attenuation",
]
