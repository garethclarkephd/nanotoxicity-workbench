"""Provenance-badged nanotoxicity endpoint scorecard with OOD refusal guardrails."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator

from nanotox_workbench.schemas.characterization import (
    BioassayRecord,
    DLSZetaRecord,
    RadiationSource,
    TEMRecord,
    XRDRecord,
)
from nanotox_workbench.schemas.nanoparticle import NanoparticleSpec
from nanotox_workbench.schemas.verification import (
    CheckStatus,
    ProvenanceBadge,
    VerificationCheck,
    badge_is_qualified,
)

if TYPE_CHECKING:
    import numpy as np

    from nanotox_workbench.geometry import SAVResult
    from nanotox_workbench.ligands import (
        FloryRegimeResult,
        LigandSpecAnalysisResult,
        StericBurialResult,
    )
    from nanotox_workbench.mva import (
        ApplicabilityDomainResult,
        GBDTSHAPResult,
        PLSModelResult,
    )

NonEmptyStr = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]

_UNMODELED_BADGES: frozenset[ProvenanceBadge] = frozenset(
    {ProvenanceBadge.NOT_MODELED, ProvenanceBadge.UNAVAILABLE}
)


class RiskLevel(StrEnum):
    """Qualitative risk tier for an individual toxicological endpoint."""

    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    OUT_OF_DOMAIN = "out_of_domain"
    NOT_MODELED = "not_modeled"


class SafetyVerdict(StrEnum):
    """Overall scorecard safety verdict governed by AD and verification guardrails."""

    LOW_CONCERN = "low_concern"
    MODERATE_CONCERN = "moderate_concern"
    HIGH_CONCERN = "high_concern"
    INSUFFICIENT_DATA = "insufficient_data"
    REFUSED = "refused"


class ScorecardMetric(BaseModel):
    """Single reported scorecard metric with a mandatory provenance badge."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: NonEmptyStr
    value: bool | int | float | str | None
    unit: str | None = None
    provenance: ProvenanceBadge
    modality: NonEmptyStr
    endpoint: NonEmptyStr
    note: str | None = None
    confidence_interval: tuple[float, float] | None = None
    cv_score: float | None = None

    @model_validator(mode="after")
    def _validate_provenance_and_value(self) -> ScorecardMetric:
        if self.provenance in _UNMODELED_BADGES and self.value is not None:
            msg = (
                f"metric {self.name!r} has provenance {self.provenance.value!r}: "
                "value must be None rather than a silent placeholder"
            )
            raise ValueError(msg)
        if isinstance(self.value, float) and not math.isfinite(self.value):
            msg = f"metric {self.name!r} numeric value must be finite"
            raise ValueError(msg)
        if self.confidence_interval is not None:
            lo, hi = self.confidence_interval
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
                msg = f"metric {self.name!r} confidence_interval must be finite with lo <= hi"
                raise ValueError(msg)
        if self.cv_score is not None and not math.isfinite(self.cv_score):
            msg = f"metric {self.name!r} cv_score must be finite"
            raise ValueError(msg)
        return self


class EndpointAssessment(BaseModel):
    """Structured toxicological assessment for a single endpoint."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    endpoint_name: NonEmptyStr
    risk_level: RiskLevel
    provenance: ProvenanceBadge
    metrics: tuple[ScorecardMetric, ...]
    summary: NonEmptyStr
    status_note: str | None = None


class EndpointScorecard(BaseModel):
    """Aggregated multiscale nanotoxicity scorecard with provenance and OOD guardrails."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: NonEmptyStr
    verdict: SafetyVerdict
    verdict_reason: NonEmptyStr
    refusal_reasons: tuple[str, ...] = ()
    unqualified_verdict_allowed: bool
    endpoints: dict[str, EndpointAssessment]
    metrics: tuple[ScorecardMetric, ...]
    checks: tuple[VerificationCheck, ...]
    modality_provenance: dict[str, ProvenanceBadge]
    missing_modalities: tuple[str, ...]


def _as_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        fval = float(value)
        if math.isfinite(fval):
            return fval
    return None


def _extract_corona_scalar(
    corona: Mapping[str, Any],
    candidate_keys: tuple[str, ...],
) -> float | str | None:
    for key in candidate_keys:
        if key in corona and corona[key] is not None:
            val = corona[key]
            fval = _as_finite_float(val)
            if fval is not None:
                return fval
            if isinstance(val, str) and val.strip():
                return val.strip()

    for container_key in ("proteins", "protein_results", "interactions"):
        entries = corona.get(container_key)
        if isinstance(entries, Sequence) and not isinstance(entries, str | bytes):
            numeric_vals: list[float] = []
            for item in entries:
                if not isinstance(item, Mapping):
                    continue
                for key in candidate_keys:
                    fval = _as_finite_float(item.get(key))
                    if fval is not None:
                        numeric_vals.append(fval)
                        break
            if numeric_vals:
                return max(numeric_vals)
        elif isinstance(entries, Mapping):
            numeric_vals = []
            for item in entries.values():
                if not isinstance(item, Mapping):
                    continue
                for key in candidate_keys:
                    fval = _as_finite_float(item.get(key))
                    if fval is not None:
                        numeric_vals.append(fval)
                        break
            if numeric_vals:
                return max(numeric_vals)
    return None


def _risk_from_score(value: float | str | None) -> RiskLevel | None:
    if value is None:
        return None
    if isinstance(value, str):
        low = value.lower()
        if "high" in low:
            return RiskLevel.HIGH
        if "mod" in low or "med" in low or "elev" in low:
            return RiskLevel.MODERATE
        if "low" in low:
            return RiskLevel.LOW
        return None
    if value >= 0.7:
        return RiskLevel.HIGH
    if value >= 0.35:
        return RiskLevel.MODERATE
    return RiskLevel.LOW


def _max_risk(levels: Sequence[RiskLevel]) -> RiskLevel:
    order = {
        RiskLevel.NOT_MODELED: 0,
        RiskLevel.LOW: 1,
        RiskLevel.MODERATE: 2,
        RiskLevel.HIGH: 3,
        RiskLevel.OUT_OF_DOMAIN: 4,
    }
    return max(levels, key=lambda lvl: order[lvl])


def _risk_from_electrostatic_kt(value: float | str | None) -> RiskLevel | None:
    """Map signed screened-charge interaction energy (k_B T) to risk tiers.

    Aligned with ``corona.interface.DEFAULT_ATTRACTION_WARN_KT`` (1.0 k_B T):
    net repulsion (<= 0) and sub-thermal attraction (< 1.0 k_B T) are LOW,
    1.0 <= score < 2.0 k_B T is MODERATE, and >= 2.0 k_B T is HIGH.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return _risk_from_score(value)
    if value >= 2.0:
        return RiskLevel.HIGH
    if value >= 1.0:
        return RiskLevel.MODERATE
    return RiskLevel.LOW


def _is_ad_check(check: VerificationCheck) -> bool:
    name = check.check_name.lower()
    return (
        name == "applicability_domain_hotelling_t2"
        or "applicability_domain" in name
        or "ood" in re.split(r"[^a-z0-9]+", name)
    )


def _extract_corona_checks(corona: Mapping[str, Any]) -> list[VerificationCheck]:
    raw_checks = corona.get("checks")
    if not isinstance(raw_checks, Sequence) or isinstance(raw_checks, str | bytes):
        return []
    parsed: list[VerificationCheck] = []
    for item in raw_checks:
        if isinstance(item, VerificationCheck):
            parsed.append(item)
        elif isinstance(item, Mapping):
            parsed.append(VerificationCheck.model_validate(item))
    return parsed


def _build_fenton_endpoint(
    sav_result: SAVResult | None,
    exposed_core_fraction: float | None,
    measured_ros_fold_change: float | None,
) -> tuple[EndpointAssessment, ProvenanceBadge]:
    metrics: list[ScorecardMetric] = []
    if sav_result is not None:
        metrics.append(
            ScorecardMetric(
                name="sa_to_volume_per_nm",
                value=sav_result.sa_to_volume_per_nm,
                unit="nm^-1",
                provenance=ProvenanceBadge.MECHANISTIC_MODEL,
                modality="geometry",
                endpoint="fenton_ros_risk",
            )
        )
        if sav_result.ssa_m2_per_g is not None:
            metrics.append(
                ScorecardMetric(
                    name="ssa_m2_per_g",
                    value=sav_result.ssa_m2_per_g,
                    unit="m^2/g",
                    provenance=ProvenanceBadge.MECHANISTIC_MODEL,
                    modality="geometry",
                    endpoint="fenton_ros_risk",
                )
            )
        else:
            metrics.append(
                ScorecardMetric(
                    name="ssa_m2_per_g",
                    value=None,
                    unit="m^2/g",
                    provenance=ProvenanceBadge.NOT_MODELED,
                    modality="geometry",
                    endpoint="fenton_ros_risk",
                    note="Core density not supplied; specific surface area not modeled.",
                )
            )
    else:
        metrics.append(
            ScorecardMetric(
                name="sa_to_volume_per_nm",
                value=None,
                unit="nm^-1",
                provenance=ProvenanceBadge.NOT_MODELED,
                modality="geometry",
                endpoint="fenton_ros_risk",
                note="Geometry modality not provided.",
            )
        )

    if exposed_core_fraction is not None:
        metrics.append(
            ScorecardMetric(
                name="exposed_core_fraction",
                value=exposed_core_fraction,
                unit="fraction",
                provenance=ProvenanceBadge.MECHANISTIC_MODEL,
                modality="geometry",
                endpoint="fenton_ros_risk",
            )
        )
    else:
        metrics.append(
            ScorecardMetric(
                name="exposed_core_fraction",
                value=None,
                unit="fraction",
                provenance=ProvenanceBadge.NOT_MODELED,
                modality="geometry",
                endpoint="fenton_ros_risk",
                note="Shell exposure geometry not provided.",
            )
        )

    if measured_ros_fold_change is not None:
        metrics.append(
            ScorecardMetric(
                name="ros_fold_change",
                value=measured_ros_fold_change,
                unit="fold_change",
                provenance=ProvenanceBadge.MEASURED,
                modality="characterization_qc",
                endpoint="fenton_ros_risk",
            )
        )

    has_geometry = sav_result is not None or exposed_core_fraction is not None
    geometry_badge = (
        ProvenanceBadge.MECHANISTIC_MODEL if has_geometry else ProvenanceBadge.NOT_MODELED
    )

    if not has_geometry and measured_ros_fold_change is None:
        assessment = EndpointAssessment(
            endpoint_name="fenton_ros_risk",
            risk_level=RiskLevel.NOT_MODELED,
            provenance=ProvenanceBadge.NOT_MODELED,
            metrics=tuple(metrics),
            summary="Geometry and ROS bioassay inputs absent; Fenton/ROS risk not modeled.",
        )
        return assessment, geometry_badge

    risks: list[RiskLevel] = [RiskLevel.LOW]
    if exposed_core_fraction is not None:
        if exposed_core_fraction >= 0.5:
            risks.append(RiskLevel.HIGH)
        elif exposed_core_fraction >= 0.1:
            risks.append(RiskLevel.MODERATE)
    if sav_result is not None and sav_result.sa_to_volume_per_nm >= 0.6:
        risks.append(RiskLevel.MODERATE)
    if measured_ros_fold_change is not None:
        if measured_ros_fold_change >= 3.0:
            risks.append(RiskLevel.HIGH)
        elif measured_ros_fold_change >= 1.5:
            risks.append(RiskLevel.MODERATE)

    endpoint_badge = (
        ProvenanceBadge.MEASURED
        if measured_ros_fold_change is not None
        else ProvenanceBadge.MECHANISTIC_MODEL
    )
    risk = _max_risk(risks)
    assessment = EndpointAssessment(
        endpoint_name="fenton_ros_risk",
        risk_level=risk,
        provenance=endpoint_badge,
        metrics=tuple(metrics),
        summary=f"Fenton/ion-release ROS risk assessed as {risk.value} ({endpoint_badge.value}).",
    )
    return assessment, geometry_badge


def _build_membrane_endpoint(
    ligand_analyses: Sequence[LigandSpecAnalysisResult] | None,
    flory_regime: FloryRegimeResult | None,
    steric_burial: StericBurialResult | None,
    measured_hemolysis_percent: float | None,
) -> tuple[EndpointAssessment, ProvenanceBadge]:
    metrics: list[ScorecardMetric] = []

    if flory_regime is not None:
        metrics.append(
            ScorecardMetric(
                name="flory_regime",
                value=flory_regime.regime.value,
                provenance=flory_regime.provenance_badge,
                modality="sterics",
                endpoint="membrane_disruption",
            )
        )
        metrics.append(
            ScorecardMetric(
                name="flory_ratio_d_over_rf",
                value=flory_regime.ratio_d_over_rf,
                unit="dimensionless",
                provenance=flory_regime.provenance_badge,
                modality="sterics",
                endpoint="membrane_disruption",
            )
        )
    else:
        metrics.append(
            ScorecardMetric(
                name="flory_regime",
                value=None,
                provenance=ProvenanceBadge.NOT_MODELED,
                modality="sterics",
                endpoint="membrane_disruption",
                note="Ligand grafting regime not provided.",
            )
        )

    if steric_burial is not None:
        metrics.append(
            ScorecardMetric(
                name="steric_burial_ratio",
                value=steric_burial.burial_ratio,
                unit="fraction",
                provenance=steric_burial.provenance_badge,
                modality="sterics",
                endpoint="membrane_disruption",
            )
        )
        metrics.append(
            ScorecardMetric(
                name="ligand_accessible_fraction",
                value=steric_burial.accessible_fraction,
                unit="fraction",
                provenance=steric_burial.provenance_badge,
                modality="sterics",
                endpoint="membrane_disruption",
            )
        )
    else:
        metrics.append(
            ScorecardMetric(
                name="steric_burial_ratio",
                value=None,
                unit="fraction",
                provenance=ProvenanceBadge.NOT_MODELED,
                modality="sterics",
                endpoint="membrane_disruption",
                note="Co-grafted ligand burial not modeled.",
            )
        )

    max_charge_74: float | None = None
    max_charge_50: float | None = None
    if ligand_analyses:
        max_charge_74 = max(a.charge_ph_74.estimated_charge for a in ligand_analyses)
        max_charge_50 = max(a.charge_ph_50.estimated_charge for a in ligand_analyses)
        metrics.append(
            ScorecardMetric(
                name="max_ligand_charge_ph74",
                value=max_charge_74,
                unit="e",
                provenance=ProvenanceBadge.MECHANISTIC_MODEL,
                modality="sterics",
                endpoint="membrane_disruption",
            )
        )
        metrics.append(
            ScorecardMetric(
                name="max_ligand_charge_ph50",
                value=max_charge_50,
                unit="e",
                provenance=ProvenanceBadge.MECHANISTIC_MODEL,
                modality="sterics",
                endpoint="membrane_disruption",
            )
        )

    if measured_hemolysis_percent is not None:
        metrics.append(
            ScorecardMetric(
                name="hemolysis_percent",
                value=measured_hemolysis_percent,
                unit="%",
                provenance=ProvenanceBadge.MEASURED,
                modality="characterization_qc",
                endpoint="membrane_disruption",
            )
        )

    has_sterics = bool(ligand_analyses) or flory_regime is not None or steric_burial is not None
    sterics_badge = (
        ProvenanceBadge.MECHANISTIC_MODEL if has_sterics else ProvenanceBadge.NOT_MODELED
    )

    if not has_sterics and measured_hemolysis_percent is None:
        assessment = EndpointAssessment(
            endpoint_name="membrane_disruption",
            risk_level=RiskLevel.NOT_MODELED,
            provenance=ProvenanceBadge.NOT_MODELED,
            metrics=tuple(metrics),
            summary="Ligand steric and hemolysis inputs absent; membrane disruption not modeled.",
        )
        return assessment, sterics_badge

    risks: list[RiskLevel] = [RiskLevel.LOW]
    if max_charge_74 is not None and max_charge_74 >= 2.0:
        risks.append(RiskLevel.HIGH)
    elif max_charge_74 is not None and max_charge_74 >= 0.5:
        risks.append(RiskLevel.MODERATE)
    if max_charge_50 is not None and max_charge_50 >= 2.0:
        risks.append(RiskLevel.HIGH)
    elif max_charge_50 is not None and max_charge_50 >= 1.0:
        risks.append(RiskLevel.MODERATE)
    if measured_hemolysis_percent is not None:
        if measured_hemolysis_percent >= 10.0:
            risks.append(RiskLevel.HIGH)
        elif measured_hemolysis_percent >= 5.0:
            risks.append(RiskLevel.MODERATE)

    endpoint_badge = (
        ProvenanceBadge.MEASURED
        if measured_hemolysis_percent is not None
        else ProvenanceBadge.MECHANISTIC_MODEL
    )
    risk = _max_risk(risks)
    assessment = EndpointAssessment(
        endpoint_name="membrane_disruption",
        risk_level=risk,
        provenance=endpoint_badge,
        metrics=tuple(metrics),
        summary=f"Membrane disruption/hemolysis risk assessed as {risk.value} ({endpoint_badge.value}).",
    )
    return assessment, sterics_badge


def _build_colloidal_endpoint(
    dls_record: DLSZetaRecord | None,
    tem_record: TEMRecord | None,
    flory_regime: FloryRegimeResult | None,
    dls_tem_check: VerificationCheck | None,
) -> EndpointAssessment:
    metrics: list[ScorecardMetric] = []
    if dls_record is not None:
        metrics.append(
            ScorecardMetric(
                name="hydrodynamic_diameter_nm",
                value=dls_record.Dh_nm,
                unit="nm",
                provenance=ProvenanceBadge.MEASURED,
                modality="characterization_qc",
                endpoint="colloidal_aggregation_risk",
            )
        )
        metrics.append(
            ScorecardMetric(
                name="polydispersity_index",
                value=dls_record.PDI,
                unit="dimensionless",
                provenance=ProvenanceBadge.MEASURED,
                modality="characterization_qc",
                endpoint="colloidal_aggregation_risk",
            )
        )
        metrics.append(
            ScorecardMetric(
                name="zeta_potential_mv",
                value=dls_record.zeta_mV,
                unit="mV",
                provenance=ProvenanceBadge.MEASURED,
                modality="characterization_qc",
                endpoint="colloidal_aggregation_risk",
            )
        )
        if tem_record is not None:
            d_tem_total = tem_record.d_TEM_nm + 2.0 * (tem_record.shell_thickness_nm or 0.0)
            metrics.append(
                ScorecardMetric(
                    name="dls_to_tem_ratio",
                    value=dls_record.Dh_nm / d_tem_total,
                    unit="dimensionless",
                    provenance=ProvenanceBadge.MEASURED,
                    modality="characterization_qc",
                    endpoint="colloidal_aggregation_risk",
                )
            )
    else:
        metrics.append(
            ScorecardMetric(
                name="hydrodynamic_diameter_nm",
                value=None,
                unit="nm",
                provenance=ProvenanceBadge.NOT_MODELED,
                modality="characterization_qc",
                endpoint="colloidal_aggregation_risk",
                note="DLS measurement not provided.",
            )
        )
        metrics.append(
            ScorecardMetric(
                name="zeta_potential_mv",
                value=None,
                unit="mV",
                provenance=ProvenanceBadge.NOT_MODELED,
                modality="characterization_qc",
                endpoint="colloidal_aggregation_risk",
                note="Zeta potential measurement not provided.",
            )
        )

    if dls_record is None and flory_regime is None:
        return EndpointAssessment(
            endpoint_name="colloidal_aggregation_risk",
            risk_level=RiskLevel.NOT_MODELED,
            provenance=ProvenanceBadge.NOT_MODELED,
            metrics=tuple(metrics),
            summary="DLS/zeta and steric stabilization inputs absent; aggregation risk not modeled.",
        )

    risks: list[RiskLevel] = [RiskLevel.LOW]
    if dls_record is not None:
        abs_zp = abs(dls_record.zeta_mV)
        if abs_zp < 10.0 or dls_record.PDI > 0.5:
            risks.append(RiskLevel.HIGH)
        elif abs_zp < 25.0 or dls_record.PDI > 0.3:
            risks.append(RiskLevel.MODERATE)
        if dls_tem_check is not None and dls_tem_check.status is not CheckStatus.PASS:
            risks.append(RiskLevel.MODERATE)
        endpoint_badge = ProvenanceBadge.MEASURED
    else:
        if flory_regime is not None and str(flory_regime.regime) == "mushroom":
            risks.append(RiskLevel.MODERATE)
        endpoint_badge = ProvenanceBadge.MECHANISTIC_MODEL

    risk = _max_risk(risks)
    return EndpointAssessment(
        endpoint_name="colloidal_aggregation_risk",
        risk_level=risk,
        provenance=endpoint_badge,
        metrics=tuple(metrics),
        summary=f"Colloidal aggregation risk assessed as {risk.value} ({endpoint_badge.value}).",
    )


def _build_cytotoxicity_endpoint(
    mva_result: PLSModelResult | GBDTSHAPResult | None,
    applicability_domain: ApplicabilityDomainResult | None,
    cytotoxicity_prediction: float | None,
    cytotoxicity_prediction_ci: tuple[float, float] | None,
    cytotoxicity_unit: str,
    measured_ic50: float | None,
    is_out_of_domain: bool,
) -> tuple[EndpointAssessment, ProvenanceBadge]:
    metrics: list[ScorecardMetric] = []

    if measured_ic50 is not None:
        metrics.append(
            ScorecardMetric(
                name="cytotoxicity_ic50_measured",
                value=measured_ic50,
                unit=cytotoxicity_unit,
                provenance=ProvenanceBadge.MEASURED,
                modality="characterization_qc",
                endpoint="cytotoxicity",
            )
        )

    has_ml_inputs = (
        mva_result is not None
        or applicability_domain is not None
        or cytotoxicity_prediction is not None
        or is_out_of_domain
    )

    if is_out_of_domain:
        ml_badge = ProvenanceBadge.OUT_OF_DOMAIN
    elif mva_result is not None:
        ml_badge = mva_result.provenance
    elif applicability_domain is not None:
        ml_badge = applicability_domain.provenance
    elif cytotoxicity_prediction is not None:
        ml_badge = ProvenanceBadge.CALIBRATED_ML
    else:
        ml_badge = ProvenanceBadge.NOT_MODELED

    cv_score: float | None = None
    if mva_result is not None:
        from nanotox_workbench.mva import GBDTSHAPResult, PLSModelResult

        if isinstance(mva_result, PLSModelResult):
            cv_score = mva_result.q2
            metrics.append(
                ScorecardMetric(
                    name="mva_cv_q2",
                    value=mva_result.q2,
                    unit="dimensionless",
                    provenance=ml_badge,
                    modality="mva_ad",
                    endpoint="cytotoxicity",
                    cv_score=mva_result.q2,
                )
            )
            metrics.append(
                ScorecardMetric(
                    name="mva_cv_rmse",
                    value=mva_result.cv_rmse,
                    provenance=ml_badge,
                    modality="mva_ad",
                    endpoint="cytotoxicity",
                    cv_score=mva_result.q2,
                )
            )
        elif isinstance(mva_result, GBDTSHAPResult):
            cv_score = mva_result.cv_r2
            metrics.append(
                ScorecardMetric(
                    name="mva_cv_r2",
                    value=mva_result.cv_r2,
                    unit="dimensionless",
                    provenance=ml_badge,
                    modality="mva_ad",
                    endpoint="cytotoxicity",
                    cv_score=mva_result.cv_r2,
                )
            )
            metrics.append(
                ScorecardMetric(
                    name="mva_cv_rmse",
                    value=mva_result.cv_rmse,
                    provenance=ml_badge,
                    modality="mva_ad",
                    endpoint="cytotoxicity",
                    cv_score=mva_result.cv_r2,
                )
            )

    if applicability_domain is not None:
        metrics.append(
            ScorecardMetric(
                name="ad_max_hotelling_t2",
                value=max(applicability_domain.query_t2),
                unit="dimensionless",
                provenance=applicability_domain.provenance,
                modality="mva_ad",
                endpoint="cytotoxicity",
            )
        )
        metrics.append(
            ScorecardMetric(
                name="ad_max_q_residual",
                value=max(applicability_domain.query_q),
                unit="dimensionless",
                provenance=applicability_domain.provenance,
                modality="mva_ad",
                endpoint="cytotoxicity",
            )
        )
        metrics.append(
            ScorecardMetric(
                name="ad_n_ood",
                value=applicability_domain.n_ood,
                unit="samples",
                provenance=applicability_domain.provenance,
                modality="mva_ad",
                endpoint="cytotoxicity",
            )
        )

    if cytotoxicity_prediction is not None:
        metrics.append(
            ScorecardMetric(
                name="cytotoxicity_predicted",
                value=cytotoxicity_prediction,
                unit=cytotoxicity_unit,
                provenance=ml_badge,
                modality="mva_ad",
                endpoint="cytotoxicity",
                confidence_interval=cytotoxicity_prediction_ci,
                cv_score=cv_score,
                note=(
                    "Sample is outside applicability domain; prediction is not qualified."
                    if is_out_of_domain
                    else None
                ),
            )
        )

    if not has_ml_inputs and measured_ic50 is None:
        metrics.append(
            ScorecardMetric(
                name="cytotoxicity_ic50",
                value=None,
                unit=cytotoxicity_unit,
                provenance=ProvenanceBadge.NOT_MODELED,
                modality="mva_ad",
                endpoint="cytotoxicity",
                note="No measured IC50 or calibrated MVA cytotoxicity model provided.",
            )
        )
        assessment = EndpointAssessment(
            endpoint_name="cytotoxicity",
            risk_level=RiskLevel.NOT_MODELED,
            provenance=ProvenanceBadge.NOT_MODELED,
            metrics=tuple(metrics),
            summary="Cytotoxicity modality absent; reported as not_modeled.",
        )
        return assessment, ProvenanceBadge.NOT_MODELED

    if is_out_of_domain:
        assessment = EndpointAssessment(
            endpoint_name="cytotoxicity",
            risk_level=RiskLevel.OUT_OF_DOMAIN,
            provenance=ProvenanceBadge.OUT_OF_DOMAIN,
            metrics=tuple(metrics),
            summary="Applicability domain check failed; cytotoxicity prediction is out of domain.",
            status_note="out_of_domain_refusal",
        )
        return assessment, ProvenanceBadge.OUT_OF_DOMAIN

    ic50_ref = measured_ic50 if measured_ic50 is not None else cytotoxicity_prediction
    if ic50_ref is not None:
        if ic50_ref < 10.0:
            risk = RiskLevel.HIGH
        elif ic50_ref < 100.0:
            risk = RiskLevel.MODERATE
        else:
            risk = RiskLevel.LOW
    else:
        risk = RiskLevel.MODERATE if (cv_score is not None and cv_score <= 0.0) else RiskLevel.LOW

    endpoint_badge = ProvenanceBadge.MEASURED if measured_ic50 is not None else ml_badge
    assessment = EndpointAssessment(
        endpoint_name="cytotoxicity",
        risk_level=risk,
        provenance=endpoint_badge,
        metrics=tuple(metrics),
        summary=f"Cytotoxicity assessed as {risk.value} ({endpoint_badge.value}).",
    )
    return assessment, ml_badge


def _build_corona_endpoint(
    corona_result: Mapping[str, Any] | None,
) -> tuple[EndpointAssessment, ProvenanceBadge, list[VerificationCheck]]:
    if corona_result is None or len(corona_result) == 0:
        metrics = (
            ScorecardMetric(
                name="debye_length_nm",
                value=None,
                unit="nm",
                provenance=ProvenanceBadge.NOT_MODELED,
                modality="corona",
                endpoint="corona_immune_activation",
                note="Corona modality not provided; reported as not_modeled rather than zero.",
            ),
            ScorecardMetric(
                name="corona_binding_risk",
                value=None,
                unit="score",
                provenance=ProvenanceBadge.NOT_MODELED,
                modality="corona",
                endpoint="corona_immune_activation",
                note="Corona modality not provided; reported as not_modeled rather than zero.",
            ),
            ScorecardMetric(
                name="corona_unfolding_risk",
                value=None,
                unit="score",
                provenance=ProvenanceBadge.NOT_MODELED,
                modality="corona",
                endpoint="corona_immune_activation",
                note="Corona modality not provided; reported as not_modeled rather than zero.",
            ),
        )
        assessment = EndpointAssessment(
            endpoint_name="corona_immune_activation",
            risk_level=RiskLevel.NOT_MODELED,
            provenance=ProvenanceBadge.NOT_MODELED,
            metrics=metrics,
            summary="Protein corona modality not provided; reported as not_modeled.",
            status_note="corona_not_modeled",
        )
        return assessment, ProvenanceBadge.NOT_MODELED, []

    raw_badge = corona_result.get("provenance") or corona_result.get("provenance_badge")
    badge = (
        ProvenanceBadge(raw_badge) if raw_badge is not None else ProvenanceBadge.MECHANISTIC_MODEL
    )
    corona_checks = _extract_corona_checks(corona_result)

    debye = _extract_corona_scalar(
        corona_result,
        ("debye_length_nm", "kappa_inv_nm", "debye_screening_length_nm"),
    )
    binding_score = _extract_corona_scalar(
        corona_result,
        ("binding_risk", "corona_binding_risk", "orientation_risk"),
    )
    electrostatic_kt = _extract_corona_scalar(
        corona_result,
        ("electrostatic_attraction_score", "attraction_score"),
    )
    unfolding = _extract_corona_scalar(
        corona_result,
        ("unfolding_risk", "corona_unfolding_risk", "delta_rmsd_unfolding_risk"),
    )
    complement = _extract_corona_scalar(
        corona_result,
        ("complement_activation_risk", "immune_activation_risk"),
    )

    any_modeled = any(
        v is not None for v in (debye, binding_score, electrostatic_kt, unfolding, complement)
    )
    if not any_modeled:
        return _build_corona_endpoint(None)

    if binding_score is not None:
        binding_val: float | str | None = binding_score
        binding_unit = "score"
        binding_note: str | None = None
        binding_risk_level = _risk_from_score(binding_score)
        extra_kt_risk_level = _risk_from_electrostatic_kt(electrostatic_kt)
    elif electrostatic_kt is not None:
        binding_val = electrostatic_kt
        binding_unit = "k_B T"
        binding_note = (
            "Screened-charge electrostatic interaction proxy in k_B T "
            "(positive = attraction, <= 0 = repulsion); "
            "thresholds aligned to 1.0 k_B T screening warning."
        )
        binding_risk_level = _risk_from_electrostatic_kt(electrostatic_kt)
        extra_kt_risk_level = None
    else:
        binding_val = None
        binding_unit = "score"
        binding_note = None
        binding_risk_level = None
        extra_kt_risk_level = None

    metrics: list[ScorecardMetric] = []
    for metric_name, val, unit, note in (
        ("debye_length_nm", debye, "nm", None),
        ("corona_binding_risk", binding_val, binding_unit, binding_note),
        ("corona_unfolding_risk", unfolding, "score", None),
    ):
        if val is not None:
            metrics.append(
                ScorecardMetric(
                    name=metric_name,
                    value=val,
                    unit=unit,
                    provenance=badge,
                    modality="corona",
                    endpoint="corona_immune_activation",
                    note=note,
                )
            )
        else:
            metrics.append(
                ScorecardMetric(
                    name=metric_name,
                    value=None,
                    unit=unit,
                    provenance=ProvenanceBadge.NOT_MODELED,
                    modality="corona",
                    endpoint="corona_immune_activation",
                    note=f"{metric_name} absent from corona result; reported as not_modeled.",
                )
            )

    if binding_score is not None and electrostatic_kt is not None:
        metrics.append(
            ScorecardMetric(
                name="corona_electrostatic_score_kt",
                value=electrostatic_kt,
                unit="k_B T",
                provenance=badge,
                modality="corona",
                endpoint="corona_immune_activation",
                note=(
                    "Screened-charge electrostatic interaction proxy in k_B T "
                    "(positive = attraction, <= 0 = repulsion); "
                    "thresholds aligned to 1.0 k_B T screening warning."
                ),
            )
        )

    if complement is not None:
        metrics.append(
            ScorecardMetric(
                name="corona_complement_activation_risk",
                value=complement,
                unit="score",
                provenance=badge,
                modality="corona",
                endpoint="corona_immune_activation",
            )
        )

    risk_candidates = [
        lvl
        for lvl in (
            binding_risk_level,
            extra_kt_risk_level,
            _risk_from_score(unfolding),
            _risk_from_score(complement),
        )
        if lvl is not None
    ]
    risk = _max_risk(risk_candidates) if risk_candidates else RiskLevel.LOW
    assessment = EndpointAssessment(
        endpoint_name="corona_immune_activation",
        risk_level=risk,
        provenance=badge,
        metrics=tuple(metrics),
        summary=f"Protein-corona and immune activation risk assessed as {risk.value} ({badge.value}).",
    )
    return assessment, badge, corona_checks


def _build_hyperthermia_endpoint(
    hyperthermia_data: Mapping[str, Any] | None,
) -> tuple[EndpointAssessment, ProvenanceBadge]:
    if hyperthermia_data is None or len(hyperthermia_data) == 0:
        metrics = (
            ScorecardMetric(
                name="hyperthermia_sar_w_per_g",
                value=None,
                unit="W/g",
                provenance=ProvenanceBadge.NOT_MODELED,
                modality="hyperthermia",
                endpoint="hyperthermia_safety",
                note="requires_hyperthermia_data",
            ),
            ScorecardMetric(
                name="hyperthermia_cem43_min",
                value=None,
                unit="min",
                provenance=ProvenanceBadge.NOT_MODELED,
                modality="hyperthermia",
                endpoint="hyperthermia_safety",
                note="requires_hyperthermia_data",
            ),
        )
        assessment = EndpointAssessment(
            endpoint_name="hyperthermia_safety",
            risk_level=RiskLevel.NOT_MODELED,
            provenance=ProvenanceBadge.NOT_MODELED,
            metrics=metrics,
            summary="Hyperthermia data absent; SAR and CEM43 marked requires_hyperthermia_data.",
            status_note="requires_hyperthermia_data",
        )
        return assessment, ProvenanceBadge.NOT_MODELED

    raw_badge = hyperthermia_data.get("provenance") or hyperthermia_data.get("provenance_badge")
    badge = ProvenanceBadge(raw_badge) if raw_badge is not None else ProvenanceBadge.MEASURED
    sar = _as_finite_float(hyperthermia_data.get("sar_w_per_g"))
    cem43 = _as_finite_float(hyperthermia_data.get("cem43_min"))
    if sar is None and cem43 is None:
        return _build_hyperthermia_endpoint(None)

    metrics_list: list[ScorecardMetric] = []
    for name, val, unit in (
        ("hyperthermia_sar_w_per_g", sar, "W/g"),
        ("hyperthermia_cem43_min", cem43, "min"),
    ):
        if val is not None:
            metrics_list.append(
                ScorecardMetric(
                    name=name,
                    value=val,
                    unit=unit,
                    provenance=badge,
                    modality="hyperthermia",
                    endpoint="hyperthermia_safety",
                )
            )
        else:
            metrics_list.append(
                ScorecardMetric(
                    name=name,
                    value=None,
                    unit=unit,
                    provenance=ProvenanceBadge.NOT_MODELED,
                    modality="hyperthermia",
                    endpoint="hyperthermia_safety",
                    note="requires_hyperthermia_data",
                )
            )

    if cem43 is not None and cem43 >= 240.0:
        risk = RiskLevel.HIGH
    elif cem43 is not None and cem43 >= 60.0:
        risk = RiskLevel.MODERATE
    else:
        risk = RiskLevel.LOW

    assessment = EndpointAssessment(
        endpoint_name="hyperthermia_safety",
        risk_level=risk,
        provenance=badge,
        metrics=tuple(metrics_list),
        summary=f"Hyperthermia safety assessed as {risk.value} ({badge.value}).",
    )
    return assessment, badge


def _resolve_sterics(
    nanoparticle: NanoparticleSpec | None,
    ligand_analyses: Sequence[LigandSpecAnalysisResult] | None,
    flory_regime: FloryRegimeResult | None,
    steric_burial: StericBurialResult | None,
    *,
    ligand_n_conformers: int,
    ligand_seed: int,
) -> tuple[
    tuple[LigandSpecAnalysisResult, ...] | None,
    FloryRegimeResult | None,
    StericBurialResult | None,
]:
    resolved_analyses: tuple[LigandSpecAnalysisResult, ...] | None
    if ligand_analyses is not None:
        resolved_analyses = tuple(ligand_analyses)
    elif nanoparticle is not None and nanoparticle.ligands:
        from nanotox_workbench.ligands import analyze_ligand_spec

        resolved_analyses = tuple(
            analyze_ligand_spec(
                lig,
                n_conformers=ligand_n_conformers,
                seed=ligand_seed,
            )
            for lig in nanoparticle.ligands
        )
    else:
        resolved_analyses = None

    resolved_flory = flory_regime
    if resolved_flory is None and resolved_analyses:
        from nanotox_workbench.ligands import classify_flory_regime

        primary = max(
            resolved_analyses,
            key=lambda item: item.flory_regime.estimated_brush_height_nm,
        )
        resolved_flory = classify_flory_regime(
            primary.ligand.grafting_density_per_nm2,
            flory_radius_nm=primary.flory_regime.flory_radius_nm,
        )

    resolved_burial = steric_burial
    if resolved_burial is None and resolved_analyses and len(resolved_analyses) >= 2:
        from nanotox_workbench.ligands import compute_steric_burial

        brush = max(
            resolved_analyses,
            key=lambda item: item.flory_regime.estimated_brush_height_nm,
        )
        co_ligands = [item for item in resolved_analyses if item is not brush]
        target = min(
            co_ligands,
            key=lambda item: (
                item.ligand.grafting_density_per_nm2,
                item.conformers.end_to_end_distance_nm.mean_nm,
            ),
        )
        resolved_burial = compute_steric_burial(
            target_reach_nm=target.conformers.end_to_end_distance_nm.mean_nm,
            brush_height_nm=brush.flory_regime.estimated_brush_height_nm,
            brush_grafting_density_per_nm2=brush.ligand.grafting_density_per_nm2,
            brush_flory_radius_nm=brush.flory_regime.flory_radius_nm,
        )

    return resolved_analyses, resolved_flory, resolved_burial


def build_endpoint_scorecard(
    *,
    sample_id: str | None = None,
    nanoparticle: NanoparticleSpec | None = None,
    sav_result: SAVResult | None = None,
    exposed_core_fraction: float | None = None,
    pinhole_threshold_nm: float = 0.5,
    ligand_analyses: Sequence[LigandSpecAnalysisResult] | None = None,
    flory_regime: FloryRegimeResult | None = None,
    steric_burial: StericBurialResult | None = None,
    ligand_n_conformers: int = 5,
    ligand_seed: int = 42,
    dls_record: DLSZetaRecord | None = None,
    tem_record: TEMRecord | None = None,
    xrd_record: XRDRecord | None = None,
    xrd_observed_two_theta_deg: float | None = None,
    xrd_declared_source: RadiationSource | str | None = None,
    bioassay_record: BioassayRecord | None = None,
    has_absorbance_control: bool = False,
    has_fluorescence_control: bool = False,
    qc_checks: Sequence[VerificationCheck] | None = None,
    mva_result: PLSModelResult | GBDTSHAPResult | None = None,
    applicability_domain: ApplicabilityDomainResult | None = None,
    ad_calibration_x: np.ndarray | None = None,
    ad_query_x: np.ndarray | None = None,
    ad_alpha: float = 0.05,
    leakage_audit_inputs: Mapping[str, Any] | None = None,
    cytotoxicity_prediction: float | None = None,
    cytotoxicity_prediction_ci: tuple[float, float] | None = None,
    cytotoxicity_unit: str = "ug/mL",
    measured_ic50: float | None = None,
    measured_ros_fold_change: float | None = None,
    measured_hemolysis_percent: float | None = None,
    corona_result: Mapping[str, Any] | None = None,
    hyperthermia_data: Mapping[str, Any] | None = None,
) -> EndpointScorecard:
    """Aggregate geometry, sterics, QC, MVA/AD, and corona results into one scorecard.

    Every reported metric carries a mandatory ``ProvenanceBadge``. Any missing modality
    is reported explicitly as ``ProvenanceBadge.NOT_MODELED`` with ``value=None`` rather
    than a silent zero. If the MVA applicability-domain check fails, any query sample is
    out of domain, or any critical upstream check fails, an unqualified safety verdict is
    refused (``verdict == SafetyVerdict.REFUSED``).
    """
    resolved_sample_id = (
        sample_id.strip()
        if isinstance(sample_id, str) and sample_id.strip()
        else (nanoparticle.name if nanoparticle is not None else "unspecified_sample")
    )

    # 1. Geometry (delegating to nanotox_workbench.geometry)
    resolved_sav = sav_result
    if resolved_sav is None and nanoparticle is not None:
        from nanotox_workbench.geometry import compute_sav_polydisperse

        resolved_sav = compute_sav_polydisperse(
            nanoparticle.core,
            density_g_cm3=nanoparticle.core_density_g_cm3,
        )

    resolved_exposed = exposed_core_fraction
    if resolved_exposed is None and nanoparticle is not None:
        from nanotox_workbench.geometry import compute_exposed_core_fraction

        resolved_exposed = compute_exposed_core_fraction(
            nanoparticle,
            pinhole_threshold_nm=pinhole_threshold_nm,
        )
    if resolved_exposed is not None:
        val = float(resolved_exposed)
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            msg = f"exposed_core_fraction must be finite and in [0, 1], got {resolved_exposed!r}"
            raise ValueError(msg)
        resolved_exposed = val

    # 2. Sterics (delegating to nanotox_workbench.ligands)
    resolved_ligands, resolved_flory, resolved_burial = _resolve_sterics(
        nanoparticle,
        ligand_analyses,
        flory_regime,
        steric_burial,
        ligand_n_conformers=ligand_n_conformers,
        ligand_seed=ligand_seed,
    )

    # 3. Characterization QC (delegating to nanotox_workbench.characterization)
    checks: list[VerificationCheck] = list(qc_checks) if qc_checks is not None else []
    existing_check_names = {c.check_name for c in checks}

    dls_tem_check: VerificationCheck | None = next(
        (c for c in checks if c.check_name == "dls_vs_tem_delta"),
        None,
    )
    if dls_record is not None and tem_record is not None and dls_tem_check is None:
        from nanotox_workbench.characterization import check_dls_vs_tem_delta

        dls_tem_check = check_dls_vs_tem_delta(dls_record, tem_record)
        checks.append(dls_tem_check)
        existing_check_names.add(dls_tem_check.check_name)

    if xrd_observed_two_theta_deg is not None:
        from nanotox_workbench.characterization import check_xrd_wavelength_consistency

        source = (
            xrd_declared_source
            if xrd_declared_source is not None
            else (xrd_record.radiation_source if xrd_record is not None else None)
        )
        if source is None:
            msg = (
                "xrd_declared_source or xrd_record is required when "
                "xrd_observed_two_theta_deg is provided"
            )
            raise ValueError(msg)
        xrd_check = check_xrd_wavelength_consistency(xrd_observed_two_theta_deg, source)
        checks.append(xrd_check)
        existing_check_names.add(xrd_check.check_name)

    if bioassay_record is not None and "bioassay_interference" not in existing_check_names:
        from nanotox_workbench.characterization import check_bioassay_interference

        bio_check = check_bioassay_interference(
            bioassay_record,
            has_absorbance_control=has_absorbance_control,
            has_fluorescence_control=has_fluorescence_control,
        )
        checks.append(bio_check)
        existing_check_names.add(bio_check.check_name)

    # 4. MVA & Applicability Domain (delegating to nanotox_workbench.mva)
    resolved_ad = applicability_domain
    if resolved_ad is None and ad_calibration_x is not None:
        from nanotox_workbench.mva import evaluate_applicability_domain

        resolved_ad = evaluate_applicability_domain(
            ad_calibration_x,
            ad_query_x,
            alpha=ad_alpha,
        )

    if leakage_audit_inputs is not None:
        from nanotox_workbench.mva import audit_replicate_leakage

        leak_check = audit_replicate_leakage(
            sample_ids=leakage_audit_inputs["sample_ids"],
            replicate_group_ids=leakage_audit_inputs["replicate_group_ids"],
            train_indices=leakage_audit_inputs["train_indices"],
            test_indices=leakage_audit_inputs["test_indices"],
        )
        checks.append(leak_check)

    if mva_result is not None:
        checks.extend(mva_result.checks)
    if resolved_ad is not None:
        checks.append(resolved_ad.check)

    # 5. Corona (plain dict or None; never imports corona module)
    corona_ep, corona_badge, corona_checks = _build_corona_endpoint(corona_result)
    checks.extend(corona_checks)

    # Deduplicate exact identical VerificationCheck entries while preserving order
    unique_checks: list[VerificationCheck] = []
    seen_checks: set[VerificationCheck] = set()
    for chk in checks:
        if chk not in seen_checks:
            seen_checks.add(chk)
            unique_checks.append(chk)

    ad_check_failed = any(c.status is CheckStatus.FAIL and _is_ad_check(c) for c in unique_checks)
    ad_result_ood = resolved_ad is not None and (
        resolved_ad.n_ood > 0
        or any(resolved_ad.ood_flags)
        or resolved_ad.check.status is CheckStatus.FAIL
        or resolved_ad.provenance is ProvenanceBadge.OUT_OF_DOMAIN
    )
    is_out_of_domain = ad_check_failed or ad_result_ood

    # 6. Build all 6 canonical endpoints
    fenton_ep, geometry_badge = _build_fenton_endpoint(
        resolved_sav,
        resolved_exposed,
        measured_ros_fold_change,
    )
    membrane_ep, sterics_badge = _build_membrane_endpoint(
        resolved_ligands,
        resolved_flory,
        resolved_burial,
        measured_hemolysis_percent,
    )
    colloidal_ep = _build_colloidal_endpoint(
        dls_record,
        tem_record,
        resolved_flory,
        dls_tem_check,
    )
    cytotoxicity_ep, mva_badge = _build_cytotoxicity_endpoint(
        mva_result,
        resolved_ad,
        cytotoxicity_prediction,
        cytotoxicity_prediction_ci,
        cytotoxicity_unit,
        measured_ic50,
        is_out_of_domain,
    )
    hyperthermia_ep, hyperthermia_badge = _build_hyperthermia_endpoint(hyperthermia_data)

    has_char_qc = any(
        item is not None
        for item in (
            dls_record,
            tem_record,
            xrd_record,
            xrd_observed_two_theta_deg,
            bioassay_record,
            measured_ic50,
            measured_ros_fold_change,
            measured_hemolysis_percent,
        )
    ) or bool(qc_checks)
    char_qc_badge = ProvenanceBadge.MEASURED if has_char_qc else ProvenanceBadge.NOT_MODELED

    modality_provenance: dict[str, ProvenanceBadge] = {
        "geometry": geometry_badge,
        "sterics": sterics_badge,
        "characterization_qc": char_qc_badge,
        "mva_ad": mva_badge,
        "corona": corona_badge,
        "hyperthermia": hyperthermia_badge,
    }
    missing_modalities = tuple(
        mod for mod, badge in modality_provenance.items() if badge in _UNMODELED_BADGES
    )

    # 7. Verdict & OOD / critical-QC refusal guardrail
    refusal_reasons: list[str] = []
    if is_out_of_domain:
        if resolved_ad is not None:
            refusal_reasons.append(
                f"Sample is out of applicability domain ({resolved_ad.n_ood}/"
                f"{len(resolved_ad.ood_flags)} OOD; {resolved_ad.check.measured_vs_threshold}); "
                "unqualified safety verdict refused."
            )
        else:
            refusal_reasons.append(
                "Applicability domain verification check failed (out of domain); "
                "unqualified safety verdict refused."
            )

    for chk in unique_checks:
        if chk.status is CheckStatus.FAIL and not _is_ad_check(chk):
            refusal_reasons.append(
                f"Critical verification check '{chk.check_name}' failed: "
                f"{chk.measured_vs_threshold}"
            )

    endpoints: dict[str, EndpointAssessment] = {
        "fenton_ros_risk": fenton_ep,
        "cytotoxicity": cytotoxicity_ep,
        "membrane_disruption": membrane_ep,
        "corona_immune_activation": corona_ep,
        "colloidal_aggregation_risk": colloidal_ep,
        "hyperthermia_safety": hyperthermia_ep,
    }
    all_metrics = tuple(m for ep in endpoints.values() for m in ep.metrics)

    qualified_endpoints = [
        ep
        for ep in endpoints.values()
        if ep.risk_level not in (RiskLevel.NOT_MODELED, RiskLevel.OUT_OF_DOMAIN)
        and badge_is_qualified(ep.provenance)
    ]
    warn_checks = [c for c in unique_checks if c.status is CheckStatus.WARN]

    if refusal_reasons:
        verdict = SafetyVerdict.REFUSED
        unqualified_allowed = False
        verdict_reason = "; ".join(refusal_reasons)
        guardrail_status = CheckStatus.FAIL
        guardrail_measured = (
            f"verdict=refused, ood={is_out_of_domain}, "
            f"failed_checks={sum(1 for c in unique_checks if c.status is CheckStatus.FAIL)}"
        )
    elif not qualified_endpoints:
        verdict = SafetyVerdict.INSUFFICIENT_DATA
        unqualified_allowed = False
        verdict_reason = "No qualified modalities were provided; all endpoints are not_modeled."
        guardrail_status = CheckStatus.WARN
        guardrail_measured = (
            f"verdict=insufficient_data, missing_modalities={len(missing_modalities)}"
        )
    else:
        highest = _max_risk([ep.risk_level for ep in qualified_endpoints])
        if highest is RiskLevel.HIGH:
            verdict = SafetyVerdict.HIGH_CONCERN
        elif highest is RiskLevel.MODERATE or warn_checks:
            verdict = SafetyVerdict.MODERATE_CONCERN
        else:
            verdict = SafetyVerdict.LOW_CONCERN
        unqualified_allowed = True
        caveat = (
            f" Missing modalities reported as not_modeled: {', '.join(missing_modalities)}."
            if missing_modalities
            else ""
        )
        warn_note = f" {len(warn_checks)} QC/MVA warning(s) recorded." if warn_checks else ""
        verdict_reason = (
            f"Qualified verdict '{verdict.value}' across {len(qualified_endpoints)} "
            f"modeled endpoint(s).{warn_note}{caveat}"
        )
        guardrail_status = CheckStatus.WARN if warn_checks else CheckStatus.PASS
        guardrail_measured = (
            f"verdict={verdict.value}, ood=False, failed_checks=0, "
            f"warn_checks={len(warn_checks)}, missing_modalities={len(missing_modalities)}"
        )

    guardrail_check = VerificationCheck(
        check_name="scorecard_verdict_guardrail",
        status=guardrail_status,
        mechanism=(
            "Aggregation gate over applicability-domain status, critical QC/leakage "
            "VerificationChecks, and modality provenance badges."
        ),
        trigger_condition=(
            "FAIL and refuse unqualified safety verdict if AD fails, any sample is out of "
            "domain, or any critical upstream VerificationCheck has status FAIL."
        ),
        scientific_rationale=(
            "An unqualified safety verdict issued on out-of-domain predictions or failed "
            "QC/leakage invariants conceals model extrapolation or measurement artifacts."
        ),
        measured_vs_threshold=guardrail_measured,
    )
    unique_checks.append(guardrail_check)

    return EndpointScorecard(
        sample_id=resolved_sample_id,
        verdict=verdict,
        verdict_reason=verdict_reason,
        refusal_reasons=tuple(refusal_reasons),
        unqualified_verdict_allowed=unqualified_allowed,
        endpoints=endpoints,
        metrics=all_metrics,
        checks=tuple(unique_checks),
        modality_provenance=modality_provenance,
        missing_modalities=missing_modalities,
    )


__all__ = [
    "EndpointAssessment",
    "EndpointScorecard",
    "RiskLevel",
    "SafetyVerdict",
    "ScorecardMetric",
    "build_endpoint_scorecard",
]
