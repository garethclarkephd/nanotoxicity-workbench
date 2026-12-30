"""RDKit conformer ensembles, Flory grafting regimes, steric burial, rSASA, and pH charge."""

from __future__ import annotations

import math
from enum import StrEnum

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from rdkit import Chem
from rdkit.Chem import AllChem, Crippen, Descriptors, Descriptors3D, rdFreeSASA, rdMolDescriptors

from nanotox_workbench.schemas.nanoparticle import LigandSpec
from nanotox_workbench.schemas.verification import ProvenanceBadge

_ANGSTROM_TO_NM = 0.1
_ANGSTROM2_TO_NM2 = 0.01
_DEFAULT_SEED = 42
_DEFAULT_FLORY_EXPONENT = 0.6
_DEFAULT_TRANSITION_TOLERANCE = 0.15
_DEFAULT_PROBE_RADIUS_A = 1.4
_DEFAULT_MAX_ITERS = 500
_POLAR_ATOMIC_NUMBERS: frozenset[int] = frozenset({7, 8, 15, 16})
_REACTIVE_ATOMIC_NUMBERS: frozenset[int] = frozenset({7, 8, 14, 15, 16})


class FloryRegime(StrEnum):
    """Polymer grafting regime according to de Gennes / Flory scaling."""

    MUSHROOM = "mushroom"
    TRANSITION = "transition"
    BRUSH = "brush"


class DistanceDistribution(BaseModel):
    """Summary statistics of a per-conformer length distribution in nanometres."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    values_nm: tuple[float, ...]
    mean_nm: float
    std_nm: float
    min_nm: float
    max_nm: float
    median_nm: float


class MolecularDescriptors(BaseModel):
    """2D physicochemical descriptors computed deterministically with RDKit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    molecular_weight_da: float
    logp: float
    tpsa_a2: float
    hbd: int
    hba: int
    rotatable_bonds: int
    formal_charge: int
    heavy_atom_count: int


class ConformerAnalysisResult(BaseModel):
    """ETKDGv3 + MMFF94s/UFF conformer ensemble and descriptor summary for a ligand."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    smiles: str
    canonical_smiles: str
    n_conformers_requested: int
    n_conformers_generated: int
    seed: int
    force_field: str
    end_to_end_distance_nm: DistanceDistribution
    radius_of_gyration_nm: DistanceDistribution
    descriptors: MolecularDescriptors
    mean_energy_kcal_mol: float | None
    cone_angle_deg: float
    excluded_footprint_nm2: float
    reactive_alerts: tuple[str, ...] = ()
    provenance_badge: ProvenanceBadge = ProvenanceBadge.MECHANISTIC_MODEL


class FloryRegimeResult(BaseModel):
    """Polymer grafting regime classification comparing anchor spacing D and Flory radius R_F."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    regime: FloryRegime
    grafting_density_per_nm2: float
    anchor_spacing_nm: float
    flory_radius_nm: float
    ratio_d_over_rf: float
    transition_band: tuple[float, float]
    monomer_length_nm: float | None = None
    degree_of_polymerization: float | None = None
    flory_exponent: float = _DEFAULT_FLORY_EXPONENT
    estimated_brush_height_nm: float
    provenance_badge: ProvenanceBadge = ProvenanceBadge.MECHANISTIC_MODEL


class StericBurialResult(BaseModel):
    """Burial and accessibility metrics for a co-grafted ligand recessed below a brush."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_reach_nm: float
    brush_height_nm: float
    brush_grafting_density_per_nm2: float
    brush_flory_radius_nm: float
    brush_regime: FloryRegime
    recess_depth_nm: float
    surface_coverage_fraction: float
    burial_ratio: float = Field(ge=0.0, le=1.0)
    accessible_fraction: float = Field(ge=0.0, le=1.0)
    provenance_badge: ProvenanceBadge = ProvenanceBadge.MECHANISTIC_MODEL


class ReactiveSASAResult(BaseModel):
    """Total, polar/apolar, and sterically accessible reactive surface area (rSASA)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    smiles: str
    total_sasa_a2: float
    polar_sasa_a2: float
    apolar_sasa_a2: float
    reactive_atom_sasa_a2: float
    total_sasa_nm2: float
    reactive_atom_sasa_nm2: float
    accessible_fraction: float = Field(ge=0.0, le=1.0)
    accessible_reactive_sasa_nm2: float
    probe_radius_a: float
    reactive_atom_indices: tuple[int, ...]
    seed: int
    method: str
    provenance_badge: ProvenanceBadge = ProvenanceBadge.MECHANISTIC_MODEL


class IonisableGroupCharge(BaseModel):
    """Contribution of one matched ionisable functional group to net charge."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    group_name: str
    kind: str
    pka: float
    atom_indices: tuple[int, ...]
    fractional_charge: float


class ChargeEstimateResult(BaseModel):
    """Estimated net molecular charge at a specified pH via Henderson-Hasselbalch."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    smiles: str
    ph: float
    formal_charge_input: int
    estimated_charge: float
    non_ionisable_formal_charge: float
    groups: tuple[IonisableGroupCharge, ...]
    method: str = "smarts_henderson_hasselbalch_v1"
    provenance_badge: ProvenanceBadge = ProvenanceBadge.MECHANISTIC_MODEL


class LigandSpecAnalysisResult(BaseModel):
    """Combined conformer, Flory scaling, and pH charge summary for a LigandSpec."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ligand: LigandSpec
    conformers: ConformerAnalysisResult
    flory_regime: FloryRegimeResult
    charge_ph_74: ChargeEstimateResult
    charge_ph_50: ChargeEstimateResult
    provenance_badge: ProvenanceBadge = ProvenanceBadge.MECHANISTIC_MODEL


# Priority-ordered SMARTS table for offline Henderson-Hasselbalch pKa estimation.
# Entries are evaluated in order; atoms already claimed by a higher-specificity group
# are skipped so functional groups are never double-counted.
# Values are textbook aqueous functional-group estimates (e.g., generic carboxylic_acid
# uses 4.0 to represent typical peptide/succinic/aromatic acids rather than acetic acid 4.76).
# Fields: (name, smarts, kind ["acid" | "base"], pka)
_PKA_TABLE: tuple[tuple[str, str, str, float], ...] = (
    ("sulfonic_acid", "[SX4](=O)(=O)[OX2H1,OX1-]", "acid", 1.0),
    ("phosphonic_acid_1", "[PX4](=O)([OX2H1,OX1-])[OX2H1,OX1-]", "acid", 2.0),
    ("phosphonic_acid_mono", "[PX4](=O)[OX2H1,OX1-]", "acid", 2.0),
    ("guanidine", "[CX3](=[NX2,NX3+])([NX3])[NX3]", "base", 12.5),
    ("amidine", "[CX3](=[NX2,NX3+])[NX3;H2,H1]", "base", 11.5),
    ("alpha_carboxylic_acid", "[CX3;$([CX3][CX4][NX3,NX4+])](=O)[OX2H1,OX1-]", "acid", 3.1),
    ("carboxylic_acid", "[CX3](=O)[OX2H1,OX1-]", "acid", 4.0),
    (
        "alpha_primary_amine",
        "[$([NX3;H2;+0]),$([NX4;H3;+1]);!$(NC=O);!$(N[a]);!$(N=*);$(N[CX4][CX3]=O)]",
        "base",
        8.0,
    ),
    (
        "aliphatic_primary_amine",
        "[$([NX3;H2;+0]),$([NX4;H3;+1]);!$(NC=O);!$(N[a]);!$(N=*)]",
        "base",
        10.5,
    ),
    (
        "aliphatic_secondary_amine",
        "[$([NX3;H1;+0]),$([NX4;H2;+1]);!$(NC=O);!$(N[a]);!$(N=*)]",
        "base",
        10.0,
    ),
    (
        "aliphatic_tertiary_amine",
        "[$([NX3;H0;+0]),$([NX4;H1;+1]);!$(NC=O);!$(N[a]);!$(N=*)]",
        "base",
        9.5,
    ),
    ("imidazole", "[nX2;r5;+0;$([nX2]1cc[nH]c1),$([nX2]1c[nH]cc1)]", "base", 6.0),
    ("pyridine", "[nX2;r6;+0]", "base", 5.2),
    (
        "aromatic_amine",
        "[$([NX3;H2,H1;+0]),$([NX4;H3,H2;+1]);$(N[a]);!$(NC=O);!$(N=*)]",
        "base",
        4.6,
    ),
    ("thiol", "[SX2H1;!$(S(=O))]", "acid", 8.3),
    ("phenol", "[OX2H1;$([OH][c])]", "acid", 10.0),
)

_COMPILED_PKA_TABLE: tuple[tuple[str, Chem.Mol, str, float], ...] = tuple(
    (name, Chem.MolFromSmarts(smarts), kind, pka) for name, smarts, kind, pka in _PKA_TABLE
)

_REACTIVE_ALERT_SMARTS: tuple[tuple[str, str], ...] = (
    ("thiol", "[SX2H1;!$(S(=O))]"),
    ("silane", "[Si]"),
    ("catechol", "c1cc(O)c(O)cc1"),
    ("primary_amine", "[NX3;H2;+0;!$(NC=O)]"),
    ("carboxylic_acid", "[CX3](=O)[OX2H1,OX1-]"),
    ("guanidine", "[CX3](=[NX2])([NX3])[NX3]"),
    ("phosphonate", "[PX4](=O)[OX2]"),
    ("aldehyde", "[CX3H1](=O)[#6]"),
    ("michael_acceptor", "[CX3]=[CX3][CX3]=O"),
)

_COMPILED_REACTIVE_ALERTS: tuple[tuple[str, Chem.Mol], ...] = tuple(
    (name, Chem.MolFromSmarts(smarts)) for name, smarts in _REACTIVE_ALERT_SMARTS
)


def _parse_smiles(smiles: str) -> Chem.Mol:
    """Parse a non-empty SMILES string into an RDKit molecule or raise ValueError."""
    if not isinstance(smiles, str) or not smiles.strip():
        msg = "smiles must be a non-empty string"
        raise ValueError(msg)
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        msg = f"invalid SMILES string: {smiles!r}"
        raise ValueError(msg)
    return mol


def _embed_and_optimize(
    mol_no_h: Chem.Mol,
    n_conformers: int,
    seed: int,
    max_iters: int = _DEFAULT_MAX_ITERS,
) -> tuple[Chem.Mol, list[int], list[float | None], str]:
    """Generate and optimize a deterministic ETKDGv3 conformer ensemble."""
    if n_conformers < 1:
        msg = "n_conformers must be >= 1"
        raise ValueError(msg)

    mol = Chem.AddHs(mol_no_h)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.numThreads = 1
    params.useRandomCoords = False

    conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_conformers, params=params))
    if not conf_ids:
        params.useRandomCoords = True
        conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_conformers, params=params))
    if not conf_ids:
        msg = "RDKit ETKDGv3 failed to embed any conformer"
        raise ValueError(msg)

    energies: list[float | None]
    if AllChem.MMFFHasAllMoleculeParams(mol):
        results = AllChem.MMFFOptimizeMoleculeConfs(
            mol,
            numThreads=1,
            maxIters=max_iters,
            mmffVariant="MMFF94s",
        )
        energies = [
            float(energy) if flag == 0 and math.isfinite(energy) else None
            for flag, energy in results
        ]
        force_field = "MMFF94s"
    else:
        results = AllChem.UFFOptimizeMoleculeConfs(
            mol,
            numThreads=1,
            maxIters=max_iters,
        )
        energies = [
            float(energy) if flag == 0 and math.isfinite(energy) else None
            for flag, energy in results
        ]
        force_field = "UFF"

    return mol, conf_ids, energies, force_field


def _summarize_distribution(values_nm: list[float]) -> DistanceDistribution:
    arr = np.asarray(values_nm, dtype=float)
    return DistanceDistribution(
        values_nm=tuple(float(v) for v in arr),
        mean_nm=float(np.mean(arr)),
        std_nm=float(np.std(arr)),
        min_nm=float(np.min(arr)),
        max_nm=float(np.max(arr)),
        median_nm=float(np.median(arr)),
    )


def _max_heavy_atom_span(mol: Chem.Mol, conf_id: int) -> tuple[float, int, int]:
    """Return max pairwise heavy-atom Euclidean distance (A) and endpoint indices."""
    conf = mol.GetConformer(conf_id)
    heavy_indices = [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1]
    if len(heavy_indices) <= 1:
        idx = heavy_indices[0] if heavy_indices else 0
        return 0.0, idx, idx

    coords = np.asarray([list(conf.GetAtomPosition(i)) for i in heavy_indices], dtype=float)
    diffs = coords[:, None, :] - coords[None, :, :]
    dist2 = np.sum(diffs * diffs, axis=-1)
    flat_idx = int(np.argmax(dist2))
    i_local, j_local = divmod(flat_idx, len(heavy_indices))
    return float(math.sqrt(dist2[i_local, j_local])), heavy_indices[i_local], heavy_indices[j_local]


def _estimate_cone_angle_deg(mol: Chem.Mol, conf_id: int) -> float:
    """Estimate full steric cone angle (degrees) along the molecule's longest heavy-atom axis."""
    span_a, idx_a, idx_b = _max_heavy_atom_span(mol, conf_id)
    if span_a <= 1e-6:
        return 0.0

    conf = mol.GetConformer(conf_id)
    p0 = np.asarray(list(conf.GetAtomPosition(idx_a)), dtype=float)
    p1 = np.asarray(list(conf.GetAtomPosition(idx_b)), dtype=float)
    axis = p1 - p0
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm <= 1e-6:
        return 0.0
    u = axis / axis_norm

    max_half_angle_rad = 0.0
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        vec = np.asarray(list(conf.GetAtomPosition(atom.GetIdx())), dtype=float) - p0
        axial = float(np.dot(vec, u))
        if axial <= 0.0:
            continue
        perp_vec = vec - axial * u
        perp = float(np.linalg.norm(perp_vec))
        # Apply a 0.1 A floor on axial offset to prevent artificial 90-deg spikes near the origin.
        half_angle = math.atan2(perp, max(axial, 0.1))
        max_half_angle_rad = max(max_half_angle_rad, half_angle)

    return float(min(180.0, math.degrees(2.0 * max_half_angle_rad)))


def _detect_reactive_alerts(mol_no_h: Chem.Mol) -> tuple[str, ...]:
    alerts = [name for name, patt in _COMPILED_REACTIVE_ALERTS if mol_no_h.HasSubstructMatch(patt)]
    return tuple(alerts)


def analyze_ligand_conformers(
    smiles: str,
    n_conformers: int = 10,
    seed: int = _DEFAULT_SEED,
) -> ConformerAnalysisResult:
    """Analyze a ligand's 3D conformer ensemble and 2D RDKit descriptors deterministically.

    Conformers are generated with ETKDGv3 (single-threaded, fixed seed) and optimized with
    MMFF94s, falling back to UFF only if MMFF94s lacks parameters for the molecule.
    ``end_to_end_distance_nm`` records the per-conformer maximum pairwise heavy-atom distance
    in nanometres so it is well-defined for both linear chains and cyclic peptides.
    """
    mol_no_h = _parse_smiles(smiles)
    mol_3d, conf_ids, energies, force_field = _embed_and_optimize(
        mol_no_h, n_conformers=n_conformers, seed=seed
    )

    e2e_values_nm: list[float] = []
    rg_values_nm: list[float] = []
    for cid in conf_ids:
        span_a, _, _ = _max_heavy_atom_span(mol_3d, cid)
        e2e_values_nm.append(span_a * _ANGSTROM_TO_NM)
        rg_a = float(Descriptors3D.RadiusOfGyration(mol_3d, confId=cid))
        rg_values_nm.append(rg_a * _ANGSTROM_TO_NM)

    # Select lowest-energy conformer for representative steric cone angle.
    best_pos = 0
    valid_energies = [(i, e) for i, e in enumerate(energies) if e is not None]
    mean_energy: float | None = None
    if valid_energies:
        best_pos = min(valid_energies, key=lambda pair: pair[1])[0]
        mean_energy = float(np.mean([e for _, e in valid_energies]))

    best_cid = conf_ids[best_pos]
    cone_angle_deg = _estimate_cone_angle_deg(mol_3d, best_cid)
    rg_dist = _summarize_distribution(rg_values_nm)
    excluded_footprint_nm2 = float(math.pi * (rg_dist.mean_nm**2))

    descriptors = MolecularDescriptors(
        molecular_weight_da=float(Descriptors.MolWt(mol_no_h)),
        logp=float(Crippen.MolLogP(mol_no_h)),
        tpsa_a2=float(rdMolDescriptors.CalcTPSA(mol_no_h)),
        hbd=int(rdMolDescriptors.CalcNumHBD(mol_no_h)),
        hba=int(rdMolDescriptors.CalcNumHBA(mol_no_h)),
        rotatable_bonds=int(rdMolDescriptors.CalcNumRotatableBonds(mol_no_h)),
        formal_charge=int(Chem.GetFormalCharge(mol_no_h)),
        heavy_atom_count=int(mol_no_h.GetNumHeavyAtoms()),
    )

    return ConformerAnalysisResult(
        smiles=smiles.strip(),
        canonical_smiles=Chem.MolToSmiles(mol_no_h, canonical=True),
        n_conformers_requested=int(n_conformers),
        n_conformers_generated=len(conf_ids),
        seed=int(seed),
        force_field=force_field,
        end_to_end_distance_nm=_summarize_distribution(e2e_values_nm),
        radius_of_gyration_nm=rg_dist,
        descriptors=descriptors,
        mean_energy_kcal_mol=mean_energy,
        cone_angle_deg=cone_angle_deg,
        excluded_footprint_nm2=excluded_footprint_nm2,
        reactive_alerts=_detect_reactive_alerts(mol_no_h),
    )


def _validate_positive_finite(value: float, name: str) -> float:
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        msg = f"{name} must be finite and > 0"
        raise ValueError(msg)
    return val


def classify_flory_regime(
    grafting_density_per_nm2: float,
    *,
    flory_radius_nm: float | None = None,
    monomer_length_nm: float | None = None,
    degree_of_polymerization: float | None = None,
    flory_exponent: float = _DEFAULT_FLORY_EXPONENT,
    transition_tolerance: float = _DEFAULT_TRANSITION_TOLERANCE,
) -> FloryRegimeResult:
    """Classify grafted polymer conformation via de Gennes / Flory scaling.

    Compares mean anchor spacing ``D = sigma^(-1/2)`` against Flory radius
    ``R_F = a * N^nu`` (default good-solvent ``nu = 3/5 = 0.6``) using an explicit
    symmetric tolerance band ``[1 - tol, 1 + tol]`` around ``D / R_F = 1``:

    - ``D / R_F > 1 + tol`` -> ``mushroom``
    - ``1 - tol <= D / R_F <= 1 + tol`` -> ``transition``
    - ``D / R_F < 1 - tol`` -> ``brush``
    """
    sigma = _validate_positive_finite(grafting_density_per_nm2, "grafting_density_per_nm2")
    nu = float(flory_exponent)
    if not math.isfinite(nu) or not (0.0 < nu <= 1.0):
        msg = "flory_exponent must be finite and in (0, 1]"
        raise ValueError(msg)
    tol = float(transition_tolerance)
    if not math.isfinite(tol) or not (0.0 <= tol < 1.0):
        msg = "transition_tolerance must be finite and in [0, 1)"
        raise ValueError(msg)

    has_rf = flory_radius_nm is not None
    has_monomer = monomer_length_nm is not None or degree_of_polymerization is not None
    if has_rf and has_monomer:
        msg = "specify either flory_radius_nm or (monomer_length_nm, degree_of_polymerization), not both"
        raise ValueError(msg)
    if not has_rf:
        if monomer_length_nm is None or degree_of_polymerization is None:
            msg = "provide either flory_radius_nm or both monomer_length_nm and degree_of_polymerization"
            raise ValueError(msg)
        a_nm = _validate_positive_finite(monomer_length_nm, "monomer_length_nm")
        n_units = _validate_positive_finite(degree_of_polymerization, "degree_of_polymerization")
        rf_nm = a_nm * (n_units**nu)
    else:
        a_nm = None
        n_units = None
        rf_nm = _validate_positive_finite(flory_radius_nm, "flory_radius_nm")

    anchor_spacing_nm = sigma**-0.5
    ratio = anchor_spacing_nm / rf_nm
    low_band = 1.0 - tol
    high_band = 1.0 + tol

    if ratio > high_band:
        regime = FloryRegime.MUSHROOM
    elif ratio < low_band:
        regime = FloryRegime.BRUSH
    else:
        regime = FloryRegime.TRANSITION

    # Continuous Alexander-de Gennes height estimate: R_F in mushroom/transition,
    # rising as R_F * (R_F / D)^((1 - nu) / nu) inside the compressed brush.
    if anchor_spacing_nm < rf_nm:
        height_nm = rf_nm * ((rf_nm / anchor_spacing_nm) ** ((1.0 - nu) / nu))
    else:
        height_nm = rf_nm

    return FloryRegimeResult(
        regime=regime,
        grafting_density_per_nm2=sigma,
        anchor_spacing_nm=anchor_spacing_nm,
        flory_radius_nm=rf_nm,
        ratio_d_over_rf=ratio,
        transition_band=(low_band, high_band),
        monomer_length_nm=a_nm,
        degree_of_polymerization=n_units,
        flory_exponent=nu,
        estimated_brush_height_nm=float(height_nm),
    )


def compute_steric_burial(
    target_reach_nm: float,
    brush_height_nm: float,
    brush_grafting_density_per_nm2: float,
    *,
    brush_flory_radius_nm: float | None = None,
    flory_exponent: float = _DEFAULT_FLORY_EXPONENT,
    transition_tolerance: float = _DEFAULT_TRANSITION_TOLERANCE,
) -> StericBurialResult:
    """Compute steric burial ratio of a short co-grafted ligand beneath a taller brush.

    Combines vertical recess fraction ``max(0, (H - L) / H)`` with lateral brush surface
    coverage ``min(1, (R_F / D)^2)`` = ``min(1, sigma * R_F^2)`` so a ligand extending above
    the brush has ``burial_ratio == 0``, while a recessed ligand under a dense brush approaches
    full occlusion.

    When ``brush_flory_radius_nm`` is omitted, ``R_F`` is recovered by inverting the
    Alexander-de Gennes height relation ``H = R_F * (R_F / D)^((1 - nu) / nu)`` for a
    compressed brush (``R_F = H^nu * D^(1 - nu)`` when ``H > D``) and ``R_F = H`` otherwise.
    """
    reach = float(target_reach_nm)
    if not math.isfinite(reach) or reach < 0.0:
        msg = "target_reach_nm must be finite and >= 0"
        raise ValueError(msg)
    height = _validate_positive_finite(brush_height_nm, "brush_height_nm")
    sigma = _validate_positive_finite(
        brush_grafting_density_per_nm2, "brush_grafting_density_per_nm2"
    )
    nu = float(flory_exponent)
    if not math.isfinite(nu) or not (0.0 < nu <= 1.0):
        msg = "flory_exponent must be finite and in (0, 1]"
        raise ValueError(msg)

    anchor_spacing_nm = sigma**-0.5
    if brush_flory_radius_nm is None:
        if height > anchor_spacing_nm:
            rf = (height**nu) * (anchor_spacing_nm ** (1.0 - nu))
        else:
            rf = height
    else:
        rf = _validate_positive_finite(brush_flory_radius_nm, "brush_flory_radius_nm")

    flory = classify_flory_regime(
        sigma,
        flory_radius_nm=rf,
        flory_exponent=nu,
        transition_tolerance=transition_tolerance,
    )
    recess_depth_nm = max(0.0, height - reach)
    vertical_recess_fraction = recess_depth_nm / height
    surface_coverage_fraction = min(1.0, (rf / flory.anchor_spacing_nm) ** 2)
    burial_ratio = min(1.0, max(0.0, vertical_recess_fraction * surface_coverage_fraction))

    return StericBurialResult(
        target_reach_nm=reach,
        brush_height_nm=height,
        brush_grafting_density_per_nm2=sigma,
        brush_flory_radius_nm=rf,
        brush_regime=flory.regime,
        recess_depth_nm=float(recess_depth_nm),
        surface_coverage_fraction=float(surface_coverage_fraction),
        burial_ratio=float(burial_ratio),
        accessible_fraction=float(1.0 - burial_ratio),
    )


def compute_reactive_sasa(
    smiles: str,
    *,
    n_conformers: int = 5,
    seed: int = _DEFAULT_SEED,
    accessible_fraction: float = 1.0,
    probe_radius_a: float = _DEFAULT_PROBE_RADIUS_A,
    reactive_smarts: tuple[str, ...] | None = None,
) -> ReactiveSASAResult:
    """Compute deterministic total, polar/apolar, and sterically accessible reactive SASA.

    Uses RDKit ``rdFreeSASA.CalcSASA`` on the lowest-energy conformer of a fixed-seed
    ETKDGv3/MMFF94s ensemble with periodic-table van der Waals radii. By default, heteroatoms
    (N, O, Si, P, S) and their directly bonded hydrogens define the reactive atom set.
    """
    acc = float(accessible_fraction)
    if not math.isfinite(acc) or not (0.0 <= acc <= 1.0):
        msg = "accessible_fraction must be finite and in [0, 1]"
        raise ValueError(msg)
    probe = _validate_positive_finite(probe_radius_a, "probe_radius_a")

    mol_no_h = _parse_smiles(smiles)
    mol_3d, conf_ids, energies, _ = _embed_and_optimize(
        mol_no_h, n_conformers=n_conformers, seed=seed
    )

    best_pos = 0
    valid_energies = [(i, e) for i, e in enumerate(energies) if e is not None]
    if valid_energies:
        best_pos = min(valid_energies, key=lambda pair: pair[1])[0]
    best_cid = conf_ids[best_pos]

    ptable = Chem.GetPeriodicTable()
    radii = [float(ptable.GetRvdw(atom.GetAtomicNum())) for atom in mol_3d.GetAtoms()]
    sasa_opts = rdFreeSASA.SASAOpts()
    sasa_opts.probeRadius = probe
    total_sasa_a2 = float(rdFreeSASA.CalcSASA(mol_3d, radii, confIdx=best_cid, opts=sasa_opts))

    reactive_heavy: set[int] = set()
    if reactive_smarts is None:
        for atom in mol_3d.GetAtoms():
            if atom.GetAtomicNum() in _REACTIVE_ATOMIC_NUMBERS:
                reactive_heavy.add(atom.GetIdx())
    else:
        for smarts in reactive_smarts:
            patt = Chem.MolFromSmarts(smarts)
            if patt is None:
                msg = f"invalid reactive SMARTS pattern: {smarts!r}"
                raise ValueError(msg)
            for match in mol_3d.GetSubstructMatches(patt):
                reactive_heavy.update(match)

    reactive_all = set(reactive_heavy)
    for idx in list(reactive_heavy):
        for nbr in mol_3d.GetAtomWithIdx(idx).GetNeighbors():
            if nbr.GetAtomicNum() == 1:
                reactive_all.add(nbr.GetIdx())

    polar_sasa_a2 = 0.0
    reactive_sasa_a2 = 0.0
    for atom in mol_3d.GetAtoms():
        idx = atom.GetIdx()
        atom_sasa = float(atom.GetDoubleProp("SASA")) if atom.HasProp("SASA") else 0.0
        atomic_num = atom.GetAtomicNum()
        is_polar = atomic_num in _POLAR_ATOMIC_NUMBERS
        if atomic_num == 1:
            is_polar = any(
                nbr.GetAtomicNum() in _POLAR_ATOMIC_NUMBERS for nbr in atom.GetNeighbors()
            )
        if is_polar:
            polar_sasa_a2 += atom_sasa
        if idx in reactive_all:
            reactive_sasa_a2 += atom_sasa

    apolar_sasa_a2 = max(0.0, total_sasa_a2 - polar_sasa_a2)
    total_sasa_nm2 = total_sasa_a2 * _ANGSTROM2_TO_NM2
    reactive_sasa_nm2 = reactive_sasa_a2 * _ANGSTROM2_TO_NM2

    return ReactiveSASAResult(
        smiles=smiles.strip(),
        total_sasa_a2=total_sasa_a2,
        polar_sasa_a2=polar_sasa_a2,
        apolar_sasa_a2=apolar_sasa_a2,
        reactive_atom_sasa_a2=reactive_sasa_a2,
        total_sasa_nm2=total_sasa_nm2,
        reactive_atom_sasa_nm2=reactive_sasa_nm2,
        accessible_fraction=acc,
        accessible_reactive_sasa_nm2=reactive_sasa_nm2 * acc,
        probe_radius_a=probe,
        reactive_atom_indices=tuple(sorted(reactive_all)),
        seed=int(seed),
        method="rdkit_freesasa_rvdw",
    )


def charge_estimate(smiles: str, ph: float = 7.4) -> ChargeEstimateResult:
    """Estimate net molecular charge at ``ph`` using an offline SMARTS pKa table.

    Applies the Henderson-Hasselbalch equation per non-overlapping ionisable site:

    - Acid: ``q = -1 / (1 + 10^(pKa - pH))``
    - Base: ``q = +1 / (1 + 10^(pH - pKa))``

    Non-ionisable formal charges (e.g., quaternary ammonium ions) are preserved verbatim.
    """
    ph_val = float(ph)
    if not math.isfinite(ph_val) or not (0.0 <= ph_val <= 14.0):
        msg = "ph must be finite and in [0, 14]"
        raise ValueError(msg)

    mol = _parse_smiles(smiles)
    claimed_atoms: set[int] = set()
    groups: list[IonisableGroupCharge] = []
    ionisable_total = 0.0

    for group_name, pattern, kind, pka in _COMPILED_PKA_TABLE:
        for match in mol.GetSubstructMatches(pattern):
            match_set = set(match)
            if match_set & claimed_atoms:
                continue
            claimed_atoms.update(match_set)
            if kind == "acid":
                q = -1.0 / (1.0 + 10.0 ** (pka - ph_val))
            else:
                q = 1.0 / (1.0 + 10.0 ** (ph_val - pka))
            ionisable_total += q
            groups.append(
                IonisableGroupCharge(
                    group_name=group_name,
                    kind=kind,
                    pka=pka,
                    atom_indices=tuple(sorted(match)),
                    fractional_charge=float(q),
                )
            )

    non_ionisable_charge = float(
        sum(atom.GetFormalCharge() for atom in mol.GetAtoms() if atom.GetIdx() not in claimed_atoms)
    )
    estimated_charge = ionisable_total + non_ionisable_charge

    return ChargeEstimateResult(
        smiles=smiles.strip(),
        ph=ph_val,
        formal_charge_input=int(Chem.GetFormalCharge(mol)),
        estimated_charge=float(estimated_charge),
        non_ionisable_formal_charge=non_ionisable_charge,
        groups=tuple(groups),
    )


def analyze_ligand_spec(
    ligand: LigandSpec,
    *,
    n_conformers: int = 10,
    seed: int = _DEFAULT_SEED,
    flory_radius_nm: float | None = None,
    transition_tolerance: float = _DEFAULT_TRANSITION_TOLERANCE,
) -> LigandSpecAnalysisResult:
    """Run conformer, Flory regime, and pH 7.4/5.0 charge analysis for a ``LigandSpec``.

    When ``flory_radius_nm`` is not supplied explicitly, estimates the unperturbed
    end-to-end Flory radius from the conformer ensemble via ``R_F = sqrt(6) * R_g``.
    """
    conformers = analyze_ligand_conformers(
        ligand.smiles,
        n_conformers=n_conformers,
        seed=seed,
    )
    resolved_rf_nm = (
        _validate_positive_finite(flory_radius_nm, "flory_radius_nm")
        if flory_radius_nm is not None
        else max(math.sqrt(6.0) * conformers.radius_of_gyration_nm.mean_nm, 1e-6)
    )
    flory = classify_flory_regime(
        ligand.grafting_density_per_nm2,
        flory_radius_nm=resolved_rf_nm,
        transition_tolerance=transition_tolerance,
    )
    return LigandSpecAnalysisResult(
        ligand=ligand,
        conformers=conformers,
        flory_regime=flory,
        charge_ph_74=charge_estimate(ligand.smiles, ph=7.4),
        charge_ph_50=charge_estimate(ligand.smiles, ph=5.0),
    )


__all__ = [
    "ChargeEstimateResult",
    "ConformerAnalysisResult",
    "DistanceDistribution",
    "FloryRegime",
    "FloryRegimeResult",
    "IonisableGroupCharge",
    "LigandSpecAnalysisResult",
    "MolecularDescriptors",
    "ReactiveSASAResult",
    "StericBurialResult",
    "analyze_ligand_conformers",
    "analyze_ligand_spec",
    "charge_estimate",
    "classify_flory_regime",
    "compute_reactive_sasa",
    "compute_steric_burial",
]
