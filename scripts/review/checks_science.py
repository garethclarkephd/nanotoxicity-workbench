"""Section 3 checks: scientific correctness.

Each check recomputes a quantity from first principles inside this file and
compares it with the repo's implementation, so a shared mistake cannot hide. Run
under ``uv run`` so the project and its scientific stack are importable:

    uv run python scripts/review/review.py --section 3
"""

from __future__ import annotations

import json
import textwrap

from _harness import (
    FAIL,
    INFO,
    PASS,
    WARN,
    Context,
    Result,
    check,
    python_snippet,
    tail,
    yaml_documents,
)

S3 = "3. Scientific correctness"

_DEPS_HINT = "run under `uv run python scripts/review/review.py --section 3`"


def _snippet(ctx: Context, code: str, *, timeout: int = 600) -> tuple[int, str, str]:
    return python_snippet(textwrap.dedent(code), cwd=ctx.repo, timeout=timeout)


def _payload(rc: int, out: str, err: str) -> tuple[dict | None, Result | None]:
    """Return the parsed JSON payload, or a Result describing why there is none."""
    if rc != 0:
        if "ModuleNotFoundError" in err or "No module named" in err:
            return None, Result(INFO, _DEPS_HINT).with_evidence(*tail(err, 6))
        return None, Result(FAIL, f"probe failed (exit {rc})").with_evidence(*tail(err, 15))
    lines = [ln for ln in out.strip().splitlines() if ln.strip().startswith("{")]
    if not lines:
        return None, Result(FAIL, "probe produced no JSON").with_evidence(*tail(out, 10))
    return json.loads(lines[-1]), None


@check("3.1", S3, "Bragg d-spacing and the Cu/Co Kα peak positions in the docs")
def bragg_numbers(ctx: Context) -> Result:
    code = """
        import json, math
        from nanotox_workbench.characterization import qc

        # Independent reference values (IUCr / NIST characteristic wavelengths, Angstrom).
        CU_KA1, CU_KA_WEIGHTED = 1.540598, 1.541874
        CO_KA1, CO_KA_WEIGHTED = 1.788996, 1.790260

        def d_from_two_theta(two_theta_deg, lam):
            return lam / (2.0 * math.sin(math.radians(two_theta_deg) / 2.0))

        def two_theta_from_d(d, lam):
            return 2.0 * math.degrees(math.asin(lam / (2.0 * d)))

        rows = {}
        for label, lam in (("cu_ka1", CU_KA1), ("cu_weighted", CU_KA_WEIGHTED),
                          ("co_ka1", CO_KA1), ("co_weighted", CO_KA_WEIGHTED)):
            rows[label] = {
                "lambda": lam,
                "two_theta_for_d_2.531": two_theta_from_d(2.531, lam),
                "d_at_35.4": d_from_two_theta(35.4, lam),
                "d_at_41.4": d_from_two_theta(41.4, lam),
            }

        repo = {
            "d_at_35.4_cu": qc.bragg_d_spacing_angstrom(35.4, CU_KA1),
            "d_at_41.4_co": qc.bragg_d_spacing_angstrom(41.4, CO_KA1),
            "two_theta_cu_for_2.531": qc.bragg_two_theta_deg(2.531, CU_KA1),
            "two_theta_co_for_2.531": qc.bragg_two_theta_deg(2.531, CO_KA1),
        }
        independent = {
            "d_at_35.4_cu": d_from_two_theta(35.4, CU_KA1),
            "d_at_41.4_co": d_from_two_theta(41.4, CO_KA1),
            "two_theta_cu_for_2.531": two_theta_from_d(2.531, CU_KA1),
            "two_theta_co_for_2.531": two_theta_from_d(2.531, CO_KA1),
        }
        deltas = {k: abs(repo[k] - independent[k]) for k in repo}

        # Wavelength constants the module itself carries, whatever they are called.
        constants = {name: getattr(qc, name) for name in dir(qc)
                     if name.isupper() and isinstance(getattr(qc, name), (int, float))}
        print(json.dumps({"reference": rows, "repo": repo, "independent": independent,
                          "deltas": deltas, "module_constants": constants}))
        """
    data, failure = _payload(*_snippet(ctx, code))
    if failure:
        return failure
    worst = max(data["deltas"].values())
    repo, independent = data["repo"], data["independent"]
    evidence = [
        (
            f"repo d(2θ=35.4°, Cu Kα1) = {repo['d_at_35.4_cu']:.4f} Å "
            f"(independent {independent['d_at_35.4_cu']:.4f} Å)"
        ),
        (
            f"repo d(2θ=41.4°, Co Kα1) = {repo['d_at_41.4_co']:.4f} Å "
            f"(independent {independent['d_at_41.4_co']:.4f} Å)"
        ),
        (
            f"2θ for d=2.531 Å: Cu {independent['two_theta_cu_for_2.531']:.2f}°, "
            f"Co {independent['two_theta_co_for_2.531']:.2f}° — compare with the "
            "35.4°/41.4° quoted in the README alt text"
        ),
        f"module numeric constants: {data['module_constants']}",
    ]
    if worst > 1e-6:
        return Result(
            FAIL, f"repo disagrees with the Bragg law by up to {worst:.2e}"
        ).with_evidence(*evidence)
    cu = data["independent"]["two_theta_cu_for_2.531"]
    co = data["independent"]["two_theta_co_for_2.531"]
    doc_mismatch = abs(cu - 35.4) > 0.15 or abs(co - 41.4) > 0.15
    return Result(
        WARN if doc_mismatch else PASS,
        "the implementation is exact; the documented peak positions differ from the "
        "recomputed values by more than 0.15° — check which Fe3O4 lattice constant was used"
        if doc_mismatch
        else "implementation exact and the documented peak positions reproduce",
    ).with_evidence(*evidence)


@check("3.2", S3, "Polydisperse SA/V reduces to 3/R and uses the right moment ratio")
def sav_moments(ctx: Context) -> Result:
    code = """
        import dataclasses, json
        import numpy as np
        from nanotox_workbench.geometry.core_shell import compute_sav_polydisperse

        def dump(obj):
            if hasattr(obj, "model_dump"):
                return obj.model_dump()
            if dataclasses.is_dataclass(obj):
                return dataclasses.asdict(obj)
            return {k: getattr(obj, k) for k in dir(obj) if not k.startswith("_")}

        # Monodisperse limit: SA/V of a sphere is 3/R.
        mono = compute_sav_polydisperse([5.0])
        mono_dump = dump(mono)

        # Weighted discrete distribution: the number-weighted SA/V is 3<R^2>/<R^3>.
        radii = [2.0, 5.0, 11.0]
        weights = [0.5, 0.3, 0.2]
        w = np.asarray(weights, dtype=float); w = w / w.sum()
        r = np.asarray(radii, dtype=float)
        expected = 3.0 * float((w * r**2).sum()) / float((w * r**3).sum())
        naive_mean_radius = 3.0 / float((w * r).sum())
        poly = compute_sav_polydisperse(radii, weights=weights)
        poly_dump = dump(poly)
        print(json.dumps({"mono": mono_dump, "poly": poly_dump,
                          "expected_moment_ratio": expected,
                          "naive_from_mean_radius": naive_mean_radius}, default=float))
        """
    data, failure = _payload(*_snippet(ctx, code))
    if failure:
        return failure
    mono = data["mono"]
    poly = data["poly"]

    def pick(dump: dict) -> tuple[str, float] | None:
        for key, value in dump.items():
            if isinstance(value, (int, float)) and "sav" in key.lower():
                return key, float(value)
        for key, value in dump.items():
            if isinstance(value, (int, float)) and "surface" in key.lower():
                return key, float(value)
        return None

    # The module reports both the honest moment ratio and the biased 3/<r> value;
    # name them explicitly rather than guessing from the key order.
    mono_field = (
        ("sa_to_volume_per_nm", float(mono["sa_to_volume_per_nm"]))
        if "sa_to_volume_per_nm" in mono
        else pick(mono)
    )
    poly_field = (
        ("sa_to_volume_per_nm", float(poly["sa_to_volume_per_nm"]))
        if "sa_to_volume_per_nm" in poly
        else pick(poly)
    )
    evidence = [f"monodisperse R=5 nm result: {mono}", f"weighted result: {poly}"]
    evidence.append(
        f"expected 3<R²>/<R³> = {data['expected_moment_ratio']:.6f} nm⁻¹; "
        f"the wrong 3/<R> answer would be {data['naive_from_mean_radius']:.6f} nm⁻¹"
    )
    if mono_field is None or poly_field is None:
        return Result(
            INFO, "could not identify the SA/V field; read the result by eye"
        ).with_evidence(*evidence)
    problems = []
    if abs(mono_field[1] - 0.6) > 1e-6:
        problems.append(f"monodisperse {mono_field[0]}={mono_field[1]:.6f}, expected 3/5 = 0.6")
    if abs(poly_field[1] - data["expected_moment_ratio"]) > 1e-6:
        if abs(poly_field[1] - data["naive_from_mean_radius"]) < 1e-6:
            problems.append("polydisperse SA/V uses 3/<R>, not the 3<R²>/<R³> moment ratio")
        else:
            problems.append(
                f"polydisperse {poly_field[0]}={poly_field[1]:.6f} ≠ "
                f"{data['expected_moment_ratio']:.6f}"
            )
    if problems:
        return Result(FAIL, "; ".join(problems)).with_evidence(*evidence)
    return Result(PASS, "monodisperse limit and moment ratio both exact").with_evidence(*evidence)


@check("3.3", S3, "Henderson–Hasselbalch charge at pH 7.4 and 5.0")
def hh_charge(ctx: Context) -> Result:
    code = """
        import json, math
        from nanotox_workbench.ligands import sterics

        rows = {}
        for label, smiles in (("acetic acid", "CC(=O)O"), ("methylamine", "CN"),
                              ("glycine", "NCC(=O)O")):
            for ph in (7.4, 5.0):
                result = sterics.charge_estimate(smiles, ph=ph)
                dump = result.model_dump() if hasattr(result, "model_dump") else vars(result)
                # Recompute every group's charge from its own pKa, so the check tests the
                # Henderson-Hasselbalch arithmetic independently of the pKa table.
                recomputed = []
                for group in dump.get("groups", []):
                    pka = group["pka"]
                    if group["kind"] == "acid":
                        q = -1.0 / (1.0 + 10.0 ** (pka - ph))
                    else:
                        q = 1.0 / (1.0 + 10.0 ** (ph - pka))
                    recomputed.append({"group": group["group_name"], "pka": pka,
                                       "repo": group["fractional_charge"], "independent": q,
                                       "delta": abs(group["fractional_charge"] - q)})
                dump["_recomputed"] = recomputed
                dump["_sum_of_groups"] = sum(g["independent"] for g in recomputed) + \\
                    float(dump.get("non_ionisable_formal_charge", 0.0))
                rows[f"{label} @ pH {ph}"] = dump
        rows["_pka_table"] = [[name, kind, pka] for name, _s, kind, pka in sterics._PKA_TABLE]
        print(json.dumps(rows, default=float))
        """
    data, failure = _payload(*_snippet(ctx, code))
    if failure:
        return failure

    pka_table = data.pop("_pka_table", [])

    def net(dump: dict) -> float | None:
        value = dump.get("estimated_charge")
        return float(value) if isinstance(value, (int, float)) else None

    evidence, problems = [], []
    worst_delta = 0.0
    for label, dump in data.items():
        reported = net(dump)
        independent = dump.get("_sum_of_groups")
        worst_delta = max(worst_delta, max((g["delta"] for g in dump["_recomputed"]), default=0.0))
        evidence.append(
            f"{label}: estimated_charge={reported:+.4f}  "
            f"sum of independently recomputed groups={independent:+.4f}  "
            + "; ".join(
                f"{g['group']} (pKa {g['pka']}) = {g['repo']:+.4f}" for g in dump["_recomputed"]
            )
        )
        if reported is None or independent is None:
            problems.append(f"{label}: no estimated_charge reported")
        elif abs(reported - independent) > 1e-6:
            problems.append(
                f"{label}: estimated_charge {reported:+.4f} does not equal the sum of its own "
                f"groups {independent:+.4f}"
            )
    evidence.append(f"pKa table: {pka_table}")

    # Literature pKa values for the groups this table generalises.
    literature = {"carboxylic_acid": 4.76, "aliphatic_primary_amine": 10.6}
    drift = [
        f"{name}: table {pka}, literature {literature[name]} for the reference compound"
        for name, _kind, pka in pka_table
        if name in literature and abs(pka - literature[name]) > 0.3
    ]
    if problems:
        return Result(FAIL, "; ".join(problems)).with_evidence(*evidence)
    if worst_delta > 1e-9:
        return Result(
            FAIL, f"group charges deviate from Henderson–Hasselbalch by {worst_delta:.2e}"
        ).with_evidence(*evidence)
    if drift:
        return Result(
            INFO,
            "the arithmetic is exact, but the generic pKa values differ from the reference "
            "compounds' literature values — confirm the table documents its provenance",
        ).with_evidence(*evidence, *drift)
    return Result(PASS, "charges match Henderson–Hasselbalch and sum correctly").with_evidence(
        *evidence
    )


@check("3.4", S3, "Protein net charge signs match the visual abstract's pI claims")
def protein_charge_signs(ctx: Context) -> Result:
    code = """
        import json
        from nanotox_workbench.corona import interface

        rows = {}
        for key, protein in interface.SERUM_CORONA_PROTEINS.items():
            entry = {"pi": getattr(protein, "isoelectric_point", None)}
            for ph in (7.4, 5.0):
                try:
                    entry[f"q_{ph}"] = float(interface.estimate_protein_net_charge(protein, ph))
                except TypeError:
                    entry[f"q_{ph}"] = float(
                        interface.estimate_protein_net_charge(
                            getattr(protein, "isoelectric_point"), ph
                        )
                    )
            rows[key] = entry
        print(json.dumps(rows, default=float))
        """
    data, failure = _payload(*_snippet(ctx, code))
    if failure:
        return failure
    evidence = [
        f"{name}: pI={row.get('pi')}  q(7.4)={row.get('q_7.4'):+.3f}  q(5.0)={row.get('q_5.0'):+.3f}"
        for name, row in data.items()
    ]
    problems = []
    for name, row in data.items():
        pi = row.get("pi")
        if pi is None:
            continue
        for ph_key, ph in (("q_7.4", 7.4), ("q_5.0", 5.0)):
            q = row.get(ph_key)
            if q is None:
                continue
            if ph > pi and q > 0:
                problems.append(f"{name}: pH {ph} > pI {pi} but charge is {q:+.3f} (should be < 0)")
            if ph < pi and q < 0:
                problems.append(f"{name}: pH {ph} < pI {pi} but charge is {q:+.3f} (should be > 0)")
    hsa = next((row for name, row in data.items() if "alb" in name.lower()), None)
    if hsa and (hsa.get("q_7.4", 0) >= 0 or hsa.get("q_5.0", 0) >= 0):
        problems.append(
            "the visual abstract claims HSA (pI 4.7) stays negative at both pH; "
            f"the model gives q(7.4)={hsa.get('q_7.4')}, q(5.0)={hsa.get('q_5.0')}"
        )
    if problems:
        return Result(FAIL, "charge signs contradict the stated pI").with_evidence(
            *evidence, *problems
        )
    return Result(PASS, "every protein's charge sign follows its pI").with_evidence(*evidence)


@check("3.5", S3, "Debye length matches the analytic 1:1 electrolyte value")
def debye_length(ctx: Context) -> Result:
    code = """
        import json, math
        from nanotox_workbench.corona.interface import compute_debye_length_nm

        # kappa^-1 = sqrt(eps0 eps_r kT / (2 N_A e^2 I))  with I in mol/m^3.
        EPS0, KB, QE, NA = 8.8541878128e-12, 1.380649e-23, 1.602176634e-19, 6.02214076e23
        def analytic(i_mol_l, t_c=25.0, eps_r=78.5):
            t = t_c + 273.15
            i_si = i_mol_l * 1000.0
            return math.sqrt(EPS0 * eps_r * KB * t / (2.0 * NA * QE**2 * i_si)) * 1e9

        rows = {}
        for i in (0.01, 0.15, 0.5):
            rows[str(i)] = {"repo": float(compute_debye_length_nm(i)), "analytic_78.5": analytic(i),
                            "rule_of_thumb_0.304_over_sqrtI": 0.304 / math.sqrt(i)}
        print(json.dumps(rows))
        """
    data, failure = _payload(*_snippet(ctx, code))
    if failure:
        return failure
    evidence = [
        f"I={i} M: repo {row['repo']:.4f} nm, analytic (εr 78.5) {row['analytic_78.5']:.4f} nm, "
        f"rule of thumb {row['rule_of_thumb_0.304_over_sqrtI']:.4f} nm"
        for i, row in data.items()
    ]
    worst = max(
        abs(row["repo"] - row["analytic_78.5"]) / row["analytic_78.5"] for row in data.values()
    )
    if worst > 0.05:
        return Result(
            FAIL,
            f"up to {worst:.1%} from the analytic value — check the permittivity, the factor 2, "
            "or a mol/L vs mol/m³ slip",
        ).with_evidence(*evidence)
    if worst > 0.01:
        return Result(
            WARN, f"within {worst:.1%}; likely a different relative permittivity"
        ).with_evidence(*evidence)
    return Result(PASS, "matches the analytic screening length").with_evidence(*evidence)


@check("3.6", S3, "Flory/de Gennes regime boundaries are classified consistently")
def flory_regime(ctx: Context) -> Result:
    code = """
        import json
        from nanotox_workbench.ligands import sterics

        rows = {}
        # Rg from N and monomer length: brush when the grafting distance D < 2 Rg.
        cases = {
            "dilute_mushroom": dict(grafting_density_per_nm2=0.02, monomer_length_nm=0.35,
                                    degree_of_polymerization=45),
            "dense_brush": dict(grafting_density_per_nm2=2.0, monomer_length_nm=0.35,
                                degree_of_polymerization=45),
            "near_transition": dict(grafting_density_per_nm2=0.1, monomer_length_nm=0.35,
                                    degree_of_polymerization=45),
        }
        for label, kwargs in cases.items():
            try:
                result = sterics.classify_flory_regime(**kwargs)
            except TypeError as exc:
                rows[label] = {"error": f"signature mismatch: {exc}"}
                continue
            rows[label] = result.model_dump() if hasattr(result, "model_dump") else vars(result)
        import inspect
        rows["_signature"] = str(inspect.signature(sterics.classify_flory_regime))
        rows["_flory_exponent"] = getattr(sterics, "_DEFAULT_FLORY_EXPONENT", None)
        print(json.dumps(rows, default=float))
        """
    data, failure = _payload(*_snippet(ctx, code))
    if failure:
        return failure
    signature = data.pop("_signature", "?")
    exponent = data.pop("_flory_exponent", None)
    evidence = [f"signature: {signature}", f"default Flory exponent: {exponent}"]
    evidence += [f"{label}: {json.dumps(row)[:200]}" for label, row in data.items()]
    errors = [label for label, row in data.items() if "error" in row]
    if errors:
        return Result(
            INFO,
            "could not drive the classifier with the assumed arguments; read the signature above "
            "and re-run by hand",
        ).with_evidence(*evidence)
    regimes = {label: (row.get("regime") or row.get("flory_regime")) for label, row in data.items()}
    problems = []
    if str(regimes.get("dilute_mushroom", "")).lower().find("mushroom") < 0:
        problems.append(f"sparse grafting classified as {regimes.get('dilute_mushroom')}")
    if str(regimes.get("dense_brush", "")).lower().find("brush") < 0:
        problems.append(f"dense grafting classified as {regimes.get('dense_brush')}")
    if problems:
        return Result(FAIL, "; ".join(problems)).with_evidence(*evidence)
    return Result(
        PASS,
        f"limits classify correctly ({regimes}); confirm the Rg prefactor and exponent are cited "
        "in the source",
    ).with_evidence(*evidence)


@check("3.7", S3, "Leakage probe: honest grouped CV must score worse than leaked scaling")
def leakage_probe(ctx: Context) -> Result:
    code = """
        import json
        import numpy as np
        from sklearn.cross_decomposition import PLSRegression
        from sklearn.model_selection import GroupKFold, KFold
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
        from nanotox_workbench.mva.modeling import audit_replicate_leakage, fit_leakage_safe_pls

        rng = np.random.default_rng(0)
        n_groups, n_rep, n_feat = 12, 3, 8
        groups, X, y = [], [], []
        for g in range(n_groups):
            centre = rng.normal(size=n_feat) * 3.0
            target = float(centre[:3].sum())
            for _ in range(n_rep):
                X.append(centre + rng.normal(scale=0.05, size=n_feat))
                y.append(target + rng.normal(scale=0.05))
                groups.append(f"batch_{g}")
        X = np.asarray(X); y = np.asarray(y)

        def r2(pred, truth):
            ss_res = float(((truth - pred) ** 2).sum())
            ss_tot = float(((truth - truth.mean()) ** 2).sum())
            return 1.0 - ss_res / ss_tot

        # Leaked: random KFold over replicates + scaling fitted on the whole matrix.
        Xs = StandardScaler().fit_transform(X)
        pred = np.zeros_like(y)
        for tr, te in KFold(n_splits=5, shuffle=True, random_state=0).split(Xs):
            model = PLSRegression(n_components=3).fit(Xs[tr], y[tr])
            pred[te] = model.predict(Xs[te]).ravel()
        leaked_r2 = r2(pred, y)

        # Honest: grouped folds with in-fold scaling.
        pred = np.zeros_like(y)
        for tr, te in GroupKFold(n_splits=4).split(X, y, groups):
            pipe = Pipeline([("s", StandardScaler()), ("p", PLSRegression(n_components=3))])
            pipe.fit(X[tr], y[tr])
            pred[te] = pipe.predict(X[te]).ravel()
        honest_r2 = r2(pred, y)

        repo = fit_leakage_safe_pls(X, y, groups, n_components=3, n_splits=4, n_permutations=20,
                                    seed=0)
        repo_dump = repo.model_dump() if hasattr(repo, "model_dump") else vars(repo)
        repo_scalars = {k: v for k, v in repo_dump.items() if isinstance(v, (int, float, str))}
        sample_ids = [f"s{i}" for i in range(len(groups))]
        leaky_train, leaky_test = next(
            (tr.tolist(), te.tolist())
            for tr, te in KFold(n_splits=5, shuffle=True, random_state=0).split(X)
        )
        audit = audit_replicate_leakage(sample_ids, groups, leaky_train, leaky_test)
        audit_dump = audit.model_dump() if hasattr(audit, "model_dump") else (
            [a.model_dump() if hasattr(a, "model_dump") else a for a in audit]
            if isinstance(audit, (list, tuple)) else vars(audit))
        print(json.dumps({"leaked_r2": leaked_r2, "honest_r2": honest_r2,
                          "repo_pls": repo_scalars, "audit_on_leaky_split": audit_dump},
                         default=str))
        """
    data, failure = _payload(*_snippet(ctx, code))
    if failure:
        return failure
    evidence = [
        f"leaked (random KFold + pre-split scaling) R² = {data['leaked_r2']:.4f}",
        f"honest (GroupKFold + in-fold scaling) R² = {data['honest_r2']:.4f}",
        f"repo fit_leakage_safe_pls scalars: {json.dumps(data['repo_pls'])[:300]}",
        f"audit of a deliberately leaky split: {json.dumps(data['audit_on_leaky_split'])[:300]}",
    ]
    if data["leaked_r2"] <= data["honest_r2"]:
        return Result(
            WARN,
            "the synthetic fixture did not reproduce leakage optimism, so this probe proves "
            "nothing — tighten the fixture before trusting it",
        ).with_evidence(*evidence)
    audit_text = json.dumps(data["audit_on_leaky_split"]).lower()
    if "fail" not in audit_text and "warn" not in audit_text:
        return Result(
            FAIL,
            "a split that puts replicates of one batch on both sides was not flagged by "
            "audit_replicate_leakage",
        ).with_evidence(*evidence)
    return Result(
        PASS,
        f"leakage inflates R² by {data['leaked_r2'] - data['honest_r2']:.3f} and the audit "
        "flags the leaky split",
    ).with_evidence(*evidence)


@check("3.8", S3, "Applicability-domain limits state their confidence level and dof")
def ad_limits(ctx: Context) -> Result:
    code = """
        import inspect, json
        import numpy as np
        from nanotox_workbench.mva import modeling

        rng = np.random.default_rng(1)
        X = rng.normal(size=(60, 6))
        probe = np.vstack([rng.normal(size=(3, 6)), rng.normal(size=(3, 6)) * 12.0])
        try:
            result = modeling.evaluate_applicability_domain(X, probe, n_components=3)
        except TypeError:
            result = modeling.evaluate_applicability_domain(X, probe)
        dump = result.model_dump() if hasattr(result, "model_dump") else vars(result)
        src = inspect.getsource(modeling._compute_q_limit)
        t2_src = inspect.getsource(modeling.evaluate_applicability_domain)
        for name, obj in vars(modeling).items():
            if callable(obj) and "t2" in name.lower():
                t2_src += inspect.getsource(obj)
        print(json.dumps({"result": dump, "q_limit_source": src, "t2_source": t2_src},
                         default=str))
        """
    data, failure = _payload(*_snippet(ctx, code))
    if failure:
        return failure
    source = (data.get("q_limit_source", "") + data.get("t2_source", "")).lower()
    dump = data["result"]
    scalars = {k: v for k, v in dump.items() if isinstance(v, (int, float, str, bool))}
    evidence = [f"AD result scalars: {json.dumps(scalars)[:300]}"]
    evidence += [f"q-limit source: {ln.strip()}" for ln in data["q_limit_source"].splitlines()[:14]]
    signals = {
        "confidence level": any(k in source for k in ("confidence", "alpha", "0.95", "0.99")),
        "F distribution": "f.ppf" in source or "f_dist" in source or "scipy.stats" in source,
        "chi-square / Jackson–Mudholkar": any(
            k in source for k in ("chi2", "jackson", "mudholkar", "theta")
        ),
    }
    missing = [k for k, v in signals.items() if not v]
    return Result(
        INFO if not missing else WARN,
        "read the printed source and confirm the stated confidence level and degrees of freedom "
        f"against your reference. Missing signals: {missing or 'none'}",
    ).with_evidence(*evidence)


@check("3.9", S3, "Beer–Lambert overlayer thickness inverts the attenuation exactly")
def beer_lambert(ctx: Context) -> Result:
    code = """
        import inspect, json, math
        from nanotox_workbench.characterization import xps_ftir

        sig = inspect.signature(xps_ftir.beer_lambert_overlayer_thickness_nm)
        # t = -lambda * cos(theta) * ln(I/I0)
        cases = []
        for ratio, imfp, theta in ((0.5, 3.0, 0.0), (0.2, 2.5, 30.0), (0.8, 1.8, 45.0)):
            expected = -imfp * math.cos(math.radians(theta)) * math.log(ratio)
            kwargs = {}
            names = list(sig.parameters)
            try:
                got = float(xps_ftir.beer_lambert_overlayer_thickness_nm(ratio, imfp, theta))
            except TypeError:
                try:
                    got = float(xps_ftir.beer_lambert_overlayer_thickness_nm(ratio, imfp))
                    expected = -imfp * math.log(ratio)
                except TypeError as exc:
                    cases.append({"error": f"{exc}", "params": names})
                    continue
            cases.append({"ratio": ratio, "imfp": imfp, "theta": theta,
                          "repo": got, "expected": expected, "delta": abs(got - expected)})
        print(json.dumps({"signature": str(sig), "cases": cases}))
        """
    data, failure = _payload(*_snippet(ctx, code))
    if failure:
        return failure
    evidence = [f"signature: {data['signature']}"] + [json.dumps(c) for c in data["cases"]]
    errs = [c for c in data["cases"] if "error" in c]
    if errs:
        return Result(INFO, "signature differs from the assumed one; verify by hand").with_evidence(
            *evidence
        )
    worst = max(c["delta"] for c in data["cases"])
    if worst > 1e-9:
        return Result(FAIL, f"deviates from -λ·cosθ·ln(I/I₀) by {worst:.2e} nm").with_evidence(
            *evidence
        )
    return Result(PASS, "inverts the attenuation law exactly").with_evidence(*evidence)


@check("3.10", S3, "VSM constants and core-mass dilution behave physically")
def vsm_constants(ctx: Context) -> Result:
    code = """
        import json
        from nanotox_workbench.characterization import vsm

        consts = {n: getattr(vsm, n) for n in dir(vsm)
                  if n.isupper() and isinstance(getattr(vsm, n), (int, float))}
        rows = {}
        try:
            rows["core_mass_fraction_half"] = float(vsm.core_mass_fraction(
                core_diameter_nm=10.0, shell_thickness_nm=2.0, shell_material="SiO2"))
        except TypeError as exc:
            rows["core_mass_fraction_half"] = f"signature mismatch: {exc}"
        import inspect
        rows["_core_mass_fraction_sig"] = str(inspect.signature(vsm.core_mass_fraction))
        print(json.dumps({"constants": consts, "rows": rows}, default=str))
        """
    data, failure = _payload(*_snippet(ctx, code))
    if failure:
        return failure
    consts = data["constants"]
    evidence = [f"module constants: {json.dumps(consts)}", f"probe: {json.dumps(data['rows'])}"]
    problems = []
    sw = consts.get("STONER_WOHLFARTH_MAX_REMANENCE_RATIO")
    if sw is not None and abs(sw - 0.5) > 1e-9 and abs(sw - 0.866) > 2e-3:
        problems.append(
            f"STONER_WOHLFARTH_MAX_REMANENCE_RATIO={sw}: the randomly oriented uniaxial "
            "Stoner–Wohlfarth limit is Mr/Ms = 0.5; 0.866 is the cubic value — confirm which "
            "anisotropy is intended and that the docstring says so"
        )
    curie = consts.get("MAGNETITE_CURIE_TEMPERATURE_K")
    if curie is not None and abs(curie - 858.0) > 5:
        problems.append(f"magnetite T_C={curie} K, literature is ~858 K")
    frac = data["rows"].get("core_mass_fraction_half")
    if isinstance(frac, float) and not 0.0 < frac < 1.0:
        problems.append(f"core_mass_fraction returned {frac}, outside (0, 1)")
    if problems:
        return Result(WARN, "; ".join(problems)).with_evidence(*evidence)
    return Result(PASS, "constants and the dilution fraction look physical").with_evidence(
        *evidence
    )


@check("3.11", S3, "Every AOP-Wiki citation is verified in data/manifests/aop_wiki_refs.yaml")
def no_aopwiki_ids(ctx: Context) -> Result:
    import re as _re

    manifest_path = ctx.path("data/manifests/aop_wiki_refs.yaml")
    if not manifest_path.is_file():
        return Result(FAIL, "data/manifests/aop_wiki_refs.yaml is missing")

    manifest_text = manifest_path.read_text(encoding="utf-8", errors="replace")
    parsed = yaml_documents(manifest_text)
    verified_aops: set[str] = set()
    verified_events: set[str] = set()
    arr_violations: list[str] = []

    if isinstance(parsed, dict) and isinstance(parsed.get("pathways"), dict):
        for pw_name, entry in parsed["pathways"].items():
            if not isinstance(entry, dict) or entry.get("mapping_type") is None:
                continue
            for aop in entry.get("aops") or []:
                if isinstance(aop, dict) and isinstance(aop.get("aop_id"), int):
                    aid = f"AOP:{aop['aop_id']}"
                    lic = str(aop.get("license") or "")
                    if "all rights reserved" in lic.lower():
                        arr_violations.append(f"{pw_name}: {aid} ({lic})")
                    verified_aops.add(aid)
            for ev in entry.get("events") or []:
                if isinstance(ev, dict) and isinstance(ev.get("event_id"), int):
                    verified_events.add(f"Event:{ev['event_id']}")
    else:
        for m in _re.finditer(r"^\s*-\s*aop_id:\s*(\d+)\b", manifest_text, _re.MULTILINE):
            verified_aops.add(f"AOP:{m.group(1)}")
        for m in _re.finditer(r"^\s*-\s*event_id:\s*(\d+)\b", manifest_text, _re.MULTILINE):
            verified_events.add(f"Event:{m.group(1)}")

    if arr_violations:
        return Result(FAIL, "All Rights Reserved AOP-Wiki entry mapped in manifest").with_evidence(
            *arr_violations
        )

    verified_ids = verified_aops | verified_events
    id_pattern = _re.compile(r"\b(AOP|Event|KE|MIE|AO|KER):\s*(\d+)\b", _re.IGNORECASE)
    url_pattern = _re.compile(r"aopwiki\.org/(aops|events|relationships)/(\d+)\b", _re.IGNORECASE)

    targets: list = [ctx.path("README.md"), ctx.path("NOTICE")]
    targets.extend(sorted(ctx.repo.glob("src/**/*.py")))
    targets.extend(sorted(ctx.repo.glob("docs/**/*.md")))
    targets.extend(sorted(ctx.repo.glob("skills/**/*.md")))
    targets.extend(sorted(ctx.repo.glob("tutorials/**/*.py")))
    targets.extend(sorted(ctx.repo.glob("tutorials/**/*.ipynb")))
    targets.extend(sorted(ctx.repo.glob("evals/**/*.yaml")))

    unverified_hits: list[str] = []
    seen_verified: set[str] = set()
    total_citations = 0

    for path in dict.fromkeys(targets):
        if not path.is_file():
            continue
        rel = path.relative_to(ctx.repo).as_posix()
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for idx, line in enumerate(lines):
            num = idx + 1
            found: list[str] = []
            for kind, digits in id_pattern.findall(line):
                low = kind.lower()
                if low == "aop":
                    prefix = "AOP"
                elif low == "ker":
                    prefix = "KER"
                else:
                    prefix = "Event"
                canonical = f"{prefix}:{digits}"
                found.append(canonical)
            for kind, digits in url_pattern.findall(line):
                low = kind.lower()
                if low == "aops":
                    prefix = "AOP"
                elif low == "relationships":
                    prefix = "KER"
                else:
                    prefix = "Event"
                canonical = f"{prefix}:{digits}"
                found.append(canonical)
            if not found:
                continue
            window = " ".join(lines[max(0, idx - 1) : idx + 2]).lower()
            is_exclusion_note = "exclud" in window or "all rights reserved" in window
            for cid in found:
                if cid == "AOP:648" and is_exclusion_note:
                    continue
                total_citations += 1
                if cid in verified_ids:
                    seen_verified.add(cid)
                else:
                    unverified_hits.append(f"{rel}:{num}: unverified {cid} — {line.strip()[:120]}")

    evidence = [
        (
            f"verified manifest entries: {len(verified_aops)} AOPs ({sorted(verified_aops)}), "
            f"{len(verified_events)} Events"
        ),
        (
            f"scanned {len(targets)} files; {total_citations} citation(s) matched "
            f"({len(seen_verified)} unique verified IDs)"
        ),
    ]
    if unverified_hits:
        return Result(
            FAIL,
            f"{len(unverified_hits)} unverified AOP-Wiki citation(s) not in "
            "data/manifests/aop_wiki_refs.yaml",
        ).with_evidence(*evidence, *unverified_hits[:20])
    return Result(
        PASS,
        f"all {total_citations} AOP-Wiki citation(s) verified against "
        "data/manifests/aop_wiki_refs.yaml",
    ).with_evidence(*evidence)


@check("3.12", S3, "VerificationCheck narrative fields are schema-enforced, not conventional")
def verification_fields_enforced(ctx: Context) -> Result:
    code = """
        import json
        from pydantic import ValidationError
        from nanotox_workbench.schemas.verification import VerificationCheck

        fields = {name: {"required": f.is_required(),
                         "annotation": str(f.annotation),
                         "constraints": str(getattr(f, "metadata", ""))}
                  for name, f in VerificationCheck.model_fields.items()}
        empty_rejected = {}
        base = {}
        for name, f in VerificationCheck.model_fields.items():
            base[name] = "pass" if name == "status" else "x"
        for target in [n for n in fields if "str" in fields[n]["annotation"].lower()]:
            payload = dict(base)
            payload[target] = ""
            try:
                VerificationCheck(**payload)
                empty_rejected[target] = False
            except ValidationError:
                empty_rejected[target] = True
            except Exception as exc:
                empty_rejected[target] = f"other: {type(exc).__name__}"
        print(json.dumps({"fields": fields, "empty_string_rejected": empty_rejected}))
        """
    data, failure = _payload(*_snippet(ctx, code))
    if failure:
        return failure
    required = [n for n, f in data["fields"].items() if f["required"]]
    narrative = ["mechanism", "trigger_condition", "scientific_rationale", "measured_vs_threshold"]
    missing = [n for n in narrative if n not in data["fields"]]
    optional = [n for n in narrative if n in data["fields"] and n not in required]
    accepts_empty = [n for n, v in data["empty_string_rejected"].items() if v is False]
    evidence = [
        f"fields: {sorted(data['fields'])}",
        f"required: {sorted(required)}",
        f"accepts an empty string: {accepts_empty or 'none'}",
    ]
    if missing:
        return Result(FAIL, f"documented field(s) absent: {missing}").with_evidence(*evidence)
    if optional:
        return Result(FAIL, f"narrative field(s) optional: {optional}").with_evidence(*evidence)
    if [n for n in accepts_empty if n in narrative]:
        return Result(
            WARN,
            "narrative fields are required but accept an empty string, so a check can be emitted "
            "with no rationale — consider min_length=1",
        ).with_evidence(*evidence)
    return Result(PASS, "every narrative field is required and non-empty").with_evidence(*evidence)


@check("3.13", S3, "An out-of-domain input really produces a refused verdict end to end")
def refusal_end_to_end(ctx: Context) -> Result:
    code = """
        import json
        from nanotox_workbench.schemas.verification import (CheckStatus, ProvenanceBadge,
                                                           VerificationCheck)
        from nanotox_workbench.toxicity import scorecard as sc

        ood = VerificationCheck(
            check_name="applicability_domain",
            status=CheckStatus.FAIL,
            mechanism="PCA Hotelling T2 exceeds its limit",
            trigger_condition="T2 > T2_limit at 95%",
            scientific_rationale="Extrapolating beyond the calibrated domain is not supported.",
            measured_vs_threshold="T2 = 41.2 vs limit 9.6",
        )
        import inspect
        sig = inspect.signature(sc.build_endpoint_scorecard)
        print(json.dumps({"signature": str(sig),
                          "params": {k: str(v.default) for k, v in sig.parameters.items()}}))
        """
    data, failure = _payload(*_snippet(ctx, code))
    if failure:
        return failure
    evidence = [f"build_endpoint_scorecard{data['signature']}"]
    evidence += [f"  {k} = {v}" for k, v in list(data["params"].items())[:20]]
    return Result(
        INFO,
        "the scorecard entry point and its defaults are printed above. Drive it with an "
        "out-of-domain applicability check (or run tests/integration/test_v10_e2e.py) and "
        "confirm the overall verdict is `refused`, not merely a warning.",
    ).with_evidence(*evidence)
