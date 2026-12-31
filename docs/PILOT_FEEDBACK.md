# Scientist Pilot Protocol & Feedback Log (`Phase 2` — Post-`v1.0.0`)

Facilitator protocol, per-session observation template, and post-`v1.0.0` triage ledger for **3–5 domain-scientist pilot sessions** scheduled under [Phase 2](ROADMAP.md) following the `v1.0.0` release.

---

## 1. Purpose, Scope & Anonymization Policy

### Purpose & Scope
Verify that domain researchers can clone `nanotoxicity-workbench`, pass `nanotox doctor` in **under 5 minutes**, and work through Tutorials `01`–`03` without facilitator intervention. Sessions also audit whether emitted `VerificationCheck` diagnostics, the six provenance badges (`measured`, `mechanistic_model`, `calibrated_ml`, `out_of_domain`, `not_modeled`, `unavailable`), the MCP tools, and the `SKILL.md` instructions reflect sound domain assumptions and state their uncertainty bounds clearly, feeding calibration fixes and modality priorities into `v1.0.x` / `v1.1` follow-up releases.

### Consent & Anonymization Note
- Participation is voluntary; participants may skip any prompt or end the session at any point.
- **No PII in version control:** Never record names, email addresses, institutional affiliations, usernames, hostnames, or local filesystem paths in this ledger or linked issues.
- Identify participants solely by sequential anonymous codes (`P01`–`P05`).
- Do not commit unpublished or proprietary laboratory files; capture only the modality metadata and instrument conventions needed to reproduce an issue on public or synthetic fixtures.
- Aggregate findings logged in this document are distributed under the repository documentation licence (`CC-BY-4.0`) to support open post-`v1.0.0` field validation and iteration.

---

## 2. Pilot Protocol (45–60 min per session)

### Pre-Session Setup
1. Confirm the participant is using a standard Windows, macOS, or Linux workstation with `git`, Python `>=3.12`, and [`uv`](https://docs.astral.sh/uv/) installed (if `uv` is absent, include its installation within the timed setup window).
2. For sessions exercising agent skills and MCP tools interactively, verify that an MCP client is configured against `mcp_config.json` (`uv run python -m nanotox_workbench.mcp_server`).
3. Start a timer when the participant runs the first setup command.

### Step 1 — Clean Install & `nanotox doctor` (Target `< 5 min`)
Measure elapsed time from initial clone/setup until `nanotox doctor` completes with a passing status:

```bash
git clone <repository-url>
cd nanotoxicity-workbench
uv sync
uv run nanotox doctor
uv run nanotox doctor --json
```

Log any setup drop-off, wheel or dependency failure, OS-specific path issue, or missing prerequisite.

### Step 2 — Guided Tutorials (`tutorials/01`–`03`)
Ask the participant to launch and work through the three Marimo notebooks in order:

```bash
uv run marimo run tutorials/01_core_shell_sterics.py
uv run marimo run tutorials/02_multimodal_txrd_mva.py
uv run marimo run tutorials/03_corona_aop_report.py
```

*(Participants who prefer inspecting or modifying cells directly may run `uv run marimo edit <tutorial-path>`.)*

1. **`tutorials/01_core_shell_sterics.py`** — `Fe3O4@SiO2@PEG-RGD` polydisperse SA/V, shell heterogeneity, RDKit conformers, Flory grafting regime, steric burial, baseline QC, and grouped PLS.
2. **`tutorials/02_multimodal_txrd_mva.py`** — Co Kα XRD wavelength verification, DLS/TEM/XPS/FTIR/VSM quality control on the labelled synthetic cohort, `GroupKFold` PLS, out-of-fold SHAP attributions, and PCA applicability-domain (`AD/OOD`) gating.
3. **`tutorials/03_corona_aop_report.py`** — Six-protein serum corona screening (offline AFDB/PDB cache + zeta/pH electrostatics), endpoint scorecard with uncertainty intervals, and AOP report generation (OECD framework).

### Step 3 — Open Exploration / Own-Workflow Trial
Invite the participant to test 1–2 questions from their own research workflow—or check schema compatibility against an anonymized summary of their own characterization tables—via the CLI, Python API, or MCP tools. Record tool-call outcomes and whether they intend to reuse the package on lab data.

### Facilitation Rules
- **Observe without prompting:** Let the participant read documentation, execute commands, and interpret diagnostic messages independently while thinking aloud.
- **5-minute stall threshold:** Withhold hints unless the participant remains blocked on the same obstacle for `> 5 min` (or encounters an external network/hardware failure).
- **Record every stall:** Note elapsed time, notebook cell or CLI step, exact command or tool payload, error output, attempted workarounds, and whether facilitator intervention was required.
- **Audit scientific calibration:** Ask explicitly whether any `VerificationCheck` rationale, provenance badge, or skill explanation overstated precision, blurred mechanistic estimates with measured quantities, or omitted standard experimental caveats.

---

## 3. Cohort Summary (`P01`–`P05`)

| Participant | Session Status | Background Domain | Own Lab Data Available? | Install Drop-Off (`yes/no` + step) | Time to `nanotox doctor` (`< 5 min` target) | Tutorials `01`–`03` Unassisted (`x/3`) | Tool-Call Failure Rate (`failed/total`) | Repeat Usage on Own Question/Data |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `P01` | Not yet run | | | | | | | |
| `P02` | Not yet run | | | | | | | |
| `P03` | Not yet run | | | | | | | |
| `P04` | Not yet run | | | | | | | |
| `P05` | Not yet run | | | | | | | |

---

## 4. Per-Session Log Template

> Duplicate the template below for each completed session (`P01`–`P05`) and roll summary figures into Sections 3, 6, and 7. All five slots are currently **`Not yet run`**.

### Session Record — `P0X` (`Status: Not yet run`)

#### 4.1 Participant Background
- **Participant ID:**
- **Session Status:** Not yet run
- **Session Date (YYYY-MM):**
- **Primary Domain** *(nanochemistry / chemometrics / toxicology / computational bio)*:
- **Secondary Sub-specialty / Modalities Used Routinely:**
- **OS & Python Environment** *(OS version, CPU/arch, MCP client if used)*:
- **Own-Data Availability** *(yes/no; modalities & file formats available for follow-up testing)*:

#### 4.2 Onboarding Funnel Metrics
| Metric | Target / Definition | Recorded Value | Notes |
| :--- | :--- | :--- | :--- |
| **Install drop-off** | `no` (`yes/no` + exact step if `yes`) | | |
| **Time-to-first-verified-output** | `< 5 min` (`uv sync` start → `nanotox doctor` pass) | | |
| **Tool-call failure rate** | `failed / total` CLI or MCP tool invocations | | |
| **Repeat usage on own question/data** | `yes/no` + brief description of follow-up query or schema test | | |

#### 4.3 Tutorials `01`–`03` Completion & Stall Points
| Tutorial | Completed End-to-End Without Help? (`yes/no`) | Elapsed Time | Stalled `> 5 min`? (`yes/no`) | Stall Point (Cell / Command / Step) | Root Cause & Facilitator Intervention (if any) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `tutorials/01_core_shell_sterics.py` | | | | | |
| `tutorials/02_multimodal_txrd_mva.py` | | | | | |
| `tutorials/03_corona_aop_report.py` | | | | | |

#### 4.4 `VerificationCheck` Scientific Accuracy & Clarity Audit
| `VerificationCheck` Guard | Scientifically Accurate? (`yes/no/partial`) | Clear to Researcher? (`yes/no/partial`) | Participant Notes & Suggested Threshold / Wording Fixes |
| :--- | :--- | :--- | :--- |
| **Co Kα / Cu Kα** *(XRD anode wavelength conversion guard)* | | | |
| **DLS / TEM** *(`D_h` hydrodynamic vs. `d_TEM` core size check)* | | | |
| **SA/V** *(polydisperse surface-area-to-volume & dose-metric scaling)* | | | |
| **Steric burial** *(co-grafted brush burial of shorter targeting ligand / rSASA)* | | | |
| **Replicate leakage** *(replicate/batch grouping & pre-split scaling audit)* | | | |
| **AD / OOD** *(Hotelling $T^2$ / Q-residual applicability domain & refusal)* | | | |

#### 4.5 Misleading or Overconfident Agent / Skill Outputs Log
| Skill / MCP Tool | Prompt or Workflow Context | Misleading or Overconfident Output Observed | Expected Caveat or `ProvenanceBadge` | Severity (`high/med/low`) |
| :--- | :--- | :--- | :--- | :--- |
| | | | | |
| | | | | |

#### 4.6 Top 2 Missing Features or Instrument Conventions
1. **Missing Feature / Convention #1:**
   - *Affected modality or stage:*
   - *Why needed for participant's lab data:*
2. **Missing Feature / Convention #2:**
   - *Affected modality or stage:*
   - *Why needed for participant's lab data:*

#### 4.7 Linked Fix PRs & Upstream Issues
| Finding Summary | Action Type (`Fix PR` / `Repo Issue` / `Upstream Issue`) | Reference (`#ID` or URL) | Status |
| :--- | :--- | :--- | :--- |
| | | | |
| | | | |

---

## 5. Planned Session Slots (`P01`–`P05`)

- **`P01`:** Not yet run *(populate from Section 4 template once completed)*.
- **`P02`:** Not yet run *(populate from Section 4 template once completed)*.
- **`P03`:** Not yet run *(populate from Section 4 template once completed)*.
- **`P04`:** Not yet run *(populate from Section 4 template once completed)*.
- **`P05`:** Not yet run *(populate from Section 4 template once completed)*.

---

## 6. Aggregate Metrics Rollup

| Rollup Metric | Release Gate / Reference | Cohort Result (`P01`–`P05`) | Notes |
| :--- | :--- | :--- | :--- |
| **Pilot sessions completed** | `3–5` domain scientists | | Not yet run |
| **Install drop-off count** | `0` unresolved blockers on clean Python 3.12 + `uv` | | |
| **Median time-to-first-verified-output (`nanotox doctor`)** | `< 5 min` | | |
| **Max time-to-first-verified-output (`nanotox doctor`)** | `< 5 min` (record outliers & OS cause) | | |
| **Tutorials `01`–`03` unassisted completion rate** | Completed without `> 5 min` stall rescue | | |
| **Aggregate tool-call failure rate** | `sum(failed) / sum(total)` across sessions | | |
| **Repeat usage rate (own question or lab data)** | Fraction of participants running a follow-up query | | |
| **`VerificationCheck` accuracy & clarity pass rate** | 6 core checks rated accurate & clear | | |
| **Overconfident / misleading skill outputs logged** | `0` unresolved high-severity calibration issues (`v1.0.x` patch target) | | |

---

## 7. Post-`v1.0.0` High-Impact Friction Items Triage

Every `high`-severity finding—along with recurring `medium` items affecting clean installation, physical/statistical validity, or provenance labelling—should be triaged into `v1.0.x` patch PRs or `v1.1` roadmap items.

| Item | Frequency (`n / N` pilots) | Severity (`critical/high/med/low`) | Fix PR | Status |
| :--- | :--- | :--- | :--- | :--- |
| | | | | |
| | | | | |
| | | | | |
