# Scientist Pilot Protocol & Feedback Log (`Milestone M3`)

Reusable facilitator protocol, per-session log template, and pre-`v1.0.0` triage ledger for **3–5 domain-scientist pilot sessions** tracked under [Milestone M3](ROADMAP.md).

---

## 1. Purpose, Scope & Anonymisation Policy

### Purpose & Scope
Validate that domain researchers can install `nanotoxicity-workbench` from a clean checkout, reach a verified `nanotox doctor` health check in **under 5 minutes**, complete Tutorials `01`–`03` without hand-holding, and audit the scientific accuracy and epistemic humility of `VerificationCheck` flags, provenance badges (`measured`, `mechanistic_model`, `calibrated_ml`, `out_of_domain`, `not_modeled`), MCP tools, and agent skills before tagging `v1.0.0`.

### Consent & Anonymisation Note
- Participation is voluntary; participants may skip questions or stop at any point.
- **Zero PII in version control:** Do not record personal names, email addresses, institutional affiliations, usernames, machine hostnames, or local filesystem paths in this document or linked issues.
- Assign each scientist a sequential anonymous identifier (`P01`–`P05`).
- Do not commit unpublished or proprietary raw laboratory datasets; record only high-level modality descriptions and instrument conventions needed to reproduce friction on public fixtures.
- Feedback logged here is distributed under the repository documentation licence (`CC-BY-4.0`) to support transparent `v1.0.0` release readiness.

---

## 2. Pilot Protocol (45–60 min per session)

### Pre-Session Setup
1. Confirm the participant is working on a standard workstation (Windows, macOS, or Linux) with `git`, Python `>=3.12`, and [`uv`](https://docs.astral.sh/uv/) available (or include `uv` installation inside the timed onboarding window if absent).
2. If testing agent skills and MCP tools interactively, ensure an MCP-compatible client is installed and configured against `plugin.json` (`uv run python -m nanotox_workbench.mcp_server`).
3. Prepare a stopwatch before the participant runs the first setup command.

### Step 1 — Clean Install & `nanotox doctor` (Target `< 5 min`)
Start timing when the participant begins repository setup and stop timing when `nanotox doctor` exits cleanly with verified output:

```bash
git clone <repository-url>
cd nanotoxicity-workbench
uv sync
uv run nanotox doctor
uv run nanotox doctor --json
```

Record any drop-off step, dependency resolution failure, OS-specific path issue, or missing system prerequisite.

### Step 2 — Guided Tutorials (`tutorials/01`–`03`)
Ask the participant to run and step through all three Marimo tutorials in sequence:

```bash
uv run marimo run tutorials/01_core_shell_sterics.py
uv run marimo run tutorials/02_multimodal_txrd_mva.py
uv run marimo run tutorials/03_corona_aop_report.py
```

*(Participants who prefer editing cells interactively may use `uv run marimo edit <tutorial-path>`.)*

1. **`tutorials/01_core_shell_sterics.py`** — `Fe3O4@SiO2@PEG-RGD` polydisperse geometry, SA/V, RDKit conformers, Flory grafting regime, steric burial, initial QC, and MVA.
2. **`tutorials/02_multimodal_txrd_mva.py`** — Co Kα TXRD wavelength check, DLS/TEM/XPS/VSM multimodal fusion, leakage-safe `GroupKFold` PLS, SHAP attributions, and PCA applicability-domain (`AD/OOD`) warnings.
3. **`tutorials/03_corona_aop_report.py`** — Serum protein corona screening (AFDB/PDB cache + ZP/pH electrostatics), endpoint toxicity scorecard, uncertainty intervals, and OECD AOP report generation.

### Step 3 — Open Exploration / Own-Question Trial
Invite the participant to pose 1–2 questions from their own research workflow (or inspect compatibility with an anonymised schema of their own lab data) using the CLI, Python API, or MCP skills, and log tool-call successes vs. failures and repeat-usage intent.

### Facilitation Rules
- **Observe silently:** Let the participant read docs, run commands, and interpret warnings independently. Ask them to think aloud.
- **5-minute stall threshold:** **Do not intervene or offer hints unless the participant has been stalled on the exact same issue for `> 5 min`** (or encounters an unrecoverable hardware/network outage).
- **Record every stall point:** Log the elapsed time, step/tutorial cell, exact command or tool invocation, error output, what the participant tried, and whether the `> 5 min` rescue rule was triggered.
- **Probe scientific calibration:** Explicitly ask whether any `VerificationCheck` rationale or agent/skill narrative overstated certainty, blurred mechanistic estimates with measured values, or missed standard domain caveats.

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

> Copy the template below for each completed session (`P01`–`P05`) and update Section 3, Section 6, and Section 7. All sessions are currently marked **`Not yet run`**.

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

- **`P01`:** Not yet run *(populate using Section 4 template when executed)*.
- **`P02`:** Not yet run *(populate using Section 4 template when executed)*.
- **`P03`:** Not yet run *(populate using Section 4 template when executed)*.
- **`P04`:** Not yet run *(populate using Section 4 template when executed)*.
- **`P05`:** Not yet run *(populate using Section 4 template when executed)*.

---

## 6. Aggregate Metrics Rollup

| Rollup Metric | Release Gate / Reference | Cohort Result (`P01`–`P05`) | Notes |
| :--- | :--- | :--- | :--- |
| **Pilot sessions completed** | `3–5` domain scientists | | Not yet run |
| **Install drop-off count** | `0` unmitigated blockers on clean Python 3.12 + `uv` | | |
| **Median time-to-first-verified-output (`nanotox doctor`)** | `< 5 min` | | |
| **Max time-to-first-verified-output (`nanotox doctor`)** | `< 5 min` (log outliers & OS cause) | | |
| **Tutorials `01`–`03` unassisted completion rate** | Completed without `> 5 min` stall intervention | | |
| **Aggregate tool-call failure rate** | `sum(failed) / sum(total)` across sessions | | |
| **Repeat usage rate (own question or lab data)** | Fraction of participants running follow-up query | | |
| **`VerificationCheck` accuracy & clarity pass rate** | 6 core guards rated accurate & clear | | |
| **Overconfident / misleading skill outputs logged** | `0` unresolved high-severity calibration bugs pre-`v1.0.0` | | |

---

## 7. Pre-`v1.0.0` High-Impact Friction Items Triage

All `high` severity items (and recurring `medium` items affecting onboarding, scientific validity, or provenance calibration) must be resolved or explicitly dispositioned before tagging `v1.0.0`.

| Item | Frequency (`n / N` pilots) | Severity (`critical/high/med/low`) | Fix PR | Status |
| :--- | :--- | :--- | :--- | :--- |
| | | | | |
| | | | | |
| | | | | |
