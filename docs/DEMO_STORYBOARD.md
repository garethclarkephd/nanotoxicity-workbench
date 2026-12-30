# Demo Storyboard: 3.5-minute narrated walkthrough

Target length: 3:30 (hard limit 4:00). Screen capture at 1920x1080, terminal font 18 pt, narration recorded separately. Every command below exists in the repository today; nothing is mocked on screen.

Licence of this script and the recorded video: CC-BY-4.0.

| # | Time | Shot | On-screen action | Narration |
| :-: | :--- | :--- | :--- | :--- |
| 1 | 0:00-0:15 | Title card, then `assets/visual_abstract.svg` full screen | Slow zoom across the four stages, left to right | "Nanotoxicity conclusions fail quietly: a wrong X-ray wavelength, a size taken from the wrong instrument, replicates leaking across a train/test split. This workbench puts those checks into tested code, and labels every number with where it came from." |
| 2 | 0:15-0:40 | Terminal, fresh clone | `uv sync` then `nanotox doctor` | "Setup is one sync and one command. The doctor checks the Python version, runs an RDKit conformer smoke test, and verifies the data manifest. Green means the clean-machine path works." |
| 3 | 0:40-1:10 | Editor: `skills/` tree, then `plugin.json` | Scroll the six skill folders, then the `tools` array | "Six composable skills sit on a FastMCP server with ten tools. The agent calls the same tested functions you can call from Python." |
| 4 | 1:10-1:50 | Agent chat, skill `np-geometry-heterogeneity` then `ligand-steric-rdkit` | Prompt: analyse `Fe3O4@SiO2@PEG-RGD`. Show `analyze_np_geometry` output, highlight exposed-core fraction and dose-metric conversion; then `analyze_ligand_sterics`, highlight Flory regime and RGD burial | "A nominal silica shell does not mean zero exposed iron once patchiness and eccentricity are included. And a longer PEG can bury the targeting peptide. Both come back as numbers with units, not prose." |
| 5 | 1:50-2:20 | Agent chat, skills `multimodal-characterization-qc` and `mva-leakage-safe-modeling` | Run `qc_characterization_bundle` on a Co K-alpha XRD bundle; show the `VerificationCheck` for wavelength. Run `run_leakage_safe_mva`; show the group-split audit and the applicability-domain flag | "Feed it Co K-alpha peaks and it will not match them against Cu tables. Split replicates across folds and the leakage audit says so. Ask for a prediction outside the calibrated domain and it declines." |
| 6 | 2:20-2:50 | Agent chat, skills `corona-structure-interface` and `nanotox-aop-reporting` | Run `screen_corona_interface` for HSA at pH 7.4 and 5.0 (offline structure cache); show the charge flip. Run `generate_toxicity_scorecard` then `generate_oecd_aop_report`; pause on the provenance badges | "The corona screen uses cached AlphaFold DB structures, so no GPU is needed. The scorecard and the OECD adverse-outcome-pathway report badge every metric: measured, mechanistic, calibrated ML, out of domain, or not modelled." |
| 7 | 2:50-3:15 | Terminal | `py evals/runner.py --models claude-sonnet-5-6 --output-dir out/` (dry run), then open `evals/tasks/` and scroll the failure-mode task IDs | "A hard-eval suite of failure-mode tasks backs this up: graders are deterministic, with no model-as-judge for numbers. The runner records exact model IDs, so results can be reproduced." |
| 8 | 3:15-3:30 | Browser: Tutorial 01 (Marimo), then README | `marimo run tutorials/01_core_shell_sterics.py`; end on README quickstart and licence section | "Three tutorials walk through the whole spine. Code is Apache 2.0; docs, tutorials, figures and eval tasks are CC-BY 4.0. Clone it and run the doctor." |

## Recording notes

- Prepare `out/` and the offline structure cache before recording so no network call appears on screen.
- If a command takes more than 3 s, cut with a jump-cut and keep the narration continuous.
- Show the real console output; do not edit numbers. Re-record if a check unexpectedly fails.
- Captions: burn in the narration column; keep command text readable for at least 2 s.
- Deliverables: `demo.mp4` (H.264, 1080p), `demo.srt`, and the poster frame from shot 1.
