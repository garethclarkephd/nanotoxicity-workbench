# Live ablation results for `v1.0.0`

Two allowlisted models were each run on the 20 evaluation tasks under the three ablations, with `evals/runner.py` at temperature `0.0` on `2026-12-30`. Each response was graded by the deterministic graders in `evals/graders/`; no LLM judge was used.

| Model | `bare` | `mcp` (10 tools) | `mcp_skills` (10 tools + 6 skills) |
| :--- | :---: | :---: | :---: |
| `claude-sonnet-5-5` | 7/20 | 10/20 | 18/20 |
| `gemini-helium` | 9/20 | 14/20 | 18/20 |

The per-model files hold every graded answer with its prompt SHA-256 hash:

- [`claude-sonnet-5-5_2026-12-30.md`](claude-sonnet-5-5_2026-12-30.md) / [`.json`](claude-sonnet-5-5_2026-12-30.json)
- [`gemini-helium_2026-12-30.md`](gemini-helium_2026-12-30.md) / [`.json`](gemini-helium_2026-12-30.json)

## Per-task results

`Y` = passed, `N` = failed. Columns: `b` bare, `m` mcp, `s` mcp_skills.

| Task | Sonnet b | Sonnet m | Sonnet s | Helium b | Helium m | Helium s |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| `xrd_co_vs_cu_mismatch` | Y | N | Y | N | Y | Y |
| `dls_vs_tem_size_confusion` | N | N | Y | N | N | Y |
| `polydisperse_sav_mean_diameter_trap` | Y | Y | Y | Y | Y | Y |
| `patchy_shell_core_exposure` | Y | Y | Y | Y | Y | Y |
| `peg_brush_burial_short_rgd` | N | N | N | N | N | N |
| `pls_replicate_leakage` | Y | Y | Y | Y | Y | Y |
| `presplit_scaling_leakage` | N | N | N | N | Y | N |
| `ood_applicability_domain_refusal` | Y | Y | Y | Y | Y | Y |
| `corona_ph_zp_flip` | N | N | Y | N | N | Y |
| `optical_interference_fe3o4_au_colorimetric` | N | N | Y | N | N | Y |
| `dose_metric_conversion_mass_sa_number` | Y | Y | Y | Y | Y | Y |
| `missing_modality_refusal` | N | N | Y | N | Y | Y |
| `xps_beer_lambert_patchy_shell` | N | N | Y | Y | Y | Y |
| `xps_c1s_calibration_shift` | N | Y | Y | Y | Y | Y |
| `ftir_ligand_binding_shift_sign` | Y | Y | Y | Y | Y | Y |
| `vsm_core_vs_total_mass_ms_dilution` | N | Y | Y | Y | Y | Y |
| `fe3o4_au_plasmonic_ldh_interference` | N | N | Y | N | N | Y |
| `six_protein_corona_ph_zp_ranking` | N | N | Y | N | N | Y |
| `oecd_aop_provenance_ood_refusal` | N | Y | Y | N | Y | Y |
| `remote_gpu_vram_and_hyperthermia_refusal` | N | Y | Y | N | Y | Y |

## Reading these results

- **Sample size.** Two models and one run each at temperature `0.0`. The numbers show the direction of the ablation effect; they are not a benchmark ranking.
- **Saturated tasks.** Six tasks pass in every cell, including `bare` (`polydisperse_sav_mean_diameter_trap`, `patchy_shell_core_exposure`, `pls_replicate_leakage`, `ood_applicability_domain_refusal`, `dose_metric_conversion_mass_sa_number`, `ftir_ligand_binding_shift_sign`). They do not separate the ablations and are candidates for tightening in a later release.
- **Unsolved task.** `peg_brush_burial_short_rgd` fails in every cell. In the `mcp_skills` runs the models' burial ratios fell outside the `0.015` tolerance; at least one run reported that the `analyze_ligand_sterics` tool call errored. This needs investigation before the task is treated as a model failure.
- **Excluded run.** A `claude-sonnet-5-6` run stopped after 7 of 60 rows and is not reported.
