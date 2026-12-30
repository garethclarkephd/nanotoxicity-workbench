# Data Licences & Attribution Ledger (`1.0.0rc1`)

**Machine-readable manifest:** [`data/manifests/v01_sources.yaml`](../data/manifests/v01_sources.yaml)  
**Last audited:** `2026-12-30`

> **Provenance & licensing policy:** Source code in this repository is licensed under **Apache-2.0**, while documentation, tutorials, figures, and evaluation task definitions are licensed under **CC-BY-4.0** (see [`NOTICE`](../NOTICE)). Because both licences permit downstream reuse with attribution, every external dataset pinned for tutorials, evaluations, or redistribution must carry a compatible open licence (`CC0-1.0`, `CC-BY-4.0`, or public domain) without non-commercial (`NC`) clauses or redistribution restrictions. All external sources in `data/manifests/v01_sources.yaml` carry `data_origin: real_public` (`real_vs_synthetic: real_public`). Synthetic data (`unit_test_synthetic`) is restricted to `tests/unit/`, with one documented exception: Tutorial 02 generates an explicitly labelled synthetic multimodal table because no single openly licensed dataset covers all six characterization modalities for one core-shell series. Synthetic or illustrative inputs are never reported as experimental measurements.

---

## 1. Protein Corona Reference Structures (AlphaFold DB & RCSB PDB)

| `source_id` | Name | Accession / DOI | URL | Licence | Redistribution | `data_origin` | `sha256` | Status | Verified On |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `afdb_hsa_p02768` | AlphaFold DB - Human Serum Albumin (HSA) | `AF-P02768-F1` (UniProt `P02768`) | `https://alphafold.ebi.ac.uk/files/AF-P02768-F1-model_v6.cif` | Creative Commons Attribution 4.0 International (`CC-BY-4.0`) | `fetch_on_demand` | `real_public` | `8ac73784130a34b8...` | `verified` | 2026-12-30 |
| `afdb_transferrin_p02787` | AlphaFold DB - Human Serotransferrin | `AF-P02787-F1` (UniProt `P02787`) | `https://alphafold.ebi.ac.uk/files/AF-P02787-F1-model_v6.cif` | Creative Commons Attribution 4.0 International (`CC-BY-4.0`) | `fetch_on_demand` | `real_public` | `988c104cd728ab6d...` | `verified` | 2026-12-30 |
| `afdb_c3_p01024` | AlphaFold DB - Human Complement C3 | `AF-P01024-F1` (UniProt `P01024`) | `https://alphafold.ebi.ac.uk/files/AF-P01024-F1-model_v6.cif` | Creative Commons Attribution 4.0 International (`CC-BY-4.0`) | `fetch_on_demand` | `real_public` | `85e18a57bacaa2c6...` | `verified` | 2026-12-30 |
| `afdb_apoa1_p02647` | AlphaFold DB - Human Apolipoprotein A-I (ApoA1) | `AF-P02647-F1` (UniProt `P02647`) | `https://alphafold.ebi.ac.uk/files/AF-P02647-F1-model_v6.cif` | Creative Commons Attribution 4.0 International (`CC-BY-4.0`) | `fetch_on_demand` | `real_public` | `82258bbe4d263e0d...` | `verified` | 2026-12-30 |
| `afdb_igg_fc_p01857` | AlphaFold DB - Human IgG1 Heavy Constant Chain / Fc (IGHG1) | `AF-P01857-F1` (UniProt `P01857`) | `https://alphafold.ebi.ac.uk/files/AF-P01857-F1-model_v6.cif` | Creative Commons Attribution 4.0 International (`CC-BY-4.0`) | `fetch_on_demand` | `real_public` | `cf2c7dc5e017eb32...` | `verified` | 2026-12-30 |
| `afdb_fibrinogen_alpha_p02671` | AlphaFold DB - Human Fibrinogen Alpha Chain (FGA) | `AF-P02671-F1` (UniProt `P02671`) | `https://alphafold.ebi.ac.uk/files/AF-P02671-F1-model_v6.cif` | Creative Commons Attribution 4.0 International (`CC-BY-4.0`) | `fetch_on_demand` | `real_public` | `cd893c32f90f3911...` | `verified` | 2026-12-30 |
| `afdb_fibrinogen_beta_p02675` | AlphaFold DB - Human Fibrinogen Beta Chain (FGB) | `AF-P02675-F1` (UniProt `P02675`) | `https://alphafold.ebi.ac.uk/files/AF-P02675-F1-model_v6.cif` | Creative Commons Attribution 4.0 International (`CC-BY-4.0`) | `fetch_on_demand` | `real_public` | `9195556d56d0b3b7...` | `verified` | 2026-12-30 |
| `afdb_fibrinogen_gamma_p02679` | AlphaFold DB - Human Fibrinogen Gamma Chain (FGG) | `AF-P02679-F1` (UniProt `P02679`) | `https://alphafold.ebi.ac.uk/files/AF-P02679-F1-model_v6.cif` | Creative Commons Attribution 4.0 International (`CC-BY-4.0`) | `fetch_on_demand` | `real_public` | `cbe67005f33fee38...` | `verified` | 2026-12-30 |
| `rcsb_pdb_1ao6_hsa` | RCSB PDB - Human Serum Albumin (`1AO6`) | `10.2210/pdb1ao6/pdb` | `https://files.rcsb.org/download/1AO6.cif` | Creative Commons CC0 1.0 Universal (`CC0-1.0`) Public Domain Dedication | `fetch_on_demand` | `real_public` | `d45995f381aa8d35...` | `verified` | 2026-12-30 |
| `rcsb_pdb_3v83_transferrin` | RCSB PDB - Diferric Human Transferrin (`3V83`) | `10.2210/pdb3V83/pdb` | `https://files.rcsb.org/download/3V83.cif` | Creative Commons CC0 1.0 Universal (`CC0-1.0`) Public Domain Dedication | `fetch_on_demand` | `real_public` | `62d7afc4797f179d...` | `verified` | 2026-12-30 |
| `rcsb_pdb_2a73_c3` | RCSB PDB - Human Complement Component C3 (`2A73`) | `10.2210/pdb2a73/pdb` | `https://files.rcsb.org/download/2A73.cif` | Creative Commons CC0 1.0 Universal (`CC0-1.0`) Public Domain Dedication | `fetch_on_demand` | `real_public` | `b284c3d63d17f944...` | `verified` | 2026-12-30 |
| `rcsb_pdb_3r2p_apoa1` | RCSB PDB - Human Apolipoprotein A-I (`3R2P`) | `10.2210/pdb3R2P/pdb` | `https://files.rcsb.org/download/3R2P.cif` | Creative Commons CC0 1.0 Universal (`CC0-1.0`) Public Domain Dedication | `fetch_on_demand` | `real_public` | `80ccfc5e830ecab7...` | `verified` | 2026-12-30 |
| `rcsb_pdb_3ave_igg_fc` | RCSB PDB - Human IgG1 Fc Fragment (`3AVE`) | `10.2210/pdb3AVE/pdb` | `https://files.rcsb.org/download/3AVE.cif` | Creative Commons CC0 1.0 Universal (`CC0-1.0`) Public Domain Dedication | `fetch_on_demand` | `real_public` | `a018f215035632cd...` | `verified` | 2026-12-30 |
| `rcsb_pdb_3ghg_fibrinogen` | RCSB PDB - Human Fibrinogen (`3GHG`) | `10.2210/pdb3GHG/pdb` | `https://files.rcsb.org/download/3GHG.cif` | Creative Commons CC0 1.0 Universal (`CC0-1.0`) Public Domain Dedication | `fetch_on_demand` | `real_public` | `d2c5e5758a9a55d6...` | `verified` | 2026-12-30 |

**Licence URLs & required attributions:**
- **AlphaFold DB (`CC-BY-4.0`):** `https://creativecommons.org/licenses/by/4.0/` — Cite Varadi, M., Bertoni, D., Magana, P., et al. (2024). *AlphaFold Protein Structure Database in 2024: providing structure coverage for over 214 million protein sequences*. *Nucleic Acids Research*, 52(D1), D368-D375 (`https://doi.org/10.1093/nar/gkad1011`). REST API metadata endpoints (`https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}`) return the active `cifUrl`/`pdbUrl`.
- **RCSB PDB (`CC0-1.0`):** `https://creativecommons.org/publicdomain/zero/1.0/` (usage policy: `https://www.rcsb.org/pages/usage-policy`). Cite Berman, H.M., et al. (2000). *Nucleic Acids Research*, 28(1), 235-242, plus primary structure citations:
  - `1AO6`: Sugio, S., Kashima, A., Mochizuki, S., Noda, M., & Kobayashi, K. (1999). *Protein Engineering*, 12(6), 439-446 (`10.1093/protein/12.6.439`).
  - `3V83`: Noinaj, N., et al. (2012). *Nature*, 483, 53-58 (`10.1038/nature10823`).
  - `2A73`: Janssen, B.J.C., et al. (2005). *Nature*, 437, 505-511 (`10.1038/nature04005`).
  - `3R2P`: Mei, X., & Atkinson, D. (2011). *Journal of Biological Chemistry*, 286(44), 38570-38582 (`10.1074/jbc.M111.238719`).
  - `3AVE`: Matsumiya, S., Yamaguchi, Y., Saito, J., et al. (2011). *Journal of Molecular Biology*, 408(3), 410-419 (`10.1016/j.jmb.2011.03.031`).
  - `3GHG`: Kollman, J.M., Pandi, L., Sawaya, M.R., Riley, M., & Doolittle, R.F. (2009). *Biochemistry*, 48(18), 3877-3886 (`10.1021/bi802205g`).

---

## 2. Crystal Structure & XRD Reference Entries (Crystallography Open Database)

| `source_id` | Phase | Accession | URL | Licence | Redistribution | `data_origin` | `sha256` | Status | Verified On |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `cod_9007644_magnetite_fe3o4` | Magnetite ($\text{Fe}_3\text{O}_4$, ambient $Fd\bar{3}m$, $a = 8.3941\ \text{\AA}$) | `COD:9007644` | `https://www.crystallography.net/cod/9007644.cif` | Creative Commons CC0 1.0 Universal (`CC0-1.0`) Public Domain Dedication | `vendored_small` | `real_public` | `08972798a1b1ef39...` | `verified` | 2026-12-30 |
| `cod_9006316_maghemite_gamma_fe2o3` | Maghemite ($\gamma\text{-Fe}_2\text{O}_3$, cubic $Fd\bar{3}m$, $a \approx 8.33\ \text{\AA}$) | `COD:9006316` | `https://www.crystallography.net/cod/9006316.cif` | Creative Commons CC0 1.0 Universal (`CC0-1.0`) Public Domain Dedication | `vendored_small` | `real_public` | `e6f9f8a1c661ceb1...` | `verified` | 2026-12-30 |
| `cod_9008463_gold_au` | Gold ($\text{Au}$, fcc $Fm\bar{3}m$, $a = 4.0783\ \text{\AA}$) | `COD:9008463` | `https://www.crystallography.net/cod/9008463.cif` | Creative Commons CC0 1.0 Universal (`CC0-1.0`) Public Domain Dedication | `vendored_small` | `real_public` | `fbd5287b2982a6e5...` | `verified` | 2026-12-30 |
| `cod_1011097_quartz_sio2` | Low Quartz ($\alpha\text{-SiO}_2$, $P3_121$, $a = 4.913\ \text{\AA}$, $c = 5.404\ \text{\AA}$) | `COD:1011097` | `https://www.crystallography.net/cod/1011097.cif` | Creative Commons CC0 1.0 Universal (`CC0-1.0`) Public Domain Dedication | `vendored_small` | `real_public` | `67c8003189d8da1e...` | `verified` | 2026-12-30 |

**Licence URL & required attributions:**
- **COD (`CC0-1.0`):** `https://creativecommons.org/publicdomain/zero/1.0/` (`https://www.crystallography.net/cod/` states: *"All data in the COD and the database itself are dedicated to the public domain and licensed under the CC0 License."*). Cite Grazulis, S., et al. (2012). *Nucleic Acids Research*, 40(D1), D420-D427 (`https://doi.org/10.1093/nar/gkr900`), plus primary literature:
  - `COD:9007644`: Fleet, M.E. (1981). *Acta Crystallographica Section B*, 37, 917-920.
  - `COD:9006316`: Pecharroman, C., Gonzalez-Carreno, T., & Iglesias, J.E. (1995). *Physics and Chemistry of Minerals*, 22(1), 21-29 (vacancy-ordered $P4_132$ model: `COD:9006317`).
  - `COD:9008463`: Wyckoff, R.W.G. (1963). *Crystal Structures*, 2nd ed., Vol. 1, pp. 7-83.
  - `COD:1011097`: Wei, P.H. (1935). *Zeitschrift fur Kristallographie*, 92, 355-362.

---

## 3. Open Nanotoxicity Tabular Datasets (Zenodo / NanoPharos)

| `source_id` | Title | DOI | URL | Files | Licence | Redistribution | `data_origin` | `sha256` | Status | Verified On |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `zenodo_15385143_metal_oxide_nanotox_csv` | Structured Nanotoxicity Datasets with Physicochemical and Toxicological Attributes of Metal Oxide Nanoparticles | `10.5281/zenodo.15385143` | `https://zenodo.org/records/15385143` | `HA3B.csv` (63.1 kB), `HaHa-Auto.csv` (267.4 kB), `HaHa-Manual.csv` (343.3 kB) | Creative Commons Attribution 4.0 International (`CC-BY-4.0`) | `fetch_on_demand` | `real_public` | `1f68c4a810c2392e...` | `verified` | 2026-12-30 |
| `zenodo_14863537_nanopharos_metal_oxide_cytotox` | Cytotoxicity data for 14 metal oxide nanoparticles (NanoPharos / NanoSolveIT) | `10.5281/zenodo.14863537` | `https://zenodo.org/records/14863537` | `NP1_Metal_Oxide_cytotoxicity.xlsx` (355.0 kB) | Creative Commons Attribution 4.0 International (`CC-BY-4.0`) | `fetch_on_demand` | `real_public` | `90838ad59174ed35...` | `verified` | 2026-12-30 |

**Licence URL & required attributions:**
- **Licence (`CC-BY-4.0`):** `https://creativecommons.org/licenses/by/4.0/`
- `zenodo_15385143_metal_oxide_nanotox_csv`: Ha, E., & Ha, S. (2025). *Structured Nanotoxicity Datasets with Physicochemical and Toxicological Attributes of Metal Oxide Nanoparticles* (v1) [Data set]. Zenodo. `https://doi.org/10.5281/zenodo.15385143`.
- `zenodo_14863537_nanopharos_metal_oxide_cytotox`: Papadiamantis, A., Janes, J., Voyiatzis, E., Sikk, L., Burk, J., Tsoumanis, A., Kieu, M.H., Yoon, T.H., Valsami-Jones, E., Lynch, I., Melagraki, G., Tamm, K., & Afantitis, A. (2025). *Cytotoxicity data for 14 metal oxide nanoparticles* (v1) [Data set]. Zenodo. `https://doi.org/10.5281/zenodo.14863537` (NanoPharos / NanoSolveIT EU Grant 814572; originally compiled from S2Nano `10.1021/nn3010087`; modeling paper `10.3390/nano10102017`).

---

## 4. Coating & Targeting Ligand Chemical Identifiers (PubChem)

Policy reference: `https://www.ncbi.nlm.nih.gov/home/about/policies/` (U.S. Government Work / Public Domain for NCBI/NLM infrastructure and factual chemical structure identifiers; third-party contributed annotations are **not** redistributed).

| `source_id` | Name | Accession | URL | Formula | SMILES (RDKit-verified) | Redistribution | `data_origin` | `sha256` | Status | Verified On |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `pubchem_cid_8200_peg4` | Tetraethylene glycol (`PEG4`) | `PubChem CID:8200` | `https://pubchem.ncbi.nlm.nih.gov/compound/8200` | $\text{C}_8\text{H}_{18}\text{O}_5$ | `C(COCCOCCOCCO)O` | `vendored_small` | `real_public` | `01820bc8a4ac1778...` | `verified` | 2026-12-30 |
| `pubchem_cid_78798_peg8` | Octaethylene glycol (`PEG8`) | `PubChem CID:78798` | `https://pubchem.ncbi.nlm.nih.gov/compound/78798` | $\text{C}_{16}\text{H}_{34}\text{O}_9$ | `C(COCCOCCOCCOCCOCCOCCOCCO)O` | `vendored_small` | `real_public` | `9c44e9473059c02b...` | `verified` | 2026-12-30 |
| `pubchem_cid_526558_mpeg8` | Octaethylene glycol monomethyl ether (`mPEG8-OH`) | `PubChem CID:526558` | `https://pubchem.ncbi.nlm.nih.gov/compound/526558` | $\text{C}_{17}\text{H}_{36}\text{O}_9$ | `COCCOCCOCCOCCOCCOCCOCCOCCO` | `vendored_small` | `real_public` | `a97e2ecdca26830e...` | `verified` | 2026-12-30 |
| `pubchem_cid_13521_aptes` | (3-Aminopropyl)triethoxysilane (`APTES`) | `PubChem CID:13521` | `https://pubchem.ncbi.nlm.nih.gov/compound/13521` | $\text{C}_9\text{H}_{23}\text{NO}_3\text{Si}$ | `CCO[Si](CCCN)(OCC)OCC` | `vendored_small` | `real_public` | `7d14619baecf27e7...` | `verified` | 2026-12-30 |
| `pubchem_cid_10465720_thiol_peg4` | 2-[2-[2-(2-Sulfanylethoxy)ethoxy]ethoxy]ethanol (`HS-PEG4-OH`) | `PubChem CID:10465720` | `https://pubchem.ncbi.nlm.nih.gov/compound/10465720` | $\text{C}_8\text{H}_{18}\text{O}_4\text{S}$ | `C(COCCOCCOCCS)O` | `vendored_small` | `real_public` | `71b6c9f1c06d6941...` | `verified` | 2026-12-30 |
| `pubchem_cid_3328704_linear_rgd` | L-Arginyl-glycyl-L-aspartic acid (linear `RGD`) | `PubChem CID:3328704` | `https://pubchem.ncbi.nlm.nih.gov/compound/3328704` | $\text{C}_{12}\text{H}_{22}\text{N}_6\text{O}_6$ | `C(C[C@@H](C(=O)NCC(=O)N[C@@H](CC(=O)O)C(=O)O)N)CN=C(N)N` | `vendored_small` | `real_public` | `0b65cf1c2b43b3c8...` | `verified` | 2026-12-30 |
| `pubchem_cid_10196873_cyclic_rgdfk` | Cyclo(-Arg-Gly-Asp-D-Phe-Lys-) (`c(RGDfK)`) | `PubChem CID:10196873` | `https://pubchem.ncbi.nlm.nih.gov/compound/10196873` | $\text{C}_{27}\text{H}_{41}\text{N}_9\text{O}_7$ | `C1C(=O)N[C@H](C(=O)N[C@@H](C(=O)N[C@H](C(=O)N[C@H](C(=O)N1)CCCN=C(N)N)CCCCN)CC2=CC=CC=C2)CC(=O)O` | `vendored_small` | `real_public` | `42a3b6ead620c052...` | `verified` | 2026-12-30 |

---

## 5. AOP-Wiki Reference Identifiers

**Machine-readable manifest:** [`data/manifests/aop_wiki_refs.yaml`](../data/manifests/aop_wiki_refs.yaml)  
**Verified snapshot:** `2026-12-30` (`599` AOPs indexed via `https://aopwiki.org/aops.json`)

> **Metadata-only & ShareAlike separation rule:** AOP-Wiki entries are licensed under **CC BY-SA** (some in-development AOPs carry **All Rights Reserved** and are excluded). To keep this repository's **CC-BY-4.0** documentation unaffected by ShareAlike wiki prose, the workbench records **factual metadata only** (ID, verbatim title, `short_name`, OECD project/status, verbatim licence notice, canonical URL, and linked Event IDs) and copies **no prose descriptions** from AOP-Wiki pages. Reports follow the OECD AOP framework structure but are **not endorsed by the OECD** (see `https://aopwiki.org/info_pages/10` and `https://aopwiki.org/info_pages/11`).

| Pathway | Mapping | Reference | Verbatim Title | OECD Project / Status | Licence | Canonical URL | Verified On |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| `fenton_ros_cytotoxicity` | `partial` | `AOP:331` | Increase in reactive oxygen species leading to growth inhibition via lipid peroxidation and cell death | `null` / Under Review | `CC BY-SA` | `https://aopwiki.org/aops/331` | 2026-12-30 |
| `fenton_ros_cytotoxicity` | `partial` | `AOP:326` | Increase in reactive oxygen species leading to growth inhibition via lipid peroxidation and decreased cell proliferation | `null` / Under Review | `CC BY-SA` | `https://aopwiki.org/aops/326` | 2026-12-30 |
| `lysosomal_inflammation` | `partial` | `AOP:144` | Endocytic lysosomal uptake leading to liver fibrosis | `1.47` / Under Review | `CC BY-SA` | `https://aopwiki.org/aops/144` | 2026-12-30 |
| `lysosomal_inflammation` | `partial` | `AOP:173` | Substance interaction with the pulmonary resident cell membrane components leading to pulmonary fibrosis | `1.32` / WPHA/WNT Endorsed | `CC BY-SA` | `https://aopwiki.org/aops/173` | 2026-12-30 |
| `lysosomal_inflammation` | `partial` | `AOP:257` | Receptor mediated endocytosis and lysosomal overload leading to kidney toxicity | `1.43` / Under Development | `CC BY-SA` | `https://aopwiki.org/aops/257` | 2026-12-30 |

- **Linked Event IDs (11 verified):** `Event:1115`, `Event:1392`, `Event:1445`, `Event:55` (`fenton_ros_cytotoxicity`); `Event:1539`, `Event:831`, `Event:898`, `Event:1493`, `Event:1494`, `Event:1496`, `Event:1497` (`lysosomal_inflammation`). All 11 IDs are pinned in `data/manifests/aop_wiki_refs.yaml`.
- **Unmapped pathways (`mapping_type: null`):** `corona_immunotoxicity`, `colloidal_aggregation`, and `hyperthermia_safety` have 0 verified matches across the 599 indexed AOP-Wiki entries.
- **Citation format:** Society for Advancement of AOPs. 2026. AOP-Wiki. Cited 2026-12-30. Available from `https://aopwiki.org` (citation info: `https://aopwiki.org/info_pages/4`).
- **Excluded due to licence:** `AOP:648` is excluded because it carries an `All Rights Reserved` licence notice; `AOPWikiRef` rejects `All Rights Reserved` entries at schema validation time.

---

## 6. Verification Summary, Deferred Sources & Exclusions

### Live Fetch & Checksum Verification
- **Manifest coverage:** All 27 entries in `data/manifests/v01_sources.yaml` were downloaded live on `2026-12-30` and pinned with full 64-character SHA-256 digests and exact byte counts (`27/27` cache hits verified via `data_loader.cache_status`).
- **AlphaFold DB (`v6`):** All eight human serum-corona protein chains resolved to active `model_v6.cif` files via `https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}`.
- **Zenodo (`15385143`, `14863537`):** Both records confirmed `cc-by-4.0` licensing through the Zenodo REST API, with matching MD5 digests across `HaHa-Manual.csv`, `HaHa-Auto.csv`, `HA3B.csv`, and `NP1_Metal_Oxide_cytotoxicity.xlsx`; primary and `additional_files` SHA-256 checksums are pinned in `data/manifests/v01_sources.yaml`.
- **PubChem ligands:** All seven canonical SMILES strings parsed cleanly in RDKit and matched their expected molecular formulas (`C8H18O5`, `C16H34O9`, `C17H36O9`, `C9H23NO3Si`, `C8H18O4S`, `C12H22N6O6`, `C27H41N9O7`); PUG-REST property JSON responses are likewise SHA-256 pinned.

### Deferred / Not Yet Audited
- **eNanoMapper (`https://data.enanomapper.net`):** Aggregates EU NanoSafety Cluster studies under heterogeneous per-project licences (some `CC-BY`, many `CC BY-NC-SA 4.0`, including NanoReg2 and caLIBRAte). Omitted from `v01_sources.yaml` to keep downstream reuse unambiguous; individual `CC-BY` exports with static DOIs can be added after per-dataset review, and researchers remain free to analyze `CC BY-NC-SA` tables locally under their original terms.
- **Interactive NanoPharos portal queries (`https://db.nanopharos.eu/Queries/Datasets.zul`):** Only the static Zenodo-archived `CC-BY-4.0` deposit (`10.5281/zenodo.14863537`) is pinned here; additional subsets require stable archival DOIs and file checksums before inclusion.
- **(11-Mercaptoundecyl)tetra(ethylene glycol) (`MUTEG`):** Lookup returned a PubChem Substance record (`SID 24885216`) without a standardized Compound identifier (`CID`); omitted in favor of verified `HS-PEG4-OH` (`PubChem CID:10465720`).
- **Multimodal `Fe3O4@SiO2` / `Fe3O4@Au` supplementary datasets** covering DLS, TEM, XRD, XPS, VSM, ROS, and cytotoxicity on the same batch series: not yet audited with per-file `CC-BY` verification.

### Excluded Due to Restrictive Licence
- **RRUFF Project (`rruff.info` / `rruff.net`):** Terms of Use (Arizona Board of Regents / University of Arizona) limit access to informational use and prohibit redistribution, publication, or commercial use without written permission. Replaced across the workbench by the **Crystallography Open Database (`COD`, `CC0-1.0`)**.
