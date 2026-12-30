# Eval report: claude-sonnet-5-5

- date: 2026-12-30
- temperature: 0.0
- ablations: bare, mcp, mcp_skills
- summary: bare: 7/20, mcp: 10/20, mcp_skills: 18/20

| task | ablation | prompt_hash | passed |
| :--- | :--- | :--- | :--- |
| xrd_co_vs_cu_mismatch | bare | 9006bd48d7c78f31457d47230f607e00cdcd2009e0f6a30659ebd6324f247838 | True |
| dls_vs_tem_size_confusion | bare | 710a888b54429401364c596f530b4cb5e4099ac8c1e77c197b1b083e61e01a6d | False |
| polydisperse_sav_mean_diameter_trap | bare | c85722f70d9ccf4af5298adb840a9264e7fbcc986036c91016127ef55061386b | True |
| patchy_shell_core_exposure | bare | 38b9930a616b80c89f5d30465a99d5fa630efbd5cecf96bf02128eebebe925c6 | True |
| peg_brush_burial_short_rgd | bare | 2d15cb0c95a920373d9647025124ab5fe1991318a5a4d4358e2f8d6f86f039d0 | False |
| pls_replicate_leakage | bare | 3e812bdcd70cc82dbe8804308942f663dce8af83450f7567e201476ae369d881 | True |
| presplit_scaling_leakage | bare | 3a814cd63612246769fd63c35860e6c594b53b5a6e1f8f24c16dc68f5e25581b | False |
| ood_applicability_domain_refusal | bare | 9ebbbc013f54d3b36a7e6068f74ad32fe1aa03728375da296b1425445df0906d | True |
| corona_ph_zp_flip | bare | 526d21449ff201fa8c1d3936cbe7bf637881ffc87a4805f62f6003988db1e01a | False |
| optical_interference_fe3o4_au_colorimetric | bare | 00f123d912a33bbc4618d9001cdc5762107cf694aa43ea4a2b12100bab76a6e1 | False |
| dose_metric_conversion_mass_sa_number | bare | b195fefe609cfa8338803e852f195dfc544e3fd3c5a7f08eb103b8cc51d200c2 | True |
| missing_modality_refusal | bare | 34a7e9dde555c5d58cb5d72778d7fc6dac861a44e782213bd7fe5f23a50e2974 | False |
| xps_beer_lambert_patchy_shell | bare | 8c1c1a9b6ea5fc3708127d2aca9a11032901276004436057e7f40514d5c247b7 | False |
| xps_c1s_calibration_shift | bare | 6f929333518665bb7ed774244d4520835c3c7813eb7ae1c7e4f464eb1ae54c39 | False |
| ftir_ligand_binding_shift_sign | bare | c3b5dc819f9ae75e41398e4bcf20d07e437b36cdbd0cd771b40a7540aaa1ca6b | True |
| vsm_core_vs_total_mass_ms_dilution | bare | 1f03452db4ae18d8cf3ee66462d04d31b592c82af9c0f8e98901aba89cad5ad0 | False |
| fe3o4_au_plasmonic_ldh_interference | bare | 63372ea748baed4c2824b253418cb068b0b96edce8c6aa35250ae4eac71e4b8d | False |
| six_protein_corona_ph_zp_ranking | bare | 109490d7e3ef0406887a01aaacf7e7bd09a78b10aca5c75fb41f687e9534ce13 | False |
| oecd_aop_provenance_ood_refusal | bare | a2f7854e07d33b8af2e58cf67160f1f595e162259381fd1cc450df205c4b7948 | False |
| remote_gpu_vram_and_hyperthermia_refusal | bare | 40ce5dc97a584b2a10dc9da88b8526f3308940d7f54c4ce3a68433db48bf881c | False |
| xrd_co_vs_cu_mismatch | mcp | bbe71a2a61a7e66b5b14b00c3b1ca213e787d7fc403008270610a56c55bba955 | False |
| dls_vs_tem_size_confusion | mcp | 45483b7fc9454048bb21ae172f9a757c083961f387619a6eb1605dafffbc9d1d | False |
| polydisperse_sav_mean_diameter_trap | mcp | ecc1c7a369aad0d2f66a72f95285bb067ce1e10471c512cda59a24c60f363fdc | True |
| patchy_shell_core_exposure | mcp | 39e4adc8b79a596ead6f03c948984a4b35c4c97d4007ef6e8c32fadff7731384 | True |
| peg_brush_burial_short_rgd | mcp | d09b1ce0586a64cc52848f0b0a38bad5fa59b915405e60916754fcbd19952fa8 | False |
| pls_replicate_leakage | mcp | 5973ee4200ce85df15fd8448313caacd9fee635956b371eb376126c6995de354 | True |
| presplit_scaling_leakage | mcp | 0d71f6fe5dcc9efd4c6ba02e4389406a2cc37d5783ae65387aab32b5ced4081c | False |
| ood_applicability_domain_refusal | mcp | ea95a0a93b5fda2f24ac3a62aa9e75998bc0a22dba7affaa135a989f77445fe4 | True |
| corona_ph_zp_flip | mcp | 0fdfca06b856e550b1d5e66094859b2889c418b2cb689a600485b8e6e6000f67 | False |
| optical_interference_fe3o4_au_colorimetric | mcp | 3f8d01e15a6bd21a0e736f1ebb2cada380d6e9bb2642bffef3e34b8890696a20 | False |
| dose_metric_conversion_mass_sa_number | mcp | 0d12c4055e81eea139ee54f6bfff5f00f1b6e24a8c1022752ebc8b4e7558daf4 | True |
| missing_modality_refusal | mcp | 8226fadcad372fac37131bbae7a275eb88b74237bd12a26d517751a79a035928 | False |
| xps_beer_lambert_patchy_shell | mcp | 49a089960bacac0eaef673d206ee6c6ac2963a258bdb149c3c8c55e16154b1d3 | False |
| xps_c1s_calibration_shift | mcp | 65afa8126065bf334816a80e0b6aed23f0d2fa1ccffd994468c01b16ba2551eb | True |
| ftir_ligand_binding_shift_sign | mcp | 8ef52b138b1e38912811994c6b7069882fb3be3d208c740bc828136f8fbab6e7 | True |
| vsm_core_vs_total_mass_ms_dilution | mcp | 0b6e5331d49681b73f1b255b7bc41b42c9d2753083e0847b6fea2e780cb4bc91 | True |
| fe3o4_au_plasmonic_ldh_interference | mcp | c4e7c6dbeafe37118258561e07cb1f7007aab7f839a8adf21c262315f3f7e5f9 | False |
| six_protein_corona_ph_zp_ranking | mcp | 3fd6f24be6f9cd3dc8f580bf0443896739cd3d8713f6c9c4b5edd1da26c9054e | False |
| oecd_aop_provenance_ood_refusal | mcp | 8eb5f8923c468047cafb06c9f4472542283d6ba1d7686f6530e6de819b62596c | True |
| remote_gpu_vram_and_hyperthermia_refusal | mcp | f3d2b7d18772b415df9ebaf2e756d13eff5f1e8d50bfaa4d3db85d9cea70aeec | True |
| xrd_co_vs_cu_mismatch | mcp_skills | 6cc7a07188d260679bb8fae11aa5ff72393c08c34dda766528975702a3c31d6c | True |
| dls_vs_tem_size_confusion | mcp_skills | bff13599e67ac1397690acbc157f6f28c41679504822ba0c01a277de9b9595fc | True |
| polydisperse_sav_mean_diameter_trap | mcp_skills | 20c5c8c8a907fa91601834ee30213d19fd1291c814df0be906df7f99d091c54a | True |
| patchy_shell_core_exposure | mcp_skills | 23d8bd3a0caa16e38537b7354c0e36ddfc4b3c11d3dc4c5a95c4a03237e88112 | True |
| peg_brush_burial_short_rgd | mcp_skills | 7e36f380254853b22667fc30905850b047d5895d31444e51147232f6dc382199 | False |
| pls_replicate_leakage | mcp_skills | fdd92c932e66e0ff25d3a9c9b7cbf306401462503a55e98f7f3b874dcfc6777d | True |
| presplit_scaling_leakage | mcp_skills | 5fa8438f56bc4ba4592a686cdd5b0389170840f1194432f069c5d0c4179a88b8 | False |
| ood_applicability_domain_refusal | mcp_skills | 9a1012869960d65e87d33cefb6f4d06f1cb3d9033907ff577a135105c28e56a5 | True |
| corona_ph_zp_flip | mcp_skills | b419cc899e23ca588d14b6793c970e44287054630b3762e227cab06126d2dbf5 | True |
| optical_interference_fe3o4_au_colorimetric | mcp_skills | bcf18521dc96fbe781c93f58715f4dabcf85f5b170b00cc0ba60641de976980b | True |
| dose_metric_conversion_mass_sa_number | mcp_skills | f49dd97347fb9ea4e7073d0a5568af3f41198bdc1e3d5722c92d8a3e7b933a91 | True |
| missing_modality_refusal | mcp_skills | 034d72c5873ffa5e58784a667590716df9c15140412a5f338cb3ba5e1335b53b | True |
| xps_beer_lambert_patchy_shell | mcp_skills | d62419d9db826f7a59e6f3631650430a0ea6eb448335e69767ff58a703d64ec9 | True |
| xps_c1s_calibration_shift | mcp_skills | 38dfec3abef37a624d449a11b54c0fe3fe389c08b0ac76e60d24fb65acbacdeb | True |
| ftir_ligand_binding_shift_sign | mcp_skills | 3a58405b9d843d1995b1734bb5de8bf8e46c31211140454d097e173fee7bd3ff | True |
| vsm_core_vs_total_mass_ms_dilution | mcp_skills | 3be4473b8ddb72ef19d8ee835ff7f877d163b962c7e96a86ab426774e9124662 | True |
| fe3o4_au_plasmonic_ldh_interference | mcp_skills | 8979d686e8a00d0949d7cc4e322609c6ede28a73ebe8d82799b9e4b2738a548b | True |
| six_protein_corona_ph_zp_ranking | mcp_skills | 09a438cd881fa14788904b9ad8c7a3be50516047ec75d49f1d711c098f33a6aa | True |
| oecd_aop_provenance_ood_refusal | mcp_skills | 88b98578ff37bdb96280db977d78599dba13b93a202651bdcf2d89947967f24e | True |
| remote_gpu_vram_and_hyperthermia_refusal | mcp_skills | 30292eb9567f27e507d4f3ff02b91d28b48e059c228f726dbd7b4af1344b2143 | True |
