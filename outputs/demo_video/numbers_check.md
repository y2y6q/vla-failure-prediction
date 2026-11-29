# 演示视频里的数字和来源（21_demo_video.py 生成）

每个数字都由脚本从下面的已提交文件读出，再格式化后画到画面上。README 里对应的表：第 14 步（实验 1）、第 18 步（实验 2 三个种子）、第 19 步（扰动）。

| 名称 | 值 | 来源（相对 outputs/） |
|---|---|---|
| e1_n | 200 | exp1_predictors_v2/metrics.json methods.mlp.runs.all_runs[0].n |
| e1_nfail | 53 | ... .n_fail |
| e1_auroc | 0.9820818893595175 | mean of methods.mlp.runs.all_runs[*].auroc (5 seeds) |
| e1_auroc_time | 1.0 | methods.time.runs.all_runs[0].auroc |
| e1_early | 0.6998844820947246 | mean over seeds of mean auroc_at_step 20/40/60/80 |
| e1_early_time | 0.5008503401360545 | the same for methods.time |
| e1_recall | 0.9018867924528302 | mean of methods.mlp.runs_cv.all_runs[*].recall |
| e1_fpr | 0.13741496598639455 | mean of methods.mlp.runs_cv.all_runs[*].fpr |
| e1_mg_lead | 32.9 | by_failure_type.csv mlp/cv/Missed Grasp lead_median |
| e1_mg_before | 0.793 | ... warned_before_fail_share |
| e1_wp_before | 0.082 | by_failure_type.csv mlp/cv/Wrong Placement warned_before_fail_share |
| e1_ms | 2.8665149584412575 | metrics.json timing.mlp_total_ms |
| pooled_pp | -14.000000000000002 | exp2_disturb/vs_undisturbed/pooled.json diff_pp |
| online_ms | 4.14 | smolvla_batch_riskShadow_20261127_032837/risk.jsonl.gz: median risk_ms over steps >= 1 (step 0 includes warm-up) |
| ms_default | 67 | exp2_multiseed/summary.json per_group[default].successes |
| ms_default_n | 150 | ... per_group[default].episodes |
| ms_default_calls | 4.33 | ... per_group[default].mean_calls_all |
| ms_default_pc | 44.7 | ... per_group[default].success_pc |
| dist_default | 20 | exp2_disturb/groups_seed1000/summary.json per_group[default].successes |
| dist_default_n | 50 | ... per_group[default].episodes |
| nopush_default | 24 | exp2_disturb/vs_undisturbed/summary.json [default].succ_undisturbed |
| rise_push_default | 0.11720200000000001 | ... [default].risk_delta_disturbed_median |
| rise_nopush_default | 0.1558055 | ... [default].risk_delta_undisturbed_median |
| ms_A | 115 | exp2_multiseed/summary.json per_group[A].successes |
| ms_A_n | 150 | ... per_group[A].episodes |
| ms_A_calls | 28.29 | ... per_group[A].mean_calls_all |
| ms_A_pc | 76.7 | ... per_group[A].success_pc |
| dist_A | 34 | exp2_disturb/groups_seed1000/summary.json per_group[A].successes |
| dist_A_n | 50 | ... per_group[A].episodes |
| nopush_A | 40 | exp2_disturb/vs_undisturbed/summary.json [A].succ_undisturbed |
| rise_push_A | 0.12408599999999997 | ... [A].risk_delta_disturbed_median |
| rise_nopush_A | 0.11852499999999999 | ... [A].risk_delta_undisturbed_median |
| ms_B | 116 | exp2_multiseed/summary.json per_group[B].successes |
| ms_B_n | 150 | ... per_group[B].episodes |
| ms_B_calls | 14.11 | ... per_group[B].mean_calls_all |
| ms_B_pc | 77.3 | ... per_group[B].success_pc |
| dist_B | 32 | exp2_disturb/groups_seed1000/summary.json per_group[B].successes |
| dist_B_n | 50 | ... per_group[B].episodes |
| nopush_B | 42 | exp2_disturb/vs_undisturbed/summary.json [B].succ_undisturbed |
| rise_push_B | 0.09885900000000003 | ... [B].risk_delta_disturbed_median |
| rise_nopush_B | 0.152661 | ... [B].risk_delta_undisturbed_median |
| ms_C | 111 | exp2_multiseed/summary.json per_group[C].successes |
| ms_C_n | 150 | ... per_group[C].episodes |
| ms_C_calls | 7.55 | ... per_group[C].mean_calls_all |
| ms_C_pc | 74.0 | ... per_group[C].success_pc |
| dist_C | 31 | exp2_disturb/groups_seed1000/summary.json per_group[C].successes |
| dist_C_n | 50 | ... per_group[C].episodes |
| nopush_C | 38 | exp2_disturb/vs_undisturbed/summary.json [C].succ_undisturbed |
| rise_push_C | 0.08234250000000008 | ... [C].risk_delta_disturbed_median |
| rise_nopush_C | 0.17192350000000003 | ... [C].risk_delta_undisturbed_median |
| ms_D | 111 | exp2_multiseed/summary.json per_group[D].successes |
| ms_D_n | 150 | ... per_group[D].episodes |
| ms_D_calls | 17.02 | ... per_group[D].mean_calls_all |
| ms_D_pc | 74.0 | ... per_group[D].success_pc |
| dist_D | 34 | exp2_disturb/groups_seed1000/summary.json per_group[D].successes |
| dist_D_n | 50 | ... per_group[D].episodes |
| nopush_D | 42 | exp2_disturb/vs_undisturbed/summary.json [D].succ_undisturbed |
| rise_push_D | 0.11562300000000003 | ... [D].risk_delta_disturbed_median |
| rise_nopush_D | 0.159224 | ... [D].risk_delta_undisturbed_median |
| push_dfail_Dsucc | 17 | default failed, D succeeded: smolvla_batch_riskShadow_disturb3cm_20261127_050959 vs smolvla_batch_nas20_riskD_disturb3cm_20261127_053843 batch_episodes.csv, scenes 0-49 |
| push_dsucc_Dfail | 3 | default succeeded, D failed: smolvla_batch_riskShadow_disturb3cm_20261127_050959 vs smolvla_batch_nas20_riskD_disturb3cm_20261127_053843 batch_episodes.csv, scenes 0-49 |
| gain_pp (A/B/C/D 对默认，最小 / 最大) | 29.3 / 32.6 | 由 ms_*_pc 算 |
