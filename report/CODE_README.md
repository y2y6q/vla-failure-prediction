# Code for "Knowing Is Not Rescuing: Early Failure Prediction and Risk-Adaptive Replanning for a Frozen VLA"

CS 6501-004 final project. Yi Ping, Yiqun Yin, Junyan Huang.

Not included: model weights, eVTA0 HDF5 data, rollout recordings, third-party libraries.
`README_zh.md` is our full lab notebook (in Chinese) with every command, check and result table.

## Scripts by question

| Report | Scripts | Results |
|---|---|---|
| Setup | `setup_linux.sh`, `download_evta0.sh` | |
| Rollouts | `07_run_smolvla_batch.sh`, `07a_*` (recording, online risk, replanning rule, bowl shift), `07b_*` (checks) | |
| Failure types | `08_smolvla_failure_types.py` | `data/labels/` |
| Q1 | `11_extract_features.py`, `12_train_predictors.py`, `13_*` (action spread), `14_exp1_by_failure_type.py`, `19_evta0_baseline.py` | `outputs/exp1_*` |
| How early, how fast (Section 4.3, post hoc) | `26_earliness.py` (reads the stored Q1 results; trains and runs nothing) | `outputs/exp1_earliness` |
| Q2 | `22_vla_internal_signals.py`, `23_internal_predictors.py`, `24_*` | `outputs/exp3_internal` |
| Q3 | `15_risk_adaptive.py`, `16_compare_groups.py`, `18_disturb_check.py`, `20_disturb_compare.py`, `25_dprime.py` | `outputs/exp2_*`, `outputs/exp3_dprime` |
| Figures | `report/make_figures.py` (draws the report figures from `outputs/`) | `report/figures` |

Folder names use an older numbering: `exp2_*` and `exp3_dprime` belong to Q3, `exp3_internal` to Q2.

## Environment

Linux with a GPU, LeRobot 0.7.1 with LIBERO, checkpoint `lerobot/smolvla_libero` (frozen), dataset `notmuch2/eVTA0_datasets`.
The eVTA0 baseline uses its own environment (`setup_evta0_env.sh`).
