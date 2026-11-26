# Data check: pick up the black bowl next to the cookie box and place it on the plate

- Generated: 2026-11-07T21:57:12 by `scripts/05_task_frame_compare.py`
- File: `E:\hand_arm_retargeting\final_vla_failure\data\evta0\libero_spatial\pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate_data.hdf5`
- Size: 2,902,839,091 bytes; SHA256 `cd18b4ce8e653452e6d2a6948ea67b82796a2eb4e1556233642c3b66e3724e32`
- Opened read-only (`h5py.File(..., 'r')`); size unchanged = True, mtime unchanged = True
- Trajectories in HDF5: 50; eVTA0 `task_index` = 30 (eVTA0's own numbering, not the LIBERO suite task id)

## Success / failure counts by source

| source | n | success | failure |
|---|---|---|---|
| HDF5 `attrs.success` | 50 | 31 | 19 |
| HDF5 `attrs.pre_srpo_aligned_terminal_reward == 1` | 50 | 31 | 19 |
| HDF5 `rewards[-1] == 1.0` | 50 | 31 | 19 |
| `train/libero/libero_trajectory_split.csv` | 50 | 31 | 19 |
| `data/libero/augmentation_report.json` rows | 50 | 31 | 19 |
| `eval/libero/policy_rollouts/policy400_terminal_manifest.csv` (eval only) | 10 | 8 | 2 |

Per-trajectory agreement across all sources: **50/50** (disagreeing: none). Full table: `per_trajectory_labels.csv`.

Checks per trajectory: split CSV success, report success, both `pre_*_terminal_reward` attrs, report `original_terminal_reward`, `rewards[-1]==1.0` iff success, only the last `dones` is True, and the manifest outcome when the trajectory is in the eval manifest.

Label note: the original binary label is `attrs.success` (= `pre_*_terminal_reward`). For failures, `rewards[-1]` is eVTA0's soft augmented target in (0, 1), not the raw outcome.

| outcome | T min | T median | T max |
|---|---|---|---|
| success | 95 | 104.0 | 208 |
| failure | 250 | 250.0 | 250 |

## Selected trajectories and frames

### success: `traj_3`

- Selection rule: lowest traj index with agreeing labels that is also in the eval manifest
- T = 107; frames used: start t=0, middle t=53, end t=106 (`(T-1)//2` for the middle)
- Labels: attrs.success=True, split CSV=True (eval), manifest=success, report=True, rewards[-1]=1.0000
- Image field: `obs_main_images`, native [256, 256, 3], stored float32; conversion rint(x*255) -> uint8 (max deviation of x*255 from an integer: 7.57e-06)
- Lossless native-resolution frames: `outputs\task_compare\pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate\frames\success_traj_3_start_t000.png`, `outputs\task_compare\pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate\frames\success_traj_3_middle_t053.png`, `outputs\task_compare\pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate\frames\success_traj_3_end_t106.png`

### failure: `traj_29`

- Selection rule: lowest traj index with agreeing labels that is also in the eval manifest
- T = 250; frames used: start t=0, middle t=124, end t=249 (`(T-1)//2` for the middle)
- Labels: attrs.success=False, split CSV=False (eval), manifest=failure, report=False, rewards[-1]=0.0040
- Image field: `obs_main_images`, native [256, 256, 3], stored float32; conversion rint(x*255) -> uint8 (max deviation of x*255 from an integer: 7.57e-06)
- Lossless native-resolution frames: `outputs\task_compare\pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate\frames\failure_traj_29_start_t000.png`, `outputs\task_compare\pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate\frames\failure_traj_29_middle_t124.png`, `outputs\task_compare\pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate\frames\failure_traj_29_end_t249.png`

## Figure

`outputs\task_compare\pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate\pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate_success_vs_failure_2x3.png` (3000x2240 px). The six panels are the stored 256x256 frames shown with nearest-neighbour upsampling (each source pixel repeated, no interpolation, no simulator rendering, no generated content). Frames are displayed as stored, without flipping.
