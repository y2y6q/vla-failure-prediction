**Table. Failure modes of the 19 failed rollouts ("pick up the black bowl next to the cookie box and place it on the plate", eVTA0).** Categories are mutually exclusive; Timeout overlaps with them.

| Category | n | % of failures | Trajectory IDs | Decision basis |
|---|---:|---:|---|---|
| Missed Grasp | 0 | 0.0 | - | Criterion: bowl never lifted with the gripper. No trajectory met it unambiguously (traj 46 is a candidate, see Other/Unclear); every failure closed the gripper at the target bowl (grasp xy within 0.3–2.1 cm of the successes' median grasp point). |
| Dropped Object | 0 | 0.0 | - | Criterion: bowl lifted and carried, then lost before the goal region. No trajectory met it unambiguously (traj 46 is a candidate, see Other/Unclear). |
| Wrong Placement | 18 | 94.7 | 2, 10, 12, 13, 19, 21, 22, 24, 25, 29, 32, 35, 38, 39, 42, 44, 45, 49 | Bowl carried rigidly (wrist-view rim row varies 1–6 px over 0.10–0.15 m of camera travel); gripper opened over the plate (t=98–110, 0.1–2.0 cm from the goal centre); bowl stays on the plate but off-centre, success never triggers in the remaining 140+ steps. |
| Other/Unclear | 1 | 5.3 | 46 | traj 46: rim pinch, bowl slipped at t=78 after ≤5 cm of gripper rise and landed back at its start; lift-off cannot be verified without object pose, so Missed Grasp vs Dropped Object is ambiguous. |
| Timeout (overlapping) | 19 | 100.0 | 2, 10, 12, 13, 19, 21, 22, 24, 25, 29, 32, 35, 38, 39, 42, 44, 45, 46, 49 | Episode ran to the maximum stored length (250 steps; all successes end by step 208) with only the last done flag set and no success. |
