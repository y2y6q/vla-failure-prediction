"""List the real LIBERO-Spatial task IDs / names from the installed LIBERO package
and check that the target task exists. Run inside the WSL `lerobot` env.

    python scripts/01_list_libero_tasks.py

Writes reports/libero_spatial_tasks.json. 02_run_smolvla_once.sh reads the task id from it.
The import path below matches the upstream LIBERO repo
(libero/libero/benchmark/__init__.py: get_benchmark_dict). If the package LeRobot installs
uses a different path, this script fails loudly instead of guessing.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITE = "libero_spatial"
TARGET = "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate"


def main() -> int:
    from libero.libero import benchmark  # noqa: PLC0415

    suite = benchmark.get_benchmark_dict()[SUITE]()
    tasks = [{"task_id": i, "name": suite.get_task(i).name, "language": suite.get_task(i).language,
              "bddl_file": suite.get_task(i).bddl_file} for i in range(suite.n_tasks)]
    hits = [t for t in tasks if t["name"] == TARGET]
    out = {"suite": SUITE, "n_tasks": suite.n_tasks, "tasks": tasks,
           "target_name": TARGET, "target_found": bool(hits),
           "target_task_id": hits[0]["task_id"] if hits else None,
           "libero_module_file": benchmark.__file__}
    p = ROOT / "reports" / "libero_spatial_tasks.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for t in tasks:
        mark = "  <== target" if t["name"] == TARGET else ""
        print(f'{t["task_id"]:2d}  {t["name"]}{mark}')
    print(f"\ntarget found: {out['target_found']}  task_id={out['target_task_id']}  [saved] {p}")
    return 0 if hits else 1


if __name__ == "__main__":
    sys.exit(main())
