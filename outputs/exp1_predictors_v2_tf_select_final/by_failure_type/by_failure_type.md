| 方法 | 阈值 | 类别 | 条数 | 报警比例 | 报警时刻中位数 | 失败时刻中位数 | Δt 中位数 | 在失败前报警的比例 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gru | cv | (all failures) | 53 | 0.87 | 77 | 73 | -1 | 0.50 |
| gru | cv | (successes) | 147 | 0.13 | 42 | – | – | – |
| gru | cv | Missed Grasp | 28 | 0.99 | 40 | 64 | 24 | 0.79 |
| gru | cv | Wrong Placement | 25 | 0.74 | 173 | 100 | -70 | 0.06 |
| mlp | cv | (all failures) | 53 | 0.90 | 75 | 73 | -2 | 0.49 |
| mlp | cv | (successes) | 147 | 0.15 | 41 | – | – | – |
| mlp | cv | Missed Grasp | 28 | 1.00 | 36 | 64 | 27 | 0.79 |
| mlp | cv | Wrong Placement | 25 | 0.79 | 155 | 100 | -56 | 0.06 |
| tf | cv | (all failures) | 53 | 0.90 | 58 | 73 | 8 | 0.56 |
| tf | cv | (successes) | 147 | 0.12 | 42 | – | – | – |
| tf | cv | Missed Grasp | 28 | 1.00 | 40 | 64 | 24 | 0.85 |
| tf | cv | Wrong Placement | 25 | 0.79 | 156 | 100 | -56 | 0.14 |
| time | cv | (all failures) | 53 | 1.00 | 101 | 73 | -34 | 0.11 |
| time | cv | (successes) | 147 | 0.07 | 101 | – | – | – |
| time | cv | Missed Grasp | 28 | 1.00 | 101 | 64 | -39 | 0.00 |
| time | cv | Wrong Placement | 25 | 1.00 | 101 | 100 | -2 | 0.24 |
| gru | evta0 | (all failures) | 53 | 1.00 | 34 | 73 | 38 | 0.71 |
| gru | evta0 | (successes) | 147 | 0.51 | 36 | – | – | – |
| gru | evta0 | Missed Grasp | 28 | 1.00 | 25 | 64 | 39 | 0.94 |
| gru | evta0 | Wrong Placement | 25 | 1.00 | 95 | 100 | 4 | 0.45 |
| mlp | evta0 | (all failures) | 53 | 1.00 | 40 | 73 | 31 | 0.65 |
| mlp | evta0 | (successes) | 147 | 0.34 | 38 | – | – | – |
| mlp | evta0 | Missed Grasp | 28 | 1.00 | 28 | 64 | 36 | 0.95 |
| mlp | evta0 | Wrong Placement | 25 | 1.00 | 115 | 100 | -8 | 0.32 |
| tf | evta0 | (all failures) | 53 | 1.00 | 41 | 73 | 29 | 0.66 |
| tf | evta0 | (successes) | 147 | 0.29 | 39 | – | – | – |
| tf | evta0 | Missed Grasp | 28 | 1.00 | 31 | 64 | 32 | 0.94 |
| tf | evta0 | Wrong Placement | 25 | 1.00 | 111 | 100 | -10 | 0.36 |
| time | evta0 | (all failures) | 53 | 1.00 | 134 | 73 | -61 | 0.02 |
| time | evta0 | (successes) | 147 | 0.05 | 134 | – | – | – |
| time | evta0 | Missed Grasp | 28 | 1.00 | 134 | 64 | -70 | 0.00 |
| time | evta0 | Wrong Placement | 25 | 1.00 | 134 | 100 | -34 | 0.04 |

多种子的方法先逐个种子算，再取平均。(successes) 一行的报警比例就是误报率。Δt = t_fail − t_warn，只统计报了警的失败；正数表示在失败发生前报警。
