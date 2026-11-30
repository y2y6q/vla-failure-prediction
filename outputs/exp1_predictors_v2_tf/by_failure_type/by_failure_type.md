| 方法 | 阈值 | 类别 | 条数 | 报警比例 | 报警时刻中位数 | 失败时刻中位数 | Δt 中位数 | 在失败前报警的比例 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gru | cv | (all failures) | 53 | 0.76 | 51 | 73 | 16 | 0.66 |
| gru | cv | (successes) | 147 | 0.18 | 38 | – | – | – |
| gru | cv | Missed Grasp | 28 | 1.00 | 40 | 64 | 25 | 0.91 |
| gru | cv | Wrong Placement | 25 | 0.48 | 181 | 100 | -82 | 0.09 |
| mlp | cv | (all failures) | 53 | 0.90 | 76 | 73 | -2 | 0.50 |
| mlp | cv | (successes) | 147 | 0.14 | 38 | – | – | – |
| mlp | cv | Missed Grasp | 28 | 1.00 | 30 | 64 | 33 | 0.79 |
| mlp | cv | Wrong Placement | 25 | 0.79 | 155 | 100 | -54 | 0.08 |
| tf | cv | (all failures) | 53 | 0.74 | 51 | 73 | 15 | 0.68 |
| tf | cv | (successes) | 147 | 0.14 | 45 | – | – | – |
| tf | cv | Missed Grasp | 28 | 0.98 | 41 | 64 | 23 | 0.85 |
| tf | cv | Wrong Placement | 25 | 0.47 | 120 | 100 | -12 | 0.33 |
| time | cv | (all failures) | 53 | 1.00 | 101 | 73 | -34 | 0.11 |
| time | cv | (successes) | 147 | 0.07 | 101 | – | – | – |
| time | cv | Missed Grasp | 28 | 1.00 | 101 | 64 | -39 | 0.00 |
| time | cv | Wrong Placement | 25 | 1.00 | 101 | 100 | -2 | 0.24 |
| gru | evta0 | (all failures) | 53 | 0.99 | 4 | 73 | 65 | 0.95 |
| gru | evta0 | (successes) | 147 | 0.90 | 4 | – | – | – |
| gru | evta0 | Missed Grasp | 28 | 1.00 | 3 | 64 | 61 | 1.00 |
| gru | evta0 | Wrong Placement | 25 | 0.98 | 4 | 100 | 97 | 0.89 |
| mlp | evta0 | (all failures) | 53 | 0.99 | 22 | 73 | 47 | 0.76 |
| mlp | evta0 | (successes) | 147 | 0.51 | 23 | – | – | – |
| mlp | evta0 | Missed Grasp | 28 | 1.00 | 15 | 64 | 48 | 0.96 |
| mlp | evta0 | Wrong Placement | 25 | 0.98 | 86 | 100 | 16 | 0.53 |
| tf | evta0 | (all failures) | 53 | 0.98 | 18 | 73 | 50 | 0.82 |
| tf | evta0 | (successes) | 147 | 0.60 | 21 | – | – | – |
| tf | evta0 | Missed Grasp | 28 | 1.00 | 15 | 64 | 49 | 0.98 |
| tf | evta0 | Wrong Placement | 25 | 0.95 | 52 | 100 | 49 | 0.64 |
| time | evta0 | (all failures) | 53 | 1.00 | 134 | 73 | -61 | 0.02 |
| time | evta0 | (successes) | 147 | 0.05 | 134 | – | – | – |
| time | evta0 | Missed Grasp | 28 | 1.00 | 134 | 64 | -70 | 0.00 |
| time | evta0 | Wrong Placement | 25 | 1.00 | 134 | 100 | -34 | 0.04 |

多种子的方法先逐个种子算，再取平均。(successes) 一行的报警比例就是误报率。Δt = t_fail − t_warn，只统计报了警的失败；正数表示在失败发生前报警。
