| 方法 | 阈值 | 类别 | 条数 | 报警比例 | 报警时刻中位数 | 失败时刻中位数 | Δt 中位数 | 在失败前报警的比例 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gru | cv | (all failures) | 53 | 0.72 | 60 | 73 | 6 | 0.57 |
| gru | cv | (successes) | 147 | 0.11 | 56 | – | – | – |
| gru | cv | Missed Grasp | 28 | 1.00 | 54 | 64 | 10 | 0.71 |
| gru | cv | Wrong Placement | 25 | 0.41 | 160 | 100 | -59 | 0.17 |
| mlp | cv | (all failures) | 53 | 0.93 | 80 | 73 | -4 | 0.48 |
| mlp | cv | (successes) | 147 | 0.10 | 68 | – | – | – |
| mlp | cv | Missed Grasp | 28 | 1.00 | 54 | 64 | 9 | 0.71 |
| mlp | cv | Wrong Placement | 25 | 0.84 | 148 | 100 | -52 | 0.17 |
| tf | cv | (all failures) | 53 | 0.83 | 70 | 73 | -4 | 0.45 |
| tf | cv | (successes) | 147 | 0.11 | 55 | – | – | – |
| tf | cv | Missed Grasp | 28 | 1.00 | 56 | 64 | 8 | 0.65 |
| tf | cv | Wrong Placement | 25 | 0.65 | 165 | 100 | -67 | 0.10 |
| time | cv | (all failures) | 53 | 1.00 | 101 | 73 | -34 | 0.11 |
| time | cv | (successes) | 147 | 0.07 | 101 | – | – | – |
| time | cv | Missed Grasp | 28 | 1.00 | 101 | 64 | -39 | 0.00 |
| time | cv | Wrong Placement | 25 | 1.00 | 101 | 100 | -2 | 0.24 |
| gru | evta0 | (all failures) | 53 | 0.97 | 39 | 73 | 30 | 0.81 |
| gru | evta0 | (successes) | 147 | 0.68 | 40 | – | – | – |
| gru | evta0 | Missed Grasp | 28 | 1.00 | 37 | 64 | 27 | 0.94 |
| gru | evta0 | Wrong Placement | 25 | 0.94 | 62 | 100 | 38 | 0.65 |
| mlp | evta0 | (all failures) | 53 | 1.00 | 35 | 73 | 37 | 0.95 |
| mlp | evta0 | (successes) | 147 | 0.90 | 37 | – | – | – |
| mlp | evta0 | Missed Grasp | 28 | 1.00 | 33 | 64 | 30 | 0.99 |
| mlp | evta0 | Wrong Placement | 25 | 1.00 | 41 | 100 | 60 | 0.90 |
| tf | evta0 | (all failures) | 53 | 0.96 | 47 | 73 | 19 | 0.70 |
| tf | evta0 | (successes) | 147 | 0.38 | 47 | – | – | – |
| tf | evta0 | Missed Grasp | 28 | 1.00 | 44 | 64 | 20 | 0.90 |
| tf | evta0 | Wrong Placement | 25 | 0.91 | 110 | 100 | -11 | 0.46 |
| time | evta0 | (all failures) | 53 | 1.00 | 134 | 73 | -61 | 0.02 |
| time | evta0 | (successes) | 147 | 0.05 | 134 | – | – | – |
| time | evta0 | Missed Grasp | 28 | 1.00 | 134 | 64 | -70 | 0.00 |
| time | evta0 | Wrong Placement | 25 | 1.00 | 134 | 100 | -34 | 0.04 |

多种子的方法先逐个种子算，再取平均。(successes) 一行的报警比例就是误报率。Δt = t_fail − t_warn，只统计报了警的失败；正数表示在失败发生前报警。
