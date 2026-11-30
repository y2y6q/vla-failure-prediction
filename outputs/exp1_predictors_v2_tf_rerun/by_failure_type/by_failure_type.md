| 方法 | 阈值 | 类别 | 条数 | 报警比例 | 报警时刻中位数 | 失败时刻中位数 | Δt 中位数 | 在失败前报警的比例 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| tf | cv | (all failures) | 53 | 0.76 | 49 | 73 | 19 | 0.70 |
| tf | cv | (successes) | 147 | 0.14 | 41 | – | – | – |
| tf | cv | Missed Grasp | 28 | 0.99 | 36 | 64 | 27 | 0.91 |
| tf | cv | Wrong Placement | 25 | 0.50 | 159 | 100 | -56 | 0.21 |
| time | cv | (all failures) | 53 | 1.00 | 101 | 73 | -34 | 0.11 |
| time | cv | (successes) | 147 | 0.07 | 101 | – | – | – |
| time | cv | Missed Grasp | 28 | 1.00 | 101 | 64 | -39 | 0.00 |
| time | cv | Wrong Placement | 25 | 1.00 | 101 | 100 | -2 | 0.24 |
| tf | evta0 | (all failures) | 53 | 0.95 | 17 | 73 | 49 | 0.80 |
| tf | evta0 | (successes) | 147 | 0.54 | 21 | – | – | – |
| tf | evta0 | Missed Grasp | 28 | 1.00 | 14 | 64 | 48 | 0.96 |
| tf | evta0 | Wrong Placement | 25 | 0.90 | 53 | 100 | 49 | 0.60 |
| time | evta0 | (all failures) | 53 | 1.00 | 134 | 73 | -61 | 0.02 |
| time | evta0 | (successes) | 147 | 0.05 | 134 | – | – | – |
| time | evta0 | Missed Grasp | 28 | 1.00 | 134 | 64 | -70 | 0.00 |
| time | evta0 | Wrong Placement | 25 | 1.00 | 134 | 100 | -34 | 0.04 |

多种子的方法先逐个种子算，再取平均。(successes) 一行的报警比例就是误报率。Δt = t_fail − t_warn，只统计报了警的失败；正数表示在失败发生前报警。
