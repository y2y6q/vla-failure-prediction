# AGENTS.md

写给在这个仓库里工作的 AI agent（Codex、Claude Code 等）。CLAUDE.md 引用的就是这个文件。

## 项目

UVA 机器人课程的 final project：给冻结的 `lerobot/smolvla_libero` 做轻量级失败预测。环境是 LIBERO-Spatial，任务是 `pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate`（"盘子旁"任务），数据用 eVTA0。

- 部署安装：照 `README.md` 的"部署"一节做。先做 A 数据部分，再做 B 仿真部分。
- 计划、分工、实验和指标：`docs/team_plan.md`。

## 硬规则

- 不训练、不微调、不修改 VLA 权重。
- 不修改 LIBERO 官方的成功条件。
- 不编造任务 ID、数据字段、结果或 API。不确定时，先在已安装的包、源码或数据里查。
- 模型、任务或数据不兼容时，报告原因，不要自己换成别的模型、任务或数据。
- 不修改 `data/evta0/` 里的原始 HDF5，不生成或伪造仿真截图。
- 只用 `scripts/download_evta0.sh` 下载需要的任务，不要下载 eVTA0 的全部数据（135 GB）。
- HDF5、模型权重、录像和 `recordings/` 不进 git（`.gitignore` 已排除）。
- 失败预测器（CNN 等）的训练按 `docs/team_plan.md` 的分工进行，组里没确定之前不要开始训练。

## 记录

- 安装和运行的日志、版本记录放进 `reports/`，文件名带机器名。提交前检查里面没有 token 或密码。
- 没有实际跑过的步骤不要写成"已验证"。README 的"当前状态"表要和实际情况一致。
- `.sh` 文件保持 LF 换行（`.gitattributes` 已设置）。
