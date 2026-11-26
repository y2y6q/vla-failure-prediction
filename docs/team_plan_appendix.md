# 组内计划：附录（参考资料）

本文件是 `team_plan.md` 的附录，内容以 `team_plan.md` 为准。这里只放参考资料：eVTA0 的核实信息、Rivanna 的申请方法、英文邮件草稿和来源。
2026-11-23 整理。

---

## A. eVTA0 实际做了什么（已核实）

| 项目 | eVTA0 | 来源 |
|---|---|---|
| 模型 | Qwen3-VL-4B-Instruct + LoRA（rank 16）+ 一个输出成功概率的小预测头 | 训练配置文件、论文 3.2 节 |
| 输入 | 最近 5 帧观测（间隔 2）+ 任务语言；**没有用动作** | 论文公式 5、配置文件 |
| 输出 | **每一步**都输出 0–1 之间的成功概率 | 论文公式 6 |
| 训练方式 | 只用整条轨迹的最终成败，通过 TD 自举把结果往前传，不需要逐帧标注 | 论文公式 8 |
| 失败标签 | 软值 0.6·sigmoid(10·(0.5−d))。d 是 V-JEPA2 特征到成功参考的距离，参考来自每个任务 10 条公开成功示范 | 本地 `data/evta0_meta/augmentation_report.json` |
| 用途 | 作为奖励 r = p − 1，用 GRPO 微调 π0.5；只在训练阶段使用 | 项目主页、README |
| 在线预警 / 重规划 | 读到的部分里没有提到 | — |
| 推理速度 | 没有报告 | — |
| 对比对象 | 只比了奖励模型（GVL、TOPReward、VLAC、Robometer），没比失败检测方法 | 论文 4.1 节 |
| 公开资源 | reward model 的 LoRA adapter 132 MB（需另下 Qwen3-VL-4B 底座，要求 transformers ≥ 5.8.0、peft ≥ 0.19.1）；4 个 π0.5 策略各 8.5 GB；数据 | HF `notmuch2/eVTA0_models` |

和我们直接相关的两点：

- **盘子旁任务的 50 条轨迹本来就在 eVTA0 的训练数据里**（train 40 条，eval 10 条，eval 中只有 3 条失败）。所以 eVTA0 基线要在我们新跑的 SmolVLA 轨迹上评估才公平。
- 我们原计划的训练方式（截取片段，用整条轨迹的最终成败当标签）比 eVTA0 的 TD 自举更简单，论文里要说明为什么这样选。

**相关工作（已核实摘要）**：

- **Diff-DAgger**（Lee, Kang, Kuo，ICRA 2025）：用扩散策略自己的训练目标估计不确定性，以此决定何时请专家介入。具体公式要读全文后才能确定。
- **Foresight**（arXiv 2606.23085，作者中也有 Kuo 老师）：用动作条件世界模型的隐变量做失败检测，只用最终成败标签训练，用 functional conformal prediction 确定阈值。

**SmolVLA 的接口（来自 LeRobot 源码）**：

- `predict_action_chunk(batch, noise=...)` 可以传入噪声，所以能多次采样动作；
- `forward(batch, noise, time)` 可以给一个指定的动作块算 flow-matching 损失；
- 默认 `chunk_size=50`、`n_action_steps=50`；
- 免训练基线就基于这两个接口来做。

---

## B. Rivanna 的申请方法（已核实，来自 rc.virginia.edu）

- **谁能申请**：学生不能发起申请，只能通过教师开设的课程，或 PI 主持的课题获得访问权限。两条路：
  1. 课程的 instructional allocation，由老师为课程申请；
  2. Kuo 老师课题组现有的 allocation，在 Grouper 里按 computing ID 把我们三人加进组。
- **多快能用**：多数请求一个工作日内完成；被加入组后，账号最多 2 小时自动创建。
- **怎么登录**：SSH 到 `login.hpc.virginia.edu`（需要 Duo 验证）；网页端是 Open OnDemand（`ood.hpc.virginia.edu`）。
- **GPU 分区**：
  - `gpu`：单个作业最长 3 天；
  - `gpu-mig`：给小作业用，不扣 SU；
  - `interactive`：最长 12 小时，每人最多 2 块 GPU；
  - 没有默认分区，每个作业都必须指定分区。
- **存储**：
  - home 200 GB；
  - scratch 10 TB，90 天未访问的文件会被删除；
  - `/project` 收费，可以组内共享。
- **限制**：不能在登录节点上安装大型 conda 环境。
- **文档里没写，需要实测**：计算节点能否联网，能否用 EGL 无显示器渲染（LIBERO 需要）。

**SU 粗估**（费率：A6000 每 GPU 小时 14.273 SU，A40 每 GPU 小时 18.669 SU；GPU 小时数都是估计）：

| 工作 | GPU 小时 | SU |
|---|---|---|
| SmolVLA 录制 + 实验 2 | 15 | ~214 |
| eVTA0 基线 | 5 | ~93 |
| 小模型训练 | 15 | ~214 |
| 调试 | 10 | ~150 |
| **合计** | **~45** | **~670**（CPU 和内存另计） |

---

## C. 给 Kuo 老师的邮件草稿（发送前请修改，由组员自己发出）

> **Subject:** GPU access for our final project (Yi Ping, Yiqun Yin, Junyan Huang)
>
> Dear Prof. Kuo,
>
> Thank you for the feedback on our milestone. We are revising the project to address your points on eVTA0, classifier-based methods, and training-free detection such as Diff-DAgger, and we are moving the write-up to the official CoRL template.
>
> To run LIBERO with a frozen SmolVLA policy and to evaluate the released eVTA0 reward model (Qwen3-VL-4B backbone) as a baseline, we need a Linux GPU machine with more memory than our 6 GB laptop GPU. Our proposal planned to use the lab GPU server. Could we get access to it? If that is not possible, could you add us to a course or group allocation on Rivanna? The Research Computing documentation says students cannot request allocations themselves. Our computing IDs are efk4ps, sdr3dd, and xtc9nt, and we estimate that we will need fewer than 1,000 SUs.
>
> Could you also let us know which CoRL template version the class should use?
>
> Best regards,
> Yi Ping, Yiqun Yin, Junyan Huang

---

## D. Rivanna 上手清单（还没在 Rivanna 上试过，模块名等以 RC 文档为准）

1. 登录：`ssh <computing_id>@login.hpc.virginia.edu`，或者用 Open OnDemand 网页。
2. 申请一个 `interactive` 分区的 GPU 会话，在里面装环境，不要在登录节点上装。运行 `scripts/setup_linux.sh` 建 `lerobot` 环境（没有 sudo 时脚本会跳过 apt，见 README"B. 仿真部分"）。
3. 设置环境变量：

```bash
export HF_HOME=/scratch/$USER/hf      # 模型和数据缓存放到 scratch
export MUJOCO_GL=egl                  # 无显示器渲染
```

4. 依次验证：
   - 计算节点能否访问 Hugging Face。如果不能，就先在登录节点下载，作业里设 `HF_HUB_OFFLINE=1`。
   - EGL 能否渲染出图。
   - 能否跑通 1 个 SmolVLA episode。
5. eVTA0 基线单独建一个 conda 环境（transformers ≥ 5.8.0、peft ≥ 0.19.1），另外下载 `Qwen/Qwen3-VL-4B-Instruct` 底座。

---

## E. 来源

| 内容 | 来源 |
|---|---|
| eVTA0 论文 | https://arxiv.org/abs/2609.33653 （HTML 版前约 30% 逐字阅读，其余只看到摘要） |
| eVTA0 训练配置 | https://raw.githubusercontent.com/duowuyms/eVTA0/master/evta0/configs/evta0.yaml |
| eVTA0 项目主页 | https://duowuyms.github.io/evta0 |
| eVTA0 模型与数据 | HF `notmuch2/eVTA0_models`、`notmuch2/eVTA0_datasets` |
| Diff-DAgger | https://arxiv.org/abs/2410.14868 （只读了摘要） |
| Foresight | https://arxiv.org/abs/2606.23085 （只读了摘要） |
| SmolVLA | HF `lerobot/smolvla_libero`；LeRobot 源码中的 `configuration_smolvla.py`、`modeling_smolvla.py` |
| LeRobot LIBERO（只支持 Linux，用 EGL 渲染） | https://huggingface.co/docs/lerobot/libero |
| Rivanna | https://www.rc.virginia.edu/getting-started/get-access-high-performance-computing-resources/aftonrivanna 、https://www.rc.virginia.edu/node/426 、https://www.rc.virginia.edu/services/compute-and-storage/storage |

**还没核实的**：
- eVTA0 用了哪两个摄像头、由哪个策略生成数据；
- Diff-DAgger 的具体公式；
- Rivanna 计算节点能否联网、能否用 EGL；
- SmolVLA 在盘子旁任务上的成功率。
