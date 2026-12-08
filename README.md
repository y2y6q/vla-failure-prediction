# 冻结 SmolVLA 的轻量级失败预测（LIBERO-Spatial，盘子旁任务）

UVA 机器人课程（CS 6501）Final Project。给冻结的 SmolVLA 做轻量级失败预测：只训练小的失败预测器，**不训练、不修改 VLA 权重**，也不改 LIBERO 的成功条件。主要结果见下面的"结果总览"，每一步的细节和检查见"当前状态"和后面各节。

- VLA：[`lerobot/smolvla_libero`](https://huggingface.co/lerobot/smolvla_libero)（冻结使用）
- 数据：[`notmuch2/eVTA0_datasets`](https://huggingface.co/datasets/notmuch2/eVTA0_datasets)（只下载目标任务）
- 环境：[`huggingface/lerobot`](https://github.com/huggingface/lerobot) 的 LIBERO 集成
- 任务：LIBERO-Spatial `pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate`
- 组内计划（分工、目标、实验、指标）：[`docs/team_plan.md`](docs/team_plan.md)
- 实验编号（2026-11-29 起，和演示视频、论文的顺序一致）：
  - 实验 1：失败预测器（CNN 特征 + 小头，在 eVTA0 上训练），对比 eVTA0-4B 和按步数；
  - 实验 2：SmolVLA 内部特征 vs CNN 特征 vs 免训练信号（原来叫"实验 3"）；
  - 实验 3：用风险调节重新查询的闭环实验，包括扰动条件和 D′（原来叫"实验 2"）。
  - 本 README 和 `docs/team_plan*.md` 已按新编号改写。目录和文件名保留旧编号：`outputs/exp2_*` 属于现在的实验 3，`outputs/exp3_*`、`reports/exp3_*` 属于现在的实验 2。脚本注释、带日期的计划文档（`docs/plan_*.md`、`docs/demo_video_plan.md`）、日志和 git 提交说明也保留旧编号。

## 结果总览（截至 2026-12-01）

这一节只汇总，数字都来自后面对应的步骤和 `outputs/` 里的文件，检查和限制见各步。图都来自实际运行：仿真录像截图、结果文件画的图，或者课程演示视频的截帧（录像加字幕）。**演示视频第二版的截帧里写的 "Exp 2"，是现在编号下的实验 3。**

### 任务和方法

- 任务：LIBERO-Spatial 任务 id 8，"把盘子旁边的黑碗拿起来放到盘子上"。策略是冻结的 `lerobot/smolvla_libero`。
- SmolVLA 每查询一次输出 50 步动作。检查点默认把 50 步全部执行完才再查询一次；一条 episode 最多 280 步，成功与否由 LIBERO 自己判定。
- 失败预测器（实验 1）：每一步把主相机和腕部相机的图像各过一遍冻结的 ResNet-18（各 512 维），再加 8 维机器人状态，共 1032 维，输入一个小头（MLP / GRU / Transformer），输出这一条最后会失败的概率。没有用 action。只用公开的 eVTA0 数据（10 个任务，400 条）训练，SmolVLA 的运行不参与训练。
- 闭环（实验 3 的 D 组）：风险高时提前重新查询 SmolVLA。

<img src="outputs/demo_video/check_frames/2_setup_t010.7s.jpg" width="640" alt="任务、两路相机和 SmolVLA 的设置（演示视频截帧）">
<img src="outputs/demo_video/check_frames/3_idea_t021.7s.jpg" width="640" alt="失败预测器和按风险重新查询的流程（演示视频截帧）">

### 实验 1：在 eVTA0 上训练的预测器，能不能在 SmolVLA 上提前报警？（第 11–14、20 步）

测试集是 SmolVLA 的 200 条运行（4 组 × 同样 50 个场景），53 条失败。阈值用 CV：在同一组的另一半 episode 上选，要求成功的 episode 误报不超过 10%。MLP / GRU / Transformer 是 5 个种子的平均。

| 方法 | 第 20–80 步 AUROC | 整条 AUROC | 召回率 | 误报率 | 没抓到碗：中位报警步 / 比失败早几步 | 每步耗时 |
|---|---|---|---|---|---|---|
| 按已走步数报警（对照） | 0.50 | 1.00 | 1.00 | 0.07 | 101 / −39 | – |
| CNN + MLP | 0.70 | 0.98 | 0.90 | 0.14 | 30 / +33 | 2.9 ms（3090） |
| CNN + GRU | 0.70 | 0.90 | 0.75 | 0.18 | 40 / +25 | 3.0 ms（3090） |
| CNN + Transformer | 0.72 | 0.90 | 0.74 | 0.14 | 41 / +23 | 3.8 ms（3090） |
| eVTA0-4B（公开的 4B 模型，不训练） | 0.58 | 0.59 | 0.19 | 0.10 | 只报了 18%，都在开头 | 215 ms（A40） |

- 整条 AUROC 高不说明问题：失败的都跑满 280 步，按步数报警整条就是 1.00。真正能比的是前 80 步，预测器 0.70 左右，按步数 0.50。
- 免训练信号（每次查询多采 8 条动作，看分散程度）在它自己的 4 组运行上，前 80 步只有 0.48–0.57（每 5 步查询的那组 0.71），每次查询还多花 1.2–2.1 秒（第 13 步）。
- 阈值不能直接从 eVTA0 搬过来：搬过来 MLP 误报 51%、GRU 90%。

<img src="outputs/exp1_predictors_v2_tf/auroc_vs_step.png" width="900" alt="AUROC 随步数变化">

上图：AUROC 随步数变化（第 t 步的分数取前 t 步风险的最大值）。前四个小图分别是参考组（`20261126_034050`，每 50 步查询）、B 组（`nas10`，每 10 步）、C 组（`nas20`，每 20 步）、A 组（`nas5`，每 5 步），最后一个是 4 组合计。time 是按步数报警，tf 是 Transformer。

<img src="outputs/demo_video/check_frames/4_predict_t032.0s.jpg" width="640" alt="一条成功和一条失败的在线风险曲线（演示视频截帧）">

### 失败类型（第 7–9、14、16 步）

SmolVLA 的失败只有两类，判定用机器人状态的规则，再由 Claude 逐条看图核对（还没有第二个人复核）。

| 失败类型 | 是什么样 | 3090 四组 53 条里 | MLP（CV 阈值）能不能提前报警 |
|---|---|---|---|
| 没抓到碗 | 第一次合拢在第 46–53 步，手指合到底时中间是空的，之后多在盘子上方徘徊到超时 | 28 | 28 条全报了，中位第 30 步，比手指合空早 33 步，79% 在合空之前 |
| 放错位置 | 碗被搬到盘子上方后松开（多在第 93–119 步），搭在盘沿上或落在盘子旁边 | 25 | 79% 报了，但中位第 155 步，只有 8% 在松开之前 |

- 规则和看图一致 48/53，不一致的 5 条用更密的帧重新判过；有 2 条是手指夹住了盘子边，只看状态会误判。
- 更频繁地重新查询，救回的主要是"放错位置"（13 → 2–6 条），"没抓到碗"只从 12 降到 5–6 条。第 4、33、46、47 个场景在 15 次运行（5 组 × 3 个种子）里一次都没成功。
- **还没做**：预测器只输出"会不会失败"，不判断"会是哪一种失败"。

<img src="outputs/smolvla_batch_20261126_034050/failures/episode_004.jpg" width="640" alt="没抓到碗：第 4 个场景">

上图：没抓到碗（检查点默认设置，第 4 个场景）。夹爪一直空着停在盘子上方，直到 280 步超时。

<img src="outputs/smolvla_batch_20261126_034050/failures/episode_021.jpg" width="640" alt="放错位置：第 21 个场景">

上图：放错位置（同一组，第 21 个场景）。碗被夹起来搬到盘子边上，第 99 步在盘子区域松开，碗搭在盘子右沿上。

### 实验 2：SmolVLA 自己的内部特征，比相机图像的 CNN 特征更早看出失败吗？（第 22 步）

在 SmolVLA 自己的 1150 条无扰动运行上训练和测试，按场景 5 折交叉验证（测试的场景没在训练里出现过）。

| 方法 | 第 20–80 步 AUROC | 场景 bootstrap 95% |
|---|---|---|
| 按步数（对照） | 0.500 | 0.50–0.50 |
| flow-matching loss（Diff-DAgger 式，免训练） | 0.537 | 0.48–0.59 |
| 内部特征，马氏距离（不用失败标签） | 0.659 | 0.57–0.74 |
| 内部特征 + MLP | 0.686 | 0.60–0.79 |
| 内部特征 + GRU | 0.683 | 0.56–0.77 |
| CNN 特征 + MLP | 0.760 | 0.69–0.83 |
| CNN 特征 + GRU | 0.719 | 0.60–0.77 |

- **假设不成立**：内部特征比 CNN 特征低 0.04–0.08，差的区间都包含 0。
- 内部特征显著好于 flow-matching loss（+0.13 到 +0.15）；flow-matching loss 本身接近随机。

### 实验 3：按风险决定什么时候重新查询（第 15–19、23 步）

| 组 | 无扰动 seed 1000 | 无扰动 3 个种子合计 | 每条 VLA 调用（3 个种子） | 碗挪 3 cm（seed 1000） |
|---|---|---|---|---|
| 默认（每 50 步查询） | 24/50 | 67/150 | 4.3 | 20/50 |
| A：每 5 步 | 40/50 | 115/150 | 28.3 | 34/50 |
| B：每 10 步 | 42/50 | 116/150 | 14.1 | 32/50 |
| C：每 20 步 | 38/50 | 111/150 | 7.6 | 31/50 |
| D：每 20 步，风险高时提前到 10 / 5 步 | 42/50 | 111/150 | 17.0 | 34/50 |

- 比默认查询得勤，成功率显著提高 29–33 个百分点（Holm 校正，按场景 bootstrap 区间远离 0）。
- A、B、C、D 之间分不出高下。D 没有比固定每 10 步更好，也没有更省：多出的查询大多花在没救回来的失败上。
- 碗挪 3 cm 后五组合计 186 → 151 条成功（−14 个百分点）。
- D′（把风险换成内部特征的风险，3090 上 3 个种子）：112/150，对照 C′ 108/150，不显著；每条调用 19.0 对 7.7。

<img src="outputs/demo_video/check_frames/5_push_t045.4s.jpg" width="640" alt="碗挪 3 cm：默认组失败，D 组成功（演示视频截帧）">

上图：同一个场景挪碗，默认组失败、D 组成功。这个场景是按事先定好的规则挑的；50 个场景里默认失败而 D 成功的有 17 个，反过来的有 3 个。

### 还没做 / 已知限制

- 失败类型分类器（预测会是哪一种失败）没做；失败标注的第二人复核（第 17 步）还在等人标。
- 4 组运行用的是同一组 50 个初始场景，200 条不是相互独立的样本。
- SmolVLA 上的分数都在录像 mp4 解码出的帧上算；压缩会让分数整体偏高约 0.1，但区分成败的能力基本不变（第 15 步）。
- 演示视频 mp4、录像、HDF5 和模型权重不在 git 里。

## 部署（队友和 AI agent 照这一节做）

分两部分。**A 数据部分**在任何系统上都能做，已实际验证。**B 仿真部分**（LeRobot + LIBERO + SmolVLA）只能在 Linux 上装，2026-11-26 已在 Rivanna（RTX 3090）上把安装、列任务、跑 SmolVLA 一次这三步都跑通，还跑了 50 条批量和实验 3 的固定间隔组（见"第 8–10 步"和"当前状态"）。项目规则见 [`AGENTS.md`](AGENTS.md)，例如不训练、不修改 VLA，也不改 LIBERO 的成功条件。

已有的结果（统计 CSV、失败分类表、每条轨迹的关键帧图）都在 `outputs/` 里，不重跑也能直接看。

### A. 数据部分（Windows / macOS / Linux，已验证）

前提：git、bash（Windows 上用 Git Bash）、curl、Python 3.10–3.12（已有结果用 3.12.7 生成），磁盘留 3 GB 以上。

```bash
git clone https://github.com/y2y6q/vla-failure-prediction.git
cd vla-failure-prediction
bash scripts/download_evta0.sh        # 主任务"盘子旁"HDF5，2.3 GB；支持断点续传，并校验 SHA256
pip install -r requirements-data.txt  # h5py / numpy / matplotlib / Pillow，版本与已有结果一致
```

- 下载脚本最后应打印 `SHA256 OK`。`bash scripts/download_evta0.sh all` 会再下载饼干盒任务，两个任务共 5.2 GB。
- 仓库里没有 HDF5，因为每个文件有 2–3 GB。不要下载 eVTA0 的全部数据（135 GB）。
- 标签和元数据的小文件已经放在 `data/evta0_meta/` 和 `data/labels/`。

验证（约 5 秒，输出写到被 git 忽略的 `outputs/check_evta0/`）：

```bash
python scripts/03_inspect_evta0.py \
  --hdf5 data/evta0/libero_spatial/pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate_data.hdf5 \
  --out outputs/check_evta0
diff outputs/check_evta0/summary_stats.csv outputs/evta0/summary_stats.csv && echo "same as repo"
```

期望输出：脚本退出码 0。`SUMMARY:` 下面第一行是 `'n': 33`（成功），第二行是 `'n': 17`（失败，`T_min` 和 `T_max` 都是 250）。最后打印 `same as repo`。

### B. 仿真部分：LeRobot + LIBERO + SmolVLA（只能在 Linux 上装，已在 Rivanna 上验证）

LeRobot 的 `[libero]` 依赖只支持 Linux。可选的机器有三种：实验室 GPU 服务器、Rivanna、Windows 上的 WSL2。目前在 Rivanna 上用课程的 allocation 跑通了（见下文"各机器的注意事项"）；实验室服务器和 WSL2 没有试过。

前提：

- Linux x86_64
- NVIDIA GPU 和驱动（先跑 `nvidia-smi` 看驱动版本）
- 能访问 GitHub、PyPI、conda-forge 和 Hugging Face
- 磁盘空间没有实测。conda 环境加 PyTorch 预计要几个 GB 到十几 GB。

```bash
cd vla-failure-prediction
bash scripts/setup_linux.sh 2>&1 | tee "reports/setup_$(hostname -s).log"
source ~/miniforge3/etc/profile.d/conda.sh && conda activate lerobot
python scripts/01_list_libero_tasks.py
bash scripts/02_run_smolvla_once.sh
```

`setup_linux.sh` 依次做这些事：

1. 能用 sudo 时，用 apt 装编译工具和 MuJoCo 渲染库。没有 sudo 时（比如 Rivanna）自动跳过。
2. 没有 conda 时，装 Miniforge 到 `~/miniforge3`。
3. 建 Python 3.12 的 `lerobot` 环境。
4. 把 LeRobot 克隆到 `~/vla_work/lerobot`，固定在 commit `d490e47`（lerobot 0.7.1）。
5. 从 cu126 源装 PyTorch，再装 `lerobot[smolvla,libero]`。
6. 把版本记录写到 `reports/versions_<机器名>.txt`。

可以用环境变量改默认值，写在命令前面，比如 `SKIP_APT=1 bash scripts/setup_linux.sh`：

| 变量 | 默认值 | 什么时候改 |
|---|---|---|
| `WORK` | `~/vla_work` | LeRobot 克隆的位置。WSL 里不要放在 `/mnt/e`，读写很慢 |
| `CONDA_DIR` | `~/miniforge3` | 机器上已经有 conda，或 home 空间不够 |
| `ENV_NAME` | `lerobot` | 环境重名时改。`02_run_smolvla_once.sh` 读同一个变量 |
| `SKIP_APT` | 自动判断 | 设为 `1` 强制跳过 apt |
| `TORCH_INDEX` | `https://download.pytorch.org/whl/cu126` | 按 `nvidia-smi` 显示的 CUDA 版本选；没有 GPU 用 `.../whl/cpu` |
| `LEROBOT_REF` | `d490e472a5d1…`（0.7.1） | 要用更新的 LeRobot 时设为 `main` |

每一步的期望结果：

- **`setup_linux.sh`**：最后打印 `[done] setup finished`。如果 `reports/versions_<机器名>.txt` 里 `avail False`，说明 PyTorch 看不到 GPU，要换 `TORCH_INDEX`。
- **`01_list_libero_tasks.py`**：打印 libero_spatial 的 10 个任务，目标任务那一行标 `<== target`，最后一行是 `target found: True`。Rivanna 上实测目标任务 id 是 **8**（`reports/list_libero_tasks_udc-an28-18.log`）。结果写到 `reports/libero_spatial_tasks.json`，02 脚本从这个文件读任务 id。
  - 第一次 import LIBERO 时它会问 `Do you want to specify a custom path for the dataset folder? (Y/N)`。回答 `N` 就行，因为我们不用 LIBERO 自带的数据集；它会写一个 `~/.libero/config.yaml`。所以第一次要在能打字回答的终端里跑。
- **`02_run_smolvla_once.sh`**：用官方 `lerobot-eval` 在目标任务上跑 1 个 episode。第一次运行会从 Hugging Face 下载 `lerobot/smolvla_libero`（约 0.9 GB）。
  - 输出在 `outputs/smolvla_run_<时间>/`，包括 `lerobot_eval.log`、逐步记录 `recordings/`，以及 02b 打印的文件清单和成功与否。
  - 脚本带了 `--rename_map`。仿真器的两个相机叫 `image`（正面 agentview）和 `image2`（腕部），模型要的输入叫 `camera1` 和 `camera2`。这个对应关系照抄自模型自己的 `train_config.json`（训练时就是这么对应的）。少了它，`lerobot-eval` 在开始前就会报 `Checkpoint feature missing from the simulator (check --rename_map): observation.images.camera1`。
  - Rivanna 实测（seed 1000）：LIBERO 判定成功，94 步，约 34 秒（`reports/run_once_udc-an28-18.log`，`outputs/smolvla_run_20261126_004915/`）。录制里有两路 360×360 视频、`observation.state`（8 维）、`action`（7 维）、`next.success`、`next.done`。视频和 parquet 不进 git。
  - 单个 episode 失败是正常的实验结果，不是安装错误。
  - 如果报 EGL 渲染错误，试 `MUJOCO_GL=osmesa bash scripts/02_run_smolvla_once.sh`。osmesa 需要系统里有 `libosmesa6`。

各机器的注意事项：

- **Rivanna**（2026-11-25/26 实测）
  - 课程的 allocation 叫 `cs6501-cbx8wm-bas`，用 `allocations` 命令可以看到。课件里写的 `cs6501-cbx8wm` 提交后 1 秒就被系统取消，要用带 `-bas` 的名字。每个作业都要明确写这个账户（OOD 表单里的 Allocation，或 `-A cs6501-cbx8wm-bas`），不要依赖默认账户。
  - 不要在登录节点上装环境。先申请 GPU 会话，在会话里运行。11-25 晚上 `gpu` 分区的 A40 排队约 1600 个作业；`interactive` 分区带 1 块 GPU（分到的是 RTX 3090 24 GB）1 分钟内就分到了，最长 12 小时。
  - Rivanna 不是 Ubuntu，也没有 sudo，脚本会跳过 apt。实测不缺系统库。
  - 计算节点能联网（GitHub、PyPI、conda-forge、Hugging Face 都通），`MUJOCO_GL=egl` 渲染正常。系统里没有 OSMesa。
  - OOD 网页终端闲置一会儿就会断开。长任务从登录节点这样放到 GPU 节点上跑，断线也不受影响：`setsid nohup srun --jobid=<作业号> --overlap bash scripts/02_run_smolvla_once.sh > reports/<日志名>.log 2>&1 < /dev/null &`。需要交互（比如第一次 import LIBERO）时用 `srun --jobid=<作业号> --overlap --pty bash` 进到节点里。
  - home 空间紧张时用 `CONDA_DIR=/scratch/$USER/miniforge3`。scratch 上的文件 90 天不访问会被清掉。
- **实验室服务器**：先问清 CUDA 驱动版本，以及有没有 sudo。
- **WSL2**：安装步骤见下文"复现命令 → WSL2"。C 盘空间不够，发行版要装到 E 盘。

出错时：把完整日志放进 `reports/`，告诉组里卡在哪一步、报了什么错。**不要为了跑通换模型、换任务、换数据，也不要改成功条件。**

## 当前状态

| 步骤 | 状态 | 产物 |
|---|---|---|
| 1 环境检查 | ✅ Windows 侧完成（WSL2 未安装）；✅ Rivanna 计算节点 `udc-an28-18` | `reports/env_check_windows.json`, `reports/env_check_report.md`, `reports/env_check_linux.json` |
| 2 安装 LeRobot + LIBERO | ✅ Rivanna 上装好：torch 2.14.1+cu126（能用 GPU）、lerobot 0.7.1、mujoco 3.8.1 | `scripts/setup_linux.sh`, `reports/setup_udc-an28-18.log`, `reports/versions_udc-an28-18.txt`, `reports/pip_freeze_udc-an28-18.txt`, `reports/conda_list_udc-an28-18.txt` |
| 3 列出任务 ID | ✅ 已安装的 LIBERO 实测目标任务 id = 8，与源码静态读取一致 | `scripts/01_list_libero_tasks.py`, `reports/libero_spatial_tasks.json`, `reports/list_libero_tasks_udc-an28-18.log` |
| 4 运行 SmolVLA 一次 | ✅ Rivanna 上跑 1 个 episode（seed 1000）：LIBERO 判定成功，94 步。第一次因缺 `--rename_map` 失败，已修 | `scripts/02_run_smolvla_once.sh`, `scripts/02b_postprocess_run.py`, `reports/run_once_udc-an28-18.log`, `reports/run_once_udc-an28-18_try1_missing_rename_map.log`, `outputs/smolvla_run_20261126_004915/` |
| 5 只下载目标 HDF5 | ✅ 2,304,643,178 字节，SHA256 与 HF LFS ETag 一致 | `data/evta0/…`, `outputs/evta0_sha256.txt` |
| 6 读取 HDF5 并统计 | ✅ | `outputs/evta0/*` |
| 7 失败类型分类（eVTA0 17 条失败） | ✅ 规则分类 + 逐条看图核对 | `scripts/04_failure_taxonomy.py`, `outputs/failure_types/*`, `data/labels/failure_types_manual.csv` |
| 7b 饼干盒任务 19 条失败：四类 + Timeout | ✅ 规则判定 + 逐条看图复核，并生成论文表格 | `scripts/06_failure_categories.py`, `outputs/failure_categories_cookie_box/*`, `data/labels/cookie_box_failure_review.csv` |
| 8 SmolVLA 批量 50 条（检查点默认：每 50 步查询一次模型） | ✅ 25/50 成功（50%，95% CI 36.6–63.4%），失败全部是 280 步超时；07b 的 11 项检查全部通过 | `scripts/07_run_smolvla_batch.sh`, `scripts/07a_eval_one_recording_per_episode.py`, `scripts/07b_summarize_batch.py`, `outputs/smolvla_batch_20261126_034050/`, `reports/batch50_udc-an28-18.log` |
| 9 SmolVLA 运行的失败分类 | ✅ 状态规则 + 看图（Claude 初看，**待第二人复核**）：3090 四组共 53 条失败 = 没抓到碗 28 / 放错位置 25；没有掉落；规则与看图一致 48/53，5 条不一致已用加密帧裁定。A40 五组的 64 条见第 16 行 | `scripts/08_smolvla_failure_types.py`, `data/labels/smolvla_batch_*_review.csv`, `outputs/smolvla_batch_*/failure_types*` |
| 10 实验 3 无扰动：A 每 5 步 / B 每 10 步 / C 每 20 步 | ✅ 3090 上（A、B、C 三组同时跑）：A 43/50、B 41/50、C 38/50，三组都比检查点默认（25/50）好，配对 McNemar p ≤ 0.0023。主表已换成同一块 A40 上的五组（第 16 行），这一行作为补充；扰动条件未开始 | `scripts/09_compare_batches.py`, `outputs/exp2_no_disturbance/`, `outputs/smolvla_batch_nas{5,10,20}_*/`, `reports/batch_nas_10_5_20_udc-an28-18.log` |
| 11 图像方向核对（实验 1 之前） | ✅ SmolVLA 录像按 RGB、不翻转，与 eVTA0 第一帧最接近（中位差 4.2 / 5.5，次优方案 14.6 / 18.5，满分 255） | `scripts/10_check_image_domain.py`, `outputs/image_domain_check/` |
| 12 下载 LIBERO-Spatial 全部 10 个任务（实验 1 训练数据） | ✅ Rivanna `/scratch`，23.7 GB，10 个文件 SHA256 全部一致 | `scripts/download_evta0.sh spatial`, `reports/evta0_spatial_download_udc-an28-18.log` |
| 13 免训练信号（每次查询多采样 8 条动作，看分散程度） | ✅ 4 组各 50 条（参考组 / C / B 在 3090，A 组在 A40 重跑）。逐条复现不成立（相同的只有 50 / 20 / 28 / 13 条），所以用各组自己的成败和失败类型。前 80 步 AUROC 参考组、C、B 组 0.48–0.57，A 组 0.71；整条 AUROC 高但大多是事后报警；每次查询多花 1.2–2.1 s | `scripts/07a_eval_one_recording_per_episode.py`, `scripts/13_eval_signal.py`, `outputs/exp1_signal/`, `outputs/smolvla_batch_*sig8_*/`, `reports/signal_*` |
| 14 实验 1：CNN 特征 + MLP / GRU / Transformer 预测器 | ✅ 3090 上训练 5 个种子 × 3 个版本。前 80 步 AUROC：MLP / GRU 0.70（按步数 0.50）；阈值从 eVTA0 直接搬来误报 51% / 90%，在 SmolVLA 一半成功 episode 上校准后 MLP 误报 14%、召回 90%；"没抓到碗"中位提前 33 步报警，"放错位置"基本是事后才报。同一配方在 A40 上重训一遍、在信号运行上评估：前 80 步 0.71，召回 0.86、误报 0.13。11-29 补因果 Transformer（同一配方、同一块 3090、4 个版本都跑了）：前 80 步 0.72，CV 下召回 0.74、误报 0.14，和 MLP / GRU 差不多，没有更好；重训的 MLP / GRU 和已提交的逐位相同；Transformer 在 GPU 上训练不逐位可复现，重跑一次合计指标变化不超过 0.02 | `scripts/11_extract_features.py`, `scripts/12_train_predictors.py`, `scripts/14_exp1_by_failure_type.py`, `outputs/exp1_predictors*/`, `reports/exp1_train_*`, `reports/exp1_tf_*`, `docs/plan_2026-11-29_exp1_tf.md` |
| 15 实验 3 D 组：风险高时提前重新查询（无扰动） | ✅ A40 上 50 条：42/50（84%），每条 VLA 调用 14.2 次（成功的 8.4 次），和 A 组（43/50，24.8 次）、B 组（41/50，13.3 次）成功率相当（配对 p = 1）；同卡对照 C 组 38/50。在线风险（原始帧）比录像 mp4 上算的低约 0.1，阈值改用"只记风险"的运行重新校准 | `scripts/15_risk_adaptive.py`, `scripts/07a_eval_one_recording_per_episode.py`, `outputs/exp2_risk_adaptive/`, `outputs/smolvla_batch_nas20_risk*/`, `reports/risk*_udc-ba06-35.log` |
| 16 实验 3 无扰动：五组在同一块 A40 上（seed 1000，11-27 计划第 1、2 项） | ✅ 默认 24、A 40、B 42、C 38、D 42（/50），五组都开风险计算（只有 D 用它）。A、B、C、D 都显著好于默认（+28 到 +36 个百分点；按场景 bootstrap 区间不含 0，且 Holm p < 0.05）；A–D 之间事先定好的比较都不显著（D 对 B 是 42 对 42，每条调用 14.2 对 12.9 次）。同一组在 A40 和 3090 上成功数差 0–3，逐场景一致 44–47/50。失败 64 条 = 没抓到碗 32 / 放错位置 29 / 其他 3（超时仍抓着）；默认、A、B 三组先盲看图再跑 08，规则与看图一致 40/44；C、D 两组看图时已见过 08 的结果（一致 19/20） | `outputs/exp2_a40/`, `scripts/16_compare_groups.py`, `outputs/smolvla_batch_*riskShadow_20261127_*/`, `data/labels/smolvla_batch_*riskShadow*_review.csv`, `reports/plan1127_chain_udc-ba06-35.sh` |
| 17 失败类型第二人复核 | ⏳ 网页已生成：3090 四组 53 条 + A40 五组 64 条，打乱顺序，只显示 6 帧图和四类定义。等第二人标注，再用 `17 agree` 算一致率和 kappa | `scripts/17_label_review.py`, `outputs/label_review/` |
| 18 实验 3 加种子：seed 2000、3000 各五组 | ✅ A40 上十组，07b 检查全部通过。三个种子合计（/150）：默认 67、A 115、B 116、C 111、D 111。A–D 都显著好于默认（+29 到 +33 个百分点），A–D 之间不显著；D 每条调用 17.0 次，B 14.1 次。第 4、33、46、47 个场景 15 次全失败。新种子的失败类型只用 08 自动分类。15 check：实验 1 的预测器在这些运行上整条 AUROC 0.85–0.99，前 80 步平均 0.53–0.87（中位 0.66） | `scripts/16_compare_groups.py`, `outputs/exp2_multiseed/`, `outputs/smolvla_batch_*_s{2000,3000}_*/`, `reports/plan1127_s{2000,3000}_*_udc-ba06-35.log` |
| 19 实验 3 扰动条件：碗移动 3 cm（11-27 计划第 4 项） | ✅ A40 上五组各 50 条（seed 1000）。成功：默认 20、A 34、B 32、C 31、D 34（无扰动时 24 / 40 / 42 / 38 / 42）。五组合计 186 → 151，b / c = 49 / 14（−14 个百分点，按场景 bootstrap −22 到 −7）；单组只有 B 的下降在 Holm 后显著（10 / 0）。有扰动时 A、D 显著好于默认，A–D 之间不显著。D 挪碗后每条提前查询 11.9 次，但没换来更多成功；风险没有专门对挪碗起反应。18 的检查：每组 47–48 条触发、都是 3.0 cm，不合格的条目在第 2、4、33、43、46、47 个场景，已列出未删。另发现：配对的两条除最前几条外从第 1 步就不同，因为策略噪声整个运行共用一串随机数 | `scripts/07a_eval_one_recording_per_episode.py`, `scripts/18_disturb_check.py`, `scripts/20_disturb_compare.py`, `outputs/exp2_disturb/`, `outputs/smolvla_batch_*disturb*/`, `reports/plan1127_step4_chain_udc-ba06-35.*`, `reports/plan1127_d3_*` |
| 20 实验 1 的 eVTA0-4B 基线（11-27 计划第 5 项） | ✅ 公开的 eVTA0 奖励模型（Qwen3-VL-4B + LoRA，不训练）在实验 1 同样 200 条上打分（每 4 步一次）。按事先定的指标基本随机：整条 AUROC 0.59（0.49–0.68），召回 0.19、误报 0.10，报警几乎都在开头（MLP 0.98 / 召回 0.90）。原因：它的成功概率开头对所有 episode 都是 0.17，之后随进展上升；只看第 t 步时第 40 步后才有区分度，且每一步都不比 MLP 好。每步 215 ms，MLP 约 3 ms | `scripts/setup_evta0_env.sh`, `scripts/19_evta0_baseline.py`, `outputs/exp1_evta0/`, `reports/setup_evta0_*`, `reports/evta0_*_udc-ba06-35.log`, `reports/pip_freeze_evta0_*.txt` |
| 21 课程演示视频 | ✅ 第二版（11-29）：`21_demo_video.py` 在 Rivanna CPU 节点上生成（课程账户，作业 23613417，25 秒）：66.7 秒，1280×720，H.264，30 fps，2001 帧，无声，只用字幕。画面全是运行时的录像，风险曲线和查询时刻来自同一次运行的 `risk.jsonl.gz`，episode 按 `docs/demo_video_plan.md` 里事先写好的规则挑（和第一版相同）。第二版改了第一版的 7 处不准：流程图、提前查询的说法、7.55 显示成 7.5、挪碗那段像是预测器察觉了挪碗、挑选规则没写明、挪碗那一行没有对照、结尾说得太宽。画面上的数字逐条和本 README 核对过（`numbers_check.md`）。用户看过第二版，同意。已下载到本地，SHA-256 一致，本地也解出全部 2001 帧。mp4 不进 git，由用户在 Canvas 提交 | `scripts/21_demo_video.py`, `docs/demo_video_plan.md`, `outputs/demo_video/`（mp4 不进 git）, `reports/demo_video_*` |
| 22 实验 2：SmolVLA 内部特征 vs CNN 特征 vs 免训练信号（新方向，11-29） | ✅ 离线提取 28 次运行 1400 条（3090，22），按场景 5 折交叉验证（23）。第 20–80 步 AUROC：内部特征 0.67–0.69，CNN 特征 0.72–0.76，配对差 −0.04 到 −0.08，区间都含 0，**假设不成立**；内部特征显著好于 flow-matching loss（+0.13 到 +0.15），flow-matching loss 本身 0.54，接近随机。在线旁路（07 `INTERNAL_SHADOW=1`）冒烟 2 条：执行的动作和 034050 逐步完全一样；在线和离线特征余弦相似度中位 0.999；每步多 0.44 s。D′ 闭环见第 23 行 | `scripts/22_vla_internal_signals.py`, `scripts/23_internal_predictors.py`, `scripts/24_internal_shadow_check.py`, `outputs/exp3_internal/`, `outputs/exp3_shadow_check/`, `outputs/smolvla_batch_intShadow_20261129_095447/`, `reports/exp3_*`, `reports/vla_internal_*`, `reports/internal_shadow_*` |
| 23 D′：用内部特征的风险做闭环（11-29） | ✅ 3090 上，规则和 D 相同，风险换成 23 的 int_mlp（场景 k 用没见过 k 的折模型），阈值在 C′（只记风险）上校准：τ_low 0.174、τ_high 0.382。seed 1000：D′ 38/50，C′ 38/50，成功的场景完全相同（b / c 0 / 0）；每条 VLA 调用 18.4 对 7.3，多出的大多花在失败上。三个种子合计 D′ 112、C′ 108（/150），b / c 6 / 10，按场景 bootstrap −3.3 到 +8.7 个百分点，**不显著**，和事先预期一致。D′ 对 A40 的 D：38 对 42，p = 0.22（跨卡，两个因素同时变）。在线风险整条 AUROC 0.99–1.00，第 20–80 步 0.57–0.72。25 check 6 次运行全部通过（在线对离线最大差 5.0e-06） | `docs/plan_2026-11-29_dprime.md`, `scripts/25_dprime.py`, `scripts/07a_eval_one_recording_per_episode.py`, `scripts/23_internal_predictors.py`, `outputs/exp3_dprime/`, `outputs/smolvla_batch_nas20_risk*_intShadow_*/`, `reports/dprime_*` |
| 24 实验 1 补充：能多早、多快预测失败（12-07，事后统计） | ✅ `26_earliness.py` 只读 12 已存的每步风险和报警步，不训练、不新跑。MLP、CV 阈值（误报 14%）：没抓到碗全部报警，中位第 30 步（1.5 s），比手指合空早 33 步（1.65 s），69% 至少早 20 步；放错位置只有 6% 在松手前报警。只和成功的比：没抓到碗第 30 步 AUROC 0.92，放错位置到第 80 步仍是 0.42–0.53。每步 2.9 ms，是 50 ms 控制周期的 6% | `scripts/26_earliness.py`, `outputs/exp1_earliness/`, `report/` |

## 目录

```
vla_failure_prediction/
├── README.md
├── AGENTS.md                    # 给 AI agent 的项目规则（CLAUDE.md 引用它）
├── requirements-data.txt        # 数据脚本需要的包
├── docs/                        # 组内计划 team_plan.md 及其附录
├── scripts/
│   ├── download_evta0.sh        # 下载 eVTA0 HDF5 并校验 SHA256
│   ├── 00_env_check.py          # 环境检查（只用标准库，Windows / WSL 都能跑）
│   ├── setup_linux.sh           # Linux（WSL2 / 实验室服务器 / Rivanna）安装 LeRobot[smolvla,libero]，并记录版本
│   ├── 01_list_libero_tasks.py  # 从已安装的 LIBERO 列出 libero_spatial 的任务
│   ├── 02_run_smolvla_once.sh   # 官方 lerobot-eval，目标任务 1 个 episode
│   ├── 02b_postprocess_run.py   # 从 eval 输出中提取视频、截图和成功结果
│   ├── 03_inspect_evta0.py      # HDF5 schema、标签来源一致性检查、统计 CSV、示例图像
│   ├── 04_failure_taxonomy.py   # 基于状态的规则失败分类、关键帧+曲线图、与人工标注对比
│   ├── 05_task_frame_compare.py # 单任务：多来源标签核对 + 成功/失败 2×3 真实帧对比图（只读）
│   ├── 06_failure_categories.py # 失败四分类（Missed Grasp / Dropped / Wrong Placement / Unclear）+ Timeout，输出论文表
│   ├── 07_run_smolvla_batch.sh  # SmolVLA 批量 N 条并逐条录制；N_ACTION_STEPS=k 改成每 k 步查询一次模型
│   ├── 07a_eval_one_recording_per_episode.py  # lerobot-eval 包装：每条录进自己的文件夹，数模型调用次数
│   ├── 07b_summarize_batch.py   # 批量结果汇总、11 项检查、首末帧总览图、每条失败的 6 帧图
│   ├── 08_smolvla_failure_types.py  # SmolVLA 录像的失败四分类（复用 04 的规则）+ 与看图标注对比 + 加密帧图
│   ├── 09_compare_batches.py    # 几组批量结果配对比较（实验 3 表格）
│   ├── 10_check_image_domain.py # SmolVLA 录像和 eVTA0 图像的方向、通道顺序核对
│   ├── 11_extract_features.py   # 实验 1：冻结 ResNet-18 逐步提取特征（eVTA0 + SmolVLA 录像）
│   ├── 12_train_predictors.py   # 实验 1：训练 MLP / GRU / Transformer 失败预测器并在 SmolVLA 上评估（两种阈值协议）
│   ├── 13_eval_signal.py        # 实验 1：免训练信号（SmolVLA 多采样的分散程度）打分，先核对逐条复现
│   ├── 14_exp1_by_failure_type.py  # 实验 1：按失败类型统计报警比例和提前量
│   ├── 15_risk_adaptive.py      # 实验 3 D 组：校准风险阈值（calibrate），核对在线风险与离线风险（check）
│   ├── 16_compare_groups.py     # 实验 3：几组、几个种子的事先定好的比较（McNemar + Holm + 按场景 bootstrap）、难场景表
│   ├── 17_label_review.py       # 失败类型第二人复核：生成打乱顺序的网页（page），算一致率和 kappa（agree）
│   ├── 18_disturb_check.py      # 实验 3 扰动条件：核对每条的碗移动是否按设计发生
│   ├── 19_evta0_baseline.py     # 实验 1：eVTA0-4B 奖励模型基线，打分（score，GPU）和评估（eval）
│   ├── 20_disturb_compare.py    # 实验 3 扰动条件：每组有扰动对同组无扰动的比较
│   ├── 21_demo_video.py         # 课程演示视频：按事先写好的规则挑 episode，用录像和在线风险记录拼成 mp4，核对画面上的数字
│   ├── 22_vla_internal_signals.py  # 实验 2：离线重跑冻结的 SmolVLA，逐步取 action expert 隐状态和 flow-matching loss
│   ├── 23_internal_predictors.py   # 实验 2：内部特征 / CNN 特征上的小头和免训练信号，按场景 5 折交叉验证
│   ├── 24_internal_shadow_check.py # 实验 2：核对在线旁路（07 INTERNAL_SHADOW=1）：回放、记账、在线对离线、开销
│   ├── 25_dprime.py             # 第 23 步 D′：内部特征风险的配置（config）、阈值校准（calibrate）、运行后核对（check）
│   ├── 26_earliness.py          # 实验 1 补充：能多早、多快预测失败（事后统计，只读 12 的结果）
│   └── setup_evta0_env.sh       # eVTA0 基线的单独 conda 环境（版本按官方固定）
├── data/
│   ├── evta0_meta/              # README、标签 CSV、augmentation_report.json（共约 2 MB）
│   ├── labels/                  # 人工/看图标注的失败类型 CSV
│   └── evta0/libero_spatial/    # HDF5 数据（不进 git，用 download_evta0.sh 下载）
├── outputs/
│   ├── evta0/                   # 统计 CSV、inspection.json、成功/失败示例 PNG + GIF
│   ├── smolvla_run_<时间>/       # 02 的单次运行
│   ├── smolvla_batch_[nasN_][sig8_|riskD_|riskShadow_][disturb3cm_][intShadow_][sSEED_]<时间>/  # 07 的批量运行：汇总、检查、图、08 的失败分类（录像 recordings/ 不进 git）
│   ├── exp2_no_disturbance/     # 09 生成的实验 3 对比表
│   ├── image_domain_check/      # 10 的结果（check.json、compare.jpg）
│   ├── exp1_predictors*/        # 12 的结果（v1、v2 主结果、v2 选 epoch 按整条、v2 去掉目标任务、v2 在信号运行上；*_tf* 是 11-29 加 Transformer 的同样 4 个版本和一次重跑）和 14 的 by_failure_type/
│   ├── exp1_signal/             # 13 的免训练信号结果和 14 的 by_failure_type/
│   ├── exp2_risk_adaptive/      # 15 的风险阈值配置和 D 组对比
│   ├── exp2_a40/                # 第 16 步：五组在同一块 A40 上（16 和 09 的结果）
│   ├── exp2_multiseed/          # 第 18 步：三个种子合计的 16 结果
│   ├── exp2_disturb/            # 第 19 步：有扰动五组的 16 结果，20 的有扰动对无扰动
│   ├── exp1_evta0/              # 第 20 步：eVTA0-4B 的分数（scores/）、19 eval / describe、14 的结果
│   ├── demo_video/              # 第 21 步：挑选结果、数字核对表、检查帧和总览图（demo_video.mp4 不进 git）
│   ├── exp3_internal/           # 第 22 步：23 的结果（summary.md、metrics.json、episodes.csv）、22 每次运行的元数据
│   ├── exp3_shadow_check/       # 第 22 步：在线旁路冒烟的 24 核对结果和离线 22 的 --check
│   ├── exp3_dprime/             # 第 23 步：D′ 的配置、25 check、09 / 16 对比表、模型索引和本地复核日志
│   └── label_review/            # 17 的复核网页（img/ 不进 git）和 key.csv
└── reports/                     # 环境报告、版本记录、运行日志
```

## 第 3 步：任务 ID（已实测确认）

上游 LIBERO 仓库（`Lifelong-Robot-Learning/LIBERO`，commit `8f1084e`）里，`libero_suite_task_map.py` 按如下顺序列出 `libero_spatial`，默认 `task_order_index=0` 对应的顺序是 `[0..9]`：

| id | name |
|---|---|
| 0 | pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate |
| 1 | pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate |
| 2 | pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate |
| 3 | pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate |
| 4 | pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate |
| 5 | pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate |
| 6 | pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate |
| 7 | pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate |
| **8** | **pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate** ← 目标 |
| 9 | pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate |

目标任务存在。上表原本是静态读源码得到的；2026-11-26 在 Rivanna 上用 LeRobot 实际安装的 LIBERO 包跑 `01_list_libero_tasks.py`，10 个任务的顺序和名字与上表完全一致，目标 id = 8（`reports/list_libero_tasks_udc-an28-18.log`）。`02_run_smolvla_once.sh` 读的是那份输出，不使用写死的 8。

⚠️ eVTA0 HDF5 里这个任务的 `task_index` 是 **36**，它是 eVTA0 自己对 40 个任务的编号，**不是** `--env.task_ids` 用的下标，两者不能混用。

## 第 5–6 步：eVTA0 数据核查结果

### 真实字段（以 `traj_0` 为例）

| 字段 | shape | dtype |
|---|---|---|
| `obs_main_images` / `next_obs_main_images` | (T, 256, 256, 3) | **float32**，取值 [0, 1]，都是 k/255 |
| `obs_wrist_images` / `next_obs_wrist_images` | (T, 256, 256, 3) | float32 |
| `obs_robot_states` / `next_obs_robot_states` | (T, 8) | float32 |
| `actions` | (T, 7) | float64 |
| `rewards` | (T,) | float32 |
| `dones` | (T,) | bool |

和 eVTA0 README 的出入：README 写的是图像为 uint8，并且没有列出 `next_obs_*` 和 `*_robot_states`。实际 HDF5 中图像是 float32，这两类字段也存在。全部字段压缩方式都是 gzip。
组属性包括 `success`, `task_index`, `task_prompt`, `pre_srpo_aligned_terminal_reward`, `pre_vjepa2_terminal_reward`, `augmented_terminal_reward`, `success_min_distance` 等。完整列表见 `outputs/evta0/inspection.json`。

### 统计（`outputs/evta0/summary_stats.csv`）

| split | 成功 | 失败 | 成功轨迹长度 T（min/中位/max） | 失败轨迹长度 T |
|---|---|---|---|---|
| all | 33 | 17 | 89 / 98 / 210 | 全部 250 |
| train | 26 | 14 | 89 / 96 / 191 | 全部 250 |
| eval | 7 | 3 | 93 / 102 / 210 | 全部 250 |

逐轨迹明细见 `outputs/evta0/trajectory_stats.csv`。

### 标签来源与终止条件（12 项一致性检查，50/50 全部通过）

- **原始二值标签**：`attrs.success`，和 `pre_srpo_aligned_terminal_reward`、`pre_vjepa2_terminal_reward`、split CSV 的 `success`、`augmentation_report.json` 的 `original_terminal_reward` 完全一致，取值只有 0 或 1。
- **`rewards[-1]` 不是原始标签**：成功轨迹 = 1.0；失败轨迹被改写成软目标 `0.6*sigmoid(10*(0.5-normalized_distance))`，本任务失败轨迹的取值范围是 0.004–0.596。这是 eVTA0 用 V-JEPA2 + DBSCAN 做的数据增强（见 `augmentation_report.json` 的 `reward_mapping`）。**做失败预测时应该用 `attrs.success` 作为标签，不要用 `rewards[-1] > 0.5`。**
- **终止条件**：每条轨迹只有最后一帧 `dones=True`，非终止步 reward 全为 0。失败轨迹长度都是 250，说明失败都是**跑满 250 步截断**；成功轨迹在 89–210 步提前结束。
- **成功判定的来源**：eVTA0 代码（`evta0/augment.py: iter_rollouts`）在没有 `success` 属性时，用原始 `rewards[-1] > 0.5` 判定成功。原始 0/1 reward 来自采集时的 LIBERO 环境，但仓库和数据卡都**没有说明**用哪个策略采集，也没有给出最大步数的配置。RLinf 集成配置里用的是 pi0.5 SFT，但这**不能证明**数据就是 pi0.5 采集的。
- **动作尺度**：`actions` 的取值范围是 [-7.43, 5.14]，超出 LIBERO 的 `Box(-1,1)`。所以这些不是 SmolVLA/LeRobot 约定下的归一化动作，和 SmolVLA rollouts 做对比之前要先弄清楚。

### 示例图像

- 成功：`outputs/evta0/success_traj_0_frames.png`、`success_traj_0_main.gif`（T=92）
- 失败：`outputs/evta0/failure_traj_2_frames.png`、`failure_traj_2_main.gif`（T=250）

图像都按存储原样显示：主相机画面是正的；腕部相机画面里饼干盒上的文字看起来是镜像的。数据集没有写明图像方向约定。

<img src="outputs/evta0/success_traj_0_frames.png" width="900" alt="eVTA0 成功轨迹 traj_0">

<img src="outputs/evta0/failure_traj_2_frames.png" width="900" alt="eVTA0 失败轨迹 traj_2">

上面两张：eVTA0 盘子旁任务的成功轨迹 traj_0（92 步）和失败轨迹 traj_2（250 步截断）。每张上排主相机、下排腕部相机。

## 第 7 步：失败类型分类（不训练任何模型）

### 方法

`scripts/04_failure_taxonomy.py` 只用 HDF5 里的真实字段：`obs_robot_states`（末端 xyz、夹爪两指 qpos）和 `actions[:,6]`（夹爪开合指令）。参考量只用 **33 条成功轨迹**标定，全部写在 `outputs/failure_types/calibration.json` 里：
- 抓取高度：成功轨迹的中位抓取高度
- 目标区（盘子）：成功轨迹最终末端 xy 的中位数为中心，半径 = 最大偏差 + 3 cm，且高度 ≤ 成功轨迹最终高度最大值 + 3 cm
- 工作区：成功轨迹末端位置的包围盒，每边外扩 15 cm
- 空抓阈值：指宽 ≤ 3 mm（成功持握时最小 3.6 mm；看图确认的空抓为 1.0–2.6 mm）

所有阈值集中在脚本顶部的 `CFG` 中。

| 主类型 | 子类型 | 定义 |
|---|---|---|
| `grasp_failure` | `empty_close` | 在碗的高度附近合拢、而且合拢前手臂没有上升，手指之间却是空的（没对准） |
| | `no_committed_close` | 在碗上方徘徊、合拢中途放弃，始终没在碗的高度真正合拢；如果后来合拢，也是在空中 |
| `transport_failure` | `dropped` / `released_early` / `carried_away` | 稳定抓起了物体，但从未把它放低到目标区 |
| `place_failure` | `released_at_goal` | 在目标区松开了夹爪，但 LIBERO 的成功判定仍为假 |
| | `held_at_goal` | 拿着物体停在目标区直到超时，从未松开 |
| | `left_goal` | 拿着物体进入了目标区，又带着它离开 |

附加标记（可以和任何类型同时出现）：`out_of_workspace`（越出工作区）、`regrasp`（多次合拢）、`high_first_close`（第一次合拢比成功抓取高度高 ≥ 2 cm）。

### 结果（`outputs/failure_types/failure_types_final.csv`）

| 类型 | 条数 | 轨迹 |
|---|---|---|
| place_failure / released_at_goal | 8 | 3, 4, 8, 16, 28, 42, 43, 44 |
| grasp_failure / no_committed_close | 4 | 5, 26, 27, 39 |
| grasp_failure / empty_close | 3 | 2, 9, 37 |
| place_failure / held_at_goal | 1 | 35 |
| transport_failure / carried_away | 1 | 49 |

- 17 条失败中有 9 条带 `out_of_workspace` 标记：手臂在失败后期飞出工作区，最高到 z = 2.1 m。
- **在目标区松手的 8 条**：看放大图，碗都**歪斜地搭在盘沿上**，或者被拉下了盘子。这是看图得出的判断；数据里没有物体位姿，无法从状态上确认 `check_success` 为什么是假。
- **与人工核对的一致性**：类型 17/17，子类型 17/17。但人工标注（`data/labels/failure_types_manual.csv`）由 Claude 看 10 帧关键帧和放大图完成，而且规则是在看过这些图之后迭代修正的（共 3 轮：加入平台期条件、目标区高度条件、合拢起点与上升量条件）。所以这个一致率**只说明规则复现了人工判断，不是在新数据上的准确率**。建议你抽查 `outputs/failure_types/sheets/*.png`。
- **反向检查**：33 条成功轨迹中，33 条被识别出稳定持握、33 条被识别出“持物到达目标区”，0 条越出工作区。

<img src="outputs/failure_types/sheets/traj_2.png" width="900" alt="eVTA0 traj_2 的规则分类图">

上图：04 给每条失败出的核对图（这里是 traj_2，判为 grasp_failure / empty_close）。上两排是主相机和腕部相机，下面的曲线是指宽（×10）、手的高度减成功抓取高度、到目标区（盘子）中心的水平距离，灰色是夹爪合拢指令。第 80–90 步之间合拢，指宽降到接近 0，说明手指之间是空的。

### 对后续训练的影响（已核实的差异）

| 项 | eVTA0（本任务） | SmolVLA + LeRobot（源码 `main@d490e47`） |
|---|---|---|
| 采集策略 | 未公开 | `lerobot/smolvla_libero` |
| 最大步数 | 250（失败都在 250 步截断） | `TASK_SUITE_MAX_STEPS["libero_spatial"] = 280` |
| 图像 | 256×256，float32 [0,1] | 默认 360×360 uint8，代码里旋转 180° |
| 动作范围 | [-7.43, 5.14] | `Box(-1, 1, (7,))` |
| 状态 | 8 维（末端位置、轴角、夹爪 qpos） | 8 维，定义相同 |
| 成功判定 | 原始 0/1，来自采集时的环境 | `env.check_success()`，成功即终止 |

本任务只有 50 条轨迹（33 成功 / 17 失败），而且失败类型最多的一类也只有 8 条。直接拿它训练 CNN+MLP 或 CNN+GRU 的多类失败分类，样本量太小。

## 第 8–10 步：SmolVLA 50 条批量运行、失败分类、实验 3（无扰动）

全部在 Rivanna（`udc-an28-18`，RTX 3090，课程账户 `cs6501-cbx8wm-bas`）上跑。模型是冻结的 `lerobot/smolvla_libero`（revision `a24f1f38`），任务是盘子旁（libero_spatial 任务 8），成功与否全部由 LIBERO 自己的 `check_success` 判定，没有改过。

### 怎么跑

```bash
# 在 GPU 作业里跑。Rivanna 上从登录节点放到节点上：setsid nohup srun --jobid=<作业号> --overlap bash ... > <日志> 2>&1 < /dev/null &
bash scripts/07_run_smolvla_batch.sh                     # 50 条，seed 1000；检查点默认设置（每 50 步查询一次模型）
N_ACTION_STEPS=10 bash scripts/07_run_smolvla_batch.sh   # 实验 3 的 B 组：每执行 10 步就重新查询一次
python scripts/08_smolvla_failure_types.py --run-dir outputs/smolvla_batch_<…> --review data/labels/<…>_review.csv
python scripts/09_compare_batches.py --ref outputs/smolvla_batch_20261126_034050 --runs outputs/smolvla_batch_nas*_… --out outputs/exp2_no_disturbance
```

- **07**（`07_run_smolvla_batch.sh`）：参数和 02 完全相同，只是 `--eval.n_episodes=50`，并通过 07a 启动 `lerobot-eval`。第 k 条用 LIBERO 的第 k 个初始状态（这个任务一共 50 个）和 seed 1000+k，所以第 0 条和 02 的单次运行是同一个场景，每一组实验也都用同样的 50 个场景。设置 `N_ACTION_STEPS` 时加上 `--policy.n_action_steps=N`，输出目录名里带 `nasN_`。
- **07a**（`07a_eval_one_recording_per_episode.py`）：绕开 LeRobot 0.7.1 的一个录制问题。`rollout()` 每一批都在同一个文件夹新建 LeRobotDataset（`lerobot_eval.py:240-257`），而建数据集时用的是 `mkdir(exist_ok=False)`（`dataset_metadata.py:842`）。所以开着 `--eval.recording=true` 跑多于一批，第二批就会报 `FileExistsError`。07a 只做一件事：让每条 episode 录进自己的 `episode_XXX/` 文件夹。策略、环境、初始状态、seed、步数上限、成功判定和 `eval_info.json` 都还是 `lerobot-eval` 自己的。它还会每条打印一行 `[episode] {...}`，并数出这一条调用了几次模型（只包一层计数，不改输入输出）。
- **07b**（`07b_summarize_batch.py`）：汇总并做 11 项检查，结果写在 `batch_summary.json` 的 `checks` 里。检查内容：每条都录到了；逐条核对录制的帧数、成功标记和视频帧数与 `eval_info.json` 一致；seed = 1000 + 编号；50 个初始画面互不相同；第 0 条的第一帧和 02 单次运行的第一帧逐像素相同；失败率区间 = 100 − LeRobot 给的成功率区间；有调用计数时，逐条核对模型调用次数 = ceil(步数 / n_action_steps)。另外出两张总览图（每条的第一帧和最后一帧，失败的加红框），并给每条失败出一张 6 个时刻的图（`failures/`）。
- **08**（`08_smolvla_failure_types.py`）：失败分类，见下文。
- **09**（`09_compare_batches.py`）：把几组放在一起比，见下文。

### 基线：检查点默认设置，25/50 成功

`outputs/smolvla_batch_20261126_034050/`，日志 `reports/batch50_udc-an28-18.log`。

- **成功 25/50（50%，95% CI 36.6–63.4%）**。成功的平均 107 步（中位 96），25 条失败**全部跑满 280 步超时**。07b 的 11 项检查全部通过。这一组跑的时候 07a 还没有调用计数，平均 4.18 次调用是按步数算出来的。
- **这个成功率比 SmolVLA 论文低，原因已经查清，不是装错了。** 这个检查点的 `config.json` 里 `chunk_size = 50`、`n_action_steps = 50`：模型一次预测 50 步动作，然后不看画面、闭着眼把 50 步全部执行完，才再看一次。一条 280 步的 episode 最多只查询 6 次模型。论文（arXiv 2506.01844）的仿真评测是每执行一步就重新预测，LIBERO-Spatial 报的是 90%（每个任务 10 次）。论文表 13 的消融（从头训练的模型，LIBERO 四个套件平均）也显示：每次执行 1 / 10 / 30 / 50 步，平均成功率是 80.3 / 82.8 / 70.8 / 51.8%。检查点的版本、图像方向和相机对应关系（rename_map）都核对过，和 LeRobot 文档一致。
- `n_action_steps` 只决定"执行几步再看一次"，不改模型权重，也不改成功判定。这正是实验 3 要比的量，所以基线顺便成了实验 3 的参考组。

<img src="outputs/smolvla_batch_20261126_034050/sheet_last_frames.jpg" width="900" alt="检查点默认设置 50 条的最后一帧">

上图：这 50 条每条的最后一帧（07b 生成）。绿框成功、红框失败，标签是"编号 成败 步数"，失败的都是 280 步。

### 失败分类（08：状态规则 + 看图复核）

**方法**

- 08 直接复用 04 的 `calibrate` / `features` / `classify`，一行没改。LeRobot 录制的 `observation.state` 和 eVTA0 的排列相同（`lerobot/sim/integrations/libero.py` 里拼成：末端位置 3 维、轴角 3 维、两指 qpos 2 维）。`action[:,6]` 是夹爪指令，+1 合、−1 开；从录像核对过，指令变号后指宽随之变化。参考量（抓取高度、盘子区域、工作区）只用**同一组里成功的 episode** 标定，不看失败的。
- 四类的判定顺序和 06 相同：没有"稳定抬起的持握" → Missed Grasp（没抓到碗）；持握后在盘子区域张开夹爪 → Wrong Placement（放错位置）；持握在别处结束 → Dropped Object（掉落）；其他 → Other/Unclear。Timeout 单独统计。
- 和 06 的差别：06 还在腕部图像里追踪碗沿，确认碗确实跟着夹爪走。这一步的像素阈值是按 eVTA0 的 256 px 图像定的，没有搬到 360 px 的 SmolVLA 录像上。所以 08 的"持握"只看状态，**分不出夹住的是碗还是别的东西**。
- 为了补上这一点，每组失败都由 Claude 先**看 07b 的失败图、在运行 08 之前**独立标一遍（`data/labels/<运行>_review.csv`）。两者不一致的，用 `08 --frames` 出更密的帧（每帧标出指宽、夹爪指令、手的高度）再判一次，结论写在同一个 CSV 的 `adjudicated_category` / `adjudication_note` 里。看图标注都**还需要第二个人复核**。

**结果**

| 组 | 失败数 | 没抓到碗 | 掉落 | 放错位置 | 其他 | 状态规则与看图一致 |
|---|---:|---:|---:|---:|---:|---|
| 基线（每 50 步） | 25 | 12 | 0 | 13 | 0 | 23/25 |
| A 组（每 5 步） | 7 | 5 | 0 | 2 | 0 | 6/7 |
| B 组（每 10 步） | 9 | 5 | 0 | 4 | 0 | 9/9 |
| C 组（每 20 步） | 12 | 6 | 0 | 6 | 0 | 10/12 |
| 合计 | 53 | 28 | 0 | 25 | 0 | 48/53 |

- **五条不一致**（`failure_types_frames/` 里有加密的帧图）：
  - 基线第 39 条：规则判"掉落"。加密帧显示，手指夹住的是**盘子边**（指宽 1.6–1.9 cm），把盘子抬起约 8 cm 后盘子滑落，碗从来没有在两指之间。所以最终是 Missed Grasp。这正是"只看状态分不出夹的是什么"的例子。
  - 基线第 44 条：看图初判 Other/Unclear，因为超时时碗被夹在空中。加密帧显示，第 111 步时碗在盘子边上，夹爪指令变成 −1，接下来 10 步指宽从 0.8 cm 张到 7.2 cm，碗被放下；之后模型又把碗夹起来。按组里的定义，这算 Wrong Placement。
  - A 组第 29 条、C 组第 29 条：看图初判 Other/Unclear（6 帧里看不出夹爪开没开）。加密帧显示，碗被捏着边放到盘子右沿上，夹爪分别在第 144 步、第 103 步张开（指宽张到 7.7 cm / 7.9 cm），碗一直搭在盘沿上直到超时。最终都是 Wrong Placement，与规则一致。
  - C 组第 33 条：规则判"掉落"。加密帧显示，第 160–194 步手指捏住的是**盘子边**，把盘子抬起、倾斜，第 194 步张开后盘子落回原处；碗从没在两指之间。和基线第 39 条同一种情况，最终是 Missed Grasp。
- 另外抽查了两条一致的（基线第 4、11 条）。这两条的 `final_holding` 为真，原因分别是最后手指捏住了盘沿、最后夹爪正在合拢，不影响分类。

<img src="outputs/smolvla_batch_20261126_034050/failure_types_frames/episode_039.jpg" width="900" alt="基线第 39 条的加密帧">

上图：基线第 39 条的加密帧（`08 --frames`，每帧标出指宽 w、夹爪指令 C/O、手相对成功抓取的高度 dz）。手指夹住的是盘子边，规则只看状态判成"掉落"，看图改判为"没抓到碗"。两类失败各一条的 6 个时刻图见上面"结果总览"。
- **放错位置**的 25 条（四组合计），碗都是被搬到盘子上方后松开：24 条在第 93–119 步松开，A 组第 29 条在第 144 步。结果碗搭在盘沿上或落在盘子旁边。**没抓到碗**的 28 条，第一次合拢都在第 46–53 步，手指在第 60–75 步合到底时中间是空的，之后大多在盘子上方徘徊到超时；其中好几条（如 C 组第 2、33、43、46 条）中途捏起过盘子边。
- **有 6 个场景四组全都失败**，而且每组的失败类型都一样：第 2、4、33、46、47 个场景都是没抓到碗，第 29 个场景都是放错位置。重新查询得再勤也救不回这几个场景。四组合计有 28 个场景至少失败过一次。

### 实验 3（无扰动）：每隔几步重新查询一次模型

> 11-27 起，实验 3 的主表是"第 16–17 步"里同一块 A40 上的五组。这一节的 3090 结果作为补充：A、B、C 三组是在 3090 上同时跑的。

team_plan 的设计是 A 每 5 步、B 每 10 步、C 每 20 步、D 由风险决定，每组 30 次。这里每组跑了 **50 次**，这样每组都用同样的 50 个初始场景（第 0–49 个），可以逐个场景配对比较。D 组用到实验 1 的预测器，放在后面的"第 15 步"；"碗移动 3 cm"的扰动条件还没做。

结果（`outputs/exp2_no_disturbance/comparison.md`，09 生成；日志 `reports/batch_nas_10_5_20_udc-an28-18.log`）：

| 每多少步重新查询 SmolVLA (n_action_steps) | 成功 | 成功率 (95% CI) | 平均步数（全部 / 成功） | 每条平均秒数 | 每条平均 VLA 调用 | 与参考配对 b / c, p | 没抓到碗 | 掉落 | 放错位置 | 其他 |
|---|---|---|---|---|---|---|---|---|---|---|
| 5（A 组） | 43/50 | 86.0% (73.8-93.0) | 122.1 / 96.4 | 19.2 | 24.76 | 1 / 19, p=4e-05 | 5 | 0 | 2 | 0 |
| 10（B 组） | 41/50 | 82.0% (69.2-90.2) | 128.7 / 95.5 | 16.6 | 13.26 | 2 / 18, p=0.0004 | 5 | 0 | 4 | 0 |
| 20（C 组） | 38/50 | 76.0% (62.6-85.7) | 140.0 / 95.7 | 17.9 | 7.26 | 2 / 15, p=0.0023 | 6 | 0 | 6 | 0 |
| 50（检查点默认，参考） | 25/50 | 50.0% (36.6-63.4) | 193.6 / 107.2 | 19.2 | 4.18* | 参考 | 12 | 0 | 13 | 0 |

b = 参考成功、这一组失败的场景数；c = 参考失败、这一组成功的场景数；p = 精确 McNemar 检验（双侧）。* = 这组跑的时候 07a 还没有计数，按 ceil(步数 / n_action_steps) 算。A、B、C 组的调用次数是 07a 数出来的，并且 07b 逐条核对过等于 ceil(步数 / n_action_steps)。

- **三组都明显好于检查点默认设置**（p 从 4e-05 到 0.0023），而且是单调的：查询越勤，成功率越高（86% → 82% → 76% → 50%），模型调用也越多（24.8 → 13.3 → 7.3 → 4.2 次）。这和 SmolVLA 论文表 13 的趋势一致。
- **A、B、C 三组之间的差别不显著**（同样的逐场景配对检验，按 batch_episodes.csv 手算）：A 对 C 是 5 / 0，p = 0.062；A 对 B 是 2 / 0，p = 0.5；B 对 C 是 5 / 2，p = 0.45。每组 50 个场景，不足以区分 76% 和 86%。
- 成功的 episode 在各组里都只要 93–96 步（中位数）。差别几乎全部来自失败的 episode 少了，而失败的仍然全部跑满 280 步超时。
- "每条平均秒数"不能拿来比速度：A、B、C 三组是在同一块 3090 上**同时**跑的，互相抢 GPU 和 CPU。
- 失败类型：四组都只有"没抓到碗"和"放错位置"两类。重新查询主要救回的是"放错位置"（13 → 2–6），"没抓到碗"只从 12 降到 5–6。四组都失败的 6 个场景见上一节。

## 第 11–14 步：实验 1（失败预测）

2026-11-26 起，失败预测器（只训练预测器，SmolVLA 本身仍然冻结）由用户和 Claude 承担全部分工。主结果在 Rivanna 上已有的 RTX 3090 作业里训练和评估。同时用课程账户排队了一个 A40 作业（`sbatch -A cs6501-cbx8wm-bas -p gpu --gres=gpu:a40:1`），当晚 19:11 排到（`udc-ba06-35`），之后的信号 A 组重跑、在信号运行上的评估和实验 3 D 组都在 A40 上做。

### 图像方向核对（`10_check_image_domain.py`，已完成）

预测器用 eVTA0 的图像训练（HDF5，float32，256×256），在我们的 SmolVLA 录像上测试（LeRobot mp4，360×360）。为了不靠猜，10 把 SmolVLA 50 条的第一帧缩到 256×256，按 8 种方式（原样 / 旋转 180° / 左右翻 / 上下翻，各分 RGB 和 BGR）和盘子旁任务 eVTA0 50 条的第一帧逐一比，取每帧最接近的一条。

| 相机 | 最接近的方式 | 中位差（0–255） | 最大差 | 次优方式 | 次优中位差 | 平均颜色 SmolVLA / eVTA0 |
|---|---|---|---|---|---|---|
| 主相机 | 原样 RGB | 4.2 | 6.3 | 原样 BGR | 14.6 | (126.6, 118.1, 109.0) / (128.3, 119.9, 111.0) |
| 腕部相机 | 原样 RGB | 5.5 | 7.9 | 原样 BGR | 18.5 | (137.5, 126.8, 116.6) / (139.5, 129.0, 118.4) |

结论：OpenCV 解出的 SmolVLA 帧转成 RGB 后，不用旋转或翻转，就和 eVTA0 一致。旋转和翻转的方案差 40–80。图见 `outputs/image_domain_check/compare.jpg`：

<img src="outputs/image_domain_check/compare.jpg" width="720" alt="SmolVLA 与 eVTA0 第一帧对比">

上图：上排主相机、下排腕部相机。从左到右是 SmolVLA 第 0 条录下的原样、按选中的方式（原样 RGB）处理后、最接近的 eVTA0 帧（traj_42 第 0 步）、两者之差放大 3 倍。

### 训练数据（已下载）

`bash scripts/download_evta0.sh spatial` 把 LIBERO-Spatial 全部 10 个任务下载到 Rivanna 的 `/scratch/sdr3dd/evta0/libero_spatial/`（23.7 GB，不进 git）。10 个文件的 SHA256 都和 Hugging Face 上的一致，日志见 `reports/evta0_spatial_download_udc-an28-18.log`。按 `libero_trajectory_split.csv`，训练集 400 条（257 成功 / 143 失败），验证集 100 条（65 / 35）。

### 方法

- **特征**（`11_extract_features.py`）：每一步的主相机和腕部相机图像，各过一遍冻结的 ImageNet ResNet-18（去掉分类层），得到 512 维向量，再加上 8 维机器人状态，共 1032 维。eVTA0 和 SmolVLA 录像用完全相同的预处理。全量提取：eVTA0 500 条 79,542 步（2 个进程 449 秒）；SmolVLA 4 组 200 条 29,218 步（参考组 9,679、A 组 6,106、B 组 6,435、C 组 6,998），每组都核对了帧数、状态行数和步数一致。特征存在 `/scratch`，不进 git。
- **预测器**（`12_train_predictors.py`）：MLP（只看当前一帧）和 GRU（看到当前为止的整段），在 eVTA0 训练集（10 个任务，400 条）上训练，每种 5 个随机种子，每个种子 40 个 epoch。每一步的标签就是这条轨迹最后是否失败；按类别和轨迹长度加权，失败和成功、长轨迹和短轨迹的权重相同。SmolVLA 的录像**不参与训练和选 epoch**。
  - 11-29 补了第三种：因果 Transformer（`--methods tf`；计划开始前写在 `docs/plan_2026-11-29_exp1_tf.md`）。它和 GRU 一样看到当前为止的整段：每步输入先投影到 128 维，加上可学习的位置编码，过 2 层、4 个头的 TransformerEncoder，用因果掩码保证第 t 步只看第 0..t 步。
  - 结构就是实验 2（第 22 步）里的 cnn_tf，事先定好，没有调参；代码只留一份（`TFHead` 移到 12，23 改用这一份，本地核对过同一种子下参数和输出都相同）。训练配方、选 epoch 和阈值都和 MLP / GRU 完全相同。
- **选 epoch**：第一版（v1）按 eVTA0 验证集上整条的 AUROC 选。结果发现 eVTA0 验证集上整条 AUROC 每个 epoch 都在 0.98 以上（最好的 epoch 到 0.999–1.000），按步数报警也是 1.0（失败都跑满 250 步，成功的早早结束）。这个指标已经饱和，epoch 之间只差千分之几，反映不出谁更能提前预测。所以第二版（v2，主结果）改成按验证集上第 20、40、60、80 步 AUROC 的平均选。v1 的结果照样保留，没有按测试结果挑版本。
- **报警阈值，两种协议**：都要求"选阈值用的成功轨迹里报警的不超过 10%"，区别是用哪些成功轨迹：
  - **eVTA0**：在 eVTA0 验证集上选，不用 SmolVLA 的任何数据；
  - **CV**：在同一组 SmolVLA 里，按 episode 编号奇偶分两半，用另一半里成功的 episode 选（用到了另一半的成败结果），相当于"部署前先在目标策略上跑几十条、校准一次阈值"。4 组合计那一行用的是各组各自选出的阈值，不重新选。
- **对照**：按已走步数报警（p_t = t / 280）。两个数据集里失败都跑到步数上限，成功的早早结束，所以"还没结束"本身就能在后期预测失败。学出来的预测器只有比它报得早，才有用。
- **免训练信号**：SmolVLA 每次预测动作时，从同一观测再多采 8 条动作（换新的噪声），记录它们的分散程度。实际执行的仍是原来那条，随机数状态采样前保存、采样后恢复。原本以为这样每条 episode 会和不开信号时完全一样（2 条冒烟测试确实相同，`reports/signal_smoke_udc-an28-18.log`），但正式跑完发现不成立，见下面"免训练信号"一节。所以信号运行的成败和失败类型都用它**自己**的结果（07 的成败 + 08 的自动分类），学出来的预测器也在同样这几组运行上重新评估，两者用的是同一批 episode、同一套标签。
- **指标**（team_plan 第 5 节）：AUROC（按整条，以及在第 20–280 步各时刻：第 t 步的分数取前 t 步里的最大值）、阈值下的准确率 / 精确率 / 召回率 / 误报率、预警提前量 Δt = t_fail − t_warn（t_warn 是分数第一次超过阈值的步；t_fail 来自 08：没抓到碗取手指第一次合空的时刻，放错位置取第一次松开的时刻）、每步推理时间（同一块 GPU，含图像预处理）。按失败类型的统计由 `14_exp1_by_failure_type.py` 生成。

### 结果：学出来的预测器（`outputs/exp1_predictors_v2/`，日志 `reports/exp1_train_v2b_udc-an28-18.log`；Transformer 在 `outputs/exp1_predictors_v2_tf/`，日志 `reports/exp1_tf_main_udc-an28-18.log`）

测试集是实验 3 的 4 组 SmolVLA 运行，共 200 条、53 条失败（没抓到碗 28、放错位置 25）。下面都是 4 组合计；± 是 5 个种子之间的标准差。各组分别的数字见 `summary.md`。

Transformer 是 11-29 在同一块 3090（作业 23618178，`udc-an28-18`，课程账户）上补训的。同一个进程里 MLP / GRU 也按原设置重训了一遍，用来核对复现：主结果和两个对照版本里，MLP / GRU / 按步数的每步分数和已提交的完全相同（每个版本 29,218 步，0 个值不同；`outputs/exp1_predictors_v2_tf/reproduction_check.txt`）。所以下面 MLP / GRU 的数字不变，只加 Transformer 一行。

**不设阈值（AUROC）：**

| 方法 | 整条 AUROC | 第 20–80 步平均 | @20 | @40 | @60 | @80 | @100 | @150 |
|---|---|---|---|---|---|---|---|---|
| 按步数（对照） | 1.00 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.92 | 0.98 |
| MLP | 0.98±0.01 | 0.70±0.01 | 0.68 | 0.67 | 0.72 | 0.73 | 0.75 | 0.86 |
| GRU | 0.90±0.03 | 0.70±0.00 | 0.69 | 0.68 | 0.71 | 0.72 | 0.73 | 0.77 |
| Transformer（11-29） | 0.90±0.08 | 0.72±0.01 | 0.66 | 0.70 | 0.75 | 0.76 | 0.77 | 0.84 |

各组的"第 20–80 步平均"：MLP 0.64–0.84，GRU 0.63–0.84，Transformer 0.62–0.82（都是 A 组最高，C 组最低）。eVTA0 验证集上同一指标是 MLP 0.96、GRU 0.95、Transformer 0.95，换到 SmolVLA 上明显变差。

**设阈值：**

| 阈值 | 方法 | 准确率 | 精确率 | 召回率 | 误报率 | 失败上第一次报警（中位步） | Δt 中位数（步） | 在失败前报警的比例 |
|---|---|---|---|---|---|---|---|---|
| eVTA0 | 按步数 | 0.96 | 0.88 | 1.00 | 0.05 | 134 | −61 | 0.02 |
| eVTA0 | MLP | 0.62±0.20 | 0.45±0.14 | 0.99 | **0.51±0.27** | 22 | 47 | 0.76 |
| eVTA0 | GRU | 0.34±0.04 | 0.28±0.01 | 0.99 | **0.90±0.05** | 4 | 65 | 0.95 |
| eVTA0 | Transformer | 0.55±0.15 | 0.39±0.10 | 0.98 | **0.60±0.20** | 18 | 50 | 0.82 |
| CV | 按步数 | 0.94 | 0.83 | 1.00 | 0.07 | 101 | −34 | 0.11 |
| CV | MLP | 0.87±0.01 | 0.70±0.02 | 0.90±0.02 | 0.14±0.01 | 76 | −2 | 0.50 |
| CV | GRU | 0.81±0.03 | 0.61±0.05 | 0.75±0.06 | 0.18±0.02 | 51 | 16 | 0.66 |
| CV | Transformer | 0.83±0.07 | 0.66±0.11 | 0.74±0.14 | 0.14±0.05 | 51 | 15 | 0.68 |

**按失败类型（CV 阈值，`by_failure_type/by_failure_type.md`）：**

| 方法 | 类别 | 条数 | 报了警的比例 | 第一次报警（中位步） | 失败时刻（中位步） | Δt 中位数 | 在失败前报警的比例 |
|---|---|---|---|---|---|---|---|
| MLP | 没抓到碗 | 28 | 1.00 | 30 | 64 | +33 | 0.79 |
| MLP | 放错位置 | 25 | 0.79 | 155 | 100 | −54 | 0.08 |
| GRU | 没抓到碗 | 28 | 1.00 | 40 | 64 | +25 | 0.91 |
| GRU | 放错位置 | 25 | 0.48 | 181 | 100 | −82 | 0.09 |
| Transformer | 没抓到碗 | 28 | 0.98 | 41 | 64 | +23 | 0.85 |
| Transformer | 放错位置 | 25 | 0.47 | 120 | 100 | −12 | 0.33 |
| 按步数 | 没抓到碗 | 28 | 1.00 | 101 | 64 | −39 | 0.00 |
| 按步数 | 放错位置 | 25 | 1.00 | 101 | 100 | −2 | 0.24 |

成功的 147 条里误报的比例：MLP 0.14、GRU 0.18、Transformer 0.14、按步数 0.07（MLP 和 GRU 的误报中位出现在第 38 步，Transformer 在第 45 步，也就是靠近碗、准备抓的时候）。Transformer 的"放错位置"两格在重跑时变化很大，见下面"怎么读"。

**两个对照版本（同样 5 个种子，结果也都提交了）：**

| 版本 | MLP 第 20–80 步 AUROC | GRU 第 20–80 步 AUROC | MLP（CV）准确率 / 召回率 / 误报率 | GRU（CV）准确率 / 召回率 / 误报率 | MLP 没抓到碗：报警步 / Δt / 失败前比例 |
|---|---|---|---|---|---|
| v2 主结果（10 个任务） | 0.70 | 0.70 | 0.87 / 0.90 / 0.14 | 0.81 / 0.75 / 0.18 | 30 / +33 / 0.79 |
| v1 选 epoch 按整条 AUROC（`exp1_predictors_v2_select_final/`；和第一次跑的 `exp1_predictors/` 比，29,218 步里只有 346 步的分数在第 4 位小数上差 1，是 GPU 浮点误差） | 0.71 | 0.69 | 0.87 / 0.90 / 0.15 | 0.87 / 0.87 / 0.13 | 36 / +27 / 0.79 |
| 去掉"盘子旁"任务的 eVTA0 数据，只用另外 9 个任务（`exp1_predictors_v2_no_target_task/`） | 0.68 | 0.62 | 0.90 / 0.92 / 0.10 | 0.84 / 0.72 / 0.11 | 54 / +9 / 0.71 |

**Transformer 在同样三个版本上（11-29，`exp1_predictors_v2_tf*/`）：** 最后一行是主结果设置下只重训 Transformer 的第二次运行，只用来看运行之间的波动，不替换第一次（计划里事先写明）。这一行的按失败类型是事后在本地跑 14 得到的，计划里没有事先写（补记在计划文件里）。

| 版本 | Transformer 第 20–80 步 AUROC | Transformer（CV）准确率 / 召回率 / 误报率 | 没抓到碗：报警步 / Δt / 失败前比例 | 放错位置：报警比例 / Δt |
|---|---|---|---|---|
| v2 主结果（`exp1_predictors_v2_tf/`） | 0.72 | 0.83 / 0.74 / 0.14 | 41 / +23 / 0.85 | 0.47 / −12 |
| v1 选 epoch 按整条 AUROC（`exp1_predictors_v2_tf_select_final/`） | 0.72 | 0.88 / 0.90 / 0.12 | 40 / +24 / 0.85 | 0.79 / −56 |
| 去掉"盘子旁"任务（`exp1_predictors_v2_tf_no_target_task/`） | 0.64 | 0.88 / 0.83 / 0.11 | 56 / +8 / 0.65 | 0.65 / −67 |
| 主结果设置再跑一次（`exp1_predictors_v2_tf_rerun/`） | 0.72 | 0.83 / 0.76 / 0.14 | 36 / +27 / 0.91 | 0.50 / −56 |

**图**（`outputs/exp1_predictors_v2_tf/`，和上面的表是同一批结果；四种方法都在图里，time 是按步数报警，tf 是 Transformer）：

<img src="outputs/exp1_predictors_v2_tf/auroc_vs_step.png" width="900" alt="AUROC 随步数变化">

<img src="outputs/exp1_predictors_v2_tf/risk_curves.png" width="900" alt="成功和失败 episode 的平均风险曲线">

<img src="outputs/exp1_predictors_v2_tf/lead_time.png" width="760" alt="报警提前量">

- 第一张：每组和合计的 AUROC 随步数变化。小图依次是参考组（每 50 步查询）、B 组（`nas10`）、C 组（`nas20`）、A 组（`nas5`）、4 组合计。
- 第二张：种子 0 的平均风险随步数变化，虚线是成功的 episode，实线是失败的。成功的 episode 在靠近碗的时候（约第 30–50 步）风险也会升高。
- 第三张：种子 0 的提前量（失败时刻减第一次报警时刻，正数是提前），只算报了警的失败。左边是 eVTA0 上选的阈值，右边是 CV 阈值。

对照（同样三个版本，CV，来自已提交的 `exp1_predictors_v2*/by_failure_type/`）：放错位置的报警比例 / Δt，MLP 是 0.79 / −54、0.79 / −56、0.84 / −52，GRU 是 0.48 / −82、0.74 / −70、0.41 / −59；MLP / GRU 的其他数字见上一张表。

每步推理时间（3090，中位数）：两路 ResNet-18 共 2.6–2.9 ms，MLP 头 0.2 ms，GRU 头 0.3–0.4 ms，合计约 3 ms。这块 GPU 当时同时在跑 SmolVLA 的信号实验，只能看数量级。11-29 补 Transformer 时，这块 3090 上没有别的任务（开始时显存占用 20 MiB、利用率 0%），三种小头在同一个进程里测，5 次运行（重跑只有 Transformer，所以 MLP / GRU 是 4 次）的中位数分别是：两路 ResNet-18 2.68–2.71 ms，MLP 头 0.20 ms，GRU 头 0.27 ms，Transformer 头 1.07–1.10 ms，Transformer 合计 3.76–3.79 ms。Transformer 头的计时是对 280 步（步数上限）的整段历史做一次完整前向，不用 KV 缓存，取最后一步的输出，是最坏情况；GRU 头只算一步递推。

Transformer 的运行命令（在 3090 作业里依次跑 4 个版本、每个后面接 14 的完整脚本是 `reports/exp1_tf_run_udc-an28-18.sh`，重跑是 `reports/exp1_tf_rerun_udc-an28-18.sh`）：

```bash
python scripts/12_train_predictors.py --methods mlp,gru,tf --features /scratch/sdr3dd/vla_features \
  --out outputs/exp1_predictors_v2_tf --ckpt /scratch/sdr3dd/vla_predictors_v2_tf
python scripts/14_exp1_by_failure_type.py --pred outputs/exp1_predictors_v2_tf --out outputs/exp1_predictors_v2_tf/by_failure_type
# 两个对照版本另加 --select final 或 --exclude-task next_to_the_plate；信号运行版用 --features /scratch/sdr3dd/vla_features_sig8，14 另加 --signal outputs/exp1_signal
```

**怎么读：**

- **整条 AUROC 高，不代表能提前预测。** 成功的 episode 中位只要 93–96 步，失败的全部跑满 280 步，所以只要过了第 100 步还没结束，基本就是失败。按步数的对照在第 100 步 AUROC 就到 0.92，整条是 1.00。MLP 整条 0.98 主要也来自这一点。真正能比较的是前 80 步：按步数在这一段是 0.50（没有信息），预测器是 0.70 左右。
- **阈值不能直接从 eVTA0 搬过来。** 在 eVTA0 验证集上定的阈值，那里误报 9%；搬到 SmolVLA 上，MLP 误报 51%、GRU 90%，GRU 基本一开局就报警。用 SmolVLA 自己的一半成功 episode 校准后（CV），MLP 误报降到 14%、召回 90%。也就是说，换一个策略用之前，需要先在这个策略上跑一些 episode 校准阈值。
- **能提前预警的是"没抓到碗"，不是"放错位置"。** MLP 对没抓到碗的 28 条全部报了警，中位在第 30 步，比手指合空（中位第 64 步）早 33 步，79% 在合空之前；按步数要到第 101 步才报。放错位置正好相反：MLP 中位到第 155 步才报，那时碗已经松开 50 多步了，只有 8% 在松开前报警；GRU 有一半根本没报。所以合计一行的 Δt 中位数接近 0（MLP −2），是这两类拉扯的结果。
- **目标任务的 eVTA0 数据帮助很大。** 只用另外 9 个任务训练时，前 80 步 AUROC MLP 从 0.70 降到 0.68，GRU 从 0.70 降到 0.62，没抓到碗的报警从第 30 步推迟到第 54 步，提前量从 33 步缩到 9 步。要注意：10 的图像核对里，SmolVLA 50 个初始画面各自最接近的 eVTA0 画面有 49 个互不相同，中位差只有 4.2/255，所以 eVTA0 这个任务的 50 条**很可能用的就是同一组 50 个初始场景**（顺序不同）。eVTA0 没有记录初始状态编号，无法逐条确认。因此主结果里预测器"见过"测试场景（但没见过 SmolVLA 在这些场景上的表现），去掉目标任务的那一版才是更干净的泛化测试。
- **选 epoch 的两种方法结果差不多**（MLP 0.70 对 0.71），说明 v1 的问题没有影响结论。MLP 和 GRU 前 80 步一样好，后期 MLP 更好、误报更少。
- **Transformer（11-29 补）和 MLP / GRU 差不多，没有更好。**
  - 前 80 步 0.72，MLP / GRU 都是 0.70。这 0.02 和种子之间的差（±0.01）、两次运行之间的差（见下）同一量级，也没做统计检验（MLP 和 GRU 之间同样没做），不能说 Transformer 更好。事先的预期是"差不多或略差"：实验 2（第 22 步）里 cnn_tf 0.728、cnn_mlp 0.760。
  - 设阈值以后不如 MLP：CV 下误报同样是 14%，召回只有 0.74（MLP 0.90）。"没抓到碗"中位第 41 步报警、提前 23 步，和 GRU（第 40 步、+25）接近，比 MLP（第 30 步、+33）晚。
  - "放错位置"仍然多半是事后才报。第一次运行报了 47%、Δt 中位 −12，看着比 MLP / GRU 早；但同样设置重跑一次就变成 50%、−56，这一类在运行之间不稳定，不能当成 Transformer 的优点。
  - 其余规律和 MLP / GRU 一样：eVTA0 阈值直接搬过来误报 60%（MLP 51%、GRU 90%），需要先在目标策略上校准；去掉目标任务后前 80 步降到 0.64（MLP 0.68、GRU 0.62）；选 epoch 按整条 AUROC 时也是 0.72。
  - **在 GPU 上训练不是逐位可复现的。** 同样的设置跑两次，MLP / GRU 每个值都相同，Transformer 选中的 epoch 却不同（第一次 11 / 33 / 29 / 38 / 27，重跑 11 / 29 / 21 / 31 / 22）。种子 0 两次都选第 11 轮，每步分数仍然平均差 0.006（最大 0.12）；其他种子平均差 0.04–0.11。合计指标变化不大：前 80 步 0.716 → 0.717，整条 0.902 → 0.905，CV 召回 0.740 → 0.758、误报 0.139 → 0.140。两次用的是同一个 eVTA0 特征文件；信号运行版那个目录里的 eVTA0 文件也只是指向它的符号链接（SHA-256 相同），那一版的 Transformer 又选出了另一组 epoch（24 / 29 / 33 / 34 / 29）。所以差别不是输入不同造成的，可能是 GPU 上某些算子的反向传播不保证确定（比如位置编码的 embedding），这一点没有单独验证。表里报的是第一次运行，没有在两次之间挑。
  - 代价：Transformer 头每步 1.07 ms（最坏情况），是 MLP 头（0.20 ms）的 5 倍多；加上 ResNet 合计 3.8 ms，MLP 是 2.9 ms。
- **注意：** SmolVLA 上的分数都是在录像（有损压缩的 mp4）解码出的帧上算的，训练用的 eVTA0 则是没压缩的图像。第 15 步发现，压缩会让分数整体偏高约 0.1，但区分成败的能力基本不变。4 组用的是同一组 50 个初始场景，200 条不是相互独立的样本，合计行只是汇总；± 只反映种子之间的差异，不含 episode 抽样的不确定性（每组 seed 0 的 bootstrap 区间见 `metrics_by_run.csv`）。失败类型来自 08（规则 + Claude 看图），还要第二个人复核。

### 免训练信号（`outputs/exp1_signal/`，13 生成；学出来的预测器在同样几组上的结果在 `outputs/exp1_predictors_v2_on_signal_runs/`，11-29 加 Transformer 的在 `outputs/exp1_predictors_v2_tf_on_signal_runs/`）

4 组带信号的运行（每次查询多采 8 条动作，`SIGNAL_SAMPLES=8`），设置和实验 3 的 4 组相同。参考组、C 组（每 20 步）、B 组（每 10 步）在 3090（`udc-an28-18`）上跑，日志 `reports/signal_runs_udc-an28-18.log`。A 组（每 5 步）出过两次问题：第一次和参考组挤在同一个 CPU 核上，卡了 9 分钟没动（`reports/signal_run_nas5_stalled_cpu0_udc-an28-18.log`）；第二次和另外两组共用 31 GB 内存，fork 时内存不足崩溃（`reports/signal_run_nas5_oom_*`）。最后单独在 A40（`udc-ba06-35`）上重跑完成（`reports/signal_run_nas5_udc-ba06-35.log`）。

**逐条复现没有成立。** 参考组 50/50 条的成败和步数都和实验 3 相同，但 C 组只有 20/50 条相同，B 组 28/50，A 组 13/50（A 组还换了 GPU 型号）。成功数是 25 / 37 / 42 / 40，实验 3 是 25 / 38 / 41 / 43，单组差 1–3 条。最可能的原因是 lerobot_eval 打开了 `torch.backends.cudnn.benchmark`（`lerobot_eval.py:829`）：同样的输入不保证得到逐位相同的结果，查询越频繁，小差异越容易把轨迹带偏。这一点没有单独做实验验证。（11-27 补充：第 19 步查到更直接的原因。策略的采样噪声来自整个运行共用的一串随机数，cudnn 的微小差异只要改变某一条的调用次数，后面各条的噪声就全部错开，见"第 19 步"。）所以信号运行的成败和失败类型都用它**自己**的（07 + 08 的自动分类，共 200 条、56 条失败：没抓到碗 28、放错位置 26、掉落 1、其他 1），学出来的预测器也在这 4 组上重新评估。为此，12 用 v2 的同样设置在 A40 上又训练了一遍，仍然只用 eVTA0，日志是 `reports/exp1_train_on_signal_runs_udc-ba06-35.log`。换了 GPU，选出的 epoch 和 3090 上不完全相同，比如 MLP 种子 0 在 A40 上是第 31 轮、eVTA0 验证 0.961，在 3090 上是第 33 轮、0.962。所以这是同一配方的另一组检查点，不是同一组。

11-29 补 Transformer 时，在 3090 上按同样设置又训练了一遍（MLP / GRU / Transformer 一起，日志 `reports/exp1_tf_on_signal_runs_udc-an28-18.log`）。训练只用 eVTA0，而这一版的 eVTA0 特征文件就是主结果那一份（符号链接，SHA-256 相同），所以这次 MLP / GRU 选中的 epoch 和 eVTA0 验证分数都和主结果的 3090 检查点相同。下面两张表里 A40 的行照旧保留，3090 的三行单独标出。

**前 80 步 AUROC（第 20、40、60、80 步的平均；分数取到当时为止的最大值）：**

| 方法 | 参考组（25 失败） | C 组 每 20 步（13） | B 组 每 10 步（8） | A 组 每 5 步（10） |
|---|---|---|---|---|
| 按步数（对照） | 0.50 | 0.50 | 0.50 | 0.50 |
| 信号 spread_all（7 维平均） | 0.52 | 0.51 | 0.52 | 0.71 |
| 信号 spread_pos（位置 3 维） | 0.50 | 0.56 | 0.57 | 0.71 |
| 信号 spread_rot（转动 3 维） | 0.54 | 0.48 | 0.49 | 0.62 |
| 信号 spread_grip（夹爪） | 0.51 | 0.57 | 0.52 | 0.40 |
| MLP（A40，5 个种子平均） | 0.65 | 0.69 | 0.82 | 0.74 |
| GRU（A40，5 个种子平均） | 0.66 | 0.66 | 0.82 | 0.75 |
| MLP（3090，11-29 重训） | 0.65 | 0.69 | 0.83 | 0.77 |
| GRU（3090，11-29 重训） | 0.67 | 0.66 | 0.80 | 0.76 |
| Transformer（3090，11-29） | 0.70 | 0.67 | 0.85 | 0.77 |

整条 AUROC：信号 spread_all 0.85 / 0.80 / 0.95 / 0.94，spread_grip 0.98 / 0.99 / 0.99 / 0.85，MLP 0.96 / 0.96 / 0.98 / 0.92（3090 重训 0.97 / 0.96 / 0.99 / 0.91），Transformer 0.88 / 0.83 / 0.93 / 0.84，按步数都是 1.00。4 组的信号不能合在一起算 AUROC：每次查询执行的步数不同，分散程度的尺度不同（合在一起 spread_all 只有 0.65），所以只按组报。

**CV 阈值（各组自己选阈值，再合计 200 条）与按失败类型（`exp1_signal/by_failure_type/`；3090 的三行来自 `exp1_predictors_v2_tf_on_signal_runs/by_failure_type/`）：**

| 方法 | 准确率 | 召回率 | 误报率 | 失败上第一次报警（中位步） | Δt 中位数 | 没抓到碗：报警步 / Δt / 失败前比例 | 放错位置：报警比例 / Δt |
|---|---|---|---|---|---|---|---|
| 按步数 | 0.92 | 1.00 | 0.11 | 100 | −31 | 100 / −37 / 0.04 | 1.00 / −2 |
| 信号 spread_all | 0.84 | 0.75 | 0.12 | 70 | −0.5 | 70 / 0 / 0.50 | 0.54 / −63 |
| 信号 spread_grip | 0.89 | 0.91 | 0.12 | 100 | −19 | 100 / −32 / 0.30 | 0.85 / −11 |
| MLP（A40） | 0.87 | 0.86 | 0.13 | 74 | +1 | 37 / +30 / 0.74 | 0.71 / −53 |
| GRU（A40） | 0.84 | 0.79 | 0.14 | 54 | +18 | 42 / +24 / 0.77 | 0.56 / −75 |
| MLP（3090 重训） | 0.87 | 0.88 | 0.13 | 67 | +7 | 34 / +31 / 0.74 | 0.73 / −45 |
| GRU（3090 重训） | 0.81 | 0.74 | 0.16 | 50 | +19 | 38 / +27 / 0.81 | 0.48 / −78 |
| Transformer（3090） | 0.80 | 0.66 | 0.14 | 42 | +26 | 36 / +27 / 0.84 | 0.34 / −44 |

**额外耗时**：信号每次查询多 8 次采样，3090 上每次查询多 2.0–2.1 s（A40 上 1.2 s）；各组平均每条查询 4–25 次。学出来的预测器每步 1.6 ms（A40，两路 ResNet-18 1.5 ms + MLP 头 0.1 ms）；3090 上 MLP 合计 2.9 ms，Transformer 合计 3.8 ms。

**怎么读：**

- **免训练信号在前 80 步基本没有信息。** 参考组、C 组、B 组都在 0.48–0.57，只有 A 组（每 5 步查询一次）到 0.71。整条 AUROC 看着高（spread_grip 到 0.98–0.99），但报警大多在失败之后：spread_grip 对没抓到碗的 Δt 中位数是 −32 步，只有 30% 在手指合空之前报警。原因是没抓到碗之后机器人在盘子上方徘徊，夹爪该开该合变得不确定，分散程度这时才变大；失败的 episode 又更长、查询次数更多，"到当时为止的最大值"自然更大。
- **学出来的预测器在新的 4 组上结论不变。** 前 80 步 0.71（各组 0.65–0.82），CV 下召回 0.86、误报 0.13；没抓到碗中位第 37 步报警，比手指合空早 30 步；放错位置仍然基本是事后才报。和实验 3 那 4 组（0.70，召回 0.90，误报 0.14，第 30 步 / +33）相当。11-29 在 3090 上补的 Transformer 也一样：前 80 步 0.72（各组 0.67–0.85），没抓到碗中位第 36 步报警、提前 27 步；误报 0.14 时召回只有 0.66，比同一块卡上重训的 MLP（召回 0.88、误报 0.13）低。
- **结论**：在这个任务上，SmolVLA 自己的采样分散程度不能提前预警，而且每次查询要多花 1–2 秒；用 eVTA0 训练的轻量预测器更早、更便宜。

## 第 15 步：实验 3 D 组——风险高时提前重新查询（`15_risk_adaptive.py`）

全部在 A40（`udc-ba06-35`，课程账户 `cs6501-cbx8wm-bas`）上跑。SmolVLA 仍然冻结，成功判定不变。D 组和同一块 A40 上其他四组的比较，见"第 16–17 步"。

```bash
# 1. 只记风险、不提前查询的 nas20，用来定阈值（同时就是同卡的 C 组对照）
N_ACTION_STEPS=20 RISK_CONFIG=outputs/exp2_risk_adaptive/risk_config.json RISK_SHADOW=1 bash scripts/07_run_smolvla_batch.sh
python scripts/15_risk_adaptive.py calibrate --online-run outputs/smolvla_batch_nas20_riskShadow_<ts> --out outputs/exp2_risk_adaptive/risk_config_online.json
# 2. D 组
N_ACTION_STEPS=20 RISK_CONFIG=outputs/exp2_risk_adaptive/risk_config_online.json bash scripts/07_run_smolvla_batch.sh
# 3. 核对和汇总（11 先提取两组的特征）
python scripts/15_risk_adaptive.py check --config outputs/exp2_risk_adaptive/risk_config_online.json --run <运行> --features <11 的输出>
python scripts/15_risk_adaptive.py summarize --runs <只记风险的运行> <D 组运行> --config outputs/exp2_risk_adaptive/risk_config_online.json --out outputs/exp2_risk_adaptive
```

完整的执行顺序见 `reports/riskD_chain_udc-ba06-35.sh`。

### 方法

- **风险**：实验 1 的 v2 MLP，取 5 个种子的平均（3090 上训练的那组检查点，`/scratch/sdr3dd/vla_predictors_v2`）。team_plan 原计划用 GRU。实验 1 里两者前 80 步一样（0.70），但 MLP 误报更少、后期更好，而且只看当前帧，不用维护隐藏状态，所以选 MLP。取 5 个种子的平均，是为了不在测试数据上挑种子。
- **在线计算**（07a，环境变量 `VLA_RISK_CONFIG`）：每一步在 SmolVLA 读动作队列之前，从环境的原始观测里取主相机、腕部相机和 8 维状态。取法用 `lerobot_eval._build_raw_frame`，和录像存的是同一帧。再按 11 的预处理（360→256 INTER_AREA → ResNet-18）算风险。A40 上每步中位 4.1–4.2 ms（含取帧、缩放、5 个头）。
- **规则**：s 是上次查询以来执行了几个动作。风险 ≥ τ_high 且 s ≥ 5，或者风险 ≥ τ_low 且 s ≥ 10，就清空 SmolVLA 的动作队列，让它马上重新查询；否则执行满 20 步再查询（n_action_steps = 20）。这样每段执行 5、10 还是 20 步，由当时的风险决定（team_plan 第 4 节）。
- **阈值**：τ_low 和 τ_high 是成功 episode 里所有步的风险的第 50、90 百分位。不用失败标签，也不看 D 组自己的结果。

### 先发现的问题：在线风险和录像上算的风险不一样

- 第一版阈值用的是实验 1 在录像（mp4）上算出的风险：4 组参考运行，τ_low 0.188、τ_high 0.933（`outputs/exp2_risk_adaptive/risk_config.json`）。2 条冒烟测试后用 `15 check` 比对，在线风险和在 mp4 上重算的风险平均差 0.12，185 步里有 42 步落在不同档位。
- 为了查原因，又跑了 2 条只记风险、不提前查询的 nas20（`RISK_SHADOW=1 RISK_SAVE_FRAMES=1`，`outputs/smolvla_batch_nas20_riskShadow_20261126_210554/`），把在线用到的帧存了下来：
  - 用存下的原始帧离线重算，和在线风险平均差 0.0003、最大 0.002，没有一步换档。说明在线计算本身没有错。
  - 第 t 步的在线风险和 mp4 上第 t+k 步的风险，k = 0 时相关最高（0.92；k = −1 / +1 是 0.87 / 0.88）。说明时间上没有错位。
  - 原始帧和 mp4 解码帧逐像素平均只差 1.6（主相机）/ 1.9（腕部）（满分 255），状态完全相同。但风险系统性地差 0.13：mp4 上的更高。LeRobot 录像用有损编码（日志里 `Using video codec: libsvtav1`），这点压缩噪声就足以让预测器的分数偏高。
- 所以第一版阈值放到线上偏高，D 组会比设计的少提前查询。改法是先跑 50 条只记风险的 nas20（`RISK_SHADOW=1`，SmolVLA 的行为和普通 nas20 完全一样），用它在线算出的风险、按同样的规则重新定阈值：**τ_low 0.119、τ_high 0.892**（`risk_config_online.json`）。在这 50 条上，成功的步有 50% / 10% 高于两个阈值（按定义），失败的步有 87% / 60%。
- 这组只记风险的运行，同时就是 **A40 上的 C 组（每 20 步）**，作为 D 组在同一块 GPU 上的对照：38/50 成功（3090 上的 C 组也是 38/50），失败 12 条 = 没抓到碗 5、放错位置 7（08 自动分类，没有看图复核）。
- **对实验 1 结论的影响不大**（`15 check` 在这 50 条上的结果，`<运行>/risk_online_vs_offline.json`）。50 条合计，在线风险平均比 mp4 上的低 0.08，相关 0.94，k = 0 时相关仍然最高。同一个预测器（5 个种子取平均），用原始帧和用 mp4 帧对比：
  - 前 80 步 AUROC 0.69 / 0.74，整条 AUROC 0.93 / 0.94；
  - CV 阈值下准确率都是 0.86，召回 0.75 / 0.83，误报 0.11 / 0.13。

  只有 12 条失败，这些差别在噪声范围内。所以压缩基本不改变区分成败的能力，实验 1 在 mp4 上得出的结论仍然成立。但阈值这种依赖分数绝对值的量，必须用实际部署时的输入来定。

### 结果

运行目录 `outputs/smolvla_batch_nas20_riskD_20261126_211743/`，日志 `reports/riskD50_udc-ba06-35.log`。对比表在 `outputs/exp2_risk_adaptive/compare_vs_default/` 和 `compare_vs_shadow/`（09 生成），调用次数在 `risk_summary.md`（`15 summarize`）。每一步的风险、档位和是否提前触发，存在各运行目录的 `risk.jsonl.gz`（从被 git 忽略的 `recordings/` 里复制出来）。07b 的 11 项检查全部通过，其中逐条核对了：模型调用次数 = 风险规则记下的查询次数。

| 组 | GPU | 成功 | 成功率 (95% CI) | 每条 VLA 调用（全部 / 成功 / 失败） | 其中风险提前触发（全部 / 成功 / 失败） | 平均步数（全部 / 成功） | 与 D 配对：D 输 / D 赢, p |
|---|---|---|---|---|---|---|---|
| A 每 5 步 | 3090 | 43/50 | 86.0% (73.8–93.0) | 24.76 / 19.67 / 56.0 | – | 122.1 / 96.4 | 3 / 2, p=1 |
| B 每 10 步 | 3090 | 41/50 | 82.0% (69.2–90.2) | 13.26 / 10.02 / 28.0 | – | 128.7 / 95.5 | 3 / 4, p=1 |
| C 每 20 步 | 3090 | 38/50 | 76.0% (62.6–85.7) | 7.26 / 5.13 / 14.0 | – | 140.0 / 95.7 | 1 / 5, p=0.22 |
| C 每 20 步（只记风险） | A40 | 38/50 | 76.0% (62.6–85.7) | 7.52 / 5.47 / 14.0 | – | 145.9 / 103.5 | 1 / 5, p=0.22 |
| **D 每 20 步，风险高时 5 / 10** | A40 | **42/50** | 84.0% (71.5–91.7) | **14.24 / 8.36 / 45.1** | 11.70 / 5.69 / 43.25 | 126.3 / 97.0 | – |
| 检查点默认 每 50 步 | 3090 | 25/50 | 50.0% (36.6–63.4) | 4.18* | – | 193.6 / 107.2 | 0 / 17, p=1.5e-05 |

"D 输"是那一组成功、D 失败的场景数，"D 赢"是那一组失败、D 成功的场景数；p 是精确 McNemar 检验。* 是按步数算的，不是数出来的（见第 8–10 步）。

**失败的场景和类型**：D 的 8 条失败是第 1、4、28、29、33、41、46、47 个场景，08 自动分类为没抓到碗 5 条、放错位置 3 条（没有看图复核）。实验 3 里四组都失败的 6 个场景（第 2、4、29、33、46、47 个）中，D 也失败了 5 个，只救回了第 2 个。第 2 个场景在实验 3 四组里都是没抓到碗；A40 上的 C 组也失败了，08 自动判为放错位置（没有看图复核）。

**风险分布**（用同一套在线阈值）：只记风险的 C 组里，成功 episode 有 10% 的步在高风险档，失败 episode 有 60%；D 组分别是 8% 和 64%。

**怎么读：**

- **成功率**：D 是 42/50，和 A（43）、B（41）一样，逐场景配对 p = 1。比同一块卡上的 C 组多 4 条（赢 5 输 1，p = 0.22，不显著），比检查点默认好得多（17 / 0）。
- **调用次数**：D 平均每条 14.2 次，和 B（13.3）差不多，比 A（24.8）少 42%。**成功的 episode 上 D 只要 8.4 次**，比 B（10.0）少 17%，比 A（19.7）少 57%。失败的 episode 上却要 45 次（B 28、A 56），因为风险一直高，几乎每 5 步就重新查询一次。
- **多出来的调用大多花在救不回来的 episode 上。** 风险规则平均每条提前触发 11.7 次：失败的 episode 平均 43 次，成功的 5.7 次。风险确实把要失败的 episode 认出来了，但 D 失败的 8 个场景里有 5 个是所有组都失败的场景，再怎么勤地重新查询也救不回来。
- **回答 team_plan 的问题 2**（无扰动条件）：用风险调节重规划频率，成功率和固定每 5 步、每 10 步相当。VLA 调用比每 5 步少 42%，和每 10 步差不多；在成功的 episode 上比两者都省。但在成功率不降的前提下，它没有比每 10 步明显少调用，原因就是上一条。一个可以讨论的方向是：高风险持续很久时停下来或求助，而不是一直重新规划。这一点没有做实验。
- **注意**：
  - D 和只记风险的 C 组在 A40 上跑；A、B、C 在 3090 上跑，而且是三组同时跑的。换卡本身就会让单条结果变：C 组在两块卡上都是 38/50，但有 6 个场景成败不同；信号运行和实验 3 同设置重跑，成功数也差 0–3 条。所以 D 和 A、B 之间 1–2 条的差别不能当成效果。
  - 每组只有 50 个场景（同一组 50 个），配对检验对 ±5 条以内的差别都不显著。
  - 每条平均秒数：D 11.5 s，同一块卡上的 C 组 10.8 s。每步风险计算中位 4.2 ms，每条约 0.5 s。3090 上几组同时跑，秒数不能和 A40 比。
  - 预测器在 D 组自己的 50 条上（8 条失败，`15 check`）：前 80 步 AUROC 0.68，CV 阈值下召回 0.875、误报 0.07。D 组的风险也影响了轨迹本身，所以这只作参考。

## 第 16–17 步：实验 3 五组在同一块 A40 上，失败类型复核（11-27 计划第 1、2 项）

计划写在 `docs/plan_2026-11-27.md`，开始前定下，分析方法也事先定好。为什么要补：之前 A、B、C 三组在 3090 上同时跑，C、D 两组在 A40 上，而换卡、重跑本身就会让成功数差 0–3 条。

```bash
# 五组都开风险计算；默认、A、B、C 只记风险（RISK_SHADOW=1），D 按风险提前查询
CFG=outputs/exp2_risk_adaptive/risk_config_online.json
SEED=1000 RISK_CONFIG=$CFG RISK_SHADOW=1 bash scripts/07_run_smolvla_batch.sh                     # 默认组（每 50 步）
SEED=1000 RISK_CONFIG=$CFG RISK_SHADOW=1 N_ACTION_STEPS=5 bash scripts/07_run_smolvla_batch.sh    # A；B 用 10，C 用 20
SEED=1000 RISK_CONFIG=$CFG N_ACTION_STEPS=20 bash scripts/07_run_smolvla_batch.sh                 # D
python scripts/16_compare_groups.py --runs <五组的运行目录> --out outputs/exp2_a40/groups_seed1000
```

完整的执行顺序见 `reports/plan1127_chain_udc-ba06-35.sh`，分析命令见 `outputs/exp2_a40/summary.md`。

- 默认、A、B 三组在 A40 作业 23494678（`udc-ba06-35`）上一组接一组地跑，跑的时候 GPU 上没有别的运行。用的 `srun -n 1 -c 4`（CPU 24–27）和 11-26 的 C、D 两组一样，所以五组的秒数大致可以比。
- 五组每一步都算风险（中位 4.1–4.2 ms），只有 D 组用它提前查询。所以每组每一步的额外开销相同。
- 16（`16_compare_groups.py`）做事先定好的比较：A、B、C、D 各自对默认组，D 对 A、D 对 B、D 对 C，A 对 C。每个比较给出逐场景配对的 b / c、精确 McNemar、Holm 校正，以及按场景重抽样的 bootstrap 95% 区间（10000 次）。只有区间不含 0、且 Holm p < 0.05 才算显著。

### 结果（`outputs/exp2_a40/summary.md`）

| 组 | 成功 | 成功率（Wilson 95%） | 平均步数（全部 / 成功） | 每条秒数 | 每条 VLA 调用（全部 / 成功 / 失败） | 对默认组 b / c |
|---|---|---|---|---|---|---|
| 默认（每 50 步） | 24/50 | 48.0%（34.8–61.5） | 193.7 / 100.3 | 12.4 | 4.22 / 2.29 / 6.00 | 参考 |
| A（每 5 步） | 40/50 | 80.0%（67.0–88.8） | 135.4 / 99.3 | 13.4 | 27.42 / 20.27 / 56.00 | 2 / 18 |
| B（每 10 步） | 42/50 | 84.0%（71.5–91.7） | 125.0 / 95.5 | 10.7 | 12.86 / 9.98 / 28.00 | 0 / 18 |
| C（每 20 步） | 38/50 | 76.0%（62.6–85.7） | 145.9 / 103.5 | 10.8 | 7.52 / 5.47 / 14.00 | 3 / 17 |
| D（每 20 步，风险高时 5 / 10） | 42/50 | 84.0%（71.5–91.7） | 126.3 / 97.0 | 11.5 | 14.24 / 8.36 / 45.12 | 0 / 18 |

| 事先定好的比较 | X / Y 成功 | b（Y 成 X 败） | c（Y 败 X 成） | Holm p | 差（百分点） | 按场景 bootstrap 95% | 显著 |
|---|---|---|---|---|---|---|---|
| A 对默认 | 40 / 24 | 2 | 18 | 0.0024 | +32 | +16 到 +48 | 是 |
| B 对默认 | 42 / 24 | 0 | 18 | 6.1e-05 | +36 | +22 到 +50 | 是 |
| C 对默认 | 38 / 24 | 3 | 17 | 0.013 | +28 | +12 到 +44 | 是 |
| D 对默认 | 42 / 24 | 0 | 18 | 6.1e-05 | +36 | +24 到 +50 | 是 |
| D 对 A | 42 / 40 | 2 | 4 | 1 | +4 | −6 到 +14 | 否 |
| D 对 B | 42 / 42 | 3 | 3 | 1 | 0 | −10 到 +10 | 否 |
| D 对 C | 42 / 38 | 1 | 5 | 0.88 | +8 | 0 到 +18 | 否 |
| A 对 C | 40 / 38 | 1 | 3 | 1 | +4 | −4 到 +12 | 否 |

同一组在两块卡上（09，以 3090 那次为参考，`outputs/exp2_a40/a40_vs_3090_*/`）：

| 组 | 3090 | A40 | b（3090 成 A40 败） | c（3090 败 A40 成） | 逐场景成败一致 |
|---|---|---|---|---|---|
| 默认 | 25/50 | 24/50 | 3 | 2 | 45/50 |
| A | 43/50 | 40/50 | 3 | 0 | 47/50 |
| B | 41/50 | 42/50 | 1 | 2 | 47/50 |
| C | 38/50 | 38/50 | 3 | 3 | 44/50 |

**怎么读：**

- **比默认组查询得勤，就显著更好。** A、B、C、D 四组都比默认组多成功 28–36 个百分点。
- **A、B、C、D 之间分不出高下。** 3090 上 A > B > C 的单调趋势，在 A40 上没有重现（A 40、B 42、C 38）。同一组换卡重跑，成功数就差 0–3 条，有 3–6 个场景结果不同。所以这几组之间 1–4 条的差别都在重跑噪声以内。
- **D 组（按风险提前查询）在这个种子上没有比固定每 10 步更省。** D 和 B 都是 42/50，D 每条 14.24 次调用，B 12.86 次。成功的 episode 上 D 少用（8.36 对 9.98），失败的 episode 上 D 多用（45.12 对 28.00），因为风险一直高。D 比同为每 20 步的 C 多成功 4 条（赢 5 输 1），区间下限正好是 0，不显著。
- 有 5 个场景（第 4、29、33、46、47 个）在五组里都没成功过。
- 风险分带（同一套在线阈值）：每组失败的 episode 里有 60–67% 的步在高风险档，成功的只有 5–10%，各组差不多。
- 第 3 项（seed 2000、3000）把每组扩到 150 条，结果见"第 18 步"：A–D 好于默认、A–D 之间分不出高下，这两点在三个种子上都成立；"D 比 C 多 4 条"在 seed 2000 上反过来了。

### 失败类型（08 + 看图）

| 组 | 失败 | 没抓到碗 | 放错位置 | 其他（超时仍抓着） | 规则与看图一致 | 看图时是否已见过 08 的结果 |
|---|---:|---:|---:|---:|---|---|
| 默认 | 26 | 12 | 14 | 0 | 23/26 | 否（盲看） |
| A | 10 | 6 | 4 | 0 | 9/10 | 否（盲看） |
| B | 8 | 3 | 2 | 3 | 8/8 | 否（盲看） |
| C | 12 | 6 | 6 | 0 | 11/12 | 是 |
| D | 8 | 5 | 3 | 0 | 8/8 | 是 |
| 合计 | 64 | 32 | 29 | 3 | 59/64 | |

没有掉落。盲看的三组，Claude 先看 07b 的 6 帧失败图写 `data/labels/<运行>_review.csv`，再跑 `08 --review`；不过 Claude 之前看过 3090 上同样场景的标注，CSV 里注明了。五条不一致都用 `08 --frames` 的加密帧裁定：

- 默认第 39 条、C 组第 2 条：规则判"放错位置"，实际手指捏住的是**盘子边**，把盘子抬起又放下，碗从没在两指之间 → 没抓到碗。
- 默认第 9 条：规则判"没抓到碗"，实际手指捏住了**碗沿**（指宽 0.3 cm，和空合拢一样，规则看不出有持握），把碗搬到盘子左边缘松开 → 放错位置。
- A 组第 12 条：规则判"没抓到碗"，加密帧显示碗被夹起 8 cm、放到盘子上、第 112 步张开，之后一直留在盘子上但不算成功 → 放错位置。
- 默认第 44 条：看图初判"其他"（超时时碗被夹在空中），加密帧显示第 111 步在盘子上方张开过 → 放错位置。

B 组的 3 条"其他"：超时时碗还夹在手里，之前没在盘子区域张开过（规则："stable hold, neither opened at the plate nor lost before it"），看图也是这样。

### 第二人复核（第 17 步，等人来标）

```bash
O=outputs
python scripts/17_label_review.py page --out $O/label_review --runs \
  $O/smolvla_batch_20261126_034050 $O/smolvla_batch_nas5_20261126_041436 $O/smolvla_batch_nas10_20261126_035939 \
  $O/smolvla_batch_nas20_20261126_043138 $O/smolvla_batch_riskShadow_20261127_032837 \
  $O/smolvla_batch_nas5_riskShadow_20261127_033951 $O/smolvla_batch_nas10_riskShadow_20261127_035148 \
  $O/smolvla_batch_nas20_riskShadow_20261126_210746 $O/smolvla_batch_nas20_riskD_20261126_211743
# 在浏览器里打开 outputs/label_review/index.html，逐条选类别，点"导出 CSV"
python scripts/17_label_review.py agree --key $O/label_review/key.csv --second <导出的 CSV> --out $O/label_review/agreement
```

- 117 条（3090 四组 53 条 + A40 五组 64 条），用固定种子打乱，改名成 item_001…item_117。网页上只有 6 帧图和四类的中文定义，没有组名、规则结果和 Claude 的标注。选择存在浏览器里，关掉再开不会丢。
- `img/` 不进 git。用上面的 `page` 命令（`--runs` 顺序不变）重新生成，图和编号都和 `key.csv` 一致。复核的人不要打开 `key.csv`。
- `agree` 把第二人的结果和 Claude 的看图初判、08 的最终类别逐条比，给出一致率、Cohen's kappa、混淆表和不一致的条目，最后由你裁定。

## 第 18 步：实验 3 加种子（11-27 计划第 3 项）

seed 2000、3000 各跑五组，加上第 16 步的 seed 1000，每组 150 条。设置和第 16 步一样：五组都算风险，只有 D 用它；D 的阈值是 seed 1000 上定的，对新种子是事先定好的。初始场景还是那 50 个（这个任务只有 50 个），换 seed 只换随机噪声，所以分析按场景成簇处理。

```bash
CFG=outputs/exp2_risk_adaptive/risk_config_online.json
SEED=2000 RISK_CONFIG=$CFG RISK_SHADOW=1 bash scripts/07_run_smolvla_batch.sh                     # 默认；A、B、C 加 N_ACTION_STEPS=5 / 10 / 20
SEED=2000 RISK_CONFIG=$CFG N_ACTION_STEPS=20 bash scripts/07_run_smolvla_batch.sh                 # D；seed 3000 同样
python scripts/16_compare_groups.py --runs <seed 1000 的五组> <seed 2000、3000 的十组> --out outputs/exp2_multiseed
```

- 十组都在 A40 作业 23494678 上跑，两个种子分两路同时跑，各固定 4 个 CPU 核（`reports/plan1127_chain_udc-ba06-35.sh`，日志 `reports/plan1127_s{2000,3000}_*_udc-ba06-35.log`）。十组的 07b 检查全部通过。
- 两路同时跑，所以这十组的秒数不比。另外，D 组的两次（seed 2000、3000）跑的时候，第 5 项的 eVTA0 打分也在这块 GPU 上，还和 seed 2000 那路共用 2 个 CPU 核，所以每步更慢（0.167 / 0.114 s，同种子的 C 组 0.076 / 0.082 s）。仿真按步同步进行，速度不进入结果。
- 新种子的失败类型只用 08 自动分类，没有看图复核（计划里事先说明了）。

### 结果（`outputs/exp2_multiseed/report.md`）

| 组 | seed 1000 | seed 2000 | seed 3000 | 合计 | 成功率（Wilson 95%，未考虑成簇） | 平均步数（全部 / 成功） | 每条 VLA 调用（全部 / 成功 / 失败） |
|---|---|---|---|---|---|---|---|
| 默认（每 50 步） | 24 | 25 | 18 | 67/150 | 44.7%（36.9–52.7） | 200.2 / 101.4 | 4.33 / 2.25 / 6.00 |
| A（每 5 步） | 40 | 38 | 37 | 115/150 | 76.7%（69.3–82.7） | 139.9 / 97.3 | 28.29 / 19.86 / 56.00 |
| B（每 10 步） | 42 | 39 | 35 | 116/150 | 77.3%（70.0–83.3） | 137.7 / 96.0 | 14.11 / 10.04 / 28.00 |
| C（每 20 步） | 38 | 39 | 34 | 111/150 | 74.0%（66.4–80.4） | 146.2 / 99.1 | 7.55 / 5.28 / 14.00 |
| D（每 20 步，风险高时 5 / 10） | 42 | 31 | 38 | 111/150 | 74.0%（66.4–80.4） | 144.5 / 96.9 | 17.02 / 8.20 / 42.13 |

| 事先定好的比较 | X / Y 成功（共 150） | b（Y 成 X 败） | c（Y 败 X 成） | Holm p | 差（百分点） | 按场景 bootstrap 95% | 显著 |
|---|---|---|---|---|---|---|---|
| A 对默认 | 115 / 67 | 5 | 53 | 2.4e-10 | +32.0 | +22.0 到 +42.0 | 是 |
| B 对默认 | 116 / 67 | 4 | 53 | 4.7e-11 | +32.7 | +23.3 到 +42.7 | 是 |
| C 对默认 | 111 / 67 | 7 | 51 | 1.2e-08 | +29.3 | +20.0 到 +38.7 | 是 |
| D 对默认 | 111 / 67 | 6 | 50 | 6.1e-09 | +29.3 | +19.3 到 +39.3 | 是 |
| D 对 A | 111 / 115 | 13 | 9 | 1 | −2.7 | −8.7 到 +2.7 | 否 |
| D 对 B | 111 / 116 | 17 | 12 | 1 | −3.3 | −10.7 到 +4.0 | 否 |
| D 对 C | 111 / 111 | 14 | 14 | 1 | 0 | −7.3 到 +7.3 | 否 |
| A 对 C | 115 / 111 | 10 | 14 | 1 | +2.7 | −4.0 到 +10.0 | 否 |

失败类型（08；seed 1000 的五组用看图复核后的结果，新种子是自动分类）：

| 组 | 失败 | 没抓到碗 | 掉落 | 放错位置 | 其他 |
|---|---:|---:|---:|---:|---:|
| 默认 | 83 | 31 | 3 | 49 | 0 |
| A | 35 | 15 | 1 | 19 | 0 |
| B | 34 | 13 | 0 | 17 | 4 |
| C | 39 | 15 | 0 | 24 | 0 |
| D | 39 | 15 | 1 | 23 | 0 |

**怎么读：**

- **第 16 步的结论在三个种子上都成立。** A、B、C、D 都比默认组多成功约 30 个百分点，区间都远离 0。A、B、C、D 之间仍分不出高下，差别在 ±4 个百分点以内。
- **D 组（按风险提前查询）没有比固定频率更好，也没有更省。** D 每条 17.0 次调用，B 14.1 次，成功数 111 对 116。和第 16 步一样，D 在成功的 episode 上少用（8.2 对 10.0），失败的 episode 上多用（42.1 对 28.0）。D 和同为每 20 步的 C 正好打平（各赢 14 场）。
- **单个种子上的差别不可靠。** D 对 C 逐种子看：seed 1000 赢 5 输 1，seed 2000 输 10 赢 2（31 对 39），seed 3000 赢 7 输 3。这些不是事先定好的比较，只说明一个种子上几条的差别会在另一个种子上反过来。seed 1000 上"D 比 C 多 4 条"不应再引用。
- 默认组 seed 3000 只有 18/50，三组种子在 18–25 之间。
- **难场景是固定的。** 第 4、33、46、47 个场景在 15 次（5 组 × 3 个种子）里一次都没成功；第 29 个 2/15，第 2、12 个 4/15。有 8 个场景每次都成功。所以失败很大程度上由场景决定，这也是要按场景做 bootstrap 的原因。
- 默认组的失败以"放错位置"为主（49/83）；查询得勤的四组，两类失败都少了，"放错位置"仍略多。

### 实验 1 的预测器在这 15 次运行上（15 check）

每次运行都边跑边算了风险（MLP，5 个种子平均，原始帧），所以这 15 次运行（750 条）也是实验 1 预测器的额外测试集。15 check 对每次运行算：在线风险和录像 mp4 上离线算的风险差多少；在线风险当预测器用时的指标（阈值按 episode 编号奇偶两折 CV，和 12 一样）。日志 `outputs/<运行>/risk_check.log`。

| 组 | 种子 | 失败 | 整条 AUROC | 第 20–80 步平均 AUROC | CV 召回 | CV 误报 |
|---|---|---:|---|---|---|---|
| 默认 | 1000 / 2000 / 3000 | 26 / 25 / 32 | 0.98 / 0.96 / 0.95 | 0.66 / 0.55 / 0.65 | 0.85 / 0.76 / 0.97 | 0.04 / 0.12 / 0.22 |
| A | 1000 / 2000 / 3000 | 10 / 12 / 13 | 0.91 / 0.85 / 0.93 | 0.77 / 0.54 / 0.60 | 0.90 / 0.67 / 0.85 | 0.12 / 0.08 / 0.08 |
| B | 1000 / 2000 / 3000 | 8 / 11 / 15 | 0.96 / 0.98 / 0.95 | 0.87 / 0.74 / 0.53 | 0.75 / 0.82 / 0.80 | 0.14 / 0.08 / 0.11 |
| C | 1000 / 2000 / 3000 | 12 / 11 / 16 | 0.93 / 0.99 / 0.99 | 0.69 / 0.69 / 0.68 | 0.75 / 1.00 / 1.00 | 0.11 / 0.10 / 0.09 |
| D（风险用来提前查询） | 1000 / 2000 / 3000 | 8 / 19 / 12 | 0.89 / 0.94 / 0.99 | 0.68 / 0.56 / 0.65 | 0.88 / 0.95 / 1.00 | 0.07 / 0.10 / 0.08 |

- 在线风险和 mp4 上算的风险相关 0.94–0.96，在线的平均低 0.06–0.09，和第 15 步的发现一致（所以 D 组用的是在线风险上重新校准的阈值）。
- 整条 AUROC 0.85–0.99，前 80 步平均 AUROC 0.53–0.87（中位 0.66），和实验 1 主表（0.70）在同一水平，但每次运行只有 8–32 条失败，单次的数波动大。
- D 组的风险会改变机器人的行为，所以 D 那一行是"闭环"下的数，和只记风险的四组不完全可比。

## 第 19 步：实验 3 扰动条件——机械臂靠近时把碗挪 3 cm（11-27 计划第 4 项）

设计、冒烟测试和事先定好的分析写在 `docs/plan_2026-11-27.md` 的"第 4 项设计"，都在正式运行之前定下。

- **怎么挪**（07a，`DISTURB_CM=3`）：每条 episode 里，夹爪中心和碗的水平距离第一次 ≤ 10 cm 时，在这一步的动作执行之前把碗平移 3 cm，只挪一次。方向垂直于"碗→盘子"的连线，所以离盘子的距离基本不变（几何上 +0.3–0.4 cm），偶数条往一侧、奇数条往另一侧。高度、朝向不变，速度清零。
- 成功判定、模型、权重都不变。LIBERO 的成功判定读物体当前的位置，挪碗不影响判定本身。
- 要在仿真里挪碗，07a 必须和环境在同一个进程，所以有扰动的运行加 `--eval.use_async_envs=false`。冒烟测试里 `DISTURB_CM=0`（只记录、不挪）的两条和无扰动的同组同场景完全一样。
- 五组：默认、A、B、C、D，seed 1000，各 50 条，同样 50 个初始场景。默认、A、B、C 只记风险，D 按风险提前查询；D 的阈值不变，预测器没见过有扰动的数据。
- 18（`18_disturb_check.py`）逐条检查：是否触发、实测是否 3.0 cm、挪之后有没有碰到桌子以外的东西、之后 10 步漂移是否 < 0.5 cm、触发是否在第一次合拢夹爪之前。不合格的列出来，不删。
- 20（`20_disturb_compare.py`）做每组"有扰动对同组无扰动"（第 16 步同一块 A40 上那次，同场景配对）：成功数、b / c、精确 McNemar；调用次数、步数；D 组挪碗之后风险规则提前查询了多少次。

```bash
CFG=outputs/exp2_risk_adaptive/risk_config_online.json
SEED=1000 RISK_CONFIG=$CFG DISTURB_CM=3 RISK_SHADOW=1 bash scripts/07_run_smolvla_batch.sh                     # 默认；A、B、C 加 N_ACTION_STEPS=5 / 10 / 20
SEED=1000 RISK_CONFIG=$CFG DISTURB_CM=3 N_ACTION_STEPS=20 bash scripts/07_run_smolvla_batch.sh                 # D
python scripts/18_disturb_check.py --run <运行> --frames 0 --frames 1
python scripts/16_compare_groups.py --runs <五组有扰动的运行> --out outputs/exp2_disturb/groups_seed1000
python scripts/20_disturb_compare.py --pair <有扰动>=<同组无扰动> ... --out outputs/exp2_disturb/vs_undisturbed
```

完整的执行顺序见 `reports/plan1127_step4_chain_udc-ba06-35.sh`（日志 `reports/plan1127_step4_chain_udc-ba06-35.log`、`reports/plan1127_d3_*_udc-ba06-35.log`）。五组在 A40 作业 23494678 上分两路跑（05:10–05:51），同时 GPU 上还有 eVTA0 打分和第 3 项那条链的收尾，所以秒数不比。冒烟测试的两次运行（`DISTURB_CM=0` 和 `3`，各 2 条）也在 `outputs/` 里，日志 `reports/smoke_disturb{0,3}_udc-ba06-35.log`。

### 结果（`outputs/exp2_disturb/`）

**挪碗本身（18）**：五组的 07b 检查都通过。每组 47–48/50 条触发，实测移动都是 3.0 cm，触发比第一次合拢夹爪早，中位 16–19 步。不合格的条目都列在各运行的 `disturb_check.json` 里，没有删：

- 没触发：第 4、33 个场景（五组都是），A、B、D 还有第 47 个。手臂一直没进到离碗 10 cm 以内。
- 触发时已经合拢过夹爪：第 46 个（五组），默认、C 还有第 47 个。这几条里碗挪完后还碰到 `robot0_base`（机械臂底座的碰撞体）。
- 挪完 10 步内碗还在动（漂移 > 0.5 cm）：第 2、43、46、47 个里的几条。
- 这些基本就是怎么查询都失败的场景（第 4、33、46、47 个在第 18 步的 15 次运行里从没成功过）。

<img src="outputs/smolvla_batch_nas10_riskShadow_disturb3cm_20261127_051009/disturb_frames/episode_000.jpg" width="900" alt="挪碗前后的帧（B 组第 0 个场景）">

上图：B 组（每 10 步查询）有扰动运行的第 0 个场景，18 `--frames 0` 生成。第 32 步还没挪（before），第 33 步碗已经挪开 3 cm（after）；上排主相机，下排腕部相机。这一条最后成功（92 步）。

**五组之间（16，和第 16、18 步同样的 8 个比较、同样的显著标准）：**

| 组 | 成功（有扰动） | 无扰动时（第 16 步） | 平均步数（全部 / 成功） | 每条 VLA 调用（全部 / 成功 / 失败） | 失败类型（08 自动分类，没看图）：没抓到碗 / 掉落 / 放错位置 / 其他 |
|---|---|---|---|---|---|
| 默认（每 50 步） | 20/50 | 24/50 | 207.8 / 99.6 | 4.48 / 2.20 / 6.00 | 17 / 0 / 13 / 0 |
| A（每 5 步） | 34/50 | 40/50 | 158.3 / 101.1 | 31.98 / 20.68 / 56.00 | 7 / 2 / 7 / 0 |
| B（每 10 步） | 32/50 | 42/50 | 165.1 / 100.4 | 16.80 / 10.50 / 28.00 | 8 / 0 / 8 / 2 |
| C（每 20 步） | 31/50 | 38/50 | 169.8 / 102.3 | 8.66 / 5.39 / 14.00 | 11 / 0 / 8 / 0 |
| D（每 20 步，风险高时 5 / 10） | 34/50 | 42/50 | 156.4 / 98.3 | 19.48 / 8.85 / 42.06 | 5 / 0 / 10 / 1 |

- 有扰动时，A、D 显著好于默认（都是 +28 个百分点；Holm p 0.046 / 0.021，按场景 bootstrap +10 到 +46 / +12 到 +44）。B、C 对默认的区间也不含 0（+24 / +22 个百分点），但 Holm p 0.14，按事先的标准不算显著。
- A、B、C、D 之间仍分不出高下：D 对 A 是 34 对 34，D 对 B 34 对 32（b / c = 4 / 6），D 对 C 34 对 31（4 / 7）。每条调用 D 19.5 次、B 16.8 次、A 32.0 次。

**每组有扰动对无扰动（20，同一块 A40、同样场景逐条配对）：**

| 组 | 成功 无扰动 → 有扰动 | b / c | McNemar p | Holm p（另加） | 平均步数 无 → 有 | 每条调用 无 → 有 |
|---|---|---|---|---|---|---|
| 默认 | 24 → 20 | 8 / 4 | 0.39 | 0.44 | 193.7 → 207.8 | 4.22 → 4.48 |
| A | 40 → 34 | 9 / 3 | 0.15 | 0.44 | 135.4 → 158.3 | 27.42 → 31.98 |
| B | 42 → 32 | 10 / 0 | 0.002 | 0.010 | 125.0 → 165.1 | 12.86 → 16.80 |
| C | 38 → 31 | 13 / 6 | 0.17 | 0.44 | 145.9 → 169.8 | 7.52 → 8.66 |
| D | 42 → 34 | 9 / 1 | 0.021 | 0.086 | 126.3 → 156.4 | 14.24 → 19.48 |

b = 无扰动成功、有扰动失败；c 反之。

- **挪碗让每一组都变差。** 五组合计 186 → 151（共 250 对），b / c = 49 / 14，成功率低 14.0 个百分点，按场景 bootstrap 95% −22.0 到 −6.8（这个合计是看了结果之后加的，不在计划里）。单组看，只有 B 的下降在 Holm 校正后仍显著。作为对照，同一组不挪碗、换一块卡重跑（第 16 步），b / c 是 3 / 2、3 / 0、1 / 2、3 / 3，两边差不多；挪碗后是 49 对 14，明显偏向变差。
- 成功的 episode 用的步数几乎不变（约 100 步）；平均步数变长，是因为失败（跑满 280 步）的多了。
- **D 组的风险规则确实被触发了，但没有换来更多成功。** 挪碗之后，D 平均每条提前查询 11.9 次（整条 17.2 次），91% 的 episode 在挪碗后 20 步内至少提前查询一次。但 D 下降的幅度（42 → 34）和其他组差不多。
- **风险并没有专门对挪碗起反应。** 挪碗后 10 步的平均风险减去挪碗前 10 步：有扰动时中位 0.08–0.12，无扰动时在同样的步上 0.12–0.17。也就是说，这个时段风险本来就在上升（手臂正在接近碗），挪碗基本没有让它升得更多：四组有扰动时升得更少，A 组略多（0.124 对 0.119）。（11-29 做视频第二版时核对后改；原来写的是"挪碗没有让它升得更多"，对 A 组不成立。）D 的提前查询主要是这种本来就有的高风险触发的。（20 的描述性补充，不在计划里。）
- 失败类型（08 自动分类，没看图复核）：B 组没抓到碗 3 → 8、放错位置 2 → 8；D 组放错位置 3 → 10。

**配对的两条在挪碗之前就已经不同（看了结果之后发现并核实的）：**

- 20 事先定的检查是"挪碗之前每一步的在线风险都相同（差 < 1e-4）"，结果五组只有 0–2 条满足。这个阈值太严：`DISTURB_CM=0` 的冒烟两条和无扰动那次走的是同一条轨迹（步数、调用、结果都一样），在线风险仍差到 0.002。改用容差 0.01，也只有 9 / 1 / 2 / 2 / 3 条（默认 / A / B / C / D）一样，其余的从第 1 步起就不同。
- 原因：lerobot_eval 只在开头设一次 torch 的随机种子（`lerobot_eval.py:833` 的 `set_seed(cfg.seed)`），每条 episode 的种子（1000 + k）只传给环境。SmolVLA 每次查询都从随机噪声出发（flow matching），这些噪声来自整个运行共用的一串随机数。所以只要某一条在两次运行里调用模型的次数不同，后面每一条的噪声就都错开了。数据和这一点对得上：第一条调用次数不同的 episode 是默认第 8 条、A 第 0 条、B / C / D 第 1 条；第 1 步风险就不同的 episode 分别从第 9、1、3、5、2 条开始。
- 所以除了每组最前面几条，配对的两条是"同一个初始场景、不同的策略噪声"。差别里混了策略本身的随机性，但它不偏向哪一边；场景是主要的变异来源（第 18 步），按场景配对和按场景 bootstrap 仍然成立。这也解释了第 13 步"逐条复现不成立"：cudnn 的微小差异只要改变某一条的调用次数，后面的就全部错开。
- 细节见 `outputs/exp2_disturb/vs_undisturbed/report.md` 的补充部分。

**实验 1 的预测器在有扰动的运行上（15 check）**：在线风险和 mp4 风险相关 0.94–0.95；整条 AUROC 0.90–0.97，前 80 步平均 0.56–0.74，CV 召回 0.60–0.81、误报 0.09–0.26，和无扰动时（第 18 步）差不多。预测器没见过有扰动的数据。

## 第 20 步：实验 1 的 eVTA0-4B 基线（11-27 计划第 5 项）

计划和冒烟结果见 `docs/plan_2026-11-27.md` 的"第 5 项设计"，都在正式打分之前写下。

- **模型**：用公开的 eVTA0 奖励模型，不训练、不调参。
  - 权重：`notmuch2/eVTA0_models` 的 `reward_model/libero/checkpoint_adapter.pth`（LoRA、`[REWARD]` 词向量和输出头），底座 `Qwen/Qwen3-VL-4B-Instruct`。
  - 代码：github.com/duowuyms/eVTA0，commit 8017928。
  - 环境单独建，版本按官方固定：torch 2.6.0、transformers 5.8.0、peft 0.19.1。见 `scripts/setup_evta0_env.sh`，`reports/pip_freeze_evta0_*.txt`。
- **输入**：任务描述，加上主相机和腕部相机各 5 帧（第 t−8、t−6、t−4、t−2、t 步），第 0 步之前用黑图补。
  - 帧的读法和实验 1 的预测器完全一样：录像 mp4 → RGB → INTER_AREA 缩到 256。
  - 输出成功概率 p_t，风险取 1 − p_t。
- **测试集**：和实验 1 主表相同的 200 条（3090 上实验 3 的 4 组，53 条失败）。标签和 t_fail 逐条核对过，和 `outputs/exp1_predictors_v2/episodes.csv` 一致。
- **阈值**：只用 CV（和免训练信号一样）。eVTA0 的训练数据可能包括 eVTA0 验证集，所以不在那上面选阈值。
- **打分间隔**：每 4 步打一次分，中间沿用上一次的分数，报警最多晚 3 步。这是按事先定的速度规则选的：每 2 步要 60–70 分钟，超过规则定的 40 分钟。
- **实际运行**：A40 作业 23494678，04:49–05:21，和第 3、4 项的 SmolVLA 共用这块 GPU（`nice` 降了优先级）。7,522 个状态，每秒约 4 个。日志 `reports/evta0_score_udc-ba06-35.log`，冒烟测试 `reports/evta0_smoke*_udc-ba06-35.log`。

```bash
# 环境（登录节点）
bash scripts/setup_evta0_env.sh 2>&1 | tee reports/setup_evta0_$(hostname -s).log
# 打分（GPU；必须 PYTHONNOUSERSITE=1，见计划）
PYTHONNOUSERSITE=1 HF_HOME=/scratch/$USER/hf python scripts/19_evta0_baseline.py score --runs <4 组运行> \
  --out outputs/exp1_evta0/scores --stride 4 --batch 8 --sanity 10 --time 30 --hdf5 <eVTA0 盘子旁任务的 HDF5>
# 评估（任何装了 12 依赖的环境）
python scripts/19_evta0_baseline.py eval --scores outputs/exp1_evta0/scores --runs <4 组运行> --out outputs/exp1_evta0
python scripts/14_exp1_by_failure_type.py --pred outputs/exp1_evta0 --out outputs/exp1_evta0/by_failure_type
# 事后加的描述（见下）
python scripts/19_evta0_baseline.py describe --scores outputs/exp1_evta0/scores --runs <4 组运行> --out outputs/exp1_evta0
```

### 结果（`outputs/exp1_evta0/summary.md`，按失败类型见 `by_failure_type/`）

标签逐条核对：200 条的 T、成败、失败类别、t_fail 和实验 1 主表完全一致；按步数报警那一行也和主表的相同。

| 方法（同样 200 条，53 条失败，CV 阈值） | 整条 AUROC（95%） | 第 20–80 步平均 AUROC | 召回率 | 误报率 | 报警时刻中位数（失败） | 每步耗时 |
|---|---|---|---|---|---|---|
| eVTA0-4B（1 − 成功概率） | 0.59（0.49–0.68） | 0.58 | 0.19 | 0.10 | 第 4 步 | 215 ms（A40，batch 1） |
| MLP（实验 1，5 个种子平均） | 0.98 | 0.70 | 0.90 | 0.14 | 第 75.5 步 | 约 3 ms（3090） |
| GRU（实验 1，5 个种子平均） | 0.90 | 0.70 | 0.75 | 0.18 | 第 50.8 步 | 约 3 ms（3090） |
| 按步数报警 | 1.00 | 0.50 | 1.00 | 0.07 | 第 101 步 | – |

- **按事先定的指标，eVTA0 基本是随机水平。** 整条 AUROC 0.59，区间包含 0.5。报了警的 10 条失败全部在第 0–8 步报警，14 条误报也都在第 0–8 步。分组看，参考组 0.45，A、B、C 组 0.61–0.65。
- 按失败类型（14）：没抓到碗 28 条报了 18%，放错位置 25 条报了 20%，成功的误报 10%。

**为什么（看了上面的结果之后加的描述，不在事先的计划里；`19 describe`，`outputs/exp1_evta0/describe.md`）：**

- eVTA0 的输出更像"任务完成了多少"：第 0 步所有 episode 都是 0.16–0.18，之后随任务进展上升。所以风险 1 − p 在开头最高，200 条里有 172 条风险最大值出现在第 8 步及以前。实验 1 的指标取风险的累计最大值（报警规则是"任何一步超过阈值"），于是 eVTA0 的分数主要由开头几步决定，成败分不开。
- 只看第 t 步的风险（不取累计最大值），同样 200 条，和 MLP / GRU 同样算法比：

| 第 t 步 | eVTA0 AUROC（bootstrap 95%） | eVTA0 成功 / 失败的 p_t 平均 | MLP（5 个种子平均） | GRU（5 个种子平均） |
|---|---|---|---|---|
| 0 | 0.52（0.43–0.62） | 0.17 / 0.17 | 0.62 | 0.58 |
| 20 | 0.48（0.39–0.56） | 0.18 / 0.18 | 0.70 | 0.70 |
| 40 | 0.65（0.55–0.74） | 0.30 / 0.27 | 0.68 | 0.63 |
| 60 | 0.73（0.65–0.80） | 0.26 / 0.23 | 0.82 | 0.76 |
| 80 | 0.80（0.72–0.88） | 0.66 / 0.40 | 0.84 | 0.79 |

- 到第 40 步以后 eVTA0 才有区分度。每一步都不比 MLP 好；和 GRU 比，第 40 步略高（0.65 对 0.63），其余各步更低。第 80 步时成功的 episode 大多已经在搬碗（成功的中位步数 94），这时的区分接近"认出进展"。
- 最后一个打分步（结果已经发生）AUROC 0.97，成功 0.66、失败 0.26。所以模型本身接得没错，它擅长认出结果，不擅长提前预测。
- 换一种用法（比如只看第 t 步、或看分数下降）可能更好，但那要看着这批结果再定规则，不算公平的基线，这里不做。

## 第 21 步：课程演示视频（`21_demo_video.py`）

课程要求、分镜、挑 episode 的规则和做完后的检查都在 `docs/demo_video_plan.md`，在生成之前写定。现在的是第二版（11-29）；第一版（11-27）哪里不准、怎么改的，见下面"第二版改了什么"。

```bash
# Rivanna 上，课程账户的 CPU 节点（不用 GPU）。实际用的命令在 reports/demo_video_udc-aw32-1c1.sh（路径是生成时的工作区），第二版用的是同一个
srun -A cs6501-cbx8wm-bas -p interactive -n 1 -c 4 --mem=16G -t 01:00:00 bash reports/demo_video_udc-aw32-1c1.sh
# 只重算挑选结果，不画视频（不需要录像）
python scripts/21_demo_video.py --select-only
```

视频的截帧在 `outputs/demo_video/check_frames/`（每段 2–3 帧），总览图是 `outputs/demo_video/storyboard.jpg`。"结果总览"里已经用了其中 4 帧，这里是结果那一段（视频里的 "Exp 2" 是现在的实验 3）：

<img src="outputs/demo_video/check_frames/6_results_t053.2s.jpg" width="640" alt="演示视频的结果页">

- **素材只用真实记录。**
  - 机器人画面：LeRobot 运行时录的 mp4，只做缩放、拼接和加字幕。
  - 风险曲线、每次 VLA 查询和风险规则提前的查询：同一次运行的 `risk.jsonl.gz`（07a 在线算出、记下的）。
  - 挪碗那段的灰线：同一场景在不挪碗的运行里的风险（默认组用只记风险的那次，D 组用无扰动的 D 组运行），整条画出来作对照。
  - 挪碗的时刻：`disturb_check.json`（18）。成败：`batch_episodes.csv`（LIBERO 自己的判定）。
  - 脚本里断言：录像帧数、风险行数、查询次数、提前查询次数、成败都和记录一致；D 组运行用的阈值和 `risk_config_online.json` 一致；
    挪碗字幕里"升幅差不多或更小"对五组都成立（容差 0.01）。
- **分段**（30 fps，共 66.7 秒）：标题 3 秒（标题、三人名字、课程）；环境 8 秒；关键想法 11 秒；风险预测 10.4 秒；扰动 13.3 秒；结果 15 秒；结尾 6 秒。
- **按规则挑出的 episode**（`outputs/demo_video/selection.json`，列出了每个候选；第二版和第一版逐字节相同）：
  - 环境：A40 默认组只记风险的那次（`smolvla_batch_riskShadow_20261127_032837`）第 0 条，成功，93 步。
  - 风险预测：同一次运行里，和本类第 0–85 步风险中位曲线最接近的成功（第 31 条，96 步）和失败（第 9 条，280 步超时）。第 0 条不参加。
  - 扰动：五条都满足的场景是第 15、17、27、37、40 个，取第 15 个。两次运行都在第 28 步（从 0 数）挪碗；默认组失败，D 组在第 30、35 步因风险提前查询，成功。
  - 挪碗那段的字幕写明：挑选规则（默认失败、D 成功、挪碗后 10 步内有提前查询）；50 个场景里默认失败而 D 成功的有 17 个，反过来的有 3 个；
    总数默认 20、D 34、每 5 步也是 34；两次运行的策略采样噪声不同（见第 19 步）。
- **数字**：都由脚本从已提交的结果文件读出，和本 README 第 14、18、19 步的表一致，每个数和来源列在 `outputs/demo_video/numbers_check.md`。
  显示时按十进制四舍五入（和 README 的表一样）。每步耗时写的是这几次在线运行记下的中位数 4 ms（A40），同时写离线测的 3 ms（3090）。
- **第二版改了什么**（11-29 用户觉得有些地方不准，逐条和记录、源码核对，找出第一版这 7 处）：
  1. 流程图把机器人状态画成也进 ResNet-18。实际是两路图像各过 ResNet-18 得 512 维，再接上 8 维状态，共 1032 维进 MLP（11）。
  2. "提前查询 = 扔掉当前 50 个动作的剩余部分"不对：D 组每个动作块只把前 20 步放进队列。改成"清空队列里还没执行的动作再查询"。
  3. 每 20 步那一行的调用次数 7.55 显示成了 7.5（Python 按二进制值取整）。改成按十进制四舍五入，显示 7.6。
  4. 挪碗那段的黄色"push"线正好落在风险跳高处，看起来像预测器察觉到了挪碗。加了灰线：同一场景不挪碗时，那一刻风险也升高（夹爪正在接近碗）。
     字幕写明：50 个场景上，挪碗后 10 步的风险升幅和不挪碗时差不多或更小（五组中位 0.08–0.12 对 0.12–0.17）。
     A 组是 0.124 对 0.119，略高，所以不写"没有升得更多"。
  5. 第一版只写"按规则挑的一个场景"，没说规则专挑"默认失败、D 成功"。现在写明规则，并给出 17 比 3。
  6. 结果页挪碗那一行（20 / 31 / 32 / 34 / 34）放在"/150"的表下面，"每组都下降"没有对照。
     现在注明只是 seed 1000 的 50 个场景，并给出同样场景不挪碗时的成功数 24 / 38 / 42 / 40 / 42。
  7. 结尾第一条"能提前发现很多失败"说得太宽。改成"多数没抓到碗的失败能提前报警（中位提前 33 步），放错位置的很少，成功的 episode 有 14% 被误报"。
  - 另外：查询次数改成"到目前为止"的累计数，并注明其中提前的次数（挪碗那一刻显示的 2 次提前查询，发生在挪碗之前）。
  - 文字变多，关键想法、挪碗、结尾三页加了 1–2.3 秒。挪碗那段的画面从 320 像素改成 300 像素，给字幕腾位置。
- **检查（第二版）**：
  - ffprobe：H.264 High、yuv420p、1280×720、30 fps、2001 帧、2.9 MB，从头到尾能解码（`reports/demo_video_v2_udc-aw32-1c0.log`；作业 23613417，节点 udc-aw32-1c0）。
  - 生成时的工作区是 main e0f09e6 加上这个脚本（未提交；上传的补丁和打补丁后的脚本都核对了 SHA-256，脚本 `825d1ae3…` 和这次提交的一致）。
  - 静态页先在本地用真实数据画过一遍看排版（画面用截图代替，只看排版）。
  - 下载到本地后 mp4 的 SHA-256 一致（`36830560…`），本地 OpenCV 解出全部 2001 帧。
  - 看图检查用的帧在 `check_frames/`（脚本直接画的）、`from_mp4/`（本地从 mp4 抽的 6 帧）和 `storyboard.jpg`。
  - 用户在浏览器里看过第二版，同意。
- **第一版**（11-27）：作业 23539924，61.4 秒，1841 帧，日志 `reports/demo_video_udc-aw32-1c1.log`。检查帧和数字表在提交 30ccffc 里，mp4 只在本地（`outputs/demo_video_v1.mp4`，不进 git）。
- **注意**：
  - 3 cm 的移动在 300 像素宽的画面里不明显，靠挪碗后定格 1 秒和标签提示。
  - mp4 不进 git（`.gitignore` 的 `*.mp4`），本地在 `outputs/demo_video/demo_video.mp4`。Canvas 由用户提交，截止 11-29 23:59（美东）。

## 第 22 步：实验 2——SmolVLA 自己的内部特征 vs CNN 特征 vs 免训练信号（新方向，11-29）

起因：老师 10-19、11-22 的意见。一是"在成败标签上训练的 MLP 只是基线，不是方法"；二是需要一个假设；三是要和免训练的 Diff-DAgger 比。11-29 用户定下这个方向：

- **假设**（SAFE，Gu et al.，arXiv 2506.09937）：冻结的 VLA 自己的内部特征，比通用图像特征更能区分会失败和会成功的 episode。
- **免训练对照**（Diff-DAgger，Lee、Kang、Kuo，arXiv 2410.14868）：拿 SmolVLA 刚生成的动作块，算它自己的训练损失（flow-matching loss）。分布外时这个损失会升高。

SmolVLA 始终冻结，只训练接在特征上的小预测头。

### 方法

- **22（离线提取）**：每条录像的每一步，用 mp4 帧、状态和任务文字，按 lerobot_eval 的同一套预处理，重新送进冻结的 SmolVLA。
  - 内部特征：用 forward pre-hook 读 action expert 最后一层的隐状态，也就是 `action_out_proj` 的输入，形状为 10 个 Euler 步 × 50 个动作位置 × 720 维。保存对 50 个位置的平均（10×720）和两端的值。
  - flow-matching loss：对重新生成的动作块抽 8 次（噪声, 时间）算损失。
  - 不改 SmolVLA 的任何东西。`--check` 核对过：重算出来的动作块和 `sample_actions` 完全一致（差 0）。
- **数据**：28 次运行，共 1400 条。
  - 无扰动 23 次、1150 条，339 条失败：默认 / A / B / C / D 五组，seed 1000、2000、3000。
  - 3 cm 扰动 5 次、250 条，99 条失败，只用来测试。
  - 在 3090 上跑（课程账户，作业 23618178），两个进程，06:50–09:21。启动脚本 `reports/vla_internal_extract_udc-an28-18.sh`，每次运行的元数据在 `outputs/exp3_internal/extract_meta/`。
- **23（预测器与评估）**：
  - 交叉验证：按场景分 5 折。50 个场景用 `default_rng(0)` 固定打乱，每折 10 个场景；每个测试折的下一折作验证折，用来选 epoch 和阈值，其余三折训练。扰动的 episode 由"测试折包含它那个场景"的模型来打分。
  - 学习型方法：同样的小头分别接在两种特征上，各 3 个种子。
    - 内部特征（`int_`）：720 维，对 10 个 Euler 步取平均。
    - CNN 特征（`cnn_`）：实验 1 用的 ResNet-18（两个相机）+ 状态，1032 维。
    - 小头有四种：MLP、SAFE-MLP（每步分数累加）、GRU、因果 Transformer。
  - 免训练方法：
    - `fm`：每步的 loss。
    - `fm_k5`：连续 5 步的 loss 都超过阈值才报警。
    - `maha`：内部特征到训练折里成功步的马氏距离，不用失败标签。
    - `time`：t/280，作参照。
  - 阈值：所有方法用同一条规则——验证折里成功的 episode 最多 10% 超过它。
- **主要指标是第 20–80 步的 AUROC。** 失败的 episode 都跑满 280 步，成功的提前结束，所以只看步数的 `time` 整条 AUROC 就是 1.000。整条 AUROC 因此不能用来比方法。这个指标是 11-29 早上 23 的冒烟测试（2 次运行，只为验证程序）看到这一点后定的，在完整运行之前。

```bash
# 3090 作业里（实际命令在 reports/vla_internal_extract_udc-an28-18.sh、reports/exp3_internal_udc-an28-18.sh）
python scripts/22_vla_internal_signals.py --runs <28 次运行> --out /scratch/$USER/vla_internal
python scripts/23_internal_predictors.py --internal /scratch/$USER/vla_internal \
  --cnn /scratch/$USER/vla_features /scratch/$USER/vla_features_a40 /scratch/$USER/vla_features_a40_disturb \
        /scratch/$USER/vla_features_riskD /scratch/$USER/vla_features_sig8 \
  --out outputs/exp3_internal --scores /scratch/$USER/vla_exp3_scores
```

### 结果（`outputs/exp3_internal/summary.md`，日志 `reports/exp3_internal_udc-an28-18.log`，11-29 09:46–10:08）

| 方法 | 第 20–80 步 AUROC（无扰动 1150 条） | 场景 bootstrap 95% | 扰动 250 条 | 召回 / 误报（无扰动） | 提前量中位数（步） |
|---|---|---|---|---|---|
| time（参照） | 0.500 | 0.50–0.50 | 0.502 | 1.00 / 0.09 | −7 |
| fm（Diff-DAgger 式） | 0.537 | 0.48–0.59 | 0.580 | 0.81 / 0.11 | −25 |
| fm_k5 | 0.597 | 0.55–0.65 | 0.577 | 0.70 / 0.11 | −14 |
| maha（内部特征，不用失败标签） | 0.659 | 0.57–0.74 | 0.637 | 0.98 / 0.14 | 5 |
| int_mlp | 0.686 ± 0.027 | 0.60–0.79 | 0.638 | 1.00 / 0.10 | 4 |
| int_safe | 0.671 ± 0.009 | 0.57–0.77 | 0.635 | 1.00 / 0.11 | −6 |
| int_gru | 0.683 ± 0.014 | 0.56–0.77 | 0.656 | 1.00 / 0.12 | 7 |
| int_tf | 0.670 ± 0.015 | 0.56–0.75 | 0.665 | 1.00 / 0.11 | 3 |
| cnn_mlp | 0.760 ± 0.017 | 0.69–0.83 | 0.718 | 1.00 / 0.11 | 9 |
| cnn_safe | 0.747 ± 0.018 | 0.67–0.84 | 0.718 | 1.00 / 0.13 | 1 |
| cnn_gru | 0.719 ± 0.028 | 0.60–0.77 | 0.695 | 0.96 / 0.10 | 11 |
| cnn_tf | 0.728 ± 0.017 | 0.61–0.80 | 0.668 | 1.00 / 0.11 | 9 |

表格说明：

- "±"是 3 个种子之间的标准差。区间是种子 0 的结果，按场景做 bootstrap。
- 提前量是相对 08 判定的失败时刻，负数表示失败之后才报警。
- 整条 AUROC 和分组结果见 `summary.md`。

配对差（第 20–80 步，无扰动；按场景 bootstrap，合并三个种子）：

| 比较 | 差 | 95% 区间 |
|---|---|---|
| int_mlp − cnn_mlp | −0.074 | −0.185 到 +0.018 |
| int_safe − cnn_safe | −0.076 | −0.160 到 +0.006 |
| int_gru − cnn_gru | −0.037 | −0.138 到 +0.056 |
| int_tf − cnn_tf | −0.057 | −0.158 到 +0.041 |
| int_safe − fm | +0.134 | +0.045 到 +0.219 |
| int_mlp − fm | +0.149 | +0.046 到 +0.242 |
| maha − fm | +0.122 | +0.061 到 +0.183 |
| fm − time | +0.037 | −0.016 到 +0.085 |

- **假设不成立。** 用同样的小头，内部特征在第 20–80 步不比 CNN 特征好。
  - 四种小头的点估计都低 0.04–0.08，但区间都包含 0，所以也不能说显著更差。
  - 250 条扰动 episode 上也一样：内部特征 0.64–0.67，CNN 特征 0.67–0.72，四个配对差的区间也都包含 0。
- **内部特征比 flow-matching loss 好得多**（+0.13 到 +0.15，区间不含 0）。不用失败标签的 `maha` 也比 `fm` 好。
- **flow-matching loss 在第 20–80 步接近随机**（0.537，区间含 0.5；和 `time` 比 +0.037，不显著）。它整条 AUROC 是 0.934，但提前量中位数是 −25 步，也就是大多在失败之后才升高。
- **报警大多来得晚。** 在召回 1.00、误报约 10% 的阈值上，学习型方法的提前量中位数只有 −6 到 11 步。
- **分组看**（第 20–80 步）：
  - 内部特征在 A、B 组较好（0.69–0.77），默认组和 C 组较差（0.60–0.66）。
  - CNN 特征各组之间差得少（0.64–0.77）。
- **限制**：
  - 离线用的是录像 mp4（AV1 压缩）的帧，噪声也是重新抽的。CNN 特征同样来自 mp4。在线和离线的差别见下一节。
  - 内部特征只试了对 Euler 步取平均这一种聚合。23 还支持 last / first / firstlast，但没有跑，以免挑着结果选。

### 在线旁路：冒烟测试和核对（07 `INTERNAL_SHADOW=1`，24）

以后要做闭环（D′：内部特征风险高时提前重新查询），需要在运行时、用原始帧算出同样的信号。

**旁路怎么做（07a）：**

- 每一步在 `select_action` 之前，用它收到的同一个 batch 再跑一遍 22 的计算。
- 旁路用自己的随机数生成器，种子和 22 `--batch 1` 用的相同（`crc32("<运行名>/<episode>/<步>")`）。
- 全局 CPU / CUDA 随机状态在旁路前保存、之后恢复，执行的动作不受影响。
- 每条存一个 `recordings/<任务>/internal_shadow/episode_XXX.npz`，在录像目录里，不进 git。

**冒烟测试：**

- 设置：seed 1000，检查点默认，2 条，3090 作业 23618178。结果在 `outputs/smolvla_batch_intShadow_20261129_095447/`。
- 核对分两步：
  1. 22 用 `--batch 1 --check` 在同样两条录像上离线重算。
  2. 24（`scripts/24_internal_shadow_check.py`）逐步对比在线和离线的结果，并和 `smolvla_batch_20261126_034050` 逐步对比，结果在 `outputs/exp3_shadow_check/shadow_smoke_check.json`。

```bash
N_EPISODES=2 INTERNAL_SHADOW=1 bash scripts/07_run_smolvla_batch.sh      # 实际命令 reports/internal_shadow_smoke_udc-an28-18.sh
python scripts/22_vla_internal_signals.py --runs outputs/smolvla_batch_intShadow_<时间> --episodes 0 1 --batch 1 --check \
  --out /scratch/$USER/vla_internal_shadowcheck
python scripts/24_internal_shadow_check.py --run outputs/smolvla_batch_intShadow_<时间> \
  --offline /scratch/$USER/vla_internal_shadowcheck --ref outputs/smolvla_batch_20261126_034050 \
  --out outputs/exp3_shadow_check/shadow_smoke_check.json
```

- **旁路不改变 SmolVLA 的行为。**
  - 两条的成败和步数都和 034050 相同：成功 94 步、失败 280 步。
  - 每一步执行的动作和 034050 完全一样（最大差 0.0）。
  - 模型查询 2 次、6 次。
- **记账一致。**
  - 每步一行。
  - 查询步数等于 `model_queries`。
  - 记下的执行动作和录像 parquet 一致（差 0）。
  - 噪声标签等于运行名。
- **在线（原始帧）和离线（mp4 帧，同样的噪声）很接近。**
  - 内部特征逐步的余弦相似度中位数是 0.9995 / 0.9990，相对差中位数 3.1% / 4.5%。相邻两步之间本身就差约 10.5%。
  - flow-matching loss 逐步相关 0.996 / 0.970。差的中位数是 0.0007 / 0.0036，相邻两步之间差 0.013 / 0.022。
- **开销**：
  - 每步中位 436–438 ms（3090；当时 23 也在同一块卡上训练）。
  - 两条的墙钟时间是 56 s / 148 s，034050 是 15 s / 27 s。
  - 按每步约 0.44 s 估算，50 条的默认组会多出约 1 小时（估算，没有实测）。
- **第一次启动（09:48）被我取消了。**
  - 原因：这个作业里用 `srun --overlap -n 1` 起的作业步都只分到 CPU 0，和 23 抢同一个核。eval 4 分钟没有输出。
  - 处理：改成申请 7 个核，用 `taskset -c 1-6` 避开 0 号核，实际跑在 5、6 号核上。
  - 取消的那次只留下 run_meta（`reports/internal_shadow_smoke_udc-an28-18_aborted_cpu0_run_meta.txt`）。

### 还没做

- **D′ 闭环**：内部特征虽然不比 CNN 特征好，用户 11-29 仍决定做 D′。已经做完，见第 23 步。
- 其他聚合方式和 V-JEPA 2 特征（可选）没有跑。

## 第 23 步：D′——用 SmolVLA 内部特征的风险做闭环（11-29）

计划在 `docs/plan_2026-11-29_dprime.md`。它在开始跑之前写好；11:00 补了加种子的一段，那时还没有任何 C′ / D′ 结果。

**要回答的问题：** 把 D 组的风险换成 SmolVLA 内部特征上的风险，闭环成功率和同一块卡上的 C′ 比，有没有差别？

- C′：nas20，只记风险，不按风险提前查询。
- 事先写下的预期：D 对 C 本身就不显著，内部特征离线也不比 CNN 好，所以 D′ 对 C′ 大概率不显著。

### 方法

- **规则**：和 D 组（第 15 步）完全一样。
  - `n_action_steps` = 20。
  - s 是上次查询以来执行的动作数。s ≥ 5 且风险 ≥ τ_high，或 s ≥ 10 且风险 ≥ τ_low，就清空动作队列、马上重新查询。
- **风险**：
  - 每一步先跑在线旁路（第 22 步，07 `INTERNAL_SHADOW=1`），拿到这一步的 `feat_meanH`。
  - 对 10 个 Euler 步取平均，得到 720 维，再用训练折的均值、标准差做 z-score。
  - 输入 23 的 int_mlp 小头。场景 k 用"测试折包含场景 k"那一折的 3 个种子的模型，风险取 3 个 sigmoid 的平均。所以给场景 k 打分的模型从没见过场景 k。
- **模型**：
  - 23 新增 `--save-models`，用 `--methods int_mlp` 重跑了一次。重跑的曲线和第 22 步的完整运行逐值相同（最大差 0.0，`rerun_vs_full.json`）。
  - 15 个模型文件（5 折 × 3 个种子）留在 Rivanna `/scratch`，不进 git。
  - 进 git 的是它们的 `models_index.json` 和 SHA-256（`models_sha256.txt`）。
- **代码**：
  - 07a 新增一种风险配置 `kind: "internal_mlp"`。
  - 新脚本 `scripts/25_dprime.py`，有三个子命令：`config`、`calibrate`、`check`。
  - 09 的组名按运行的 `risk_config.json` 标出"只记内部特征风险"（C′）和"D′ 组"。
  - 07 没有改。
- **阈值**：
  - 规则和 D 相同：在 C′ 上取成功 episode 所有步风险的 50% / 90% 分位数。
  - 结果：τ_low = 0.174，τ_high = 0.382。
  - C′ 失败 episode 的步数里，87% 超过 τ_low，78% 超过 τ_high。
- **运行**：
  - 全部在 3090 作业 23618178 上（`udc-an28-18`，课程账户），seed 1000，episode 0–49。
  - 顺序：两次冒烟 → C′ → 校准 → D′，一前一后跑。
  - 然后补 seed 2000、3000，各跑一对 C′、D′，阈值用 seed 1000 校准的那组。A6000 作业（23618179）一直在排队，所以也在这块 3090 上跑。
  - 两个种子是同时跑的，它们的秒数不能和 seed 1000 比。

```bash
# 1. 存模型并写配置；实际命令 reports/dprime_step1_udc-an28-18.sh
python scripts/23_internal_predictors.py --internal /scratch/$USER/vla_internal --cnn <第 22 步的五个特征目录> \
  --methods int_mlp --out outputs/exp3_dprime/int_mlp_rerun --scores /scratch/$USER/vla_exp3_scores_dprime \
  --save-models /scratch/$USER/vla_exp3_models
python scripts/25_dprime.py config --models /scratch/$USER/vla_exp3_models --out outputs/exp3_dprime/risk_config_shadow.json
# 2. 冒烟、C′、校准、D′，每步后都有检查；实际命令 reports/dprime_step2_udc-an28-18.sh
N_ACTION_STEPS=20 RISK_CONFIG=outputs/exp3_dprime/risk_config_shadow.json RISK_SHADOW=1 INTERNAL_SHADOW=1 \
  bash scripts/07_run_smolvla_batch.sh                                        # C′
python scripts/25_dprime.py calibrate --online-run outputs/smolvla_batch_nas20_riskShadow_intShadow_<时间> \
  --out outputs/exp3_dprime/risk_config_dprime.json
N_ACTION_STEPS=20 RISK_CONFIG=outputs/exp3_dprime/risk_config_dprime.json INTERNAL_SHADOW=1 \
  bash scripts/07_run_smolvla_batch.sh                                        # D′
python scripts/25_dprime.py check --run outputs/smolvla_batch_nas20_riskD_intShadow_<时间> --out outputs/exp3_dprime/check_dprime.json
# 3. seed 2000、3000（加 SEED=...）；实际命令 reports/dprime_seeds_udc-an28-18.sh
# 4. 本地：重算阈值、09 对比、16 合并三个种子；实际命令 reports/dprime_local_checks_yyq.sh，输出 outputs/exp3_dprime/local_checks.log
```

### 检查（都实际跑过）

- **25 check，6 次运行全部通过：**
  - 用保存的模型和旁路存下的特征离线重算每步风险，和在线记下的风险比，最大差 5.0e-06。
  - 每一步"清空"与否、s 的记账，都和按日志重推的规则一致。
  - 查询次数在 `risk.jsonl`、旁路 npz 和 `model_queries` 三处一致。
- **冒烟 1**（只记风险，2 条）：
  - 24 的记账检查通过。
  - 和 11-26 同卡的 nas20 运行（`smolvla_batch_nas20_20261126_043138`）比：第 0 条成败、步数相同；第 1 条在第 40 步分开（这次失败，那次成功）。这是已知的 GPU 不确定性，按计划只报告。
- **冒烟 2**（τ_low = τ_high = 0 的测试配置，只为走一遍清空队列的代码，不进分析）：2 条，规则逼出 39 次查询，规则和日志一致。
- **本地复核**：
  - 用下载的 `risk.jsonl.gz` 重新校准，阈值和整个配置都和 Rivanna 上的相同。
  - 本地重跑 09，数字和 Rivanna 的相同（只有组名不同）。
- **C′ 复现了 043138**：50 条的成败和步数逐条相同。只记风险和旁路都不改变执行的动作，这一点和第 22 步的冒烟一致。

### 结果

**主比较：seed 1000，同一块 3090**（`compare_vs_cprime/`）

| 组 | 成功 | 和 C′ 配对 b / c, p | 每条 VLA 调用（全部 / 成功 / 失败） | 其中规则逼出的（全部 / 成功 / 失败） | 平均步数（全部 / 成功） |
|---|---|---|---|---|---|
| C′（只记内部特征风险） | 38/50 | 参考 | 7.26 / 5.13 / 14.0 | 0 | 140.0 / 95.7 |
| D′（内部特征风险高时提前） | 38/50 | 0 / 0，p = 1 | 18.42 / 8.79 / 48.9 | 15.8 / 6.0 / 46.6 | 140.2 / 96.0 |

- **不显著**，成功的 38 个场景完全相同，符合事先的预期。
- **多出来的查询几乎都花在没救回来的失败上。**
  - 12 条失败，78% 的步数风险 ≥ τ_high，每条被规则逼出 46.6 次查询，一条也没救回来。
  - 成功的每条多查 6.0 次。

**加种子**（`compare_vs_cprime_s2000/`、`compare_vs_cprime_s3000/`、`multiseed/`）

| 种子 | C′ | D′ | b / c, p | 每条 VLA 调用 C′ / D′ |
|---|---|---|---|---|
| 1000 | 38/50 | 38/50 | 0 / 0，p = 1 | 7.26 / 18.42 |
| 2000 | 36/50 | 39/50 | 2 / 5，p = 0.45 | 7.80 / 17.44 |
| 3000 | 34/50 | 35/50 | 4 / 5，p = 1 | 7.90 / 21.18 |
| 合计 | 108/150 | 112/150 | 6 / 10，p = 0.45 | 7.65 / 19.01 |

- 合计用 16 算：D′ 比 C′ 高 2.7 个百分点，按场景 bootstrap 区间 −3.3 到 +8.7，**不显著**。
- `multiseed/report.md` 是 16 写的，表里 C′ 写作"C"、D′ 写作"D"。
- 场景 2、4、29、33、46、47 在三个种子、两组里都失败。

**次要比较：跨卡，seed 1000**（`compare_vs_a40_d/`、`compare_all_vs_cprime/`）

- **D′ 对 A40 上的 D**：38 对 42，b / c = 5 / 1，p = 0.22。
  - 这一对同时换了特征（内部 vs CNN）、训练数据（SmolVLA 自己的 rollout vs eVTA0）和 GPU，分不开是哪个因素。
- **C′ 对 A40 上的 C**：38 对 38，b / c = 3 / 3。换卡本身就会让成败不同。
- **三个种子合计**：A40 上 D 111/150、C 111/150；3090 上 D′ 112/150、C′ 108/150。跨卡，只描述。

**在线风险本身**（25 check，只作描述）

| | 整条 AUROC | 第 20–80 步 AUROC |
|---|---|---|
| C′，三个种子 | 0.998 / 0.998 / 1.000 | 0.685 / 0.651 / 0.574 |
| D′，三个种子 | 0.989 / 1.000 / 0.998 | 0.696 / 0.724 / 0.696 |
| 23 离线 int_mlp（mp4 帧，1400 条） | 0.987 | 0.686 |

- 第 20–80 步的 AUROC 取前 t 步风险的最大值，t = 20、40、60、80 平均，定义和 23 相同。
- 每次运行只有 50 条，所以只描述，不做检验。

**其他：**

- **失败类型**（08 自动分类，没有看图复核）：
  - seed 1000：C′ 没抓到碗 5、掉落 1、放错位置 6；D′ 6 / 0 / 6。
  - 三个种子合计：C′ 17 / 1 / 24；D′ 17 / 0 / 21。
- **开销**：
  - 旁路每步中位 432–443 ms；风险小头本身每步中位 0.83 ms（seed 1000），两个种子同时跑时约 1.07 ms。
  - seed 1000 每条平均 73.2 s（C′）、77.0 s（D′），不开旁路的 043138 是 17.9 s。
  - 旁路里包括 8 次 flow-matching loss 采样；只取特征要多少时间没有单独测。

### 结论

- 把风险换成 SmolVLA 自己的内部特征，闭环成功率没有提高：
  - seed 1000 上，D′ 和 C′ 成功的场景完全相同；
  - 三个种子合计高 2.7 个百分点，不显著。
- 和 D 组一样，提前的查询主要花在失败的 episode 上。风险能认出"这条正在失败"，但那时已经救不回来；第 20–80 步的区分能力只有 0.57–0.72。
- **限制：**
  - 每个种子只有 50 个场景。
  - D′ 对 D 同时换了两个因素，而且跨卡。
  - 补的两个种子是同时跑的，秒数不能比。
  - 失败类型只有 08 的自动分类。

### 产物

- `outputs/exp3_dprime/`：
  - 配置：`risk_config_shadow.json`、`risk_config_smoke_zero.json`（只供测试）、`risk_config_dprime.json`；
  - 25 check 的结果：`check_*.json`；冒烟的 24 / 25 结果：`smoke_*`；
  - 09 的对比表：`compare_*`；16 的合并结果：`multiseed/`；
  - 模型重跑核对：`int_mlp_rerun/`、`rerun_vs_full.json`、`models_index.json`、`models_sha256.txt`；
  - 本地复核日志：`local_checks.log`。
- 8 次运行（不含 `recordings/`）：
  - `outputs/smolvla_batch_nas20_riskShadow_intShadow_*`（C′，含冒烟 1）；
  - `outputs/smolvla_batch_nas20_riskD_intShadow_*`（D′，含冒烟 2）。
  - 每个运行文件夹顶层有 `episodes.jsonl` 和 `risk.jsonl.gz` 的副本，15 / 25 calibrate / 09 / 16 在 git checkout 上就能读。
- 日志和实际跑的脚本：`reports/dprime_*`。

## 第 24 步：实验 1 补充——能多早、多快预测失败（12-07，事后统计）

12-02 课堂展示后补的：老师提到"能多早、多快预测失败"也是失败预测的重要部分。数据 11-26 就有，这里只是统计出来。**这是看过结果之后加的描述，不在事先的计划里；没有训练、没有新跑任何实验。**

```bash
python scripts/26_earliness.py --pred outputs/exp1_predictors_v2_tf --out outputs/exp1_earliness
```

- 输入：`outputs/exp1_predictors_v2_tf/` 的 `episodes.csv`（12 存下的报警步、失败类型、失败时刻）和 `step_scores.csv.gz`（每步风险）。
- 输出：`outputs/exp1_earliness/summary.md`、`earliness.json`、`curves.csv`。报告里的图 3 由 `report/make_figures.py` 从这些文件画出。
- 报警步直接用 12 存下的，不从 `step_scores.csv.gz` 重新推：这个文件只保留 4 位小数，饱和的风险会和阈值打平，重新推的话 MLP / GRU / Transformer 各有 43 / 213 / 173 对（共 1000 对 episode × 种子）报警步不同。
- 环境每秒 20 步（LeRobot 的 LIBERO 环境），所以 20 步 = 1 秒。

**多早（MLP，5 个种子平均，200 条里 53 条失败）：**

| 阈值（误报率） | 类别 | 报了警 | 失败前报警 | 早 ≥10 步 | 早 ≥20 步 | 报警步中位 | 提前量中位（四分位） |
|---|---|---|---|---|---|---|---|
| 在 SmolVLA 上选（0.14） | 没抓到碗（28） | 1.00 | 0.79 | 0.74 | 0.69 | 30 | +33（+11，+39） |
| 在 SmolVLA 上选（0.14） | 放错位置（25） | 0.79 | 0.06 | 0.04 | 0.04 | 155 | −54（−79，−21） |
| 从 eVTA0 搬来（0.51） | 没抓到碗 | 1.00 | 0.96 | 0.96 | 0.95 | 15 | +48（+43，+56） |
| 从 eVTA0 搬来（0.51） | 放错位置 | 0.98 | 0.52 | 0.47 | 0.47 | 86 | +16（−24，+68） |

比例的分母是这一类的全部失败（14 的"在失败前报警的比例"分母是报了警的失败，所以放错位置那格是 0.08，这里是 0.06）。

**多早能分开（到第 t 步为止的最大风险，只和成功的比；括号里是按场景 bootstrap 的 95% 区间）：**

| 第 t 步 | 1 | 10 | 20 | 30 | 50 | 80 |
|---|---|---|---|---|---|---|
| 没抓到碗 | 0.72（0.55–0.86） | 0.75 | 0.84（0.68–0.94） | 0.92（0.81–0.97） | 0.96 | 0.97 |
| 放错位置 | 0.50 | 0.50 | 0.49 | 0.47 | 0.44 | 0.45（0.29–0.62） |
| 全部失败 | 0.62（0.48–0.74） | 0.63 | 0.68（0.51–0.80） | 0.71 | 0.71 | 0.73 |

- 前 80 步合计的 0.70 是两类混出来的：没抓到碗很早就能分开，放错位置到第 80 步都和随机差不多。
- 第 1 步就有 0.72，说明预测器一部分是认出了难的初始场景：eVTA0 训练数据里很可能有同样 50 个初始场景中的 40 个（别的策略跑的；初始画面几乎相同，但 eVTA0 没有记录场景编号，见第 14 步的说明）。去掉目标任务再训练（第 14 步的对照），没抓到碗的报警中位从第 30 步推到第 54 步，提前量从 33 步缩到 9 步。

**多快：** MLP 每步 2.9 ms（3090；两路 ResNet-18 2.7 ms + 头 0.2 ms），是 50 ms 控制周期的 6%；闭环里在线算中位 4.1 ms（A40）。eVTA0-4B 每次 215 ms（A40），超过 4 个控制周期。内部特征在查询那一步不花额外时间，但想每步都有风险就得每步多跑一次 SmolVLA，旁路运行里每步 437 ms（3090，当时同卡在训练）。动作分散度每次查询多 1.2–2.1 s。


## 附：“饼干盒旁的黑碗”任务的标签核对与对比图

任务为 `pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate`，eVTA0 `task_index` = 30。HDF5 是按需额外下载的：2,902,839,091 字节，SHA256 `cd18b4ce…3e24e32`，与 HF LFS ETag 一致。

- **成功/失败数量**：**31 成功 / 19 失败**。HDF5 `attrs.success`、`pre_srpo_aligned_terminal_reward`、`rewards[-1]==1`、split CSV、augmentation report 五个来源给出的数字完全相同。eval manifest 只含 10 条，为 8 成功 / 2 失败。逐条轨迹核对 **50/50 一致**。
- **轨迹长度**：成功轨迹 95–208 步（中位 104）；失败轨迹全部 250 步。
- **示例轨迹**：成功 `traj_3`（T=107），失败 `traj_29`（T=250）。规则是取标签全部一致、且出现在 eval manifest 中、编号最小的那一条。
- **取帧**：起始、中间、结束三帧分别是 t = 0、(T−1)//2、T−1，全部取自 `obs_main_images` 的存储帧。保存的 PNG 与 HDF5 像素逐值一致（误差 0）。
- **对比图**：3000×2240 px，256 px 原图用最近邻放大，没有插值，没有仿真渲染。
- 产物在 `outputs/task_compare/<task>/`：对比 PNG、6 张原分辨率帧、`data_check_report.md/json`、`per_trajectory_labels.csv`。
- 看图观察（未经状态验证）：`traj_29` 结束时，碗歪斜地搭在盘沿上，与“盘子旁”任务中 `released_at_goal` 类失败的样子相同。

### 饼干盒任务 19 条失败的四类划分（`scripts/06_failure_categories.py`）

| 类别 | 条数 | 占 19 条失败 | 轨迹 ID |
|---|---:|---:|---|
| Missed Grasp | 0 | 0.0% | – |
| Dropped Object | 0 | 0.0% | – |
| Wrong Placement | 18 | 94.7% | 2, 10, 12, 13, 19, 21, 22, 24, 25, 29, 32, 35, 38, 39, 42, 44, 45, 49 |
| Other/Unclear | 1 | 5.3% | 46 |
| Timeout（单独统计，可与上面重叠） | 19 | 100.0% | 全部 19 条 |

判定依据（HDF5 里**没有物体位姿**，所以“物体运动”只能间接判断）：

- **抓对了碗**：19 条失败的闭合位置都在成功轨迹抓取中位点 0.3–2.1 cm 以内。
- **碗是否跟着夹爪走**：抬升和搬运过程中，腕部相机里黄色碗沿的像素行位置基本不动（变化 1–6 px，对应相机移动 0.10–0.15 m）。成功轨迹的这个值 ≤ 8 px。碗如果留在桌上，碗沿会随相机高度大幅移动。
- **Wrong Placement**：在盘子上方（距目标中心 0.1–2.0 cm）、t=98–110 时张开夹爪，之后碗一直在盘子上但偏离中心（看图判断，其中 10 条明显搭在盘沿上，8 条只能看出偏心）。LIBERO 一判定成功就会终止 episode，而这些轨迹在之后 140 步以上都没有成功。
- **traj_46 → Other/Unclear**：夹爪只夹住了碗沿（夹爪开口 1.9–2.4 cm，成功轨迹为 0.36–0.61 cm）。t=78 时碗沿在腕部图像中突跳 45 px，同时夹爪开口塌到空夹的宽度，碗落回原位。打滑前夹爪最多上升 5 cm，但无法确定碗是否真正离开过桌面，所以 Missed Grasp 和 Dropped Object 都有可能。按要求不做猜测，记为 Unclear。纯规则判为 Missed Grasp，这是规则与最终标签唯一不一致的一条（一致率 18/19）。
- **Timeout**：19 条都跑满 250 步，只有最后一步 `done=True`，且未成功。成功轨迹最长 208 步。250 是从数据里观察到的最大长度，eVTA0 没有写明步数上限。
- 看图结论（碗沿是否压在盘沿、清晰还是只看出偏心）由 Claude 在 256 px 图像上判断，记录在 `data/labels/cookie_box_failure_review.csv`，未经独立人工复核。

产物（`outputs/failure_categories_cookie_box/`）：

- `failure_categories_per_trajectory.csv`：逐条证据与理由
- `failure_category_summary.csv`
- `failure_category_table.tex`：booktabs + tabularx，已用 pdflatex 编译验证
- `failure_category_table.png` 和 `.md`
- `run_meta.json`

## 复现命令

### Windows（数据部分，已实际运行）

在仓库根目录用 Git Bash 运行：

```bash
python scripts/00_env_check.py
bash scripts/download_evta0.sh all    # 两个任务的 HDF5，校验 SHA256
# 标签/元数据（小文件，已在仓库里，不用重新下载；下面是当初的下载命令）
B=https://huggingface.co/datasets/notmuch2/eVTA0_datasets/resolve/main
for f in README.md data/libero/dataset_metadata.json data/libero/augmentation_report.json \
         eval/libero/demonstrations/progress_trajectory_ids.csv \
         eval/libero/policy_rollouts/policy400_terminal_manifest.csv \
         train/libero/libero_trajectory_split.csv; do curl -sL -o data/evta0_meta/$(basename $f) $B/$f; done
python scripts/03_inspect_evta0.py --hdf5 data/evta0/libero_spatial/pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate_data.hdf5
python scripts/04_failure_taxonomy.py --hdf5 data/evta0/libero_spatial/pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate_data.hdf5 --manual data/labels/failure_types_manual.csv
# 饼干盒任务
COOKIE=data/evta0/libero_spatial/pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate_data.hdf5
python scripts/05_task_frame_compare.py --hdf5 $COOKIE
python scripts/04_failure_taxonomy.py --hdf5 $COOKIE --out outputs/failure_types_cookie_box
python scripts/06_failure_categories.py --hdf5 $COOKIE \
  --features outputs/failure_types_cookie_box/features_and_auto_labels.csv \
  --review data/labels/cookie_box_failure_review.csv --out outputs/failure_categories_cookie_box
```

实际使用的解释器是 `E:\Anaconda3-2024.10-1-Windows-x86_64\python.exe`（Python 3.12.7，h5py 3.11.0，numpy 1.26.4，Pillow 10.4.0）。

### WSL2（第 2–4 步，尚未运行）

1. 在**管理员** PowerShell 中安装 WSL2，然后重启。因为 C 盘空间不足，发行版装到 E 盘：
   ```powershell
   wsl --install --no-distribution
   # 重启后
   wsl --install -d Ubuntu-24.04 --location E:\WSL\Ubuntu-24.04
   ```
2. 进入 Ubuntu 后，按上文"B. 仿真部分"的命令运行（本机仓库在 `/mnt/e/vla_failure_prediction`）：
   ```bash
   cd /mnt/e/vla_failure_prediction
   bash scripts/setup_linux.sh 2>&1 | tee "reports/setup_$(hostname -s).log"
   source ~/miniforge3/etc/profile.d/conda.sh && conda activate lerobot
   python scripts/01_list_libero_tasks.py
   bash scripts/02_run_smolvla_once.sh
   ```
