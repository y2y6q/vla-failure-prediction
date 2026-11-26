# 环境检查报告（2026-11-07）

原始数据：`reports/env_check_windows.json`（由 `scripts/00_env_check.py` 生成）。

## 本机实测

| 项 | 结果 |
|---|---|
| OS | Windows 11 家庭版 中文版 10.0.26300，x64 |
| CPU / 内存 | i7-11800H，15.9 GB |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU，**6 GB** 显存（空闲时已占用约 1.5 GB） |
| 驱动 | 546.30，驱动支持的最高 CUDA 为 **12.3** |
| nvcc / CUDA Toolkit | 未安装（PyTorch wheel 自带运行时，不需要） |
| Python | 系统 `python` = 3.8.0；`py` 还有 3.14；Anaconda base = 3.12.7（conda 24.9.2） |
| 现有 `.venv-libero` | Python 3.8、torch 1.11 CPU、robosuite 1.4 —— **不满足** LeRobot（需要 Python ≥ 3.12） |
| ffmpeg | 未安装 |
| **WSL2** | **未安装**（`wsl --status` 返回“适用于 Linux 的 Windows 子系统没有安装”，exit 50）；BIOS 虚拟化已开启 |
| 磁盘剩余 | C: 17.5 GB，D: 36 GB，E: 81 GB |

## 与官方要求的对照（读取于 2026-11-07）

来源：<https://huggingface.co/docs/lerobot/installation>，<https://huggingface.co/docs/lerobot/libero>

1. **LIBERO 只支持 Linux**：文档原文是“LIBERO requires Linux (`sys_platform == 'linux'`)”，`[libero]` extra 在 Windows 上不会安装。→ **必须用 WSL2（或真 Linux）。目前这一步受阻。**
2. **Python ≥ 3.12**，推荐 `conda create -n lerobot python=3.12`。
3. **驱动**：Linux 默认的 PyTorch wheel 是 CUDA 13 版本，需要驱动 ≥ 580.65。本机 546.30 不够，所以按文档改用
   `pip install --index-url https://download.pytorch.org/whl/cu126 torch torchvision`，并从 CPU index 安装 torchcodec。
   文档说明 cu126 index 会安装 torch 2.14。WSL2 直接使用 Windows 驱动，不需要在 Linux 里另装驱动。
4. **ffmpeg**：torch < 2.10 时必须 `conda install ffmpeg -c conda-forge`；torch 2.14 也可以用系统 ffmpeg。
5. **WSL 中的 evdev**：文档要求在 WSL 中安装 LeRobot 时执行 `conda install evdev -c conda-forge`。
6. **渲染**：文档对无头机器建议 `MUJOCO_GL=egl`。WSL2 下 EGL 能否走 NVIDIA 加速**尚未验证**；不可用时用 `MUJOCO_GL=osmesa`（CPU 软件渲染，较慢，但不影响成功判定）。

## 风险

- **C 盘只剩 17.5 GB**：WSL 默认装在 C 盘，conda、torch、LeRobot 加模型缓存大约要 10–15 GB，空间不够用。建议把发行版装到 E 盘（见 README 第 1 步）。
- **显存 6 GB**：SmolVLA 约 0.45 B 参数，单环境 batch=1 推理预计够用，但没有实测。
- **cu126 搭配 12.3 驱动**：依赖 CUDA 12.x 小版本兼容。如果 `torch.cuda.is_available()` 为 False，可以升级 Windows 驱动到 ≥ 580.65，再改用默认 wheel。
