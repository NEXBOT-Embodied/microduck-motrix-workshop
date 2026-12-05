# MicroDuck × Motrix 行走强化学习工作坊

用 MotrixLab 训练 MicroDuck，在 MotrixSim 中观察行走。第一版提供三份教学模型（A 组参考模型、走偏示例、直行候选）、带中文注释的行走配置，以及修改参数、训练、回放和录制的统一入口。

## 教学资料

[教学方案与技术说明](docs/课堂讲义.md)包含教学安排、强化学习基础、平台分工、工程运行、参数实验与结果分析，配有 13 幅技术图示和真实仿真画面。人员分工、课前准备及待落实事项见[教学实施与保障方案](docs/教学实施与保障方案.md)。

环境配置、操作报错与训练结果说明见[常见问题与故障处理（FAQ）](docs/常见问题与故障处理.md)。

实际运行记录：[20 秒短训练回放](docs/media/本次短训练回放.mp4)。

<img src="docs/images/04_行走观察对照.png" alt="小鸭子行走观察对照" width="640">

## 环境检查与策略回放

在已完成课前环境准备的电脑上，从工程根目录执行。以下示例使用 Windows PowerShell。在 macOS 或 Linux 上，将每条命令开头的 `.\tools\lesson.cmd` 换成 `sh tools/lesson.sh`，参数相同。

```powershell
.\tools\lesson.cmd check --brief
.\tools\lesson.cmd play --case a
.\tools\lesson.cmd play --case drift
.\tools\lesson.cmd play --case straight
```

完成当前案例回放并关闭仿真窗口后，再执行下一条命令。`a` 是 A 组参考模型：教师用 `configs/walking_constraints_A.yaml` 从课堂起步模型续训 256 轮得到的模型，供学员与自己的 B 组结果对照。`drift` 是走偏示例；`straight` 是直行候选，也是课堂续训的起始模型。

## 奖励参数对照实验

A 组模型已随工程提供，学员只需完成 B 组实验。复制 `configs/walking_constraints_A.yaml`，将副本命名为 `walking_constraints_B.yaml`，把其中的 `task.rewards.penalty_heading_rate.weight` 从 `-20.0` 改为 `-25.0`，其余参数保持一致。然后依次执行：

```powershell
.\tools\lesson.cmd train --steps 256 --constraints configs/walking_constraints_B.yaml --dry-run
.\tools\lesson.cmd train --steps 256 --constraints configs/walking_constraints_B.yaml --render
.\tools\lesson.cmd play-trained --latest
.\tools\lesson.cmd play-trained --latest --record --seconds 20
```

上述命令依次完成参数核对、训练、回放及视频保存，随后用 `play --case a` 回放 A 组参考模型并对照观察。`256` 表示新增的并行采样循环数，用于验证操作流程。训练结果位于 `outputs/training_outputs/local_tutorial/`。完成 B 组后，可以再次复制配置做拓展实验：继续加大这一权重，或保持 `-20.0` 不变、改用其他参数。

## 工程结构与核心算法

| 功能 | 文件或目录 |
| --- | --- |
| 全部行走约束与中文注释 | `configs/walking_constraints.yaml` |
| A 组参考配置（B 组练习的复制来源） | `configs/walking_constraints_A.yaml` |
| YAML 加载与任务配置 | `src/microduck_course/constraints.py` |
| 教学任务与航向变化率惩罚 | `src/microduck_course/task.py`、`heading_rewards.py` |
| 训练和回放适配 | `src/microduck_course/runtime.py` |
| FastSAC 的 Actor、Critic 与经验池 | `upstream/MotrixLab/motrix_rl_builtin/src/motrix_rl_builtin/fastsac/` |
| MicroDuck 的 MJCF、URDF、网格与关节表 | `models/microduck/` |
| 三份课堂模型及对应配置 | `policies/source_runs/` |
| 契约检查 | `checks/` |

## 课前环境准备

从工程根目录运行。安装器使用 Python 3.12 和仓库内固定版 MotrixLab 的依赖锁，在 `upstream/MotrixLab/.venv` 中安装课程环境。

| 平台 | 安装命令 | 默认 PyTorch |
| --- | --- | --- |
| Windows x86_64（需 Git for Windows） | `powershell -ExecutionPolicy Bypass -File .\install.ps1` | CUDA 12.8 |
| macOS Apple Silicon（原生 arm64 终端） | `sh install.sh` | macOS 原生构建 |
| Linux x86_64（glibc 2.28 或更新） | `sh install.sh` | 检测到可用 NVIDIA 驱动时选 CUDA 12.8，其余情况选 PyPI 默认构建 |

Linux 可用 `sh install.sh --gpu cuda` 显式选择 CUDA。Windows 和 Linux 可用 `--gpu default` 选择 PyPI 默认构建。Linux 上该构建包含随 PyTorch 分发的 CUDA 库，也可在 CPU 上运行。课堂续训按 CUDA、MPS、CPU 的顺序选用可用设备。固定版 MotrixSim SDK 的平台范围见上表。

安装器优先使用中科大 uv 镜像、南京大学 Python 和 CUDA wheel 镜像、阿里云 PyPI 镜像，MotrixSim SDK 从 Motphys 自有源下载。国内镜像失败时会用官方源重试，也可加 `--official` 直接使用官方源。

安装结束后会运行课堂环境检查。macOS 和 Linux 可以用以下命令重复检查和回放。

```sh
sh tools/lesson.sh check --brief
sh tools/lesson.sh play --case drift
```

原生回放窗口需要图形桌面和可用的图形驱动，Linux 还需要 Vulkan 运行库。若已有可用环境，可把 `COURSE_PYTHON` 指向该环境的 Python。否则课堂入口按本工程 `.venv`、`upstream/MotrixLab/.venv` 的顺序查找。安装只在课前进行。

Windows x64 和 Ubuntu x86_64 虚拟机另有显式选择 PyTorch CPU 或 CUDA 构建的入口。以下示例安装 CPU 构建，已有 uv 和 Python 3.12 可复用，缺失时会下载并校验。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\install_course.ps1 -Backend cpu
.\tools\lesson.cmd check --brief --allow-cpu
```

```bash
bash tools/install_course.sh --backend cpu
bash tools/lesson.sh check --brief --allow-cpu
```

验收 NVIDIA 环境时，安装时选 `cuda`，检查时使用 `check --brief --require-cuda`。安装和验证细节见[国内源安装与验证](docs/国内源安装与验证.md)及[虚拟机 Codex 验证提示词](docs/虚拟机Codex验证提示词.md)。

## 第一版状态与来源

算法为 FastSAC，最终行走画面由 MotrixSim 展示。直行候选的已有严格测试为六次通过五次，课堂实验继续比较方向、迈步和稳定性。第二引擎 Sim2Sim 尚待实测；本课不做 Sim2Real。

MotrixLab 固定提交为 `1ddb9743c220c3a1e234ea0237d5ce9cc56d0499`。上游代码、机器人模型各自的来源与许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)，发布快照说明见 [upstream/README.md](upstream/README.md)。本仓库未另行为用户自有代码指定开源许可证。
