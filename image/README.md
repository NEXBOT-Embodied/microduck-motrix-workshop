# 教师镜像准备包

`image/Dockerfile` 用于构建 Linux x86_64 的 NVIDIA GPU 训练镜像。RoboGo 和算力自由的镜像接入方式、GPU 调度和图形访问方式仍需各平台确认。

## Docker 训练镜像

镜像复用课程安装器和 MotrixLab 的 `uv.lock`，包含 Python 3.12、CUDA 12.8 版 PyTorch、MotrixSim、MicroDuck 网格和教程使用的两个固定检查点。构建可在无 GPU 的 Linux Docker 主机执行。Windows 无 WSL 时，可通过 SSH 在同一台 Linux 构建机或租赁实例上执行。运行 GPU 训练时，实例需要支持 CUDA 12.8 的 NVIDIA 驱动和 NVIDIA Container Toolkit，或由算力平台完成等效的 GPU 注入。

在仓库根目录构建。使用 `--build-arg PACKAGE_SOURCE=mirror` 可优先从国内镜像下载 Debian、Python 和 PyTorch 依赖，下载失败时回退到官方源。MotrixSim SDK 仍使用 Motphys 源。

```sh
docker build --platform linux/amd64 -f image/Dockerfile -t microduck-workshop:cu128 .
docker run --rm --network none microduck-workshop:cu128
docker run --rm --gpus all --network none microduck-workshop:cu128 \
  sh tools/lesson.sh check --require-cuda
```

构建时会离线创建 MotrixSim 环境并 reset。随后两条 `docker run` 命令分别验证离线依赖及检查点、GPU 可见性。用真实短训验证 FastSAC 和 checkpoint 保存。镜像默认以 UID/GID `1000:1000` 运行，平台挂载的输出目录需允许该用户写入。每个学员实例使用独立持久盘。

```sh
docker volume create microduck-outputs
docker run --rm --gpus all --network none \
  -v microduck-outputs:/opt/microduck-course/outputs \
  microduck-workshop:cu128 \
  microduck-course train --classroom configs/teacher_local_smoke.yaml \
    --from-scratch --student cloud-smoke
docker run --rm --network none \
  -v microduck-outputs:/opt/microduck-course/outputs \
  microduck-workshop:cu128 ls -l outputs/training_outputs/cloud-smoke
```

验收时核对运行清单的 `status: completed`、`checkpoint` 和 `checkpoint_sha256`，并检查 `motrix_runs` 下的训练指标。使用教程的固定检查点续训时，在同样的 GPU 和持久盘设置下将容器命令换成 `sh tools/lesson.sh train --steps 256 --yaw-weight -25`。该入口使用 512 个并行环境，资源需求高于 32 环境短训。`microduck-course train` 的课堂 `starter` 由 `configs/policies.yaml` 单独登记。

平台支持从仓库拉取镜像时，使用平台指定的镜像仓库和标签。支持上传 Docker 归档时，在构建机导出下面的文件。

```sh
docker save -o image/microduck-workshop-cu128.tar microduck-workshop:cu128
gzip image/microduck-workshop-cu128.tar
```

平台的 Docker 配置需映射输出持久盘到 `/opt/microduck-course/outputs`。如需持久化 `collect` 生成的提交包，再挂载 `/opt/microduck-course/submissions`。交互窗口与离屏录像需要在目标平台验证图形环境和驱动能力。

## 整机模板准备

推荐先在平台提供的一台 Linux GPU 测试实例中验证，整套课程放在 `/opt/microduck-course` 或平台分配的课程工作目录。每人获得可写工作副本和独立 outputs，不让 50 人共写教师目录。

镜像应包含：固定版 MotrixLab 源码与锁文件、完整 MicroDuck 网格、MotrixSim SDK、Torch/FastSAC 依赖、可访问的远程图形环境、课程 package、参考/起步真实策略与元数据、教师 PPT/手册/FAQ、已录制真实演示视频。无需 Sim2Real/硬件控制栈。

## 构建顺序

1. 供应方确认镜像格式（整机模板、Docker 还是平台环境快照）、GPU 型号/驱动、系统、远程桌面、学员目录隔离和持久盘。
2. 教师在测试实例准备所需图形运行库和 NVIDIA 驱动。
3. 在工程根目录运行 `sh image/prepare_linux.sh --apply`。它调用课程安装器，以 CUDA 12.8 配置安装固定版 MotrixLab 和课程包，并导出依赖版本。依赖下载需要网络和可访问的 MotrixSim SDK 源。
4. 核对脚本保存的 `image/runtime-freeze.txt`。
5. 运行 `check --runtime`，再做官方/本课程训练及 MotrixSim 窗口和离屏录制验收。
6. 实际训练并观看 reference、starter，填写 `configs/policies.yaml`。两项当前均缺失，构建脚本不会生成假权重。
7. 冷启动复制 2 份学员实例，逐项验证文件写入、策略保存、端口和桌面相互隔离；之后按验收计划逐级升至 50 人真实并行训练。
8. 冻结版本、保存 `uv.lock` 与 `uv pip freeze`、包清单、平台模板 ID、教师演示视频及验收记录。平台 ID/账号等保存在主办方私密清单，不写入可公开课程仓库。

## 提供给平台方的确认事项

| 项目 | 必须拿到的答复 |
|---|---|
| 并发使用方式 | 50 人每人独立代码、训练进程、仿真实例与可写盘；同镜像可创建多实例 |
| GPU / CPU | 单用户配额、50 人同时训练的总配额、超额行为、排队是否会中断课堂 |
| 图形能力 | MotrixSim 原生窗口通过什么桌面/流媒体协议访问，或是否支持真实离屏渲染 |
| 持久化 | 断线、实例重启后代码/checkpoint/日志是否保留 |
| 模板发布 | 教师复制模板的权限、版本冻结、回滚方式、是否可禁止学生改共享基镜像 |
| 登录 | 主平台和备用平台各至少覆盖最终名单，课前实测有效，不在材料中公开账号 |
| 容量 | 登录、同时拉起实例、训练和图形会话分别压测；“50 人登录”不足以证明“50 人独立训练” |

详细运行门槛与记录表见 `acceptance_plan.md`。
