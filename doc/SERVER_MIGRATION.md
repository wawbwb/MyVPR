# 训练服务器源码同步与新服务器准备

这次同步以云端最新 `main` 为基础，补充服务器尚未发布的源码、配置、测试、实验实现和精简报告。没有在旧训练工作区执行 pull、checkout、reset 或清理；运行中的五臂训练不受文件覆盖影响。

## 拉取

```bash
git clone https://github.com/wawbwb/MyVPR.git
cd MyVPR
# 已克隆且工作区干净时：git pull --ff-only origin main
```

仓库里的 `logs/` 有些文件其实是实验源码，不能一概当成缓存：当前实现会读取这些目录中的 `model.py`、`network.py`、官方 SALAD 源码快照和基线采样合同。本次保留它们的原相对位置。

## 包含与排除

- 包含：项目源码、配置、测试、实验 `.py`、说明和最终报告、少量协议/指标 JSON。
- 包含：基线固定地点采样日程与地点索引，保证跨服务器实验仍能采用相同采样流。
- 包含：SALAD 官方 Nordland 的三份清单/真值 `.npy`，属于小型评测元数据，不是图像/特征缓存。
- 少量基线 `.npz` 是逐查询 Top-K/布尔命中证据，用于配对检验，不含图像特征；仅按显式白名单纳入。
- 不包含：任何模型 checkpoint/权重、训练状态、数据集图像、特征或相似度矩阵、逐步训练日志、PID/状态/锁、下载包、生成画廊和缓存目录。
- 历史源码可能引用已清理的退役缓存。这是研究归档，不保证每个退役实验都可仅靠 Git 重建。

## 新服务器另行准备的本地输入

1. 按 `environment.yml` 准备环境；近期 SALAD 实验还需要兼容的 PyTorch/torchvision、pytorch-metric-learning、pynvml、pandas/scipy/Pillow 等。BF16 要求支持 BF16 的 NVIDIA GPU。
2. 准备 GSV-Cities 全量23城62514地点及 `Dataframes/`、`Images/`，放到 `datasets/gsv_cities/` 或建立软链接。
3. 准备 `datasets/pitts30k-test/`、`datasets/msls-val/`、`datasets/nordland/images/test/`；Git 不包含这些图像。
4. 准备原始 Meta DINOv2 源码目录 `~/.cache/torch/hub/facebookresearch_dinov2_main/` 和 `~/.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth`。本次没有把它们作为权重推送到 Git。
5. 若运行五臂对照，需自行把原 `logs/chapter3_salad_official_aligned_v1/base_aligned/final.pt` 传到新服务器同一相对位置，以执行只读基线机制诊断。该基线是对照，五个新臂仍各自从原始 Meta + 同seed SALAD初始状态训练。需要继续某个已进行的训练时，还必须另行传输对应 `training.pt`；Git 不承载训练进度。

Nordland 主表直接读取 `logs/chapter3_salad_official_spclf_f128_v1/official_nordland/` 的官方三个 `.npy`：27592冬季图库、2760夏季查询、±1帧。镜像本地目录名相反：`images/test/queries/` 是冬季图库，`database/` 是夏季序列。不能按目录英文名猜季节。

## 安全启动一个新运行

原实验脚本保留了原机器 GPU UUID。不要在另一张 GPU 上直接照搬旧 `launch.py`，也不要把已经归档的 `complete.json` 当成模型权重存在。

先做只读输入检查（不会训练，不初始化 CUDA 模型）：

```bash
python scripts/launch_chapter3_portable.py --experiment logs/chapter3_salad_aligned_abc_v1 --gpu 0
```

准备好输入后，显式在一个新的输出目录启动：

```bash
PYTHONDONTWRITEBYTECODE=1 python -B scripts/launch_chapter3_portable.py \
  --experiment logs/chapter3_salad_aligned_abc_v1 \
  --gpu 0 --output logs/chapter3_salad_aligned_abc_server2_v1 --run
```

启动器只复制源码和用户批准的A规格到新目录；仅在新进程内覆盖 GPU UUID/锁标识，不修改历史脚本、不下载权重，也不会在此次 Git 同步中自动运行。它用于重新开始一次独立实验，不会在缺少 checkpoint 时假装接续旧训练。

当前五臂：A跨冻结边界融合（gamma已获批0.10）；768-d解耦EMA×2；动态dustbin；静态打分原型正交正则；解耦EMA×1。前三臂完成后先输出阶段报告，再执行后两臂。每臂4168更新，沿用 `base_aligned` 的优化器、GradCache和官方Sinkhorn路径，严禁混用旧协议结果作为新基线。

## 同步边界

服务器旧工作区的 `main` 可能继续落后于云端，因为本次从独立暂存区制作提交并推送，没有覆盖在跑代码。等训练结束后再处理该工作区的快进/归并，不要在训练期间直接用云端覆盖它。新服务器从云端 `main` 克隆即可取得本次合并后的代码。
