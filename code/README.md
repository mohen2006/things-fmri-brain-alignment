# 实验复现

从仓库根目录运行。正式计算使用 Python 3.12、PyTorch 2.4.1、torchvision 0.19.1 和 NVIDIA H20。预处理需要 pandas、PyTables、NumPy、Pillow，图表还需要 matplotlib 和 SciPy。[架构实验协议](roi8/protocol.txt) · [脑监督训练协议](training/PROTOCOL.md)

## 数据和预训练权重

从发布者获取 THINGS-fMRI 的 v2 表格归档 `betas_csv.zip`，再按原发布者许可解压刺激图片，得到 `data/object_images/`。预处理命令根据原始刺激标识核对图片顺序，并为每人分别提取 V1、hV4 与双侧 LOC。训练和验证的索引已随代码提供。[脑响应与标注](https://plus.figshare.com/articles/dataset/20492835) · [刺激图片](https://osf.io/jum2f/)

```sh
python -m pip install -r code/requirements.txt
python code/prepare_loc.py data/betas_csv.zip data/loc.npz
python code/prepare_rois.py data/betas_csv.zip data/v1_hv4.npz
python code/prepare_weights.py code
```

## 运行架构比较与脑监督训练

```sh
python code/roi8/run.py --loc data/loc.npz --rois data/v1_hv4.npz --images data/object_images --out runs/roi8
python code/training/train.py --loc data/loc.npz --rois data/v1_hv4.npz --images data/object_images --access-file data/publisher_image_access.txt --out runs/braintrain
```

每条命令使用一个新的输出目录。使用已解压的图片目录时，训练入口仍要求传入 `--access-file` 参数，该路径仅在读取加密的原始图片归档时才会被打开。架构实验输出逐层得分和逐体素向量；训练实验输出评分表、曲线及适配器权重。

## 从正式分数重画论文图表

第一条命令重画图 2、图 4，并用脑响应矩阵复算跨被试 RSA。第二条命令生成图 1、图 3、图 5 和图 6，仅需仓库中的结果与分箱计数。把字体路径替换为支持中文的本机字体。

```sh
python code/figures.py --roi-results results_summary/archives/THINGS_roi8_tables.zip --train-results results_summary/archives/THINGS_braintrain_scores.zip --loc data/loc.npz --rois data/v1_hv4.npz --out runs/paper_figures --font /path/to/chinese-font.ttf
python code/analysis_figures.py --roi-results results_summary/archives/THINGS_roi8_tables.zip --generalization results_summary/archives/THINGS_generalization_summary.zip --histogram results_summary/generalization/reliability_histogram.csv --out runs/paper_figures --font /path/to/chinese-font.ttf
```

## 复现分半可靠性和未见类别检验

下列命令先按会话取回原始重复试次，再在三次类别抽样、三个随机种子、三名留出被试下重新训练三组适配器。每次训练使用 4,800 张图，另用 960 张验证，两个条件共用同一批 100 张测试图。最后一条命令可仅用公开结果包和类别元数据复核论文中的配对比较。[补充实验协议](generalization/PROTOCOL.md)

```sh
python code/generalization/prepare_repeats.py data/betas_csv.zip code/training/baseline_split.npz data/repeats.npz
python code/generalization/study.py --loc data/loc.npz --rois data/v1_hv4.npz --images data/object_images --access-file data/publisher_image_access.txt --repeats data/repeats.npz --out runs/category-study
python code/generalization/summarize.py results_summary/archives/THINGS_generalization_summary.zip code/training/labels.npz runs/category-summary
```

## 使用同一批体素比较两个预测方向

先按前文准备图像、脑响应和八个网络的权重。第一条命令用原归档的验证集分数确定各被试、各脑区的共享体素，复算正向表。第二条命令固定原来选定的反向目标层，在每种体素比例下重新校准岭回归。第三条直接核对课程平台归档并重算表 6，无需 GPU。

```sh
python code/screening/prepare.py results_summary/archives/THINGS_roi8_results.zip results_summary/archives/THINGS_roi8_tables.zip code/roi8
python code/screening/decode.py --code code/roi8 --loc data/loc.npz --rois data/v1_hv4.npz --images data/object_images --access data/publisher_image_access.txt --out runs/screening-reverse
python code/screening/summarize.py results_summary/screening/forward.csv results_summary/archives/THINGS_screening_results.zip runs/screening-table
```
