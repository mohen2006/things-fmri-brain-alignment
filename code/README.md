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

## 运行两个实验

```sh
python code/roi8/run.py --loc data/loc.npz --rois data/v1_hv4.npz --images data/object_images --out runs/roi8
python code/training/train.py --loc data/loc.npz --rois data/v1_hv4.npz --images data/object_images --access-file data/publisher_image_access.txt --out runs/braintrain
```

每条命令使用一个新的输出目录。使用已解压的图片目录时，训练入口仍要求传入 `--access-file` 参数，该路径仅在读取加密的原始图片归档时才会被打开。架构实验输出逐层得分和逐体素向量；训练实验输出评分表、曲线及适配器权重。

## 从正式分数重画论文图表

下列命令从已发布的结果表重画两张主图，并用脑响应矩阵复算跨被试 RSA。把字体路径替换为本机已安装的中文字体路径。

```sh
python code/figures.py --roi-results results_summary/archives/THINGS_roi8_tables.zip --train-results results_summary/archives/THINGS_braintrain_scores.zip --loc data/loc.npz --rois data/v1_hv4.npz --out runs/paper_figures --font /path/to/chinese-font.ttf
```
