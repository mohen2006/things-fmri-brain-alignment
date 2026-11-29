# 视觉网络与人类视觉皮层的双向预测及脑监督训练效应

中国科学院大学《认知神经科学》第 14 组课程项目。我们用 THINGS-fMRI 研究两个问题：不同视觉脑区分别与网络的哪一层对应？如果把“让脑活动能预测网络特征”也写进训练目标，模型的视觉表征会发生什么变化？

**八种网络都以浅层最好地预测 V1。训练和读出校准均排除测试类别后，双向训练仍使三名留出被试的 hV4 更容易预测模型特征，反向相关均值从 0.585 升至 0.663。未见类别上的整体表征相似性从 0.050 降至 0.040。**

- [课程论文 PDF · 12 页](report/course_report.pdf) · [可编辑的 Word 稿](report/source/course_report.docx)
- [实验环境、数据与复现命令](code/README.md)
- [论文六幅图、结果表及指标说明](results_summary/README.md)

## 八种网络在三个脑区的表现

三名被试分别观看自然物体图片。每名被试用 7,200 张图拟合映射、1,440 张图选层与正则化系数，并在 100 张新图片上评分。测试图来自训练中出现过的类别，每张的脑响应取 12 次测量的均值。

我们比较五种 CNN（AlexNet、VGG-16、ResNet-18、DenseNet-121、MobileNetV2）、两种 Transformer（ViT-B/32、Swin-T）和一种混合网络（MaxViT-T）。每个网络预选浅、中、深三层，用岭回归分别预测脑区体素或模型特征通道。

![八种预训练网络在 V1、hV4、LOC 上两个方向的测试相关](results_summary/figures/bidirectional_prediction.png)

在每个脑区的 24 次正向选层（8 个网络 × 3 名被试）中，V1 全部选中浅层；hV4 有 17 次选中中层、7 次选中深层；物体选择性的外侧枕叶复合体（LOC）有 13 次选中中层、11 次选中深层。每格为三名被试等权平均的测试相关，正向和反向各自在验证集上选层。[模型与脑区均值](results_summary/architectures/group_means.csv) · [逐被试选层](results_summary/architectures/validation_selected.csv)

## 脑监督训练改变了什么

在 ResNet-18 第三残差组上训练轻量视觉适配器。每次用两名被试的 hV4 提供训练信号，在第三名被试上评估。本组方案在 Lu 与 Wang 的正向脑监督方法上增加反向训练项。错配对照只将反向项的脑响应在同一类别内互换，保留正确的正向配对。

| 训练条件 | 特征→hV4 *r* | hV4→特征 *r* | 表征相似性 ρ | 分类 Top-1 |
|---|---:|---:|---:|---:|
| 原始冻结特征 | 0.187 | 0.330 | −0.072 | — |
| 仅分类训练 | 0.198 | 0.570 | 0.073 | 14.0% |
| Li 等方法改编 | 0.201 | 0.502 | 0.069 | 28.0% |
| Lu 与 Wang 方法改编 | 0.202 | 0.581 | 0.077 | 17.0% |
| 本组双向训练 | 0.203 | **0.644** | 0.076 | 10.8% |
| 本组反向同类错配 | 0.202 | 0.623 | 0.071 | 11.2% |

相比 Lu 改编，加入反向项使三名被试的反向相关分别提高 0.066、0.062 和 0.060。相比同类错配，正确配对的平均额外增益为 0.021。与此同时，特征有效秩从 Lu 改编的 4.58 降至 3.85，提示模型特征的变异集中到了较少的方向。本研究观察到的改善主要体现在可解码性上。[逐被试与种子结果](results_summary/training/scores.csv) · [三个脑区的训练条件均值](results_summary/training/group_means.csv)

![以 Lu 正向监督为零基线，相同留出被试在反向同类错配和双向训练时的 hV4 反向相关变化与 RSA 变化](results_summary/figures/held_out_subjects.png)

正反向 *r* 都用留出被试的训练图片单独校准读出，RSA 则直接比较 100 张测试图片的成对距离排序。三名被试、同一套测试图和固定的视觉适配器限定了这些结论的适用范围。

## 分半可靠性和未见类别

两组训练使用相同的 100 张官方测试图，每张图取 12 次重复测量的平均响应。两组均使用 480 类、4,800 张训练图和 960 张验证图。未见条件在训练适配器、拟合留出被试的读出及验证选参时排除全部测试类别。固定三次类别抽样、三个训练种子和三名留出被试，共完成 162 次训练。下表给出 hV4 到模型特征的相关。

| 测试类别 | Lu 正向监督 | 双向训练 | 反向同类错配 | 双向减 Lu | 双向减错配 |
|---|---:|---:|---:|---:|---:|
| 已见 | 0.592 | 0.675 | 0.637 | +0.084 | +0.039 |
| 未见 | 0.585 | 0.663 | 0.623 | +0.078 | +0.040 |

同一测试类别在适配与校准过程中是否出现，由两组训练条件控制。ImageNet 预训练可能包含相近类别，三次抽样也共用同一套测试图。[逐被试结果](results_summary/generalization/subject_means.csv) · [逐种子配对差值](results_summary/generalization/paired_differences.csv) · [类别划分](results_summary/generalization/category_splits.npz)

![未见类别的 hV4 反向预测增益。空心圆、方块和三角区分三次类别抽样，各含三个训练种子。菱形和右侧数值给出每名被试九次配对差值的均值。](results_summary/figures/unseen_category_differences.png)

另将每名被试的 12 个会话按奇偶分为两半，对每个体素跨 100 张图计算相关。三个脑区的分半相关中位数如下。

| 被试 | V1 | hV4 | LOC |
|---|---:|---:|---:|
| 01 | 0.121 | 0.090 | 0.099 |
| 02 | 0.092 | 0.142 | 0.102 |
| 03 | 0.047 | 0.069 | 0.054 |

该指标衡量同一体素在两个独立会话集合中的稳定性。反向读出从多个体素预测模型通道，两种相关的数值不能直接换算。[逐脑区四分位数](results_summary/generalization/reliability.csv) · [实验协议](code/generalization/PROTOCOL.md)

## 数据与文献

- Hebart 等，THINGS-data 的自然图像与人类脑活动数据。[数据论文](https://doi.org/10.7554/eLife.82580) · [fMRI 数据](https://plus.figshare.com/articles/dataset/20492835) · [刺激图片](https://osf.io/jum2f/)
- Muzellec 与 Kar，模型和脑表征的双向预测。[Nature Machine Intelligence, 2026](https://doi.org/10.1038/s42256-026-01204-0)
- Li 等，利用神经表征相似性训练视觉模型。[NeurIPS, 2019](https://proceedings.neurips.cc/paper/2019/hash/70117ee3c0b15a2950f1e82a215e812b-Abstract.html)
- Lu 与 Wang，利用人类 fMRI 信号优化视觉模型。[Cognitive Neurodynamics, 2025](https://doi.org/10.1007/s11571-025-10252-y)
