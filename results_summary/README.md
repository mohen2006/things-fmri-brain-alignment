# 结果表与图

正式论文包含架构比较与脑监督训练两个实验。CSV 中的相关系数保留原始精度，首页与论文四舍五入至三位小数。

| 文件 | 内容 |
|---|---|
| [架构比较均值](architectures/group_means.csv) | 每个网络、脑区和预测方向在验证选层后的三人均值。图 1 对应预训练模型的 native 特征。 |
| [逐被试选层](architectures/validation_selected.csv) · [逐层得分](architectures/all_layer_scores.csv) | 选中的网络层、验证及测试表现，以及包含随机初始化对照在内的 2,160 条逐条件记录。 |
| [预训练增益](architectures/pretraining_gain.csv) · [逐体素选层](architectures/per_voxel_selection.csv) | 预训练与三个随机网络的比较，以及逐体素与整个脑区选层的敏感性分析。 |
| [训练条件均值](training/group_means.csv) · [训练逐项得分](training/scores.csv) | V1、hV4 和 LOC 的编码、解码、RSA、有效秩与分类结果。得分表有 144 行，包含冻结参照。 |
| [训练曲线](training/curves.csv) · [运行记录](training/COMPLETE.json) | 39 次视觉适配器训练，每次 6 轮。种子为 11、22、33。 |
| [跨人 RSA 参照](training/between_subject_reference.csv) | 每个脑区用另两名被试的平均图片距离排序，与留出被试的排序求 Spearman 相关。 |
| [架构比较图](figures/bidirectional_prediction.png) · [逐被试训练比较图](figures/held_out_subjects.png) | 论文两张主图的高分辨率版本。 |

**三个指标的读法。** 正向和反向均先对每个体素或特征通道跨测试图片求 Pearson 相关，再取目标单元的中位数。RSA 对两套表征的 4,950 个配对距离求 Spearman 相关。训练条件先在同一被试内平均种子，再平均被试。三名被试约束了总体推断，跨人 RSA 提供表征结构参照。

**文件来源。** [运行归档](archives/)保留了课程平台八模型研究的原始结果及其汇总，还有训练研究的完整数值表和固定划分。训练得分压缩包抽取自原始归档，内含每轮损失和运行元数据。单独列出的 CSV 便于在 GitHub 直接预览。[校验清单](../FILES_SHA256.txt)

**早期实验。** [两种 ResNet](pilots/two_resnets/)和[四种网络的分层比较](pilots/four_networks/)给出本组在双侧 LOC 上的前期结果。各阶段复用了测试图片，解释时应作为同一数据集上的逐步探索。
