# 复现范围与差异

## 可核对的来源

- 论文：Yuli Liu, Christian Walder, Lexing Xie, Yiqun Liu. *Probabilistic Attention for Sequential Recommendation*. KDD 2024: 1956–1967. DOI: https://doi.org/10.1145/3637528.3671733。
- 官方实现：https://github.com/l-lyl/PAtt ，下载提交 `cefe8b639f9a03c7c4e4da515046909079b472a3`。
- 框架：https://github.com/THUwangcy/ReChorus ，下载提交 `c164ec4303cc20ddcfbd1b57de366a481811d1e5`。
- 课程给定的 ReChorus 软件学报论文、作业要求。
- 论文全文下载端点返回 HTTP 403；未声称完成全文逐式核验。算法对应的是公开代码实际运行分支，不能当作完整论文所有变体的复现。

## 已实现的核心

官方 `modules.py:DPPAttention.forward` 的实际分支依次执行：Q = Linear(X)，F = Q ⊙ Q，L = FFᵀ；计算全部二元子矩阵的行列式；对二元概率取负并叠加负的核对角线；除以 sqrt(d)，施加因果掩码、softmax；以 X 为值聚合，再通过残差、LayerNorm 和 FFN。这里没有使用其声明但闲置的 key/value 参数，也没有执行注释中的类别核分支。适配文件是 `ReChorus/src/models/sequential/PAtt.py`。

## 有意改动

1. 官方实现把每个子矩阵搬到 CPU 求行列式再调用 `.cuda()`，且部分尺寸固定。本实现用二阶行列式的解析式进行批量计算，支持 CPU、任意批量和长度。float64 的显式求行列式对照测试验证二者等价。
2. 官方把二元行列式展平成一维后调用 `torch.triu`，不符合该接口要求，也不等于唯一物品对求和。本实现以 i>j 的有效二元项求和，执行可解释的二元子集归一化。这是对意图的修正，不声称逐位复刻原代码错误。
3. 每个查询位置仅使用其历史前缀进行归一化，排除 padding。多层情形也不会通过全序列归一化泄露未来。最终位置可见全部输入历史，仍不包含预测目标。
4. 因可变长度批处理引入 padding，需要掩码和单元素安全分母；保留官方 1e-5 子矩阵对角稳定项，分母下界为 1e-12。稳定项使其成为数值近似，不能把稳定后的重复索引项解释为真实二元子集。
5. 接入 ReChorus 的 SequentialModel、SeqReader、Dataset、BaseRunner、BPR 排序损失和评测。作者 trainers.py 第121–141、192–198行按有效位置分别计算正负样本二元交叉熵，本文采用单负例分差损失；本实验为框架内统一协议下的核心机制迁移，不是原论文表格数值重现。
6. 使用 64 维、10 步历史、单层，dropout=0.2，lr=0.001，weight_decay=1e-5；每次最多训练 20 轮、验证集 NDCG@10 按框架默认规则早停（耐心值 5，另检查最近 5 轮单调不增）。三个种子为 2026/2027/2028；不保证已收敛，未做大规模超参搜索。
7. 本项目未实现类别感知核或论文所有多样性实验。扩展统计仅报告在固定候选集内的类别覆盖和目录覆盖，不能替代论文全目录多样性结论。
7. 作者 modules.py 在 softmax 后执行 attn_dropout，但 README 的 Beauty 命令将其概率设为0，因此此处与示例等效。作者 main.py 对验证和测试使用 full_sort=True。当前 PAttBlock 仅在投影和前馈输出处应用 dropout，另有输入 dropout。此处保留已训练的结构，避免改变检查点对应的训练协议。

## 数据协议

Grocery 直接使用 ReChorus 官方提供的完整 train/dev/test 和固定 99 个负样本。审计发现其验证集有6336行、测试集有6363行包含重复负样本；没有与用户全历史交互物品重叠。为保留框架原始基准，主实验不修改候选，并在评测中保留重复槽位；扩展的类别覆盖统计先对推荐物品去重。MovieLens-1M 是框架列出的内置数据源，原始数据从 https://files.grouplens.org/datasets/movielens/ml-1m.zip 获取。保留评分>=4，迭代5-core，用户内按时间和原始物品编号稳定排序，最后一次为测试、倒数第二次为验证，其余为训练；这与框架 MovieLens notebook 的按全局时间切分不同，具体转换完全公开。验证/测试各均匀无放回抽取99个该用户全历史未交互物品。

每个模型共享切分和候选；训练负采样使用框架默认，仅排除训练期已点击物品，可能采到验证/测试正例。在线历史按框架顺序追加：测试时可看到此前验证事件；不把验证/测试事件作为梯度更新样本。时间相同的事件采用确定性顺序，不能声称恢复其真实先后关系。只有一个正例，HR@K与Recall@K等价。评测统计为100候选抽样排名，不是全目录排名。

## 许可证

ReChorus 原框架是 MIT；作者 PAtt 代码是 GPL-3.0。适配代码及整个分发项目按 GPL-3.0 分发，保留 `LICENSE`、`ReChorus/LICENSE` 和 `references/PAtt-author-code/LICENSE`。数据版权归其提供方，课程数据仅用于研究/教学；向公开仓库发布前应核对数据许可，建议只上传代码与下载说明。

## 补充实验

两个数据集各补跑点积消融种子2027、2028，参数与原2026配置一致。results/summary.json 的 additional_tags 和 additional_environment 标记新增运行及环境。主实验沿用原始记录。
