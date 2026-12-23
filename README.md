# PAtt 序列推荐课程大作业

本项目将 KDD 2024 论文 **Probabilistic Attention for Sequential Recommendation** 的作者公开代码中正在执行的核心注意力分支迁移到 **ReChorus 2.0**，与框架现有的 **SASRec、GRU4Rec** 在 **Grocery_and_Gourmet_Food、MovieLens-1M** 上比较。

[课程代码仓库](https://github.com/xhw-3/PAtt-ReChorus-coursework)。如为私有仓库，请确认助教有读取权限。

**复现边界：这是核心机制在统一框架下的适配实验；没有复现原论文全部变体及原表格数值。** 明确改动、数据协议与尚未实现部分见 [REPRODUCTION.md](REPRODUCTION.md)。

## 文件

- `ReChorus/src/models/sequential/PAtt.py`：新增模型，直接继承框架 SequentialModel。
- `ReChorus/src/models/sequential/SASRec.py`、`GRU4Rec.py`：框架原有基线。
- `scripts/run_experiments.py`：真实调用框架 SeqReader / Dataset / BaseRunner / BPR，不是独立模拟训练。
- `scripts/prepare_movielens.py`：第二数据集的确定性预处理。
- `scripts/audit_data.py`、`tests/test_patt.py`：数据审计和数值/因果性测试。
- `scripts/analyze_results.py`：从保存的预测独立复算指标并汇总三种子。
- `results/`：逐次配置、完整训练日志、测试指标、汇总表与数据指纹。
- `results/rank_counts.json`：每次运行第1至100名的正例频数，不含逐用户记录。
- `report/`：报告 PDF、可编辑 Markdown 源稿及图表。
- `references/PAtt-author-code/`：保留作者源代码与GPL许可证以便核对。

## 无数据集复核

提交包和代码仓库只保留源码、文档、报告和汇总实验记录。用 Python 3.10+ 在根目录运行以下命令，无需联网或安装第三方库。

    python scripts/check_metrics.py

脚本校对24次训练日志与 JSON，按排名频数重算 HR 和 NDCG（K 取5、10、20），再检查主实验均值与样本标准差。频数能验证指标计算，不能替代重新训练。

## 从头训练

请在独立副本运行。先安装依赖并恢复两套数据，保留原目录作为交付版本。Grocery 脚本使用固定的上游提交，MovieLens 从 GroupLens 下载，已有压缩包时可传 --archive 路径。两套数据均不随作业分发。

    python -m pip install -r requirements.txt
    python -m unittest discover -s tests -v
    python scripts/prepare_grocery.py
    python scripts/prepare_movielens.py
    python scripts/audit_data.py

训练前将副本中的 results 重命名为 original_results，将已有 checkpoints 移出项目。训练脚本自动创建空的 results 和 checkpoints。原始环境见 original_results/summary.json。不同平台可能产生数值差异。

    python scripts/run_experiments.py --epochs 20 --seeds 2026 2027 2028
    python scripts/run_experiments.py --models PAtt --mode dot --epochs 20 --seeds 2026 2027 2028
    python scripts/analyze_results.py

如需从检查点回放，在训练副本再运行 python scripts/audit_data.py 和 python scripts/verify_runs.py。相同配置已完成时脚本跳过，不要并发运行相同任务。

MovieLens使用评分>=4、迭代5-core、每用户留二法；与上游 notebook 的全局时间切分不同。Grocery保留官方提供切分和候选，其中部分负候选重复，数据审计详见 `results/data_audit.json`。

## 如何解读实验

每行是1个正例加99个固定负候选，报告的是**抽样候选评测** HR/NDCG@5/10/20。三种子报告均值及样本标准差。仅以验证集 NDCG@10 选轮次；测试集在选模结束后评测。测试历史允许看到已发生的验证事件，留出事件不作为训练正样本，但训练负采样可能抽中留出物品。

统一嵌入维度64、历史长度10、Adam学习率0.001、weight_decay=1e-5、batch=512。PAtt与SASRec一层单头；GRU4Rec隐藏维度64，dropout参数对上游GRU内部不生效。最多20轮，耐心5轮。该有限预算不代表所有模型都完成最佳调参。

点积消融保持PAtt外层结构与训练设置，只把核行列式注意力换为Q Qᵀ；使用三个种子。补跑的2027和2028点积实验环境见 summary.json 的 additional_environment。扩展类别数与目录覆盖只在抽样候选内计算；电影多标签与商品单分类的数值不能跨数据集直接比较。

## 报告和打包

在完整项目根目录运行以下命令，把示例编号 1 换成实际编号。

    python scripts/package_submission.py --group 1

命令更新 metadata.json、PDF、Markdown、交付清单，在项目上一级的 output 目录生成压缩包及 SHA-256 文件。不传 --group 时沿用 metadata.json 的编号。正文请编辑 scripts/build_report.py，打包时会重新生成报告。文字分析针对随附实验，重新训练后需要按新数值复核。

不传 --group 时直接使用已有 PDF，便于从相同 Git 版本打包。单独生成报告可运行 python scripts/build_report.py。排版需要 ReportLab、Pillow、Poppler 的 pdftoppm。Windows 使用微软雅黑和 matplotlib 自带的 DejaVu Sans，Linux 使用 DroidSansFallbackFull 和 DejaVu Sans。打包排除个人检查清单、答辩提纲、重复图表和缓存。公开发布前请遵守数据许可。

## 比较提交包与 GitHub

填写编号并生成报告后，把 ZIP 解压到独立目录，对照仓库合并文件并提交。每次修改后从同一份项目重新打包。更新远程跟踪分支后执行以下命令，替换路径与实际分支名。

    git fetch origin
    python scripts/compare_release.py "作业.zip" "仓库目录" --ref origin/main

脚本只读比较指定提交与 ZIP，忽略文本行尾差异，列出缺失、内容不同和额外文件。MATCH 表示全部一致。无需将 ZIP 自身提交到 Git。

## 来源与许可证

- [PAtt官方代码](https://github.com/l-lyl/PAtt)，提交 `cefe8b639f9a03c7c4e4da515046909079b472a3`。
- [ReChorus官方框架](https://github.com/THUwangcy/ReChorus)，提交 `c164ec4303cc20ddcfbd1b57de366a481811d1e5`。
- [论文 DOI](https://doi.org/10.1145/3637528.3671733)。
- [MovieLens-1M](https://grouplens.org/datasets/movielens/1m/)。

PAtt作者代码为GPL-3.0，本项目整体按GPL-3.0分发；原框架MIT许可证、作者GPL许可证均保留。数据版权归原提供方。
