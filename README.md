# PAtt 序列推荐课程大作业

本项目将 KDD 2024 论文 **Probabilistic Attention for Sequential Recommendation** 的作者公开代码中正在执行的核心注意力分支迁移到 **ReChorus 2.0**，与框架现有的 **SASRec、GRU4Rec** 在 **Grocery_and_Gourmet_Food、MovieLens-1M** 上比较。

代码已上传至 [xhw-3/PAtt-ReChorus-coursework](https://github.com/xhw-3/PAtt-ReChorus-coursework)（私有仓库）。课程提交前需授予助教访问权限，或由仓库所有者调整可见性。

**复现边界：这是核心机制在统一框架下的适配实验；没有复现原论文全部变体及原表格数值。** 原文全文端点返回403。明确改动、数据协议与尚未实现部分见 [REPRODUCTION.md](REPRODUCTION.md)。全部报告数字来自本机真实运行；不要求也不保证 PAtt 优于基线。

## 文件

- `ReChorus/src/models/sequential/PAtt.py`：新增模型，直接继承框架 SequentialModel。
- `ReChorus/src/models/sequential/SASRec.py`、`GRU4Rec.py`：框架原有基线。
- `scripts/run_experiments.py`：真实调用框架 SeqReader / Dataset / BaseRunner / BPR，不是独立模拟训练。
- `scripts/prepare_movielens.py`：第二数据集的确定性预处理。
- `scripts/audit_data.py`、`tests/test_patt.py`：数据审计和数值/因果性测试。
- `scripts/analyze_results.py`：从保存的预测独立复算指标并汇总三种子。
- `results/`：逐次配置、完整训练日志、测试指标、汇总表与数据指纹。
- `checkpoints/`：各次验证集选优模型；`*_predictions.npz` 为测试候选与预测，提交压缩包中保留。
- `report/`：报告 PDF、可编辑 Markdown 源稿及图表。
- `references/PAtt-author-code/`：保留作者源代码与GPL许可证以便核对。

## 环境与运行

建议 Python 3.10+、PyTorch 2.x。实际运行的精确版本记录于 `results/summary.json`；本机使用CPU，未依赖CUDA。不要照搬上游 requirements 中的 `python==...` 或 `pickle` 作为 pip 包安装。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/audit_data.py
python scripts/run_experiments.py --epochs 20 --seeds 2026 2027 2028
python scripts/run_experiments.py --models PAtt --mode dot --epochs 20 --seeds 2026
python scripts/analyze_results.py
```

已有同名完整 `.json` 结果会跳过；要重新训练，请先把该次 JSON、日志和模型移至备份目录，以免误将旧结果当成新配置。可用 `--datasets MovieLens_1M --models PAtt --seeds 2026` 限定单次运行。不要并发启动相同的 `(dataset, model, mode, seed)`，以免覆盖日志和检查点。

本提交包带预处理数据。若仅从代码仓库获取，先从 ReChorus 官方相同提交取得 Grocery CSV，再运行：

```bash
python scripts/prepare_movielens.py --archive /path/to/ml-1m.zip
```

省略 archive 参数则从 GroupLens 官方地址下载。MovieLens使用评分>=4、迭代5-core、每用户留二法；与上游 notebook 的全局时间切分不同。Grocery保留官方提供切分和候选，其中部分负候选重复，数据审计详见 `results/data_audit.json`。

## 如何解读实验

每行是1个正例加99个固定负候选，报告的是**抽样候选评测** HR/NDCG@5/10/20。三种子报告均值及样本标准差。仅以验证集 NDCG@10 选轮次；测试集在选模结束后评测。测试历史允许看到已发生的验证事件，训练参数不使用验证或测试标签。

统一嵌入维度64、历史长度10、Adam学习率0.001、weight_decay=1e-5、batch=512。PAtt与SASRec一层单头；GRU4Rec隐藏维度64，dropout参数对上游GRU内部不生效。最多20轮，耐心5轮。该有限预算不代表所有模型都完成最佳调参。

点积消融保持PAtt外层结构与训练设置，只把核行列式注意力换为Q Qᵀ；仅使用2026种子，不能把它与三种子结果混合计算方差。扩展类别数与目录覆盖只在抽样候选内计算；电影多标签与商品单分类的数值不能跨数据集直接比较。

## 完成课程提交

报告已填入徐颢玮（24334142）与姚丹妮（24334155）。小组编号需要补充；小组分工是建议安排，需要按实际贡献核实。代码仓库实际地址集中记录在 `report/metadata.json` 并写入最终报告；若使用私有仓库，需给助教访问权限。

封面字段集中在 `report/metadata.json`。填写后可运行 `python scripts/build_report.py` 重新生成PDF和Markdown；此可选排版脚本需要额外安装 `reportlab`、系统Poppler以及代码中指定的中文/西文字体，训练和评测本身不依赖这些排版组件。当前主机的内置Word渲染器与系统库不兼容，因此最终交付格式为已渲染检查的PDF和可编辑Markdown。

推荐公开代码仓库只发布源代码、脚本、汇总日志和说明，按数据提供方条款获取数据；课程提交包可保留运行所需的本地数据和检查点。`.gitignore` 已默认排除数据CSV、模型和大预测文件。最后按课程要求重命名为 `期末作业-小组编号(1)-张三-李四.zip`，用真实信息替换示例。

## 来源与许可证

- [PAtt官方代码](https://github.com/l-lyl/PAtt)，提交 `cefe8b639f9a03c7c4e4da515046909079b472a3`。
- [ReChorus官方框架](https://github.com/THUwangcy/ReChorus)，提交 `c164ec4303cc20ddcfbd1b57de366a481811d1e5`。
- [论文 DOI](https://doi.org/10.1145/3637528.3671733)。
- [MovieLens-1M](https://grouplens.org/datasets/movielens/1m/)。

PAtt作者代码为GPL-3.0，本项目整体按GPL-3.0分发；原框架MIT许可证、作者GPL许可证均保留。数据版权归原提供方。
