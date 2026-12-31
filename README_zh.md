# 分布式评论评分预测

为每条电商评论预测 1 到 5 星评分，并导出 CSV。本项目面向 PolyU COMP5434 课程，展示评论文本、商品信息与用户历史如何共同作用于评分预测。

[中文版](README_zh.md) · [English](README.md) · [快速开始](#快速开始) · [实验结果](#实验结果) · [文档导航](#文档导航)

## 快速开始

在任意现代浏览器中打开本地仓库里的 [技术看板](tech_dashboard.html)，即可浏览实验结果。在 Windows 上，于仓库根目录运行：

```powershell
Start-Process ./tech_dashboard.html
```

**中文看板**可离线打开。无需 Python、GPU 或竞赛数据，就能查看历史分数与融合比例。看板内容定格于 2026 年 6 月 27 日。若要处理课程数据，请继续阅读[代码与复现指南](code/README.md#pipeline-execution-order)。

## 实验结果

### 解读成绩表

均方根误差（RMSE）越低，预测越接近真实评分。看板将三模型基线与加入微调语言模型的融合方案进行对比。[课程幻灯片第 8–9 页](ppt/slides.pdf)还报告了标题关键词规则的进一步实验。

| 方案 | 历史 Kaggle RMSE |
| --- | ---: |
| LightGBM、XGBoost 与神经网络基线 | 0.69931 |
| 60% 方差扩展文本预测 + 40% 堆叠预测 | **0.59770** |
| 上述融合叠加 10 组标题关键词规则 | **0.58296** |

![看板中的基线、前五名提交与 60/40 融合方案](docs/assets/dashboard-overview.png)

*看板展示到模型融合为止。额外规则把 "Five stars" 等明确标题直接映射为评分。以上为历史成绩，不是本次重新评测的结果。*

### 对比融合比例

看板左下表显示，文本权重从 90% 降到 60% 时，RMSE 从 0.61725 降至 0.59770；继续降到 50% 时回升到 0.60073。完整组合见[比例优化实验记录](docs/progress/2026-06-20-ve-stacking-ratio-optimization.md)。

![看板中的模型性能对比与 60% 文本、40% 堆叠的最佳结果](docs/assets/dashboard-detail.png)

*两张截图均来自仓库内置看板，状态和排名对应上述快照。*

## 基本流程

1. **整理评论。** Spark 清洗文本、提取时间特征，并关联商品信息。默认会话使用本机 CPU 核心运行。
2. **生成两路预测。** DeBERTa 文本模型读取标题与正文，方差扩展（VE）把偏窄的预测分布拉伸到训练评分的分布；Stacking V3 则组合文本、商品元数据和用户–商品关系模型的输出。
3. **融合并导出。** 历史最佳融合权重为 60/40。每条结果包含原始评论 `id` 和 1 到 5 之间的小数 `rating`。

## 运行流程

先准备支持 Spark 的 JDK 环境，并通过课程授权获取 `train.csv`、`test.csv` 和 `prodInfo.csv`，放入 `data/`。在仓库根目录运行：

```bash
python -m pip install -r code/requirements.txt
python code/etl/run_etl.py
```

`artifacts/etl/` 下会生成三个 Parquet 文件和 `metrics.json`。后续步骤见[特征准备、训练与导出](code/README.md#step-4-feature-engineering)，需要额外依赖、缓存特征与兼容的模型检查点。

**复现边界。** [CSV 生成脚本](code/models/submit_stacking_v3.py)只生成文本权重 75% 到 95%、步长 5% 的本地候选文件，不会生成历史 60/40 融合，不应用标题规则，也不会上传 Kaggle。[60/40 计算示例](code/README.md#final-blending)展示了如何基于已保存的预测复现融合；使用前请核对导出 ID 与 `sample_submission.csv`。

## 团队与使用范围

PolyU COMP5434 Big Data Computing · Team 9 · 授课教师 Prof. Jieming SHI

MA Jiyuan、Yee Lok CHIU、ZHANG Boxin、YANG Ziting

仅限学术用途。竞赛数据与模型产物不要提交到版本库。

## 文档导航

| 想了解的内容 | 入口 |
| --- | --- |
| 查看输入字段与评测规则 | [课程要求说明](docs/specification/COMP5434_Project_Specification.pdf) |
| 分阶段运行并核对输入 | [代码与复现指南](code/README.md) |
| 了解 Spark 的使用方式 | [分布式计算分析](docs/reports/distributed-computing-analysis.md) |
| 查看集成模型构成与实验 | [集成模型指南](docs/designs/ensemble-composition-guide.md) · [Stacking 消融实验](docs/changelog/2026-06-18-stacking-v3-ablation-study.md) |
| 查阅完整结果与资源开销 | [项目报告](docs/reports/2026-06-23-project-report-v1.md) · [答辩幻灯片](ppt/slides.pdf) |
