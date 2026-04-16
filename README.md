# AI for Digital Media 课程项目：基于 Transformer 的情感分类系统

这是一个适合课程展示的入门级项目，目标是用 **Transformer 模型** 对文本做三分类情感识别（`negative / neutral / positive`）。

## 1. 项目特点
- 代码结构清晰：预处理、训练、测试、可视化分离。
- 基于 HuggingFace `transformers`，模型选用轻量 `bert-tiny`，便于在普通电脑快速演示。
- 自带示例数据，可直接运行。
- 结果自动输出报告与图表，方便做 PPT 展示。

## 2. 项目结构

```text
.
├── data/
│   ├── raw/
│   │   └── sentiment_sample.csv      # 示例原始数据
│   └── processed/
│       └── splits.json               # 预处理后划分结果（运行后生成）
├── figures/
│   ├── confusion_matrix.png          # 混淆矩阵（运行后生成）
│   ├── loss_curve.png                # 损失曲线（运行后生成）
│   └── metrics_curve.png             # 指标曲线（运行后生成）
├── outputs/
│   ├── best_model/                   # 训练后模型
│   ├── train_log_history.json        # 训练日志
│   ├── val_metrics.json              # 验证集指标
│   └── test_report.txt               # 测试集分类报告
├── src/
│   ├── config.py                     # 全局配置
│   ├── data_utils.py                 # 数据预处理与 Dataset
│   ├── train.py                      # 训练脚本
│   ├── evaluate.py                   # 测试+混淆矩阵
│   └── visualize.py                  # 可视化曲线
├── requirements.txt
└── README.md
```

## 3. 环境安装

```bash
python -m venv .venv
source .venv/bin/activate  # Windows 使用 .venv\Scripts\activate
pip install -r requirements.txt
```

## 4. 一键流程（建议展示顺序）

### Step 1) 训练模型
```bash
python src/train.py
```
输出：
- `outputs/best_model/`
- `outputs/train_log_history.json`
- `outputs/val_metrics.json`

### Step 2) 测试模型
```bash
python src/evaluate.py
```
输出：
- 终端打印分类报告
- `outputs/test_report.txt`
- `figures/confusion_matrix.png`

### Step 3) 生成训练曲线
```bash
python src/visualize.py
```
输出：
- `figures/loss_curve.png`
- `figures/metrics_curve.png`

## 5. 可讲解的技术流程
1. **数据预处理**：读取 CSV、清洗空文本、标签映射到数字。
2. **划分数据集**：训练/验证/测试，保证类别分布均衡（stratify）。
3. **文本编码**：Tokenizer 把句子转成 token id 与 attention mask。
4. **Transformer 微调**：使用 `Trainer` 对 `bert-tiny` 进行分类任务训练。
5. **评估结果**：accuracy + macro F1 + confusion matrix。
6. **可视化**：展示 loss 曲线和验证指标变化。

## 6. 5 分钟汇报可讲的结果总结（可直接念）

> 本项目实现了一个基于 Transformer 的三分类情感分析系统，任务是识别文本情绪为正向、中性或负向。  
> 我们采用了 HuggingFace 的轻量模型 bert-tiny，使用 Python 完成了从数据预处理、模型训练、测试评估到结果可视化的完整流程。  
> 在实验中，模型能够在小规模样本上学习到基本情绪特征，并通过 accuracy 与 macro F1 对性能进行量化。  
> 我们还输出了混淆矩阵，分析模型在哪些类别上容易混淆；同时通过 loss 和指标曲线观察训练收敛趋势。  
> 这个项目的价值在于：结构清晰、可复现、可扩展，后续可以替换成更大数据集或更强模型（如 RoBERTa）进一步提升效果。对于 AI for Digital Media 场景，它可以直接应用在评论分析、用户反馈理解和内容情绪监测等任务中。

## 7. 你可以继续扩展的方向
- 换成真实数据集（如 IMDb、ChnSentiCorp）。
- 增加预测 API（Flask/FastAPI）。
- 增加前端页面展示实时情感判断。
- 引入中文预训练模型（如 `hfl/chinese-roberta-wwm-ext`）。
