# 专家A – 重复性检测

## 概述

本模块对 Qwen2.5-7B-Instruct-1M 模型进行微调，用于自动识别重复的客户投诉。作为自动化审核流水线的第一道过滤器，它会在所有投诉进入证据充分性评估前进行初步筛查。

## 工作流程

### 1) 目标与输入/输出

**目标**

自动判断一个投诉属于​​**重复​**​类别还是​​**非重复**​​类别。

**输入**

一条投诉记录，包含以下字段：
*   `sn`：投诉ID
*   `content`：投诉文本内容
*   `cotitle`：商家/平台名称
*   `history_context`：历史记录（cotitle, content, status）
*   `service_fields`：投诉类别

**输出**

*   **PASS**：投诉是唯一的。转发给 `Expert_B` 进行证据充分性评估。
*   **DUP** (Duplicate)：投诉是重复的。直接拒绝该投诉，无需进一步审核。

---

### 2) 环境设置

核心要求在以下文件中指定：

*   `environment.yml` (Conda环境)
*   `requirements.txt` (Pip依赖)

主要依赖库：torch, transformers, datasets, pandas, numpy, tqdm

**安装步骤**

克隆代码库并安装依赖：

```bash
git clone <repo> # https://github.com/esemsc-sf324/Heimao_review_experts.git
cd <repo>
# Using conda (recommended)
conda env create -f environment.yml
conda activate <env-name>

# Or using pip
pip install -r requirements.txt
```

---

### 3) 数据预处理

 Notebook 文件: `Data_Preprocess_Duplication.ipynb`

**处理步骤**

1.  **清洗**: 清洗原始数据，过滤掉无效样本，简化输入信息。
2.  **标注**: 根据业务规则分配 `PASS` 或 `DUP` 标签。
3.  **提示词工程**: 根据各个输入字段构建给大语言模型(LLM)的输入提示(Prompt)。
4.  **导出**: 将处理后的数据集保存到下面展示的标准化目录结构中。

**输出结构**

```
/root/autodl-tmp/data/
  ├─ train_val_data.jsonl      # train + valid
  ├─ general_test_data.jsonl   # test
  ├─ his_rag_data.jsonl        # history (RAG)
  └─ data.csv / data.jsonl     # snapshot

Data fields include: sn, content, cotitle, prompt, and label(PASS/DUP)
```

---

### 4) 训练

脚本文件:

*   `train.py` — SFT (全参数微调)，使用 **Focal Loss**
*   `train_lora.py` — LoRA (低秩适应)，使用 **Cross Entropy** (交叉熵损失)
  > 注意：实验表明 LoRA 方法的准确率低于全参数微调，因此两种方法使用了不同的损失函数。

运行方式:

```bash
# SFT
python train.py

# LoRA
python train_lora.py
```

关键参数（模型路径、数据路径、超参数）**在脚本内部进行配置**。

---

### 5) 推理

脚本文件: `Expert_dup_Inference.py`

```python
# -------------------- Inference -------------------- #
@torch.no_grad()
def run_dup_inference(
    texts: List[str],
    batch_size: int = 1,
    bundle: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], List[float]]:
    """
    Batched inference:
      append one placeholder token at the end,
      take last-step logits at indices [<CLS_PASS>, <CLS_DUP>].

    Returns:
      pred_labels: list of labels (Chinese strings: "通过" / "重复提交") (Pass/Duplication)
      pred_probs : list of P(DUP) in [0, 1]
    """
```

**用法示例**

```python
from Expert_dup_Inference import run_dup_inference

# Example usage 
text = [
    "Complaint_1",
    "Complaint_2"
]

labels, probs = run_dup_inference(texts, batch_size=2)
print(labels)  # e.g. ['Duplication', 'Pass']
print(probs)   # e.g. [0.94, 0.08] (probability of Duplication)

```

---

### 6) 评估与复现

 Notebook 文件: `evaluation_duplication.ipynb`

**设置**

在不同规模（50 / 100 / 500 / 全量数据集）的预留测试集上进行全面评估，报告标准指标：

*   准确率(Accuracy), 精确率(Precision), 召回率(Recall), F1分数,
*   完整的分类报告(classification report)
*   支持可复现的评估运行

---

### 7) 模型权重

微调后的模型权重因其文件大小而未存储在此 Git 代码库中，​​请查阅本代码库顶层的 README 文件​​，以获取下载它们的说明。