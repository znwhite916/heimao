# 专家B - 证据充分性评估模块

## 概述

本模块基于 **Qwen2.5-VL-7B-Instruct** 模型进行微调，用于评估用户投诉是否包含充分的支持证据。作为投诉审核流程的第二层过滤器，它仅处理由专家A（重复性检测模块）识别为非重复的投诉工单。

## 工作流程

### 1) 目标与输入/输出

**核心目标**  
自动判断投诉材料是否包含**足够支持证据**以进入下一处理阶段。

**输入数据**  
投诉记录包含：
* `sn`：投诉单号
* `content`：投诉文本
* `cotitle`：商户/平台名称
* `img_files`：上传的证据图片
* `service_fields`：投诉类别  
  > 说明：视觉与OCR互为补充。OCR置信度≥0.6的文本优先用于补充图像信息，最终决策需交叉验证文本与图像内容。

**输出结果**  
* **通过 (PASS)**：证据充分，进入人工审核阶段（如商户验证）
* **证据不全 (INS)**：证据缺失或不完整，投诉被拒绝
---

### 2) 环境配置

因核心建模与OCR库存在依赖冲突，需配置两个独立环境：

* **通用环境**（训练/推理/数据处理）：

  * `environment.yml`(Conda)
  * `requirements.txt`(Pip)

* **OCR专用环境**（PaddleOCR预处理）：

  * `environment_OCR.yml`(Conda)
  * `requirements_OCR.txt`(Pip)
 
  > 说明：选择 **PaddleOCR** 因其在中文截图文字识别中具备高精度，符合主要证据图像类型需求。

**安装**

```bash
# General environment
conda env create -f environment.yml
conda activate <env-name> # expert_B

# OCR environment
conda env create -f environment_OCR.yml
conda activate <ocr-env-name> #expert_B_ocr
```

---

### 3) 数据预处理

文件：`Data_Preprocess_Insufficient.ipynb`

**处理步骤**：
1. **数据清洗**：过滤无效样本
2. **图像筛选**：识别有效证据截图
3. **OCR提取**：对选定图像执行文字识别
4. **提示词构建**：组合投诉文本 + OCR文本
5. **数据导出**：保存标准化格式数据集

**输出文件结构**：

```
/root/autodl-tmp/data/
  ├─ train_val_data.jsonl      # train + validation
  ├─ general_test_data.jsonl   # test
  ├─ few_shot_data.jsonl       # few_shot samples for prompt
  └─ data.csv / data.jsonl     # consolidated snapshot

Data fields include: sn, content, cotitle, imgs, ocr_text, prompt, and label(PASS/INS)
```

---
### 4) 模型训练

脚本：`train_multi.py`

* 采用 **Deepspeed Stage 2** 多GPU训练策略，显著优化显存占用
* 核心参数（模型路径/数据路径/训练轮次）在脚本内配置

**启动训练**：

```bash
python train_multi.py
```

---

### 5) 推理服务

脚本：`Expert_ins_Inference.py`  
提供封装化的推理API接口

**核心接口**：

```python
# -------------------- Inference -------------------- #
@torch.no_grad()
def run_ins_inference(
    texts: List[str],
    img_paths: List[List[str]],
    batch_size: int = 1,
    bundle: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], List[float]]:
    """
    Perform batched inference.
    Returns:
        pred_labels: list of label strings ("通过" / "证据不全") (Pass/Insufficient)
        pred_probs:  probability of positive class ("证据不全") (Insufficient)
    """
```

**调用示例**：

```python
from Expert_ins_Inference import run_ins_inference

texts = [
    "Complaint text 1", 
    "Complaint text 2"
]

img_paths = [
  ["path_to_images_of_Complaint_1"],
  ["path_to_images_of_Complaint_2"],
]

labels, probs = run_ins_inference(texts, batch_size=2)

print(labels)  # ['INS','PASS']
print(probs)   # [0.87, 0.15]  (probability of INS)
```

**关键说明**：
* 输入：投诉文本 + 图像 + OCR结果 → 输出：证据充分性分类
* 概率范围：`[0, 1]`，对应"证据不全"类别的置信度
* 原始输出为中文标签（公司要求），可通过映射转换英文

---

### 6) 效果评估与复现

文件：`evaluation_insufficient.ipynb`

**评估方案**：
1. 多规模测试集验证（50/100/500/全量）
2. 报告核心指标：准确率、精确率、召回率、F1值
3. 完整分类报告输出
4. 支持完全可复现的评估流程

---

### 7) 模型权重

微调后的模型权重**不存储在Git仓库**中（文件过大）。  
**请查阅本仓库顶层README文件**获取私有存储空间的下载指引。
