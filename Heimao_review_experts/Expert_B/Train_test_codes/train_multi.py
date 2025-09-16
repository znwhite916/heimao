# -*- coding: utf-8 -*-
"""
Multimodal Classification Training Script (Qwen2.5-VL)

This script fine-tunes Qwen2.5-VL for a 2-class classification task:
    Class 0: PASS 
    Class 1: INSUFFICIENT EVIDENCE
"""

# ================ Environment ================
import os, torch, json
from datasets import load_from_disk
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    TrainingArguments, Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback
)
from transformers import Qwen2_5_VLProcessor, Qwen2_5_VLForConditionalGeneration
from torch.nn import functional as F
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from torch.nn.utils.rnn import pad_sequence
from PIL import Image
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt


# ================ Path ================
BASE_MODEL = "/root/autodl-tmp/models/qwen/Qwen2___5-VL-7B-Instruct"
DATA_DIR = "/root/autodl-tmp/processed_data"  
OUT_DIR = "/root/autodl-tmp/qwen2.5_vl_finetuned_round_15"  
TOKENIZER_DIR = "/root/autodl-tmp/processed_data"
PLACEHOLDER_PATH = "/root/autodl-tmp/placeholder.jpg"


# os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
os.environ["DISABLE_TORCHDYNAMO"]  = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

processor = Qwen2_5_VLProcessor.from_pretrained(
    BASE_MODEL, 
    trust_remote_code=True,
    use_fast=True,                     # utilize the fast process mechanism of Qwen
    max_pixels=256*28*28*14,
)

# ================ tokenizer & CLS_IDS ================
# Although inference outputs are PASS, INS special tokens, 
# during training stage, labels should be encoded as 0/1 integers, corresponding to <CLS_PASS> and <CLS_DUP> 
# for the CE loss function.
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR, trust_remote_code=True)

ID2NAME   = {0:"通过", 1:"证据不全"}
CLS_TOKENS = ["<CLS_PASS>", "<CLS_INS>"]      # 0 / 1
CLS_MARK   = "<|cls|>"                # Position placeholder


tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
if tokenizer.pad_token_id is None:
    tokenizer.add_special_tokens({"pad_token": "[PAD]"})
tokenizer.add_special_tokens({"additional_special_tokens": CLS_TOKENS + [CLS_MARK]})

CLS2ID       = {t: tokenizer.convert_tokens_to_ids(t) for t in CLS_TOKENS}
CLS_IDS      = list(CLS2ID.values())
CLS_MARK_ID  = tokenizer.convert_tokens_to_ids(CLS_MARK)
processor.tokenizer = tokenizer


# ================ training data ================
train_ds = load_from_disk(f"{DATA_DIR}/train")
valid_ds = load_from_disk(f"{DATA_DIR}/val")
print(f"[✓] Train={len(train_ds)} | Valid={len(valid_ds)}")

# Count positive/negative sample ratio
ins_id = CLS_IDS[1]
pos = sum(train_ds["label_bin"])      # 1 represents Insufficient evidence
neg = len(train_ds) - pos

pos_weight = neg / pos                # weight for imbalanced classes
class_weight = torch.tensor([1.0, pos_weight], device="cuda", dtype=torch.float)


# ================ Load Model ================
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    BASE_MODEL,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    # device_map="auto",
)

# model config
model.config.use_dynamic_ntk = True
model.config.use_logn_attn = True
model.config.max_position_embeddings = tokenizer.model_max_length


# ================ Collator ================
class MMClsCollator:
    """
    Custom collator for multimodal classification:
        1. Load images; fallback to placeholder if missing
        2. Build text as: <image_tokens> + text + <|cls|>
        3. Encode multimodal inputs via processor
        4. Record <|cls|> positions for classification
    """
        
    def __init__(self, tokenizer, processor, placeholder_path):
        self.tok = tokenizer
        self.proc = processor
        self.ph = placeholder_path
        self.img_tok = processor.image_token  # # special visual token string

    def __call__(self, batch):
        texts, imgs_all, cls_pos_list, cls_labels = [], [], [], []
        for row in batch:
            # 1) images
            imgs = []
            for p in row["img_paths"]:
                try:
                    imgs.append(Image.open(p).convert("RGB"))
                except:
                    pass

            # use placeholder image to keep modality shape consistent
            if not imgs:
                imgs = [Image.open(self.ph).convert("RGB")]

            # 2) build text  (prefix  + body +  <|cls|>)
            body = row["text"].replace(self.img_tok, "")
            prefix = " ".join([self.img_tok]*len(imgs))
            texts.append(f"{prefix} {body} {CLS_MARK}")

            imgs_all.extend(imgs)
            cls_labels.append(row["label_bin"])          # binary label: 0 / 1

        # Dynamic length based on the longest length in the batch
        # Truncate and pad to the longest sample within the batch
        enc = self.proc(
            text=texts, images=imgs_all,
            padding="longest", truncation=True,
            max_length=self.tok.model_max_length,
            return_tensors="pt",
        )

        # Record <|cls|> position per sample (the position to extract final label)
        cls_pos = (enc["input_ids"] == CLS_MARK_ID).nonzero(as_tuple=False)

        # reorder by batch
        cls_pos = cls_pos[cls_pos[:, 0].sort()[1]]     
        enc["cls_pos"] = cls_pos[:, 1]               # shape (bs,)
        enc["class_label"] = torch.tensor(cls_labels, dtype=torch.long)

        # close
        for im in imgs_all: 
            im.close()

        return enc

collator = MMClsCollator(tokenizer, processor, PLACEHOLDER_PATH)


# Data check
# check image-token alignment, prefix must contain exactly len(imgs) image tokens
sample = train_ds[0]
imgs = sample["img_paths"] or [PLACEHOLDER_PATH]
prefix = " ".join([processor.image_token]*len(imgs))
assert prefix.count(processor.image_token) == len(imgs)

# test for collator output shapes 
batch = [train_ds[i] for i in range(4)]
tmp = collator(batch)
print({k: v.shape for k,v in tmp.items()})


# ================ training arguments ================
args = TrainingArguments(
    output_dir=OUT_DIR,
    per_device_train_batch_size=1,
    per_device_eval_batch_size =1,

    gradient_accumulation_steps=30, # logically accumulation

    learning_rate = 1e-5,
    num_train_epochs= 4,

    max_grad_norm = 3,   # set max value for the oscillation of grad norm
    

    # warmup mechanism for aggressive lr
    lr_scheduler_type="linear",  # linear decay
    weight_decay = 0.01,         # typically 0.01 - 0.1, larger dacay means more aggressive in lr decend

    warmup_ratio=0.05,           # only 5% warmup
    warmup_steps=20,
    
    deepspeed="deepspeed_config.json",

    bf16=True,
    gradient_checkpointing=True,
    remove_unused_columns=False,                    # keep pixel_values from processor outputs
    label_names=["class_label", "cls_pos"],         # make labels explicit for Trainer
    report_to=[],

    logging_steps = 10,
    eval_strategy = "steps",
    eval_steps = 50,

    load_best_model_at_end=True,
    # load_best_model_at_end=False,
    metric_for_best_model="f1_ins",
    greater_is_better=True,
    save_total_limit=1,
)

# The focal loss is used to reduce the weight of easily classified samples (Pass label in this case)
class SoftTargetFocalLoss(nn.Module):
    """
    Focal loss (with soft/one-hot targets):
        loss_i = - ((1 - p_t)^gamma) * log(p_t), where p_t is the prob of the true class
        set gamma > 0 to increase the effect of the down-weight
    """

    def __init__(self, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma                         # adjust factor
        self.reduction = reduction                 # calculate loss of the batch: take mean to all samples' loss

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)       # logits: (bs, C), targets: one‑hot (bs, C)
        pt    = (probs * targets).sum(dim=1)       # the prob of true label

        log_pt = torch.log(pt + 1e-12)                # avoid log(0) for numerical stability
        loss   = -((1 - pt) ** self.gamma) * log_pt   # adjusted loss, focal loss

        if self.reduction == "mean":
            return loss.mean()
        
        elif self.reduction == "sum":
            return loss.sum()
        
        return loss
    
class MultiModalTrainer(Trainer):
    """
    Custom Trainer:
        1.compute_loss: 
            run forward with pixel inputs,
            slice logits at <|cls|> position, 
            apply focal loss on 2-class head (<CLS_PASS>, <CLS_INS>)
        2.prediction_step: produce class predictions for metrics
    """
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        pixel_values   = inputs.pop("pixel_values")
        image_grid_thw = inputs.pop("image_grid_thw")
        cls_pos        = inputs.pop("cls_pos")
        labels         = inputs.pop("class_label")

        # forward
        outs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            return_dict=True, use_cache=False,
        )

        logits = outs.logits  # (bs, L, V)
        batch_idx = torch.arange(logits.size(0), device=logits.device)
        cls_logits = logits[batch_idx, cls_pos][:, CLS_IDS]  # (bs,2) only extract logits of the two class tokens

        # convert labels into one-hot for focal loss
        one_hot = torch.zeros_like(cls_logits).scatter_(1, labels.unsqueeze(1), 1)
        loss    = SoftTargetFocalLoss(gamma=2.0)(cls_logits.float(), one_hot)

        return (loss, outs) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only=False, ignore_keys=None):
        pixel_values = inputs.pop("pixel_values")               # image tensor 
        image_grid_thw = inputs.pop("image_grid_thw")           # per-sample image grid (T,H,W) required by Qwen VL
        cls_pos = inputs.pop("cls_pos")                         # position of <|cls|> placeholder token in each sequence
        labels = inputs.pop("class_label")

        with torch.no_grad():
            outs = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                pixel_values=pixel_values,                      # images batch
                image_grid_thw=image_grid_thw,                  # image meta data
                return_dict=True, use_cache=False,  
            )

        logits = outs.logits
        batch_idx = torch.arange(logits.size(0), device=logits.device)
        preds = logits[batch_idx, cls_pos][:, CLS_IDS].argmax(-1)
        
        # return (loss, predictions, labels) to Trainner
        # loss is None since we do not need it during prediction.
        return (None, preds, labels)                     
           
# ================ util ================ #
# Convert to numpy
def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    elif isinstance(x, (list, tuple)):
        return np.asarray(x)
    
    # already ndarray
    return x 

# ================ compute_metrics ================ #
def compute_metrics(eval_pred):
    preds, labels = eval_pred               
    preds  = to_numpy(preds)
    labels = to_numpy(labels)

    acc       = accuracy_score (labels, preds)
    precision = precision_score(labels, preds, average=None, zero_division=0)
    recall    = recall_score   (labels, preds, average=None, zero_division=0)
    f1        = f1_score       (labels, preds, average=None, zero_division=0)

    # Return metrics: index 0: PASS, index 1: INSUFFICIENT
    return {
        "accuracy":       acc,
        "precision_pass": precision[0],
        "recall_pass":    recall[0],
        "f1_pass":        f1[0],
        "precision_ins":  precision[1],
        "recall_ins":     recall[1],
        "f1_ins":         f1[1],
    }


def print_training_summary():
    """
    Simplified training parameter summary
    """
    print("\n" + "="*50)
    print(f"{'Training Parameters Summary':^50}")
    print("="*50)
    print(f"Model: \t\t\t{BASE_MODEL.split('/')[-1]}")
    print(f"Dataset: \t\tTrain: {len(train_ds)} | Valid: {len(valid_ds)}")
    print(f"Class Ratio: \t\tPass: {neg} | Insufficient: {pos} (Ratio {neg/pos:.1f}:1)")
    print(f"Class Weights: \t\tPass: {class_weight[0].item()} | Insufficient: {class_weight[1].item():.1f}")
    print(f"Learning Rate: \t\t{args.learning_rate:.1e}")
    print(f"Weight Decay: \t\t{args.weight_decay}")
    print(f"Batch Size: \t\tEffective: {args.per_device_train_batch_size}*{args.gradient_accumulation_steps}*1={args.per_device_train_batch_size * args.gradient_accumulation_steps * 1}") #这里需要手动传 device的数量
    print(f"Max Grad Norm: \t\t{args.max_grad_norm}")
    print(f"LR Scheduler: \t\t{args.lr_scheduler_type} (Warmup {args.warmup_ratio*100}%)")
    print(f"Optimizer: \t\t{args.optim}")
    print(f"Evaluation: \t\tEvery {args.eval_steps} steps ({args.eval_strategy})")

    early_stop_value = "Not configured"
    for callback in trainer.callback_handler.callbacks:
        if hasattr(callback, 'early_stopping_patience'):
            early_stop_value = callback.early_stopping_patience
            break
            
    print(f"Early Stopping: \tPatience: {early_stop_value}")
    print(f"Devices: \t\t{torch.cuda.device_count()}x{torch.cuda.get_device_name(0)}")
    print(f"Precision: \t\tBF16 Training | FP16 Validation")
    print(f"Context Length: \t\t{tokenizer.model_max_length} tokens")
    print(" ")
    print("="*50 + "\n")

# expand embeddings to include newly added special tokens
model.resize_token_embeddings(len(tokenizer))         

trainer = MultiModalTrainer(
    model             = model,
    args              = args,
    train_dataset     = train_ds,
    eval_dataset      = valid_ds,
    data_collator     = collator,
    compute_metrics   = compute_metrics,
    callbacks         = [EarlyStoppingCallback(early_stopping_patience=2)],
)

# ================ Start Training ================
print_training_summary()
trainer.train()
tokenizer.save_pretrained(OUT_DIR)
print("tokenizer saved")

# ========== Visualization: Loss & LR Curves ==========
# extarct log info from trainer
logs = trainer.state.log_history

train_steps, train_loss = [], []
eval_steps, eval_loss = [], []

for rec in logs:
    # training loss
    if "loss" in rec and "step" in rec:  
        train_steps.append(rec["step"])
        train_loss.append(rec["loss"])

    # validating loss
    if "eval_loss" in rec and "step" in rec:  
        eval_steps.append(rec["step"])
        eval_loss.append(rec["eval_loss"])

plt.figure(figsize=(8,5))
plt.plot(train_steps, train_loss, label="train loss")
plt.plot(eval_steps, eval_loss, label="eval loss")
plt.xlabel("steps")
plt.ylabel("loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.title("Training & Validation Loss")
plt.show()
plt.savefig(f"{OUT_DIR}/loss_curve.png")

# save model
trainer.save_model(OUT_DIR)

# ================ Inference ================
# Simple batched inference 
@torch.no_grad()
def predict(texts, bs=1):
    res = []
    for i in range(0, len(texts), bs):
        enc = tokenizer(
            texts[i : i + bs], padding=True, return_tensors="pt"
        ).to(model.device)

        current_bs = enc["input_ids"].shape[0]

        seq_len = enc["attention_mask"].sum(-1) - 1
        logits = model(**enc).logits

        batch_idx   = torch.arange(current_bs, device=logits.device)
        last_logits = logits[batch_idx, seq_len][:, CLS_IDS]

        idx = last_logits.argmax(-1).cpu().tolist()
        res.extend(ID2NAME[j] for j in idx)
        
    return res