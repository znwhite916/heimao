# -*- coding: utf-8 -*-
"""
Thie file is used to LoRa fine-tunes a Qwen2.5 causal LM as a 2-class classifier ("Pass" vs "Duplicate").
The classification is done by a verbalizer-style head (selecting two CLS token logits at last step) with Cross-Entropy loss.. 
"""
# ─────────── Environment ───────────
import os, torch
from datasets import load_from_disk
from transformers import (AutoTokenizer, AutoModelForCausalLM,
                          BitsAndBytesConfig, TrainingArguments, Trainer,
                          default_data_collator)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, f1_score


local_rank = int(os.getenv("LOCAL_RANK", "0"))
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
os.environ["DISABLE_TORCHDYNAMO"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# ─────────── Path ───────────
BASE_MODEL_DIR = "/root/autodl-tmp/models/qwen2.5-7B-1M"
TOKENIZER_DIR = "/root/autodl-tmp/cls_tokenizer"
DATA_DIR = "/root/autodl-tmp/processed_cls"
OUT_DIR = "./qwen2.5_lora_cls_round_1"

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
os.environ["DISABLE_TORCHDYNAMO"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# ─────────── tokenizer & CLS_IDS ───────────
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR, trust_remote_code=True)
CLS_TOKENS = ["<CLS_PASS>", "<CLS_DUP>"]
CLS_IDS    = [tokenizer.convert_tokens_to_ids(t) for t in CLS_TOKENS]
print(f" tokenizer size = {len(tokenizer)}  |  CLS ids = {CLS_IDS}")


# ─────────── Data ───────────
train_ds = load_from_disk(f"{DATA_DIR}/train")
valid_ds = load_from_disk(f"{DATA_DIR}/valid")
print(f" dataset  train={len(train_ds)}  valid={len(valid_ds)}")

# Class weights for label imbalance (computed from last token labels)
num_pass = sum(int(s["labels"][-1] == CLS_IDS[0]) for s in train_ds)
num_dup  = len(train_ds) - num_pass
w_pass, w_dup = len(train_ds)/num_pass, len(train_ds)/num_dup
class_weight = torch.tensor([w_pass, w_dup])       # [2]

# ─────────── Base model───────────
# BitsAndBytes quantization config, a placeholder
bnb_cfg = None
device_map = {"": f"cuda:{local_rank}"} if torch.cuda.is_available() else None

base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_DIR,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        # device_map={'': torch.cuda.current_device()},
        device_map= device_map,
        quantization_config=bnb_cfg,
)

# ensure tokenizer-size alignment for special CLS tokens
base_model.resize_token_embeddings(len(tokenizer))

# prepare for k-bit training
if bnb_cfg is not None:
    base_model = prepare_model_for_kbit_training(base_model)
else:
    base_model.enable_input_require_grads()


# ───────────inject LoRA ───────────
lora_cfg = LoraConfig(
    r=64,
    lora_alpha=128,
    lora_dropout=0.05,
    target_modules=[
        "q_proj","k_proj","v_proj","o_proj",
        "up_proj","down_proj","gate_proj",
    ],
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(base_model, lora_cfg)

# print summary of trainable parameter 
model.print_trainable_parameters() 

# ─────────── Training parameters  ───────────
args = TrainingArguments(
    output_dir                = OUT_DIR,
    per_device_train_batch_size = 8,
    per_device_eval_batch_size  = 8,
    gradient_accumulation_steps = 4,   # 16*4=64 steps, relatively stable
    learning_rate               = 1e-3,
    num_train_epochs            = 3,
    bf16                        = True,        
    gradient_checkpointing      = False,
    optim="adamw_torch",               # more stable optimizer

    warmup_ratio = 0.05,
    lr_scheduler_type = "cosine",
    max_grad_norm = 1.0,

    logging_steps             = 10,
    eval_steps                = 100,
    # save_strategy             = "steps",
    # save_steps                = 1000,
    # save_total_limit          = 2,
    save_strategy            = "no",         # only save final model 
    report_to                 = [],
    ddp_find_unused_parameters = False,
)

# ─────────── Custom Trainer ───────────
class LoRACLSTrainer(Trainer):
    """
    Customized Trainer
        computes CE over two verbalizer logits
        converts last label token id to binary label (0: PASS, 1: DUP)
    """

    def compute_loss(self, model, inputs, return_outputs=False,
                     num_items_in_batch=None):
        device = model.device
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                  for k, v in inputs.items()}

        outs   = model(**inputs)
        logits = outs.logits                     # (bs, L, V)
        cls_logits = logits[:, -1][:, CLS_IDS]   # (bs, 2)

        # ── labels: token-id to 0/1 ──
        labels_tok = inputs["labels"][:, -1]
        labels     = (labels_tok == CLS_IDS[1]).long()   # 0:PASS, 1:DUP

        # Ensure data type compatibility
        cls_logits = cls_logits.to(torch.float32)  # convert to float32
        labels = labels.to(torch.long)             # Ensure integer type
        
        # Calculate loss
        loss = F.cross_entropy(
            cls_logits, 
            labels,
            weight=class_weight.to(device).to(torch.float32)  # ensure weight is float32
        )
        
        return (loss, outs) if return_outputs else loss

    # ------------ inference / eval ------------
    def prediction_step(self, model, inputs, *args, **kwargs):
        loss, _, _ = super().prediction_step(model, inputs, *args, **kwargs)

        device = model.device
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                  for k, v in inputs.items()}
        cls_logits = model(**inputs).logits[:, -1][:, CLS_IDS]
        preds  = cls_logits.argmax(-1).cpu()                   # 0/1

        labels_tok = inputs["labels"][:, -1]
        labels = (labels_tok == CLS_IDS[1]).long().cpu()

        return loss, preds, labels

    def evaluate(self, *args, **kwargs):
        out = super().evaluate(*args, **kwargs)
        preds = torch.cat(self.prediction_loop_result.predictions)
        refs  = torch.cat(self.prediction_loop_result.label_ids)
        out.update({
            "eval_accuracy": accuracy_score(refs, preds),
            "eval_f1":       f1_score(refs, preds, average="macro"),
        })
        return out


# ─────────── run ───────────
trainer = LoRACLSTrainer(
    model = model,
    args = args,
    train_dataset = train_ds,
    eval_dataset = valid_ds,
    data_collator = default_data_collator,
)

# verify gradient status before training 
sample = next(iter(train_ds))               # expects dict with tensors
sample = {k: torch.tensor(v).unsqueeze(0).to(model.device) for k, v in sample.items()}
loss = trainer.compute_loss(model, sample)
loss.backward()                             # test backpropagation 

print("gradient test passed")


trainer.train()

# ─────────── Save LoRA adapter ───────────
model.save_pretrained(os.path.join(OUT_DIR, "lora_adapter"))
tokenizer.save_pretrained(OUT_DIR)
print("LoRA adapter saved to", OUT_DIR)