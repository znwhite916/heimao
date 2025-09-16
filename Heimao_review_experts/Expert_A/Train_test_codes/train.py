# -*- coding: utf-8 -*-
"""
Thie file is used to fine-tunes a Qwen2.5 causal LM as a 2-class classifier ("Pass" vs "Duplicate")
with a verbalizer-style head (selecting two CLS token logits at last step) and Focal Loss. 
"""
# ================ Environment ================
import os, torch
from datasets import load_from_disk
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    TrainingArguments, Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback
)
from torch.nn import functional as F
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score


# ================ Path ================
BASE_MODEL = "/root/autodl-tmp/models/qwen2.5-7B-1M"
DATA_DIR = "/root/autodl-tmp/processed_data"               # Changed the dataset field name from "labels" to "cls_labels"
OUT_DIR = "/root/autodl-tmp/qwen2.5_finetuned_round_16"  
TOKENIZER_DIR = "/root/autodl-tmp/processed_data"

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
os.environ["DISABLE_TORCHDYNAMO"]  = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# ================ tokenizer & CLS_IDS ================
# Although inference outputs are PASS, DUP special tokens, 
# during training stage, labels should be encoded as 0/1 integers, corresponding to <CLS_PASS> and <CLS_DUP> 
# for the CE loss function.
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR, trust_remote_code=True)
CLS_IDS   = [ tokenizer.convert_tokens_to_ids("<CLS_PASS>"),
              tokenizer.convert_tokens_to_ids("<CLS_DUP>") ]
ID2NAME   = {0:"通过", 1:"重复提交"}                          # "通过"=Pass, "重复提交"=Duplicate

# ================ Data ================
train_ds = load_from_disk(f"{DATA_DIR}/train")
valid_ds = load_from_disk(f"{DATA_DIR}/valid")
print(f" Train={len(train_ds)} | Valid={len(valid_ds)}")


# Calculate positive/negative sample ratio
dup_id = CLS_IDS[1]
pos = sum(seq[-1]==dup_id for seq in train_ds["labels"])
neg = len(train_ds) - pos

pos_weight = (len(train_ds) - pos) / pos          
class_weight = torch.tensor([1.0, pos_weight],   # [Pass, Duplication]
                            dtype=torch.float,
                            device="cuda")

# # weight factor for imbalanced label
# dup_weight_factor = 1.5  
# pos_weight = (len(train_ds) - pos) / pos * dup_weight_factor

# class_weight = torch.tensor([1.0, pos_weight], # [Pass, Duplication]
#                             dtype=torch.float,
#                             device="cuda")


# ================ Load Model ================
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL, trust_remote_code=True,
    torch_dtype=torch.bfloat16, device_map="auto"
)

# model config
model.config.use_dynamic_ntk = True
model.config.use_logn_attn = True
model.config.max_position_embeddings = tokenizer.model_max_length

# ================ Collator ================
collator = DataCollatorWithPadding(
    tokenizer, pad_to_multiple_of=8, return_tensors="pt"
)

# ================ training arguments ================
args = TrainingArguments(
    output_dir                  = OUT_DIR,
    per_device_train_batch_size = 1,
    per_device_eval_batch_size  = 1,
    gradient_accumulation_steps = 30,
    
    learning_rate               = 2.5e-5,
    num_train_epochs            = 6,

    # fp16_full_eval              = True, 
    bf16                        = True,
    gradient_checkpointing      = True,

    weight_decay                = 0.1, # typically 0.01 - 0.1, larger dacay means more aggressive in lr decend
    max_grad_norm               = 5,
    
    warmup_ratio                = 0.03,
    lr_scheduler_type           = "cosine",
    optim                       = "paged_adamw_8bit",

    logging_steps               = 10,
    eval_strategy               = "steps",
    eval_steps                  = 100,

    load_best_model_at_end      = True,
    metric_for_best_model       = "eval_f1_dup",
    greater_is_better           = True,
    # save_total_limit            = 1,

    # save_strategy               = "epoch",   
    save_total_limit            = 1,       

    report_to                   = [],
)

# ================ Custom Trainer ================
class CLSTrainer(Trainer):
    def _move_model_to_device(self, model, device):
        # Keep model placement as handled by Accelerate 
        return model
    
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """
        Compute Focal Loss for classification between Pass and Duplicate
            select the last-step logits(special token) for loss calculation
            apply focal loss:  FL = alpha_y * (1 - p_t)^gamma * CE, averaged over batch.
        """
        # forward
        outs = model(input_ids      = inputs["input_ids"],
                       attention_mask = inputs["attention_mask"],
                       use_cache=False)
        logits = outs.logits                          # (batch_size, seq_len, vocab_size)

        # Extract logits at the last token → project to 2 CLS labels
        TEMP = 2.0                                     # temperature
        cls_logits = logits[:, -1, CLS_IDS] / TEMP     # (bs, 2)

        # Binary target: CLS_DUP/CLS_PASS
        tgt_bin = (inputs["labels"][:, -1] == dup_id).long()

        # Focal Loss
        gamma = 2.5   # factor 
        alpha = class_weight

        # calculate softmax probability
        probs = F.softmax(cls_logits.float(), dim=1)          # (bs,2)

        # probability of true class
        pt = probs.gather(1, tgt_bin.unsqueeze(1)).squeeze(1) # (bs,)

        # use log-softmax to calculate CE
        log_p = F.log_softmax(cls_logits.float(), dim=1)    # use log_sum_exp instead of log, more stable (log_0)
        # per-sample CE
        ce = F.nll_loss(log_p, tgt_bin, reduction="none")   # (bs,)

        # 4) focal loss = α * (1−p_t)^γ * CE
        at = alpha[tgt_bin]                                  # class weight α
        fl = at * (1 - pt)**gamma * ce                       # focal loss formula

        loss = fl.mean()

        return (loss, outs) if return_outputs else loss

    # ================ Validation ================
    def prediction_step(self,model,inputs,prediction_loss_only=False,ignore_keys=None):
        with torch.no_grad():
            logits = model(input_ids=inputs["input_ids"],
                           attention_mask=inputs["attention_mask"],
                           use_cache=False).logits
            
        cls_logits = logits[:, -1, CLS_IDS]
        preds      = cls_logits.argmax(-1).cpu()
        labels     = (inputs["labels"][:, -1] == dup_id).long().cpu()
        return None, preds, labels
    

def compute_metrics(eval_pred):
    """
    compute accuracy and per-class precision, Recall and F1 score.
    """
    preds, labels = eval_pred
    acc = accuracy_score(labels, preds)
    # per-class
    precision, recall, f1, _ = precision_score(labels, preds, average=None), \
                               recall_score  (labels, preds, average=None), \
                               f1_score      (labels, preds, average=None), \
                               None
    return {
        "accuracy":       acc,
        "precision_pass": precision[0],
        "recall_pass":    recall[0],
        "f1_pass":        f1[0],
        "precision_dup":  precision[1],
        "recall_dup":     recall[1],
        "f1_dup":         f1[1],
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
    # print(f"Class Ratio: \t\tPass: {neg} | Duplicate: {pos} (Ratio {neg/pos:.1f}:1)")
    # print(f"Class Weights: \t\tPass: {class_weight[0].item()} | Duplicate: {class_weight[1].item():.1f}")
    print(f"Learning Rate: \t\t{args.learning_rate:.1e}")
    print(f"Weight Decay: \t\t{args.weight_decay}")
    print(f"Batch Size: \t\tEffective: {args.per_device_train_batch_size}*{args.gradient_accumulation_steps}*1={args.per_device_train_batch_size * args.gradient_accumulation_steps * 1}")  #这里需要手动传 device的数量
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

trainer = CLSTrainer(
    model           = model,
    args            = args,
    train_dataset   = train_ds,
    eval_dataset    = valid_ds,
    data_collator   = collator,
    compute_metrics = compute_metrics,
    callbacks       = [EarlyStoppingCallback(early_stopping_patience=3)],
)

# ================ Start Training ================
print_training_summary()
trainer.train()
trainer.save_model(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)

# ================ Inference Test ================
# batch prediction 
# (just for test, the actual inference fucntion is encapsulated, shown in evaluation notebook) 
@torch.no_grad()
def predict(texts, bs=1):
    res = []
    for i in range(0, len(texts), bs):
        enc = tokenizer(
            texts[i : i + bs], padding=True, return_tensors="pt"
        ).to(model.device)
        
        seq_len = enc["attention_mask"].sum(-1) - 1
        logits = model(**enc).logits
        last_logits= logits[torch.arange(bs), seq_len][:, CLS_IDS]
        idx = last_logits.argmax(-1).cpu().tolist()
        res.extend(ID2NAME[j] for j in idx)
    return res


# check
print("Example →", predict(["系统：\n你是一名消费者投诉审核专家，只做判断，不输出任何多余解释。\n\n用户指令：\n请根据以下“历史记录”与“当前投诉”，严格按规则判断，输出仅限：\n- 通过\n- 重复提交\n\n规则（优先级从高到低）：\n1. ​双投诉对象冲突必驳回​\n \n - 若历史记录中存在一条投诉对象是平台A（如淘宝、京东等），且当前投诉对象是：\n - 平台A的自营业务/品牌/活动 → 重复提交（原规则1）。\n - 平台A的第三方商家，但名称模糊（如“商家”、“旗舰店”不含全名）或不完整（无法定位具体商户）→ 重复提交（强化名称模糊规则）。\n - _例外_：如果名称完整清晰（如“小米官方旗舰店”），且不是自营，则通过。\n\n2. ​​历史状态冲突必驳回\n - 若历史记录中存在投诉：\n - 状态为“处理中/已回复/待分配商家”，且核心问题可关联当前投诉（同一订单或问题类别相同）→ 重复提交。\n - 状态为“已完成”，且内容显示商家已履约（如退款、协商方案），但当前投诉要求更多赔付（如额外赔偿）→ 重复提交。\n \n - _定义“可关联的核心问题”_：问题类别包括：\n - 电商：退货退款、假货、价格问题等，视为类间互斥，但类内可关联。\n - 金融：收费问题（利息、担保费）、催收骚扰、捆绑销售等，视为核心问题可关联（e.g. 不同借款事件的催收视为同一问题）。\n \n3. ​同一个商家兜底重复\n - 若历史记录中存在对当前同一商家的投诉（商家名称匹配），且：\n - 时间相近（e.g. 3个月内），或问题相似（基于问题类别定义）→ 重复提交。\n - _例外_：提供新事件证据（如新问题描述），则通过。\n \n4. ​平台自营冲突必驳回​\n - 若当前投诉对象是平台A的自营，且历史有平台A投诉 → 重复提交。\n \n5. ​其他放行\n - 不符合以上 → 通过。\n\n—— \n下面先给出示例：\n示例：\n历史记录：[状态: 投诉已完成] 商家: 马上消费金融客服；标题: 客服前后说法不一欺骗消费者；领域: 金融、支付；内容: 刚开始跟客服说退会员费，只给退了一小部分，我也问了客服这个会员费再哪查看，客服只是告诉我最近一段时间的，后面还是我自己在平台上看到了，居然还有两个98，两个40的没退，客服也没告知，然后我继续打客服反馈，给我退款，结果另一个客服就说只能退一次，而且你自己也同意这个方案的，我真的服了，那我问你们的时候怎么不说呢，要么就推三阻四，又说跟领导申请，结果两三天了，然后才打电话说还是不能退，完全就是欺骗消费者，会员搞的也隐蔽，不仔细看根本看不出来，取消管理也很难发现 || [状态: 投诉已完成] 商家: 乐享淘商城；标题: 高利贷高炮贷款；领域: 金融、支付；内容: 2450到手才1600左右，而且分期只能分一期，客服跟我说是正常的，这么高的利息，和额外的费用真的正常吗？ || [状态: 已回复] 商家: 同程金服；标题: 砍头息高利贷；领域: 金融、支付；内容: 同城金融借款，同城金融以会员的名义变相收取违反国家规定的利息，放高利贷，要求同城金融退还多收取高利息 || [状态: 投诉已完成] 商家: 爱用商城官方微博；标题: 点击无提示 自动开会员；领域: 购物平台；内容: 无意下载浏览购物，自动生成开通额度 扣费会了 还自动分\n3期还款 虛假宣传 诱骗消费者\n当前新的投诉对象为：马上消费金融客服\n当前领域：金融、支付\n投诉标题：客服处理敷衍还欺骗\n投诉内容：刚开始跟客服说退会员费，只给退了一小部分，我也问了客服这个会员费再哪查看，客服只是告诉我最近一段时间的，后面还是我自己在平台上看到了，居然还有两个98，两个40的没退，客服也没告知，然后我继续打客服反馈，给我退款，结果另一个客服就说只能退一次，而且你自己也同意这个方案的，我真的服了，那我问你们的时候怎么不说呢，要么就推三阻四，又说跟领导申请，结果两三天了，然后才打电话说还是不能退，完全就是欺骗消费者，会员搞的也隐蔽，不仔细看根本看不出来，取消管理也很难发现\n输出：重复提交\n示例结束。\n—— \n接下来是当前情况：\n当前用户的历史记录为：[状态: 投诉已完成] 商家: 马上消费金融客服；标题: 安逸花会员费何时休？退钱！；领域: 金融、支付；内容: 胡乱扣钱我今天才知道什么会员，要求把这一年钱给我退了 \n当前新的投诉商家为：马上消费金融客服 \n当前领域：金融、支付 \n投诉标题：安逸花，借3000还2400，高利息谁来管？ \n投诉内容：利息太高了，借了三千还了我1200现在还有2400，要求退款\n输出你的判断\n "]))
