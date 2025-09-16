#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Inference script for Qwen2.5-VL binary classification (PASS vs INSUFFICIENT).

Loads tokenizer, processor and finetuned checkpoint
Provides a clean function `run_inference(texts, img_paths, batch_size)` that returns:
    (pred_labels: List[str], pred_probs: List[float])
"""

from typing import List, Tuple, Dict, Any, Optional
import math
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoTokenizer
from transformers import Qwen2_5_VLProcessor, Qwen2_5_VLForConditionalGeneration


# -------------------- Paths / Constants -------------------- #
MODEL_DIR = "/root/autodl-tmp/qwen2.5_vl_finetuned_round_15/checkpoint-128"
TOKENIZER_DIR = "/root/autodl-tmp/cls_tokenizer_expert_ins"
PLACEHOLDER_PATH= "/root/autodl-tmp/placeholder.jpg"
BASE_MODEL = "/root/autodl-tmp/models/qwen/Qwen2___5-VL-7B-Instruct"

BASE = 256 * 28 * 28
MAX_PIXELS = BASE * 14

# Label / token mapping
CLS2NAME = {"<CLS_PASS>": "通过", "<CLS_INS>": "证据不全"}
CLS_MARK = "<|cls|>"  


# ----------- Lazy cache to avoid reloading the model on every call ----------- #
_CACHE: Dict[str, Any] = {}


# -------------------- Utils -------------------- #
def _to_str(x: Any) -> str:
    """Safely convert inputs to str; NaN/None → ''."""
    if x is None:
        return ""
    try:
        if isinstance(x, float) and math.isnan(x):
            return ""
    except TypeError:
        pass
    return str(x)

def load_model_and_processor() -> Dict[str, Any]:
    """Load tokenizer/processor/model once and cache."""
    if _CACHE:
        return _CACHE

    # load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER_DIR,
        trust_remote_code=True,
        local_files_only=True,
        padding_side="left",
    )

    # load processor
    processor = Qwen2_5_VLProcessor.from_pretrained(
        BASE_MODEL,
        trust_remote_code=True,
        local_files_only=True,
        max_pixels=MAX_PIXELS,
    )

    processor.tokenizer = tokenizer

    # load model
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        trust_remote_code=True,
        local_files_only=True,
        device_map="auto",
        torch_dtype=torch.bfloat16,   # requires BF16-capable GPU
    )

    required_tokens = ["<CLS_PASS>", "<CLS_INS>", "<|cls|>"]
    missing = [tok for tok in required_tokens
               if tokenizer.convert_tokens_to_ids(tok) in (None, -1)]
    
    if missing:
        raise ValueError(
            f"Missing special tokens in TOKENIZER_DIR: {missing}. "
            "Make sure TOKENIZER_DIR points to the finetuned tokenizer you saved after training "
            "(the one with additional_special_tokens)."
        )

    # class token ids
    cls2id = {t: tokenizer.convert_tokens_to_ids(t) for t in CLS2NAME}
    for t, tid in cls2id.items():
        if tid is None or tid < 0:
            raise ValueError(f"Special class token {t} not found in tokenizer vocab.")

    # id -> label name
    id2label = {tid: CLS2NAME[tok] for tok, tid in cls2id.items()}

    bundle = {
        "tokenizer": tokenizer,
        "processor": processor,
        "model": model,
        "CLS2ID": cls2id,
        "ID2LABEL": id2label,
        "MAX_TEXT_LEN": tokenizer.model_max_length - 1,   # leave 1 for placeholder
        "PLACEHOLDER_ID": tokenizer.eos_token_id or tokenizer.pad_token_id,
    }

    _CACHE.update(bundle)
    return bundle


# -------------------- Core Inference -------------------- #
def run_ins_inference(
    texts: List[str],
    img_paths: List[List[str]],
    batch_size: int = 1,
    bundle: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], List[float]]:
    """
    Perform batched inference.
    Returns:
        pred_labels: list of label strings ("通过" / "证据不全")
        pred_probs:  probability of positive class ("证据不全")
    """
    if bundle is None:
        bundle = load_model_and_processor()

    processor   = bundle["processor"]
    model = bundle["model"]
    CLS2ID = bundle["CLS2ID"]
    ID2LABEL = bundle["ID2LABEL"]

    # Keep 2-class ids tensor on model device for indexing
    cls_ids_tensor = torch.tensor([CLS2ID["<CLS_PASS>"], CLS2ID["<CLS_INS>"]],
                                  device=model.device)  # (2,)

    model.eval()
    pred_labels: List[str] = []
    pred_probs:  List[float] = []

    with torch.no_grad():
        for s in range(0, len(texts), batch_size):
            batch_texts = [_to_str(t) for t in texts[s: s + batch_size]]
            batch_img_lists = img_paths[s: s + batch_size]

            # flatten all images for processor
            prefixed_texts = []
            all_imgs = []

            for t, img_list in zip(batch_texts, batch_img_lists):
                # Open images for this sample (use placeholder if missing)
                imgs = []
                for p in img_list:
                    try:
                        imgs.append(Image.open(p).convert("RGB"))
                    except Exception:
                        pass
                if not imgs:
                    imgs = [Image.open(PLACEHOLDER_PATH).convert("RGB")]

                # Text body, remove any residual image_token from text to avoid duplicate counting
                body = t.replace(processor.image_token, "")

                # prefix, create a sequence of image_tokens corresponding to the number of images
                prefix = " ".join([processor.image_token] * len(imgs))

                # Training-Inference alignment: append <|cls|> at the end, inference will also read logits at this position
                text_with_prefix_and_cls = f"{prefix} {body} {CLS_MARK}".strip()
                prefixed_texts.append(text_with_prefix_and_cls)

                # collect all images in a flat list
                all_imgs.extend(imgs)

            # build multimodal encoding (multi-images)
            enc = processor(
                text=prefixed_texts,
                images=all_imgs,
                padding="longest",
                truncation=True,
                max_length=bundle["MAX_TEXT_LEN"],
                return_tensors="pt",
            ).to(model.device)

            # Forward
            logits = model(**enc, use_cache=False).logits

            # use actual batch size to avoid last-batch out-of-range 
            current_bs = enc["input_ids"].shape[0]
            batch_idx  = torch.arange(current_bs, device=logits.device)

            cls_mark_id = processor.tokenizer.convert_tokens_to_ids(CLS_MARK)
            if cls_mark_id in (None, -1):
                raise ValueError(f"Token id for {CLS_MARK} not found in tokenizer. "
                                f"Ensure load_model_and_processor() bound the finetuned tokenizer.")

            eq_mat = (enc["input_ids"] == cls_mark_id) 
            if not isinstance(eq_mat, torch.Tensor) or eq_mat.dtype != torch.bool:
                raise TypeError("Internal error: expected a boolean tensor when locating <|cls|>.")

            cls_pos = eq_mat.nonzero(as_tuple=False)
            cls_pos = cls_pos[cls_pos[:, 0].sort()[1]]              # shape: (B, 2)
            
            batch_idx  = torch.arange(cls_pos.size(0), device=logits.device)
            cls_logits = logits[batch_idx, cls_pos[:, 1]][:, cls_ids_tensor]  # (B, 2)

            probs = F.softmax(cls_logits, dim=-1)                  # (B, 2)
            idx   = cls_logits.argmax(-1)                          # (B,)

            for i, prob_vec in zip(idx, probs):
                 # i ∈ {0,1} (index within [CLS_PASS, CLS_INS])
                true_tid = int(cls_ids_tensor[i].item())        # map to vocab id
                pred_labels.append(ID2LABEL[true_tid])          # "PASS" or "INSUFFICIENT"
                pred_probs.append(float(prob_vec[1].item()))    # P(INS)

            # release image resources
            for im in all_imgs:
                im.close()

    return pred_labels, pred_probs


# only run_inference function can be called
__all__ = ["run_ins_inference"]