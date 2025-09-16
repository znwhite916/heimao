#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
The file is used to inference for binary classification (PASS vs DUPLICATE).
It uses a verbalizer-style head which is select logits of two class tokens 
(<CLS_PASS>, <CLS_DUP>) at the final time step and compute softmax for P(DUP).
"""

from typing import List, Tuple, Dict, Any, Optional
import math
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

# -------------------- Paths -------------------- #
MODEL_DIR = "/root/autodl-tmp/qwen2.5_finetuned_round_11/checkpoint-676"
TOKENIZER_DIR = "/root/autodl-tmp/cls_tokenizer"           

# label names for class tokens ( they must match training style)
CLS2NAME = {"<CLS_PASS>": "通过", "<CLS_DUP>": "重复提交"}

# cache to avoid repeated loads
_CACHE: Dict[str, Any] = {}


# -------------------- Utils -------------------- #
def _to_str(x: Any) -> str:
    """
    convert any input to str, NaN/None to ''。
    """
    if x is None:
        return ""
    try:
        if isinstance(x, float) and math.isnan(x):
            return ""
    except TypeError:
        pass
    return str(x)


def load_model_and_tokenizer() -> Dict[str, Any]:
    """
    load the tokenizer, model and id-maps
    """
    if _CACHE:
        return _CACHE

    # use the fine-tuned tokenizer that contains <CLS_PASS> and <CLS_DUP>.
    tok = AutoTokenizer.from_pretrained(
        TOKENIZER_DIR,
        trust_remote_code=True,
        local_files_only=True,
        padding_side="left",
    )

    # verify that required special tokens (<CLS_PASS> and <CLS_DUP>) are available
    required_tokens = ["<CLS_PASS>", "<CLS_DUP>"]
    missing = [t for t in required_tokens if tok.convert_tokens_to_ids(t) in (None, -1)]
    if missing:
        raise ValueError(
            f"Missing special tokens in TOKENIZER_DIR: {missing}. "
            "Make sure TOKENIZER_DIR points to the finetuned tokenizer saved after training."
        )

    # load the trained model
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        trust_remote_code=True,
        local_files_only=True,
        device_map="auto",
        torch_dtype=torch.bfloat16, 
    )

    # build id maps 
    CLS2ID = {t: tok.convert_tokens_to_ids(t) for t in CLS2NAME}
    ID2NAME = {v: CLS2NAME[k] for k, v in CLS2ID.items()}

    # special token: <eos> as the placeholder token for the last position
    PLACEHOLDER_ID = tok.eos_token_id or tok.pad_token_id
    if PLACEHOLDER_ID in (None, -1):
        raise ValueError("Neither eos_token_id nor pad_token_id is set in tokenizer.")

    bundle = {
        "tokenizer": tok,
        "model": model,
        "CLS2ID": CLS2ID,
        "ID2NAME": ID2NAME,
        "CLS_IDS_T": torch.tensor([CLS2ID["<CLS_PASS>"], CLS2ID["<CLS_DUP>"]],
                                  device=model.device),          # (2,)
        "MAX_TEXT_LEN": tok.model_max_length - 1,                # reserve one position for the placeholder at the end
        "PLACEHOLDER_ID": PLACEHOLDER_ID,
    }
    _CACHE.update(bundle)
    return bundle


# -------------------- Inference -------------------- #
@torch.no_grad()
def run_dup_inference(
    texts: List[str],
    batch_size: int = 1,
    bundle: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], List[float]]:
    """
    Batched inference 
        append one placeholder token at the end, then take the last step logits at indices [<CLS_PASS>, <CLS_DUP>].
        pred_labels is the list of labels
        pred_probs is the list of probabilities, P(DUP)
    """
    if bundle is None:
        bundle = load_model_and_tokenizer()

    tok          = bundle["tokenizer"]
    model        = bundle["model"]
    CLS2ID       = bundle["CLS2ID"]
    ID2NAME      = bundle["ID2NAME"]
    CLS_IDS_T    = bundle["CLS_IDS_T"]         # (2,)
    MAX_TEXT_LEN = bundle["MAX_TEXT_LEN"]
    PLACEHOLDER  = bundle["PLACEHOLDER_ID"]

    model.eval()

    pred_labels: List[str] = []
    pred_probs:  List[float] = []

    # comvert inputs into strings
    safe_prompts = [_to_str(p) for p in texts]

    for s in range(0, len(safe_prompts), batch_size):
        batch = safe_prompts[s: s + batch_size]

        # tokenize
        enc = tok(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_TEXT_LEN,     
            add_special_tokens=False,
            return_tensors="pt",
        )

        # append placeholder token <eos> and mark its position
        ph = torch.full((enc.input_ids.size(0), 1), PLACEHOLDER, dtype=torch.long)
        pad = torch.ones_like(ph, dtype=torch.long)
        enc["input_ids"] = torch.cat([enc.input_ids, ph], 1)
        enc["attention_mask"] = torch.cat([enc.attention_mask, pad], 1)

        enc = {k: v.to(model.device) for k, v in enc.items()}

        # forward
        logits = model(**enc, use_cache=False).logits             # (B, L, V)

        # take last-step logits at indices of the two class tokens
        last_logits = logits[:, -1, CLS_IDS_T]                    # (B, 2)
        probs = F.softmax(last_logits, dim=-1)                    # (B, 2)
        idx = last_logits.argmax(-1)                              # (B,)

        # output predicted labels and P(duplicate)
        # map back to original label: "通过"/"重复提交"
        for i, prob_vec in zip(idx, probs):
            true_tid = int(CLS_IDS_T[i].item())
            pred_labels.append(ID2NAME[true_tid])            # "通过"/"重复提交"
            pred_probs.append(float(prob_vec[1].item()))     # P(duplicate)

    return pred_labels, pred_probs


__all__ = ["run_dup_inference"]
