#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data preprocessing & packaging pipeline for duplication-detection project.

This script extracts the actual data-processing logic from the provided notebook:
- Loading raw JSON (info.txt per folder), building history context
- Normalizing/encoding/decoding service fields
- Business-domain filtering over history segments
- Label sanitation (remove invalid "重复提交" without any history)
- Prompt construction for Qwen-inference training
- Dataset split & saving (JSON/CSV)
- Tokenizer-time packaging into Arrow datasets with single-CLS supervision
"""

# =========================
# Standard library imports
# 这些包都在qwen25的环境里
# =========================
import os
import re
import json
import random
from random import sample, choice
from collections import defaultdict
from typing import Dict, Any, List, Optional

# =========================
# Third-party imports
# =========================
import numpy as np
import pandas as pd
import datasets
from datasets import load_dataset, Dataset, load_from_disk

import transformers
from transformers import AutoTokenizer
# =============================================================================
# Paths & basic setup
# =============================================================================
PROJECT_ROOT = "/root/autodl-tmp"           
os.makedirs(PROJECT_ROOT, exist_ok=True)
os.chdir(PROJECT_ROOT)

# ------------------------
# Batch-1/2/3 原始数据根目录
# ------------------------
B1_D2 = "/root/autodl-tmp/train_data 2"
B1_D3 = "/root/autodl-tmp/train_data 3"
B1_D4 = "/root/autodl-tmp/train_data 4"

B2_PASS = "/root/autodl-tmp/test_data_pass"
B2_DUP  = "/root/autodl-tmp/test_data_dup"

B3_P_1 = "/root/autodl-tmp/train_data_0702/train_data_外卖餐饮/review_pass"
B3_D_1 = "/root/autodl-tmp/train_data_0702/train_data_外卖餐饮/repeat"
B3_P_2 = "/root/autodl-tmp/train_data_0702/train_data_娱乐生活/review_pass"
B3_D_2 = "/root/autodl-tmp/train_data_0702/train_data_娱乐生活/repeat"
B3_P_3 = "/root/autodl-tmp/train_data_0702/train_data_旅游出行住宿/review_pass"
B3_D_3 = "/root/autodl-tmp/train_data_0702/train_data_旅游出行住宿/repeat"
B3_P_4 = "/root/autodl-tmp/train_data_0702/train_data_购物平台/review_pass"
B3_D_4 = "/root/autodl-tmp/train_data_0702/train_data_购物平台/repeat"
B3_P_5 = "/root/autodl-tmp/train_data_0702/train_data_金融支付/review_pass"
B3_D_5 = "/root/autodl-tmp/train_data_0702/train_data_金融支付/repeat"

# 输出目录
OUT_DATA_DIR = "/root/autodl-tmp/data"
os.makedirs(OUT_DATA_DIR, exist_ok=True)

# Tokenizer 部分
BASE_MODEL_DIR = "/root/autodl-tmp/models/qwen2.5-7B-1M"
PROCESSED_DIR  = "/root/autodl-tmp/processed_data"
os.makedirs(PROCESSED_DIR, exist_ok=True)


# =============================================================================
# Helper functions for data loading
# =============================================================================
def join_history_lines(filtered_history_list):
    """
    Concatenate a series of de-duplicated (by sn) historical entries into a single
    string for further prompt construction.
    """
    lines = []
    for h in filtered_history_list:
        cotitle = h.get("cotitle", "unkonwn cotitle")
        title   = h.get("title", "unkonwn title")
        content = h.get("content", "unkonwn content")
        status  = h.get("status", "unkonwn status")
        field   = h.get("service_field1", "unkonwn field")

        # 这部分中文是提示词的一部分，对输入数据进行整合
        lines.append(
            f"[状态: {status}] 商家: {cotitle}；标题: {title}；领域: {field}；内容: {content}"
        )
    return " || ".join(lines)


def load_data_with_history_context(root_dir: str) -> pd.DataFrame:
    """
    Read the info.txt file under the given path and construct 'sample + contextual history'
    """
    records = []
    if not os.path.isdir(root_dir):
        return pd.DataFrame(records)

    for folder in os.listdir(root_dir):
        folder_path = os.path.join(root_dir, folder)
        info_path   = os.path.join(folder_path, "info.txt")
        if not (os.path.isdir(folder_path) and os.path.isfile(info_path)):
            continue
        try:
            with open(info_path, "r", encoding="utf-8") as f:
                info = json.load(f)
        except Exception as e:
            print(f"Failed:{info_path} Error is:{e}")
            continue

        sn       = info.get("sn")
        history  = info.get("history", []) or []

        # Full concatenation
        full_ctx = join_history_lines(history)
        # Non-duplicate concatenation
        filtered = [h for h in history if h.get("sn") != sn]
        nondup_ctx = join_history_lines(filtered)

        record = {
            "sn": sn,
            "uid": info.get("uid"),
            "cotitle": info.get("cotitle"),
            "title": info.get("title"),
            "content":  info.get("content"),
            "service_field1": info.get("service_field1"),
            "service_field2": info.get("service_field2"),
            "folder_id": folder,
            "history_context": full_ctx,
            "non_duplicate_history_context": nondup_ctx,
        }
        records.append(record)

    return pd.DataFrame(records)


def preprocess_missing(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    sf = df["service_field1"].astype(str).str.strip()
    sf = sf.replace(["", "None", "none", "nan", "<NA>", "NaT"], pd.NA)
    df["service_field1"] = sf
    return df


# Primary category mapping, 这里是业务内部的规则
primary_mapping = {
    1:  "共享服务", 6:  "购物平台", 10: "数码产品", 16: "日用百货", 22: "美妆服饰",
    25: "货运物流", 28: "旅游、出行、住宿", 37: "娱乐、生活", 44: "教育培训",
    48: "金融、支付", 55: "电信服务", 60: "房产家居", 66: "外卖、餐饮", 71: "医疗、美容",
    75: "汽车汽配", 82: "婚恋交友", 83: "其他", 84: "机场航空公司", 85: "维修养护",
    86: "景区景点", 87: "百货", 88: "共享充电宝", 89: "证券", 90: "咨询公司",
    91: "健身机构", 92: "信用评估", 93: "主播", 94: "优惠返利", 95: "影音直播",
    96: "文学动漫", 97: "工具", 98: "技术推广", 99: "摄影", 100:"休闲娱乐场所",
    101:"生活服务", 102:"成人培训", 103:"兴趣培训（K12）", 104:"课外辅导", 105:"媒体", 106:"宠物",
    109:"国际教育",
}

# name -> id
name_to_id: Dict[str, int] = {v: k for k, v in primary_mapping.items()}

# regex for history field extraction
_FIELD_RE = re.compile(r"领域[:：]\s*([^；\|\n]+)")


def add_service_field_name(df: pd.DataFrame,
                           primary_mapping: Dict[int, str]) -> pd.DataFrame:
    """
    Add `service_field_name` (human-readable) decoded from df['service_field1'].
    """
    df = df.copy()

    def map_name(x):
        if pd.isna(x):
            return "未知"
        if isinstance(x, (int, np.integer)):
            return primary_mapping.get(int(x), "未知")
        if isinstance(x, float) and not np.isnan(x):
            return primary_mapping.get(int(x), "未知")
        s = str(x).strip()
        if s.isdigit():
            return primary_mapping.get(int(s), "未知")
        if s in primary_mapping.values():
            return s
        return "未知"

    df["service_field_name"] = df["service_field1"].map(map_name)
    return df


# Name->ID for encoding in text
name2id = {name: idx for idx, name in primary_mapping.items()}
sorted_names = sorted(name2id.keys(), key=len, reverse=True)

def encode_field(text: str) -> str:
    """
    Replace primary-domain names with numeric IDs in plain strings.
    """
    if not isinstance(text, str):
        return text
    out = text
    for name in sorted_names:
        pattern = re.escape(name)
        replacement = str(name2id[name])
        out = re.sub(pattern, replacement, out)
    return out


def encode_history_domains(df: pd.DataFrame,
                           name_to_id: Dict[str, int]) -> pd.DataFrame:
    """
    Replace in history-context texts all “领域: <name>” → “领域: <ID>”.
    """
    df = df.copy()

    def repl(m: re.Match) -> str:
        raw = m.group(1).strip()
        if raw.isdigit():
            return m.group(0)
        nid = name_to_id.get(raw)
        if nid is not None:
            return f"领域: {nid}"
        return m.group(0)

    def encode_text(text: str) -> str:
        return _FIELD_RE.sub(repl, text or "")

    for col in ("history_context", "non_duplicate_history_context"):
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).map(encode_text)
    return df


def dedupe_df(df: pd.DataFrame, subset: list[str] | None = None, keep: str = "first") -> pd.DataFrame:
    """
    Remove completely duplicate rows from a DataFrame.
    """
    if subset is None:
        subset = df.columns.tolist()
    return df.drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)


def count_history_entries(history_context: str) -> int:
    """
    Split by '||' and return number of non-empty segments.
    """
    if not isinstance(history_context, str) or not history_context.strip():
        return 0
    return len([p for p in history_context.split('||') if p.strip()])


# ---------------------------
# 业务域定义（含子类 ID 映射）（设置4个主要domain，在进行filter的同时，避免信息丢失）
# ---------------------------
BUSINESS_DOMAINS = {
    "金融支付": [48, 50, 51, 52, 53, 54, 49, 89, 92],
    "旅游出行住宿": [28, 29, 30, 31, 32, 33, 34, 35, 36, 25, 26, 27, 84, 86, 100],
    "购物平台": [6, 7, 8, 9, 10,11,12,13,14,15, 16,17,18,19,20,21, 22,23,24, 66,67,68,69,70, 80,81,87, 25,26,27],
    "其他": [
        1,2,3,4,5, 37,38,39,40,41,42,43, 44,45,47, 55,56,57,58,59,
        60,61,62,63,64,65, 71,72,73,74, 75,76,77,78,79, 82,83,85,88,
        90,91,93,94,95,96,97,98,99,101,102,103,104,105,109
    ],
}
DOMAIN_MAP = {did: dom for dom, ids in BUSINESS_DOMAINS.items() for did in ids}

# 用于 history 段落里的“领域: <数字>”
_FIELD_RE_NUM = re.compile(r"领域[:：]\s*(\d+)")


def filter_history_by_domain(df: pd.DataFrame) -> pd.DataFrame:
    """
    对每行 non_duplicate_history_context 的各段：
      - 若 service_field1 不可解析为有效 domain ⇒ 保留全部段（不过滤）
      - 否则：带有 “领域:<数字>” 的段，只有当其所属大类与当前 service_field1 一致时才保留；
             无“领域:”标记的段，始终保留
    """
    df = df.copy()

    def _filter_row(row: pd.Series) -> str:
        raw_sf1 = row.get("service_field1")
        sf1_id = None

        if pd.notna(raw_sf1):
            if isinstance(raw_sf1, int):
                sf1_id = raw_sf1
            else:
                s = str(raw_sf1).strip()
                if s.isdigit():
                    sf1_id = int(s)
                else:
                    sf1_id = name_to_id.get(s)

        ctx = row.get("non_duplicate_history_context", "") or ""
        segments = [seg.strip() for seg in ctx.split("||") if seg.strip()]

        if sf1_id is None or sf1_id not in DOMAIN_MAP:
            return " || ".join(segments)

        domain = DOMAIN_MAP[sf1_id]
        kept: list[str] = []
        for seg in segments:
            m = _FIELD_RE_NUM.search(seg)
            if m:
                did = int(m.group(1))
                if DOMAIN_MAP.get(did) == domain:
                    kept.append(seg)
            else:
                kept.append(seg)
        return " || ".join(kept)

    df["filtered_history_context"] = df.apply(_filter_row, axis=1)
    return df


def filter_useless_samples(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop rows where `filtered_history_context` is empty AND `label` == '重复提交'.
    """
    df = df.copy()

    def count_history(s: str) -> int:
        if not isinstance(s, str) or not s.strip():
            return 0
        parts = [p for p in s.split('||') if p.strip()]
        return len(parts)

    df['history_count'] = df['filtered_history_context'].apply(count_history)
    keep_mask = (df['history_count'] > 0) | (df['label'] != '重复提交')
    cleaned = df[keep_mask].reset_index(drop=True)
    cleaned = cleaned.drop(columns=['history_count'])
    return cleaned


# 过滤结束后的人类可读解码
SERVICE_FIELD1_NAME = primary_mapping
def decode_history_domains(text: str) -> str:
    """
    Replace "领域: <number>" in history_context with "领域: <name>".
    """
    def _repl(m):
        did = int(m.group(1))
        name = SERVICE_FIELD1_NAME.get(did, f"未知({did})")
        return f"领域: {name}"
    return re.sub(r"领域[:：]\s*(\d+)", _repl, text)


# ---------------------------
# 构造 few-shot 领域配对示例
# ---------------------------
def to_bin(lbl: str) -> int:
    """0=pass, 1=duplication"""
    lbl = str(lbl).strip().lower()
    return 0 if lbl in {"通过", "pass"} else 1


def _prepare(df: pd.DataFrame, primary_map: Dict[int, str]) -> pd.DataFrame:
    df = df.copy()
    df["service_field1"] = pd.to_numeric(df["service_field1"], errors="coerce").astype("Int64")
    df["primary_label"]  = df["service_field1"].map(primary_map).fillna("未知")
    df["bin_label"]      = df["label"].map(to_bin)
    return df


def _build_indices(df: pd.DataFrame) -> tuple[Dict[int, List[int]], Dict[int, List[int]]]:
    field2idx = {0: defaultdict(list), 1: defaultdict(list)}
    global_idx= {0: [], 1: []}
    for i, row in df.iterrows():
        lbl = row["bin_label"]
        sf1 = row["service_field1"]
        field2idx[lbl][sf1].append(i)
        global_idx[lbl].append(i)
    return field2idx, global_idx


def _pick(idx_pool: List[int], exclude: int, rnd: random.Random) -> Optional[int]:
    cand = [j for j in idx_pool if j != exclude]
    if not cand:
        return None
    return rnd.choice(cand)


def build_single(rec: pd.Series) -> str:
    return "\n".join([
        f"历史记录：{rec['history_context']}",
        f"当前新的投诉对象为：{rec['cotitle']}",
        f"当前领域：{rec['primary_label']}",
        f"投诉标题：{rec['title']}",
        f"投诉内容：{rec['content']}",
    ])


def build_pair(df: pd.DataFrame, pass_idx: int, dup_idx: int) -> str:
    rec1 = df.loc[pass_idx]
    rec2 = df.loc[dup_idx]
    return "\n".join([
        "下面先给出示例：",
        "示例一：",
        build_single(rec1),
        f"输出：{'通过'}",
        "",
        "示例二：",
        build_single(rec2),
        f"输出：{'重复提交'}",
        "示例结束。"
    ])


def add_correspond_example(df_raw: pd.DataFrame,
                           primary_mapping: Dict[int, str],
                           seed: int = 42) -> pd.DataFrame:
    """
    为每行构造一对 (PASS, DUPLICATE) 示例，优先在同领域内采样，不足时回退到全局池。
    """
    rnd = random.Random(seed)
    df  = _prepare(df_raw, primary_mapping)
    field2idx, global_idx = _build_indices(df)

    pairs = []
    for i, row in df.iterrows():
        sf1 = row["service_field1"]
        pass_idx = _pick(field2idx[0][sf1], i, rnd)
        dup_idx  = _pick(field2idx[1][sf1], i, rnd)
        if pass_idx is None:
            pass_idx = _pick(global_idx[0], i, rnd)
        if dup_idx is None:
            dup_idx  = _pick(global_idx[1], i, rnd)
        if pass_idx is not None and dup_idx is not None:
            text = build_pair(df, pass_idx, dup_idx)
        else:
            text = ""
        pairs.append(text)

    df["correspond_example"] = pairs
    return df


# =============================================================================
# Label helpers
# =============================================================================
LABEL_SET = ["通过", "商家名称有误", "明确购买平台", "重复提交"]

def assign_label(df, label, indices=None):
    """
    Assign a single label to specific rows in a DataFrame.
    """
    assert label in LABEL_SET, f"不合理标签：{label}，必须是 {LABEL_SET}"
    if "label" not in df.columns:
        df["label"] = None
    if indices is None:
        df["label"] = label
    else:
        if isinstance(indices, int):
            indices = [indices]
        for idx in indices:
            df.at[idx, "label"] = label
    return df


# =============================================================================
# Prompt template（保持原有模板，用于产出 df 的 Prompt column）（这里的Prompt是经过详细的测试的，测试
# 对象主要是 pre-trained Qwen 7B 和GPT）
# =============================================================================
def build_qwen_duplication_prompt(row):
    template = """系统：
你是一名消费者投诉审核专家，只做判断，不输出任何多余解释。

用户指令：
请根据以下“历史记录”与“当前投诉”，严格按规则判断，输出仅限：
- 通过
- 重复提交

规则（优先级从高到低）：
1. ​双投诉对象冲突必驳回​
    
    - 若历史记录中存在一条投诉对象是平台A（如淘宝、京东等），且当前投诉对象是：
        - 平台A的自营业务/品牌/活动 → 重复提交（原规则1）。
        - 平台A的第三方商家，但名称模糊（如“商家”、“旗舰店”不含全名）或不完整（无法定位具体商户）→ 重复提交（强化名称模糊规则）。
        - _例外_：如果名称完整清晰（如“小米官方旗舰店”），且不是自营，则通过。

2. ​​历史状态冲突必驳回
    - 若历史记录中存在投诉：
        - 状态为“处理中/已回复/待分配商家”，且核心问题可关联当前投诉（同一订单或问题类别相同）→ 重复提交。
        - 状态为“已完成”，且内容显示商家已履约（如退款、协商方案），但当前投诉要求更多赔付（如额外赔偿）→ 重复提交。
        
    - _定义“可关联的核心问题”_：问题类别包括：
        - 电商：退货退款、假货、价格问题等，视为类间互斥，但类内可关联。
        - 金融：收费问题（利息、担保费）、催收骚扰、捆绑销售等，视为核心问题可关联（e.g. 不同借款事件的催收视为同一问题）。
   
3. ​同一个商家兜底重复
    - 若历史记录中存在对当前同一商家的投诉（商家名称匹配），且：
        - 时间相近（e.g. 3个月内），或问题相似（基于问题类别定义）→ 重复提交。
        - _例外_：提供新事件证据（如新问题描述），则通过。
    
4. ​平台自营冲突必驳回​
    - 若当前投诉对象是平台A的自营，且历史有平台A投诉 → 重复提交。
    
5. ​其他放行
    - 不符合以上 → 通过。

—— 
接下来是当前情况：
当前的投诉单号为：{sn}  
当前用户的历史记录为：{filtered_history_context}  
当前新的投诉商家为：{cotitle}  
当前领域：{primary_label} 
投诉标题：{title}  
投诉内容：{content}
输出你的判断
"""
    return template.format(**row)


# =============================================================================
# Split & Save helpers
# 这里的这个 his_ratio 原本是想留给 rag的，或者说是留给embedding来构建 few shot 和 Historical filter的，
# 但是 7B模型的embedding表现一般，而且数据需要额外的处理
# =============================================================================
def split_dataframe(df, train_ratio=0.8, test_ratio=0.15, his_ratio=0.05):
    """
    Randomly split DataFrame into training set, testing set, and history set.
    """
    total_ratio = train_ratio + test_ratio + his_ratio
    if total_ratio > 1.0:
        raise ValueError(f"比例总和 ({total_ratio:.2f}) 不能超过100%")
    indices = np.random.permutation(len(df))
    train_end = int(len(df) * train_ratio)
    test_end  = train_end + int(len(df) * test_ratio)
    his_end   = test_end  + int(len(df) * his_ratio)
    train_indices   = indices[:train_end]
    test_indices    = indices[train_end:test_end]
    history_indices = indices[test_end:his_end]
    train_val_df = df.iloc[train_indices].reset_index(drop=True)
    test_df      = df.iloc[test_indices].reset_index(drop=True)
    history_df   = df.iloc[history_indices].reset_index(drop=True)
    return train_val_df, test_df, history_df


# =============================================================================
# Tokenizer-time packaging（“单 CLS 监督”）
# =============================================================================
def tokenizer_packaging(raw_json_path: str,
                        out_dir: str,
                        base_model_dir: str,
                        train_ratio=0.8,
                        val_ratio=0.2):
    """
    - 仅保留 {prompt, label}
    - 文本尾部留一个位置（用 PLACEHOLDER_ID），labels 仅在尾部位置监督 <CLS_PASS>/<CLS_DUP>
    - 分层划分 train/valid；保存为 Arrow 格式到 out_dir/train & out_dir/valid
    - 保存加入 special tokens 后的 tokenizer 到 out_dir
    """
    KEEP_COLS  = {"prompt", "label"}
    tokenizer = AutoTokenizer.from_pretrained(base_model_dir, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    CLS_TOKENS = ["<CLS_PASS>", "<CLS_DUP>"]
    tokenizer.add_special_tokens({"additional_special_tokens": CLS_TOKENS})
    CLS2ID = {t: tokenizer.convert_tokens_to_ids(t) for t in CLS_TOKENS}
    PLACEHOLDER_ID = tokenizer.eos_token_id

    _BAD = re.compile(r"(?:<CLS_(?:PASS|DUP)>)|(?:\|\><\|endoftext\|\>)+", re.I)
    def clean_text(t: str) -> str:
        return _BAD.sub("", str(t)).strip()

    def bin_label(lbl):
        if isinstance(lbl, (int, float)):
            return int(lbl != 0)
        lbl = str(lbl).strip().lower()
        if lbl in ("通过", "pass", "pass审核", "pass_audit"):
            return 0
        if lbl in ("重复提交", "重复", "dup", "duplicate"):
            return 1
        raise ValueError(f"未知 label: {lbl!r}")

    def build_sample(ex):
        text   = clean_text(ex["prompt"])
        y_bin  = bin_label(ex["label"])
        cls_id = CLS2ID["<CLS_PASS>" if y_bin == 0 else "<CLS_DUP>"]
        ids = tokenizer(text, add_special_tokens=False,
                        max_length=tokenizer.model_max_length - 1,
                        truncation=True).input_ids
        if tokenizer.bos_token_id is not None:
            ids.insert(0, tokenizer.bos_token_id)
        input_ids = ids + [PLACEHOLDER_ID]
        attention_mask = [1] * len(input_ids)
        labels = [-100] * len(ids) + [cls_id]
        return {"input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels}

    raw = load_dataset("json", data_files=raw_json_path, split="train")
    raw = raw.remove_columns([c for c in raw.column_names if c not in KEEP_COLS])
    raw = raw.map(lambda ex, idx: {"split_id": idx}, with_indices=True)

    def stratified_split(dataset, ratios, seed=42):
        class_groups = {}
        for row in dataset:
            lbl = bin_label(row['label'])
            class_groups.setdefault(lbl, []).append(row)

        splits = [[] for _ in range(len(ratios))]
        ratios_np = np.array(ratios) / sum(ratios)

        np.random.seed(seed)
        for _, rows in class_groups.items():
            indices = np.arange(len(rows))
            np.random.shuffle(indices)
            split_points = np.cumsum(len(rows) * ratios_np).astype(int)[:-1]
            chunks = np.split(rows, split_points)
            for i in range(len(ratios)):
                splits[i].extend(chunks[i])

        return [Dataset.from_list(chunk).sort("split_id") for chunk in splits]

    train_data, val_data = stratified_split(raw, ratios=[train_ratio, val_ratio], seed=42)
    os.makedirs(out_dir, exist_ok=True)

    for name, dataset in zip(["train", "valid"], [train_data, val_data]):
        processed = [build_sample(r) for r in dataset]
        Dataset.from_list(processed).save_to_disk(f"{out_dir}/{name}")

    # 保存 tokenizer（带新增 special tokens）
    tokenizer.save_pretrained(out_dir)
    return len(train_data), len(val_data)


# =============================================================================
# 整体流程，这里是由于手头上的数据的特性，如果后续数据的结构统一的话，没必要再分这么多batch了
# =============================================================================
def main():
    # ---------- First batch ----------
    df_2 = load_data_with_history_context(B1_D2)
    df_3 = load_data_with_history_context(B1_D3)
    df_4 = load_data_with_history_context(B1_D4)

    # 合并为第一批：重复池 & 随机采样通过池
    df_first_d = pd.concat([df_2, df_3], axis=0, ignore_index=True)
    df_4 = df_4.sample(frac=1).reset_index(drop=True)
    df_first_p = df_4[:1500].copy()

    # ---------- Second batch ----------
    df_second_p = load_data_with_history_context(B2_PASS)
    df_second_d = load_data_with_history_context(B2_DUP)
    # 统一缺失
    df_second_p = preprocess_missing(df_second_p)
    df_second_d = preprocess_missing(df_second_d)
    # 打乱并截断 pass
    df_second_p = df_second_p.sample(frac=1).reset_index(drop=True).copy()[:390]

    # ---------- Third batch ----------
    df_1_p = load_data_with_history_context(B3_P_1); df_1_d = load_data_with_history_context(B3_D_1)
    df_2_p = load_data_with_history_context(B3_P_2); df_2_d = load_data_with_history_context(B3_D_2)
    df_3_p = load_data_with_history_context(B3_P_3); df_3_d = load_data_with_history_context(B3_D_3)
    df_4_p = load_data_with_history_context(B3_P_4); df_4_d = load_data_with_history_context(B3_D_4)
    df_5_p = load_data_with_history_context(B3_P_5); df_5_d = load_data_with_history_context(B3_D_5)
    df_third_d = pd.concat([df_1_d, df_2_d, df_3_d, df_4_d, df_5_d], axis=0, ignore_index=True)

    # 这里是出于训练时label，fields的平衡，进行的降采样，正常推理不需要
    df_1_p = df_1_p.sample(frac=1).reset_index(drop=True)
    df_2_p = df_2_p.sample(frac=1).reset_index(drop=True)
    df_3_p = df_3_p.sample(frac=1).reset_index(drop=True)
    df_4_p = df_4_p.sample(frac=1).reset_index(drop=True)
    df_5_p = df_5_p.sample(frac=1).reset_index(drop=True)
    # df_third_p = pd.concat(
    #     [df_1_p[:154], df_2_p[:324], df_3_p[:256], df_4_p[:228], df_5_p[:255]],
    #     axis=0, ignore_index=True
    # )

    df_third_p = pd.concat([df_1_p, df_2_p, df_3_p, df_4_p, df_5_p], axis=0, ignore_index=True)

    # ---------- Labeling ----------
    assign_label(df_first_d, "重复提交")
    assign_label(df_second_d, "重复提交")
    assign_label(df_third_d, "重复提交")
    assign_label(df_first_p, "通过")
    assign_label(df_second_p, "通过")
    assign_label(df_third_p, "通过")

    # ---------- Decode human-readable name column ----------
    df_first_p = add_service_field_name(df_first_p, primary_mapping)
    df_first_d = add_service_field_name(df_first_d, primary_mapping)
    df_second_p = add_service_field_name(df_second_p, primary_mapping)
    df_second_d = add_service_field_name(df_second_d, primary_mapping)
    df_third_p  = add_service_field_name(df_third_p,  primary_mapping)
    df_third_d  = add_service_field_name(df_third_d,  primary_mapping)

    # ---------- Encode textual fields to numeric ids ----------
    for _df in [df_first_d, df_first_p, df_second_p, df_second_d, df_third_p, df_third_d]:
        _df['service_field1'] = _df['service_field1'].map(encode_field)

    df_first_p = encode_history_domains(df_first_p, name_to_id)
    df_first_d = encode_history_domains(df_first_d, name_to_id)
    df_second_p= encode_history_domains(df_second_p, name_to_id)
    df_second_d= encode_history_domains(df_second_d, name_to_id)
    df_third_p = encode_history_domains(df_third_p, name_to_id)
    df_third_d = encode_history_domains(df_third_d, name_to_id)

    # ---------- Combine all ----------
    df_part_1 = pd.concat([df_first_d, df_first_p], axis=0, ignore_index=True)
    df_part_2 = pd.concat([df_second_d, df_second_p], axis=0, ignore_index=True)
    df_part_3 = pd.concat([df_third_d, df_third_p], axis=0, ignore_index=True)
    combined_df = pd.concat([df_part_1, df_part_2, df_part_3], axis=0, ignore_index=True)

    # ---------- Deduplicate ----------
    combined_df = dedupe_df(combined_df,
                            subset=["uid", "label", "non_duplicate_history_context", "content"],
                            keep="first")

    # ---------- Domain-based filter on history ----------
    df = filter_history_by_domain(combined_df.copy())

    # ---------- Secondary filter: drop invalid duplicate with empty history ----------
    df = filter_useless_samples(df)

    # ---------- 解码回可读历史领域名 ----------
    df["filtered_history_context"] = df["filtered_history_context"].apply(decode_history_domains)

    # ---------- Few-shot 对应示例 ----------
    df = add_correspond_example(df, primary_mapping)
    df["correspond_example"] = df["correspond_example"].apply(decode_history_domains)

    # ---------- 生成训练 Prompt ----------
    # 需要 primary_label
    df_tmp = _prepare(df, primary_mapping)
    df["primary_label"] = df_tmp["primary_label"]
    df["prompt"] = df.apply(build_qwen_duplication_prompt, axis=1)

    # ---------- 保存 CSV/JSON ----------
    TRAIN_RATIO = 0.8
    TEST_RATIO  = 0.15
    HIS_RATIO   = 0.05
    np.random.seed(42)
    train_val_df, test_df, history_df = split_dataframe(df, train_ratio=TRAIN_RATIO,
                                                         test_ratio=TEST_RATIO, his_ratio=HIS_RATIO)

    # JSON（行式 jsonl）
    train_val_df.to_json(f"{OUT_DATA_DIR}/train_val_data.jsonl", orient="records", lines=True, force_ascii=False)
    test_df.to_json     (f"{OUT_DATA_DIR}/general_test_data.jsonl", orient="records", lines=True, force_ascii=False)
    history_df.to_json  (f"{OUT_DATA_DIR}/his_rag_data.jsonl", orient="records", lines=True, force_ascii=False)

    # 
    df.to_json(f"{OUT_DATA_DIR}/data.jsonl", orient="records", lines=True, force_ascii=False)

    # CSV
    train_val_df.to_csv(f"{OUT_DATA_DIR}/train_val_data.csv", index=False)
    test_df.to_csv     (f"{OUT_DATA_DIR}/general_test_data.csv", index=False)
    history_df.to_csv  (f"{OUT_DATA_DIR}/his_rag_data.csv", index=False)
    df.to_csv          (f"{OUT_DATA_DIR}/data.csv", index=False)

    # Tokenizer-time packaging
    _ = tokenizer_packaging(
        raw_json_path=f"{OUT_DATA_DIR}/train_val_data.jsonl",
        out_dir=PROCESSED_DIR,
        base_model_dir=BASE_MODEL_DIR,
        train_ratio=0.8,
        val_ratio=0.2
    )
    print("Preprocessing & packaging completed.")


if __name__ == "__main__":
    main()
