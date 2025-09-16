from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from pydantic import BaseModel, conlist
from typing import Dict, Any, List
import pandas as pd
from pathlib import Path
from pydantic import Field
import os, re, json, tempfile, zipfile, shutil

# 这些函数都来自 Data_preprocess_pipeline 文件
from Data_preprocess_pipeline import (
    primary_mapping, name_to_id,
    join_history_lines, load_data_with_history_context,
    encode_history_domains, filter_history_by_domain,
    decode_history_domains, build_qwen_duplication_prompt,
)

# 路径config
OUTPUT_BASE_DIR = Path("/root/autodl-tmp/dup_outputs/processed_data")  # 自定义
OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)

REQUIRED_OUT_COLS = [
    "sn","cotitle","title","content","service_field1",
    "history_context","non_duplicate_history_context",
    "filtered_history_context","primary_label","prompt"
]

app = FastAPI(title="Data Preprocess", version="1.1.0")

def _resolve_safe_path(p: str) -> Path:
    if not p:
        raise ValueError("empty save_csv_path")
    cand = Path(p)
    if not cand.is_absolute():
        cand = OUTPUT_BASE_DIR / cand
    cand = cand.resolve()
    base = OUTPUT_BASE_DIR.resolve()
    if not str(cand).startswith(str(base)):
        raise ValueError(f"save_csv_path must be under {base}, got {cand}")
    cand.parent.mkdir(parents=True, exist_ok=True)
    return cand

def _compute_primary_label(df: pd.DataFrame, mapping: Dict[int, str]) -> pd.DataFrame:
    df = df.copy()
    def _to_id(x):
        if pd.isna(x): return None
        s = str(x).strip()
        if s.isdigit():
            return int(s)
        for k, v in mapping.items():
            if v == s:
                return k
        return None
    sf1_id = df["service_field1"].map(_to_id)
    df["primary_label"] = sf1_id.map(mapping).fillna("未知")
    return df

def _build_prompts_from_root_dir(root_dir: str) -> pd.DataFrame:
    if not os.path.isdir(root_dir):
        raise ValueError(f"root_dir not found: {root_dir}")

    # 目录扫描 + 读取 info.txt（按 sn 子目录）
    df = load_data_with_history_context(root_dir)
    if df.empty:
        raise ValueError(f"no valid info.txt under {root_dir}")

    # 编码“领域: 名称” -> “领域: 数字”
    df = encode_history_domains(df, name_to_id)

    # 历史分段同域过滤（依赖 service_field1）
    df = filter_history_by_domain(df)

    # 过滤后再解码为“领域: 名称”以便可读
    df["filtered_history_context"] = df["filtered_history_context"].apply(decode_history_domains)

    # 基于 service_field1 推出 primary_label
    df = _compute_primary_label(df, primary_mapping)

    # 生成 prompt
    df["prompt"] = df.apply(build_qwen_duplication_prompt, axis=1)

    return df[REQUIRED_OUT_COLS].copy()

# 批处理
class DirReq(BaseModel):
    root_dir: str = Field(..., description="如 /root/autodl-tmp/train_data, 下层路径是 sn 子目录及 info.txt")
    save_csv_path: str = Field(..., description="保存路径：相对 OUTPUT_BASE_DIR 或绝对路径")

@app.post("/prep/from_dir")
def prep_from_dir(req: DirReq) -> Dict[str, Any]:
    try:
        df = _build_prompts_from_root_dir(req.root_dir)
        out_path = _resolve_safe_path(req.save_csv_path)
        df.to_csv(out_path, index=False, encoding="utf-8-sig")
        return {"ok": True, "rows": len(df), "saved_csv": str(out_path)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"prep_from_dir failed: {e}")


@app.post("/prep/from_zip")
async def prep_from_zip(
    file: UploadFile = File(..., description="包含若干 sn 子目录及 info.txt 的 zip"),
    save_csv_path: str = Form(..., description="保存路径：相对 OUTPUT_BASE_DIR 或绝对路径"),
) -> Dict[str, Any]:
    try:
        with tempfile.TemporaryDirectory() as td:
            zip_path = Path(td) / "in.zip"
            with open(zip_path, "wb") as f:
                shutil.copyfileobj(file.file, f)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(Path(td) / "unzipped")
            root_dir = str(Path(td) / "unzipped")
            df = _build_prompts_from_root_dir(root_dir)
            out_path = _resolve_safe_path(save_csv_path)
            df.to_csv(out_path, index=False, encoding="utf-8-sig")
            return {"ok": True, "rows": len(df), "saved_csv": str(out_path)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"prep_from_zip failed: {e}")



