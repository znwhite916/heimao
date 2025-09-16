import os
import time
import threading
from typing import List, Optional, Dict, Any
from pathlib import Path
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, conlist

from Expert_dup_Inference import load_model_and_tokenizer, run_dup_inference

app = FastAPI(title="Duplication Detection", version="1.0.0")

# config
OUTPUT_BASE_DIR = Path("/root/autodl-tmp/dup_outputs")
OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)
MAX_TEXT_TOKENS = 200_000

# 全局加载
_bundle: Dict[str, Any] = {}
_bundle_lock = threading.Lock()    

class InferRequest(BaseModel): 
    texts: conlist(str, min_length=1, max_length=64) = Field(..., description="待判别文本，也就是已构造好的prompt")
    batch_size: Optional[int] = Field(16, ge=1, le=64, description="批大小（同步内批处理）")
    save_csv_path: Optional[str] = Field(  
        None,
        description="可选: 保存预测到 CSV 的相对或者绝对路径，注意路径需要位于 OUTPUT_BASE_DIR 下"
    )

class InferResponse(BaseModel):
    labels: List[str]
    probs: List[float]
    detail: Dict[str, Any] = {}

@app.on_event("startup")
def _startup():
    global _bundle
    t0 = time.time()
    _bundle = load_model_and_tokenizer()
    dt = time.time() - t0
    print(f"[startup] model+tokenizer loaded in {dt:.2f}s; device={_bundle['model'].device}")

@app.get("/healthz")
def healthz():
    ok = bool(_bundle)
    dev = str(_bundle["model"].device) if ok else "N/A"
    return {"ok": ok, "device": dev, "max_text_len": _bundle.get("MAX_TEXT_LEN", None)}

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

# --- 同步推理路由 ---
@app.post("/infer", response_model=InferResponse)
def infer(req: InferRequest):
    if not _bundle:
        raise HTTPException(status_code=503, detail="Model not ready")
    # 输入长度的简单保护
    for i, t in enumerate(req.texts):
        if not isinstance(t, str) or len(t) == 0:
            raise HTTPException(status_code=400, detail=f"texts[{i}] is empty")
        
        # 硬限制字符数，避免极端长文本（这里可以在测试不同token length之后，选择一个GPU能够容纳的数值）
        if len(t) > MAX_TEXT_TOKENS:
            raise HTTPException(
                status_code=413,
                detail=f"texts[{i}] too long in tokens: {len(t)} > {MAX_TEXT_TOKENS}"
            )

    t0 = time.time()

    labels, probs = run_dup_inference(req.texts, batch_size=req.batch_size, bundle=_bundle)
    dt = time.time() - t0

    detail = {"elapsed_sec": round(dt, 3), "batch_size": req.batch_size}

    # 落盘 CSV
    if req.save_csv_path is not None:
        try:
            out_path = _resolve_safe_path(req.save_csv_path)
            df = pd.DataFrame({
                "text": req.texts,
                "pred_label": labels,
                "pred_prob": probs,
            })
            # UTF-8
            df.to_csv(out_path, index=False, encoding="utf-8-sig")
            detail["saved_csv"] = str(out_path)
            detail["saved_rows"] = len(df)
            
        except Exception as e:
            # 保存失败，返回 detail
            detail["save_error"] = f"{type(e).__name__}: {e}"

    return InferResponse(labels=labels, probs=probs, detail=detail)
