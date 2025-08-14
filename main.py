from __future__ import annotations

import io
import json
import math
import os
import textwrap
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pydantic_settings import BaseSettings
from starlette.responses import JSONResponse

# OpenAI-compatible client for OpenRouter
from openai import OpenAI


# ---------------------------
# Settings
# ---------------------------
class Settings(BaseSettings):
    OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY")
    OPENROUTER_MODEL: str = os.getenv("OPENROUTER_MODEL")
    MAX_CONTEXT_CHARS: int = 120_000  # Keep well under 131k
    TEMPERATURE: float = 0.2
    OPENROUTER_BASE: str = "https://openrouter.ai/api/v1"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()  # will raise if API key missing; that's okay—fast fail at startup


# ---------------------------
# FastAPI app
# ---------------------------
app = FastAPI(title="Excel Analyzer with OpenRouter AI", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------
# Utility functions
# ---------------------------

def safe_read_excel(file_bytes: bytes) -> Dict[str, pd.DataFrame]:
    """Read all sheets from an Excel file into DataFrames safely.
    Uses openpyxl engine for .xlsx. Raises HTTPException on failure.
    """
    try:
        with io.BytesIO(file_bytes) as bio:
            sheets = pd.read_excel(bio, sheet_name=None, engine="openpyxl")
        # Normalize column names: strip whitespace
        normalized = {}
        for name, df in sheets.items():
            df2 = df.copy()
            df2.columns = [str(c).strip() for c in df2.columns]
            normalized[str(name).strip() or "Sheet"] = df2
        if not normalized:
            raise ValueError("Excel appears to have no sheets or readable content.")
        return normalized
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read Excel: {e}")


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series)


def _is_datetime(series: pd.Series) -> bool:
    return pd.api.types.is_datetime64_any_dtype(series)


def memory_usage_df(df: pd.DataFrame) -> int:
    """Approximate memory usage in bytes (including object dtypes)."""
    return int(df.memory_usage(deep=True).sum())


def summarize_sheet(df: pd.DataFrame, sheet_name: str, sample_rows: int = 5,
                    max_categories: int = 10, max_corr_vars: int = 12) -> Dict[str, Any]:
    """Create a compact, JSON-serializable summary of a single sheet.
    Limits heavy computations (e.g., correlation) to a cap for safety.
    """
    n_rows, n_cols = df.shape
    mem_bytes = memory_usage_df(df)

    # Type inference snapshot
    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}

    # Missingness, uniqueness
    missing_pct = (df.isna().sum() / max(n_rows, 1) * 100).round(2).to_dict()
    nunique = df.nunique(dropna=True).to_dict()

    # Numeric stats
    numeric_cols = [c for c in df.columns if _is_numeric(df[c])]
    desc_numeric = (
        df[numeric_cols].describe().round(3).to_dict() if numeric_cols else {}
    )

    # Categorical frequency (top categories)
    categorical_cols = [c for c in df.columns if not _is_numeric(df[c])]
    cat_top = {}
    for c in categorical_cols:
        vc = df[c].astype(str).value_counts(dropna=True).head(max_categories)
        cat_top[c] = {str(k): int(v) for k, v in vc.items()}

    # Correlations (limit to top variance columns to control size)
    corr_info = {}
    if len(numeric_cols) >= 2:
        # pick up to max_corr_vars columns by variance
        variances = df[numeric_cols].var(numeric_only=True).sort_values(ascending=False)
        top_vars = list(variances.head(max_corr_vars).index)
        corr_mat = df[top_vars].corr(numeric_only=True).round(3)
        corr_info = {
            "variables": top_vars,
            "matrix": corr_mat.to_dict(),
        }

    # Duplicate rows
    duplicate_rows = int(df.duplicated().sum())

    # Simple outlier counts via z-score > 3
    outliers = {}
    if numeric_cols:
        z = (df[numeric_cols] - df[numeric_cols].mean()) / (df[numeric_cols].std(ddof=0) + 1e-9)
        outliers = (np.abs(z) > 3).sum().to_dict()

    # Sample a few rows for context (head + tail if big)
    samples = {}
    if n_rows <= sample_rows:
        samples["head"] = df.head(sample_rows).astype(str).to_dict(orient="records")
    else:
        head = df.head(math.ceil(sample_rows/2)).astype(str).to_dict(orient="records")
        tail = df.tail(math.floor(sample_rows/2)).astype(str).to_dict(orient="records")
        samples["head"] = head
        samples["tail"] = tail

    return {
        "sheet": sheet_name,
        "shape": {"rows": int(n_rows), "cols": int(n_cols)},
        "approx_memory_bytes": int(mem_bytes),
        "dtypes": dtypes,
        "missing_pct": missing_pct,
        "unique_counts": nunique,
        "numeric_describe": desc_numeric,
        "categorical_top": cat_top,
        "correlations": corr_info,
        "duplicate_rows": duplicate_rows,
        "outlier_counts": outliers,
        "samples": samples,
    }


def clamp_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    # Keep the head primarily; add a footer note
    head = text[: max(0, max_chars - 3000)]  # leave room for footer
    footer = "\n\n[TRUNCATED to respect context limit]\n"
    return head + footer


def build_prompt(report_summaries: List[Dict[str, Any]], file_level_meta: Dict[str, Any]) -> str:
    """Build a compact, well-structured system/user prompt for the model."""
    preamble = textwrap.dedent(
        f"""
        You are a meticulous data analyst. Analyze the following Excel workbook summary
        and produce a clear, prioritized report with:
        - Key findings and trends across sheets
        - Data quality issues (missingness, duplicates, outliers)
        - Relationships/correlations worth attention
        - Practical, business-ready insights and next steps

        Keep it structured with headings, bullet points, and short paragraphs.
        Avoid restating raw stats unless needed to explain an insight.

        Workbook meta: {json.dumps(file_level_meta, separators=(',',':'))}
        """
    ).strip()

    # Compact JSON of summaries
    body_json = json.dumps(report_summaries, separators=(",", ":"))

    full = preamble + "\n\nDATA_SUMMARIES_JSON=" + body_json

    # Respect context
    budget = int(os.getenv("MAX_CONTEXT_CHARS", settings.MAX_CONTEXT_CHARS))
    return clamp_text(full, budget)


# ---------------------------
# OpenRouter AI client
# ---------------------------
client = OpenAI(
    base_url=settings.OPENROUTER_BASE,
    api_key=settings.OPENROUTER_API_KEY,
)


def call_openrouter_model(prompt: str) -> str:
    """Call the configured OpenRouter model with a single message prompt.
    Uses the Chat Completions API (OpenAI-compatible).
    """
    model = os.getenv("OPENROUTER_MODEL", settings.OPENROUTER_MODEL)
    temperature = float(os.getenv("TEMPERATURE", settings.TEMPERATURE))

    try:
        completion = client.chat.completions.create(
            model=model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": "You are an expert data analyst."},
                {"role": "user", "content": prompt},
            ],
        )
        content = completion.choices[0].message.content if completion and completion.choices else None
        if not content:
            raise RuntimeError("Model returned no content")
        return content
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"OpenRouter call failed: {e}")


# ---------------------------
# Models
# ---------------------------
class AnalysisResponse(BaseModel):
    file_meta: Dict[str, Any]
    sheet_summaries: List[Dict[str, Any]]
    ai_report_markdown: str


# ---------------------------
# Routes
# ---------------------------
@app.get("/health")
async def health() -> Dict[str, Any]:
    return {"status": "ok", "model": os.getenv("OPENROUTER_MODEL", settings.OPENROUTER_MODEL)}


@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_excel(file: UploadFile = File(...)):
    if not file.filename.lower().endswith((".xlsx", ".xlsm", ".xltx", ".xltm")):
        raise HTTPException(status_code=400, detail="Please upload an .xlsx (or compatible) Excel file.")

    try:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        sheets = safe_read_excel(raw)
        sheet_summaries: List[Dict[str, Any]] = []
        total_rows = 0
        total_cols = 0
        total_bytes = 0

        for name, df in sheets.items():
            s = summarize_sheet(df, name)
            sheet_summaries.append(s)
            total_rows += s["shape"]["rows"]
            total_cols += s["shape"]["cols"]
            total_bytes += s["approx_memory_bytes"]

        file_meta = {
            "filename": file.filename,
            "num_sheets": len(sheets),
            "total_rows": int(total_rows),
            "total_cols": int(total_cols),
            "approx_memory_bytes": int(total_bytes),
        }

        prompt = build_prompt(sheet_summaries, file_meta)
        ai_markdown = call_openrouter_model(prompt)

        return AnalysisResponse(
            file_meta=file_meta,
            sheet_summaries=sheet_summaries,
            ai_report_markdown=ai_markdown,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {e}")
    

@app.get("/")
def root():
    return {"message":"Server is running."}   


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)



