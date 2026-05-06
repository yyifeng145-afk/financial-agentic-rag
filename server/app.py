"""
FastAPI 服务层
提供 REST API 接口:
  POST /api/upload       - 上传研报并解析
  POST /api/analyze      - 完整多智能体分析
  POST /api/anomaly      - 独立异动检测
  GET  /api/search       - 知识库语义检索
  GET  /api/status       - 系统状态
"""

import json
import logging
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import chromadb
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import (
    OPENAI_API_KEY,
    API_PORT,
    CHROMA_DIR,
    COLLECTION_NAME,
    UPLOAD_DIR,
)
from agents.llm_client import create_llm_client
from workflow.graph import build_workflow, make_initial_state

# ── 日志 ──
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ── 全局实例 ──
app = FastAPI(
    title="金融研报与市场异动多智能体分析系统",
    description="Agentic RAG: LangGraph + OpenAI + ChromaDB",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 延迟初始化（首次请求时创建）
_llm_client = None
_chroma_collection = None
_workflow = None


def get_llm():
    global _llm_client
    if _llm_client is None:
        if not OPENAI_API_KEY:
            raise HTTPException(500, "OPENAI_API_KEY 未配置，请在 .env 中设置")
        _llm_client = create_llm_client()
    return _llm_client


def get_collection():
    global _chroma_collection
    if _chroma_collection is None:
        from agents.embedding import get_chroma_collection
        _chroma_collection = get_chroma_collection()
    return _chroma_collection


def get_workflow():
    global _workflow
    if _workflow is None:
        _workflow = build_workflow(get_llm(), get_collection())
    return _workflow


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 请求/响应模型
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class AnalyzeRequest(BaseModel):
    query: str = Field(..., description="分析需求描述")
    stock_codes: list[str] = Field(default=[], description="股票代码列表")
    fetch_days: int = Field(default=60, ge=10, le=365, description="行情获取天数")


class AnomalyRequest(BaseModel):
    stock_codes: list[str] = Field(..., min_length=1, description="股票代码列表")
    days: int = Field(default=60, ge=10, le=365)


class SearchRequest(BaseModel):
    query: str
    stock_code: str = ""
    top_k: int = Field(default=5, ge=1, le=20)


class QARequest(BaseModel):
    question: str = Field(..., description="用户问题")
    stock_code: str = Field(default="", description="限定股票代码")
    top_k: int = Field(default=5, ge=1, le=10, description="检索片段数")
    chat_history: list[dict] = Field(default=[], description="历史对话")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# API 路由
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@app.get("/")
async def root():
    return {
        "service": "金融研报与市场异动多智能体分析系统",
        "version": "1.0.0",
        "endpoints": ["/api/upload", "/api/analyze", "/api/anomaly", "/api/search", "/api/qa", "/api/status"],
    }


@app.get("/api/status")
async def system_status():
    """系统状态检查"""
    collection = get_collection()
    return {
        "status": "running",
        "api_key_configured": bool(OPENAI_API_KEY),
        "vector_db_count": collection.count(),
        "upload_dir": str(UPLOAD_DIR),
        "timestamp": datetime.now().isoformat(),
    }


@app.post("/api/upload")
async def upload_report(file: UploadFile = File(...)):
    """
    上传研报文件 → 解析 → 向量化入库
    支持 PDF / TXT / MD
    """
    allowed = {".pdf", ".txt", ".md", ".docx"}
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(400, f"不支持的文件格式 {suffix}，支持: {allowed}")

    # 保存文件
    file_id = str(uuid.uuid4())[:8]
    filename = f"{file_id}_{file.filename}"
    save_path = UPLOAD_DIR / filename

    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    logger.info(f"文件已保存: {save_path}")

    # 运行研报解析工作流（仅 doc_parser 阶段）
    from agents.doc_parser import DocParserAgent

    parser = DocParserAgent(get_llm(), get_collection())
    result = parser.run({"uploaded_file": str(save_path), "parsed_reports": []})

    if "error_log" in result and result["error_log"]:
        raise HTTPException(500, result["error_log"][0])

    return {
        "file_id": file_id,
        "filename": filename,
        "parsed_info": result.get("parsed_reports", []),
        "messages": result.get("messages", []),
    }


@app.post("/api/analyze")
async def full_analyze(request: AnalyzeRequest):
    """
    完整多智能体分析流程
    输入 query + stock_codes → Supervisor 编排 → 输出报告
    """
    session_id = str(uuid.uuid4())[:8]

    state = make_initial_state(
        user_query=request.query,
        stock_codes=request.stock_codes,
        fetch_days=request.fetch_days,
    )

    wf = get_workflow()
    result = wf.invoke(state)

    return {
        "session_id": session_id,
        "report": result.get("final_report", ""),
        "parsed_reports": result.get("parsed_reports", []),
        "anomaly_signals": result.get("anomaly_signals", []),
        "cross_analysis": result.get("cross_analysis", []),
        "market_data": result.get("market_data", {}),
        "messages": result.get("messages", []),
        "iterations": result.get("iteration_count", 0),
    }


@app.post("/api/anomaly")
async def detect_anomalies(request: AnomalyRequest):
    """独立的异动检测（不走完整工作流）"""
    from agents.data_fetch import DataFetchAgent

    agent = DataFetchAgent()
    all_signals = []
    all_market = {}

    for code in request.stock_codes:
        df = agent.fetch_stock_data(code, days=request.days)
        if df.empty:
            all_market[code] = {"error": f"无法获取 {code} 的行情数据"}
            continue
        all_market[code] = agent.summarize_market(df, code)
        signals = agent.detect_anomalies(df, code)
        all_signals.extend(signals)

    return {
        "signals": all_signals,
        "signal_count": len(all_signals),
        "market_data": all_market,
    }


@app.get("/api/search")
async def search_knowledge(q: str, stock_code: str = "", top_k: int = 5):
    """知识库语义检索"""
    from agents.retriever import RetrieverAgent

    retriever = RetrieverAgent(get_collection())
    filters = {}
    if stock_code:
        filters["stock_code"] = stock_code

    results = retriever.hybrid_search(q, filters=filters if filters else None, top_k=top_k)
    return {"query": q, "results": results, "count": len(results)}


@app.post("/api/qa")
async def knowledge_qa(request: QARequest):
    """
    知识库智能问答
    基于已入库的研报知识，通过 RAG 检索 + LLM 生成回答
    """
    from agents.qa_agent import QAAgent

    qa = QAAgent(get_llm(), get_collection())
    result = qa.answer(
        question=request.question,
        chat_history=request.chat_history,
        stock_code=request.stock_code,
        top_k=request.top_k,
    )
    return result


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 启动入口
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server.app:app", host="0.0.0.0", port=API_PORT, reload=True)