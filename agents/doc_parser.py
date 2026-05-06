"""
研报解析 Agent
职责: PDF/DOCX → 文本提取 → LLM 结构化抽取 → 向量化存储
"""

import json
import logging
import re
from pathlib import Path
from typing import Any

from config import CHUNK_SIZE, CHUNK_OVERLAP

logger = logging.getLogger(__name__)


EXTRACTION_PROMPT = """你是专业的金融研报分析师。请从以下研报文本中提取关键信息，
严格以 JSON 格式返回（不要包含任何其他文字、不要用 ```json 包裹）。

需要提取的字段：
{{
    "title": "研报标题",
    "source": "发布机构(券商名称)",
    "publish_date": "发布日期 (YYYY-MM-DD)，若无法确定填 unknown",
    "analyst": "分析师姓名",
    "target_company": "研究标的公司名称",
    "stock_code": "股票代码(6位数字，如 600519)，若无法确定填空字符串",
    "rating": "投资评级(买入/增持/中性/减持/卖出/未评级)",
    "target_price": "目标价(纯数字，无法确定填 null)",
    "current_price": "当前价格(纯数字，无法确定填 null)",
    "core_views": ["核心观点1", "核心观点2"],
    "risk_factors": ["风险因素1", "风险因素2"],
    "industry": "所属行业",
    "key_catalysts": ["催化剂/驱动因素"]
}}

研报文本（前8000字）：
{text}
"""


class DocParserAgent:
    """研报解析 Agent"""

    def __init__(self, llm_client, chroma_collection):
        self.llm = llm_client
        self.collection = chroma_collection

    # ── PDF 文本提取 ──

    def extract_text_from_pdf(self, file_path: str) -> list[dict]:
        """从 PDF 提取各页文本"""
        import fitz  # PyMuPDF - 延迟导入
        doc = fitz.open(file_path)
        pages = []
        for i, page in enumerate(doc):
            text = page.get_text("text")
            if text.strip():
                pages.append({"page_num": i + 1, "text": text})
        doc.close()
        logger.info(f"PDF 提取完成: {len(pages)} 页有效文本, 文件={file_path}")
        return pages

    def extract_text_from_txt(self, file_path: str) -> list[dict]:
        """纯文本/Markdown 文件直接读取"""
        text = Path(file_path).read_text(encoding="utf-8", errors="ignore")
        return [{"page_num": 1, "text": text}]

    def extract_text(self, file_path: str) -> list[dict]:
        """统一入口：根据扩展名选择提取方式"""
        suffix = Path(file_path).suffix.lower()
        if suffix == ".pdf":
            return self.extract_text_from_pdf(file_path)
        elif suffix in (".txt", ".md"):
            return self.extract_text_from_txt(file_path)
        else:
            # 尝试当作文本文件处理
            return self.extract_text_from_txt(file_path)

    # ── LLM 结构化提取 ──

    def extract_structured_info(self, full_text: str) -> dict:
        """调用 LLM 提取研报的结构化字段"""
        from agents.llm_client import chat_completion

        truncated = full_text[:8000]

        raw = chat_completion(
            client=self.llm,
            prompt=EXTRACTION_PROMPT.format(text=truncated),
            max_tokens=2000,
            temperature=0.1,
        )

        # 清理可能的 markdown 包裹
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

        try:
            info = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("LLM 返回的 JSON 解析失败，使用原始文本")
            info = {
                "title": "解析失败",
                "source": "",
                "raw_extraction": raw[:500],
                "stock_code": "",
                "core_views": [],
                "risk_factors": [],
            }

        logger.info(f"结构化提取完成: {info.get('title', 'N/A')}")
        return info

    # ── 文本分块 ──

    @staticmethod
    def chunk_text(full_text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
        """语义分块：优先按段落切分，段落过长时再按字符数切"""
        paragraphs = re.split(r"\n{2,}", full_text)
        chunks = []
        current = ""

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            if len(current) + len(para) + 1 <= chunk_size:
                current = current + "\n" + para if current else para
            else:
                if current:
                    chunks.append(current)
                # 段落本身超长时硬切
                if len(para) > chunk_size:
                    start = 0
                    while start < len(para):
                        chunks.append(para[start : start + chunk_size])
                        start += chunk_size - overlap
                else:
                    current = para
                    continue
                current = ""

        if current:
            chunks.append(current)

        return chunks

    # ── 向量化存储 ──

    def store_chunks(self, chunks: list[str], metadata_base: dict, batch_size: int = 8) -> dict:
        """将分块文本存入 ChromaDB（分批写入，兼容阿里百炼 embedding 每批≤10 条限制）"""
        ids = []
        documents = []
        metadatas = []

        stock = metadata_base.get("stock_code", "unknown")
        date = metadata_base.get("publish_date", "unknown")

        for i, chunk in enumerate(chunks):
            chunk_id = f"{stock}_{date}_{i}"
            ids.append(chunk_id)
            documents.append(chunk)
            metadatas.append(
                {
                    "source": metadata_base.get("source", ""),
                    "stock_code": stock,
                    "company": metadata_base.get("target_company", ""),
                    "rating": metadata_base.get("rating", ""),
                    "publish_date": date,
                    "industry": metadata_base.get("industry", ""),
                    "chunk_index": i,
                }
            )

        # 分批写入
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            self.collection.upsert(
                ids=ids[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
            )

        count = self.collection.count()
        logger.info(f"向量存储完成: {len(chunks)} 个块 (分 {(len(chunks)-1)//batch_size+1} 批), 库总量={count}")

        return {"chunk_count": len(chunks), "collection_total": count}

    # ── Agent 主入口 ──

    def run(self, state: dict) -> dict:
        """
        完整流水线: 文件 → 文本 → 结构化 → 向量化
        state 中需要 uploaded_file 字段
        """
        file_path = state.get("uploaded_file", "")
        if not file_path or not Path(file_path).exists():
            logger.error(f"文件不存在: {file_path}")
            return {"error_log": [f"文件不存在: {file_path}"]}

        # Step 1 - 提取文本
        pages = self.extract_text(file_path)
        full_text = "\n\n".join(p["text"] for p in pages)

        if not full_text.strip():
            return {"error_log": ["文件内容为空"]}

        # Step 2 - LLM 结构化抽取
        structured = self.extract_structured_info(full_text)

        # Step 3 - 分块 + 向量化
        chunks = self.chunk_text(full_text)
        embed_stats = self.store_chunks(chunks, structured)

        # 合并到 state
        existing = list(state.get("parsed_reports", []))
        existing.append(structured)

        return {
            "parsed_reports": existing,
            "workflow_stage": "parsed",
            "messages": [f"[DocParser] 解析完成: {structured.get('title', 'N/A')}, "
                         f"共 {embed_stats['chunk_count']} 个文本块已入库"],
        }