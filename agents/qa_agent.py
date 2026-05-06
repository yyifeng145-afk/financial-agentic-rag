"""
知识库智能问答 Agent (RAG QA)
职责: 基于已入库的研报知识库，通过 RAG 检索 + LLM 生成 回答用户问题
特点:
  - 先检索相关研报片段
  - 将检索结果作为上下文注入 LLM prompt
  - 生成带数据来源引用的回答
  - 支持多轮对话（携带历史消息）
"""

import logging
from typing import Any

from agents.retriever import RetrieverAgent

logger = logging.getLogger(__name__)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 从 prompts/ 目录读取提示词模板
# 修改提示词只需编辑 prompts/qa_system.txt 和 prompts/qa_user.txt
# 无需改代码，重启服务即可生效
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def _load_prompt(filename: str, fallback: str = "") -> str:
    """从 prompts/ 目录读取提示词文件，读取失败则返回 fallback"""
    filepath = PROMPTS_DIR / filename
    try:
        text = filepath.read_text(encoding="utf-8").strip()
        if text:
            logger.info(f"提示词已加载: {filepath}")
            return text
    except FileNotFoundError:
        logger.warning(f"提示词文件不存在: {filepath}，使用内置默认值")
    except Exception as e:
        logger.warning(f"读取提示词文件失败: {filepath}, 错误: {e}")
    return fallback


# 内置兜底默认值（仅在文件读取失败时使用）
_FALLBACK_SYSTEM = "你是一个专业的问答助手，请基于参考资料回答问题。如果资料中没有相关信息，请明确说明'知识库中未找到相关内容'，不要编造。"
_FALLBACK_USER = "【参考资料】\n{context}\n\n【用户问题】\n{question}\n\n请基于参考资料回答。"

# 启动时加载（后续修改文件需重启服务生效）
QA_SYSTEM_PROMPT = _load_prompt("qa_system.txt", _FALLBACK_SYSTEM)
QA_USER_PROMPT = _load_prompt("qa_user.txt", _FALLBACK_USER)


class QAAgent:
    """知识库智能问答 Agent"""

    def __init__(self, llm_client, collection):
        self.llm = llm_client
        self.retriever = RetrieverAgent(collection)

    def answer(
        self,
        question: str,
        chat_history: list[dict] | None = None,
        stock_code: str = "",
        top_k: int = 5,
    ) -> dict:
        """
        基于知识库回答问题（提示词模板后端固定，防止幻觉）

        Parameters:
            question:     用户问题
            chat_history: 历史对话
            stock_code:   限定搜索的股票代码（可选）
            top_k:        检索片段数量

        Returns:
            {
                "answer": "回答文本",
                "sources": [...],
                "source_count": 5,
                "has_knowledge": True/False,
            }
        """
        # Step 1: 检索相关知识
        filters = {}
        if stock_code:
            filters["stock_code"] = stock_code

        chunks = self.retriever.hybrid_search(
            query=question,
            filters=filters if filters else None,
            top_k=top_k,
        )
        chunks = self.retriever.rerank(chunks, top_k=top_k)

        # Step 2: 构建上下文
        if not chunks:
            return {
                "answer": "当前知识库中暂无相关信息。请先上传相关研报，系统解析入库后即可进行问答。",
                "sources": [],
                "source_count": 0,
                "has_knowledge": False,
            }

        context_parts = []
        companies = set()
        industries = set()

        for i, chunk in enumerate(chunks):
            meta = chunk.get("metadata", {})
            source = meta.get("source", "未知")
            company = meta.get("company", "未知")
            date = meta.get("publish_date", "未知")
            score = chunk.get("relevance_score", 0)

            companies.add(company)
            if meta.get("industry"):
                industries.add(meta["industry"])

            context_parts.append(
                f"[片段{i+1}] (来源: {source}, 公司: {company}, "
                f"日期: {date}, 相关度: {score:.2f})\n"
                f"{chunk.get('content', '')}"
            )

        context = "\n\n---\n\n".join(context_parts)

        # Step 3: 构建历史对话
        history_text = ""
        if chat_history:
            history_parts = []
            for msg in chat_history[-6:]:  # 最多保留最近 6 轮
                role = "用户" if msg.get("role") == "user" else "助手"
                history_parts.append(f"{role}: {msg.get('content', '')}")
            history_text = "\n".join(history_parts)
        else:
            history_text = "（无历史对话）"

        # Step 4: 调用 LLM 生成回答
        from agents.llm_client import chat_completion

        prompt = QA_USER_PROMPT.format(
            context=context,
            chunk_count=len(chunks),
            companies="、".join(companies) if companies else "未知",
            industries="、".join(industries) if industries else "未知",
            chat_history=history_text,
            question=question,
        )

        answer = chat_completion(
            client=self.llm,
            prompt=prompt,
            system_prompt=QA_SYSTEM_PROMPT,
            max_tokens=2000,
            temperature=0.1,  # 低温度 = 更保守、更少幻觉
        )

        logger.info(
            f"问答完成: question='{question[:30]}...', "
            f"sources={len(chunks)}, answer_len={len(answer)}"
        )

        return {
            "answer": answer,
            "sources": chunks,
            "source_count": len(chunks),
            "has_knowledge": True,
        }