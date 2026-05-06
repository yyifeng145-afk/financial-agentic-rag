"""
知识检索 Agent (RAG Retriever)
职责: 从 ChromaDB 向量库中检索与用户 query 相关的研报片段
支持: 语义检索 + 元数据过滤 (股票代码/行业/日期)
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)


class RetrieverAgent:
    """RAG 检索 Agent"""

    def __init__(self, chroma_collection):
        self.collection = chroma_collection

    def hybrid_search(
        self,
        query: str,
        filters: dict | None = None,
        top_k: int = 10,
    ) -> list[dict]:
        """
        混合检索: 语义相似度 + 元数据过滤
        filters 支持: stock_code, industry, date_after
        """
        where_filter = None
        if filters:
            conditions = []
            if filters.get("stock_code"):
                conditions.append({"stock_code": {"$eq": filters["stock_code"]}})
            if filters.get("industry"):
                conditions.append({"industry": {"$eq": filters["industry"]}})
            if filters.get("date_after"):
                conditions.append({"publish_date": {"$gte": filters["date_after"]}})

            if len(conditions) == 1:
                where_filter = conditions[0]
            elif len(conditions) > 1:
                where_filter = {"$and": conditions}

        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=min(top_k, self.collection.count() or 1),
                where=where_filter if where_filter else None,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            logger.warning(f"检索异常: {e}")
            return []

        chunks = []
        if results["documents"] and results["documents"][0]:
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                chunks.append(
                    {
                        "content": doc,
                        "metadata": meta,
                        "relevance_score": round(max(0, 1 - dist), 4),
                    }
                )

        logger.info(f"检索完成: query='{query[:30]}...', 返回 {len(chunks)} 条")
        return chunks

    def rerank(self, chunks: list[dict], top_k: int = 5) -> list[dict]:
        """
        重排序 - 当前使用相似度排序
        生产环境可替换为 Cohere Rerank / BGE-Reranker
        """
        sorted_chunks = sorted(chunks, key=lambda x: x["relevance_score"], reverse=True)
        return sorted_chunks[:top_k]

    # ── Agent 主入口 ──

    def run(self, state: dict) -> dict:
        """
        根据用户 query + 已有上下文进行检索
        """
        query = state.get("user_query", "")
        if not query:
            return {"retrieved_chunks": [], "messages": ["[Retriever] 无查询内容"]}

        # 尝试从已解析研报中提取过滤条件
        filters = {}
        parsed = state.get("parsed_reports", [])
        if parsed:
            first = parsed[0]
            if first.get("stock_code"):
                filters["stock_code"] = first["stock_code"]

        # 知识库为空的安全检查
        if self.collection.count() == 0:
            logger.info("知识库为空，跳过检索")
            return {
                "retrieved_chunks": [],
                "workflow_stage": "retrieved",
                "messages": ["[Retriever] 知识库为空，请先上传研报"],
            }

        # 执行检索
        raw = self.hybrid_search(query, filters=filters if filters else None)
        reranked = self.rerank(raw)

        return {
            "retrieved_chunks": reranked,
            "workflow_stage": "retrieved",
            "messages": [f"[Retriever] 检索到 {len(reranked)} 条相关片段"],
        }
