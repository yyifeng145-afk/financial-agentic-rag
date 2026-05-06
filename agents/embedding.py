"""
纯 Python 向量存储（替代 ChromaDB）
- 使用阿里百炼 embedding API 生成向量
- 使用 numpy 计算余弦相似度
- 使用 JSON 文件持久化
- 零本地 C 依赖，不会在 Windows 上崩溃
"""

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI

from config import OPENAI_API_KEY, OPENAI_BASE_URL, CHROMA_DIR

logger = logging.getLogger(__name__)

_openai_client = None


def _get_openai_client() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        kwargs = {"api_key": OPENAI_API_KEY}
        if OPENAI_BASE_URL:
            kwargs["base_url"] = OPENAI_BASE_URL
        _openai_client = OpenAI(**kwargs)
    return _openai_client


def embed_texts(
    texts: list[str],
    model: str = "text-embedding-v3",
    batch_size: int = 8,
) -> list[list[float]]:
    """调用 embedding API，分批处理，返回向量列表"""
    client = _get_openai_client()
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(model=model, input=batch)
        for item in response.data:
            all_embeddings.append(item.embedding)

    return all_embeddings

class SimpleVectorStore:
    """
    纯 Python 向量存储，功能等同于 ChromaDB Collection。

    数据结构:
        ids:        list[str]
        documents:  list[str]
        metadatas:  list[dict]
        embeddings: list[list[float]]   (numpy array for search)
    """

    def __init__(self, persist_path: str = ""):
        self._ids: list[str] = []
        self._documents: list[str] = []
        self._metadatas: list[dict] = []
        self._embeddings: list[list[float]] = []
        self._id_index: dict[str, int] = {}  # id -> index 快速查找

        self._persist_path = Path(persist_path) if persist_path else Path(CHROMA_DIR) / "vectorstore.json"
        self._persist_path.parent.mkdir(parents=True, exist_ok=True)

        # 启动时加载
        self._load()

    # ── 核心操作 ──

    def upsert(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict],
        embeddings: list[list[float]] | None = None,
    ):
        """插入或更新文档（如果不提供 embeddings，自动调 API 生成）"""
        if embeddings is None:
            embeddings = embed_texts(documents)

        for doc_id, doc, meta, emb in zip(ids, documents, metadatas, embeddings):
            if doc_id in self._id_index:
                # 更新已有
                idx = self._id_index[doc_id]
                self._documents[idx] = doc
                self._metadatas[idx] = meta
                self._embeddings[idx] = emb
            else:
                # 新增
                idx = len(self._ids)
                self._ids.append(doc_id)
                self._documents.append(doc)
                self._metadatas.append(meta)
                self._embeddings.append(emb)
                self._id_index[doc_id] = idx

        self._save()

    def query(
        self,
        query_texts: list[str],
        n_results: int = 5,
        where: dict | None = None,
        include: list[str] | None = None,
    ) -> dict:
        """
        语义检索，返回格式兼容 ChromaDB:
        {
            "ids": [[id1, id2, ...]],
            "documents": [[doc1, doc2, ...]],
            "metadatas": [[meta1, meta2, ...]],
            "distances": [[dist1, dist2, ...]],
        }
        """
        if not self._ids:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

        # 生成查询向量
        query_emb = embed_texts(query_texts)[0]
        query_vec = np.array(query_emb, dtype=np.float32)

        # 元数据过滤
        candidate_indices = self._filter_by_metadata(where)

        if not candidate_indices:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

        # 计算余弦相似度
        doc_matrix = np.array(
            [self._embeddings[i] for i in candidate_indices], dtype=np.float32
        )

        # 归一化
        query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
        doc_norms = doc_matrix / (
            np.linalg.norm(doc_matrix, axis=1, keepdims=True) + 1e-10
        )

        # 余弦相似度 → 距离 (distance = 1 - similarity)
        similarities = doc_norms @ query_norm
        distances = 1.0 - similarities

        # 排序取 top_k
        top_k = min(n_results, len(candidate_indices))
        top_indices = np.argsort(distances)[:top_k]

        result_ids = []
        result_docs = []
        result_metas = []
        result_dists = []

        for idx in top_indices:
            real_idx = candidate_indices[idx]
            result_ids.append(self._ids[real_idx])
            result_docs.append(self._documents[real_idx])
            result_metas.append(self._metadatas[real_idx])
            result_dists.append(float(distances[idx]))

        return {
            "ids": [result_ids],
            "documents": [result_docs],
            "metadatas": [result_metas],
            "distances": [result_dists],
        }

    def count(self) -> int:
        return len(self._ids)

    def get(self, include: list[str] | None = None) -> dict:
        """返回所有数据"""
        return {
            "ids": self._ids,
            "documents": self._documents,
            "metadatas": self._metadatas,
        }

    # ── 元数据过滤 ──

    def _filter_by_metadata(self, where: dict | None) -> list[int]:
        """根据 where 条件过滤，返回符合条件的索引列表"""
        if not where:
            return list(range(len(self._ids)))

        candidates = []
        for i, meta in enumerate(self._metadatas):
            if self._match(meta, where):
                candidates.append(i)
        return candidates

    @staticmethod
    def _match(meta: dict, where: dict) -> bool:
        """递归匹配 ChromaDB 风格的 where 条件"""
        if "$and" in where:
            return all(SimpleVectorStore._match(meta, cond) for cond in where["$and"])
        if "$or" in where:
            return any(SimpleVectorStore._match(meta, cond) for cond in where["$or"])

        for key, condition in where.items():
            if key.startswith("$"):
                continue
            value = meta.get(key, None)
            if isinstance(condition, dict):
                for op, target in condition.items():
                    if op == "$eq" and value != target:
                        return False
                    if op == "$ne" and value == target:
                        return False
                    if op == "$gte" and (value is None or value < target):
                        return False
                    if op == "$lte" and (value is None or value > target):
                        return False
                    if op == "$gt" and (value is None or value <= target):
                        return False
                    if op == "$lt" and (value is None or value >= target):
                        return False
            else:
                # 简写: {"key": "value"} 等价于 {"key": {"$eq": "value"}}
                if value != condition:
                    return False
        return True

    # ── JSON 持久化 ──

    def _save(self):
        """保存到 JSON 文件"""
        try:
            payload = {
                "ids": self._ids,
                "documents": self._documents,
                "metadatas": self._metadatas,
                "embeddings": self._embeddings,
            }
            self._persist_path.write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
            logger.debug(f"向量库已保存: {len(self._ids)} 条, 文件={self._persist_path}")
        except Exception as e:
            logger.warning(f"向量库保存失败: {e}")

    def _load(self):
        """从 JSON 文件加载"""
        if not self._persist_path.exists():
            return

        try:
            payload = json.loads(self._persist_path.read_text(encoding="utf-8"))
            self._ids = payload.get("ids", [])
            self._documents = payload.get("documents", [])
            self._metadatas = payload.get("metadatas", [])
            self._embeddings = payload.get("embeddings", [])
            self._id_index = {doc_id: i for i, doc_id in enumerate(self._ids)}
            logger.info(f"向量库已加载: {len(self._ids)} 条, 文件={self._persist_path}")
        except Exception as e:
            logger.warning(f"向量库加载失败: {e}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 全局单例
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

_store_instance = None


def get_chroma_collection(chroma_dir: str = "") -> SimpleVectorStore:
    """
    获取向量存储实例（全局单例）。
    API 兼容 ChromaDB Collection，所有调用方无需修改。
    """
    global _store_instance
    if _store_instance is None:
        persist = str(Path(chroma_dir or str(CHROMA_DIR)) / "vectorstore.json")
        _store_instance = SimpleVectorStore(persist_path=persist)
    return _store_instance