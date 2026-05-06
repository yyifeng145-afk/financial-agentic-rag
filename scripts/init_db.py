"""
数据库初始化脚本
运行: python scripts/init_db.py
"""

import sys
from pathlib import Path

# 确保项目根目录在 path 中
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chromadb
from config import CHROMA_DIR, COLLECTION_NAME, DATA_DIR, UPLOAD_DIR


def init():
    print("=" * 50)
    print("金融研报与市场异动多智能体分析系统 - 初始化")
    print("=" * 50)

    # 创建目录
    for d in [DATA_DIR, UPLOAD_DIR, CHROMA_DIR, DATA_DIR / "cache"]:
        d.mkdir(parents=True, exist_ok=True)
        print(f"  ✅ 目录: {d}")

    # 初始化 ChromaDB
    from agents.embedding import get_chroma_collection
    collection = get_chroma_collection()
    print(f"  ✅ ChromaDB 集合 '{COLLECTION_NAME}' 已就绪, 当前文档数: {collection.count()}")

    print()
    print("初始化完成! 下一步:")
    print("  1. 复制 .env.example → .env 并填入 OPENAI_API_KEY")
    print("  2. 启动 API:  uvicorn server.app:app --reload --port 8000")
    print("  3. 启动 UI:   streamlit run ui/app.py --server.port 8501")


if __name__ == "__main__":
    init()