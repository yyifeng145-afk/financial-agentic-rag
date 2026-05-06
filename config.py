"""
全局配置模块 - 统一管理环境变量与系统参数
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env
load_dotenv(override=True)

# ── 路径配置 ──
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = BASE_DIR / "uploads"
CHROMA_DIR = Path(os.getenv("CHROMA_PERSIST_DIR", str(DATA_DIR / "chroma_db")))

# 确保目录存在
for d in [DATA_DIR, UPLOAD_DIR, CHROMA_DIR, DATA_DIR / "cache"]:
    d.mkdir(parents=True, exist_ok=True)

# ── API Key ──
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# ── OpenAI 兼容端点 (可选) ──
# 留空 = 使用 OpenAI 官方 https://api.openai.com/v1
# 填入自定义地址可接入: DeepSeek / 通义千问 / Ollama / vLLM 等
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "")

# ── LLM 配置 ──
# 可替换为: gpt-4o-mini / gpt-4-turbo / deepseek-chat / qwen-plus 等
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o")
LLM_MAX_TOKENS = 4096
LLM_TEMPERATURE = 0.3

# ── 向量库配置 ──
COLLECTION_NAME = "financial_reports"
EMBEDDING_DIM = 384  # ChromaDB 默认 all-MiniLM-L6-v2
CHUNK_SIZE = 500  # 字符数
CHUNK_OVERLAP = 80

# ── 异动检测阈值 ──
ANOMALY_THRESHOLDS = {
    "price_change_pct": 5.0,       # 日涨跌幅 %
    "volume_ratio": 3.0,            # 量比
    "turnover_rate": 10.0,          # 换手率 %
    "bollinger_window": 20,         # 布林带窗口
    "bollinger_std": 2.0,           # 布林带标准差倍数
    "isolation_contamination": 0.05,# Isolation Forest 异常比例
}

# ── 工作流配置 ──
MAX_ITERATIONS = 10  # 最大 Agent 迭代次数
DEFAULT_FETCH_DAYS = 60  # 默认获取行情天数

# ── 服务端口 ──
API_PORT = int(os.getenv("API_PORT", "8000"))
UI_PORT = int(os.getenv("UI_PORT", "8501"))

# ── 日志 ──
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")