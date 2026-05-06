FROM python:3.11-slim

WORKDIR /app

# 系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Python 依赖
COPY pyproject.toml .
RUN pip install --no-cache-dir -e . 2>/dev/null || \
    pip install --no-cache-dir \
    langgraph langchain-core langchain-openai openai \
    chromadb fastapi "uvicorn[standard]" streamlit \
    akshare pandas numpy scikit-learn PyMuPDF \
    python-multipart pydantic httpx python-dotenv

# 复制项目代码
COPY . .

# 创建数据目录
RUN mkdir -p /app/data/chroma_db /app/uploads /app/data/cache

# 暴露端口
EXPOSE 8000 8501

# 默认启动 API
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
