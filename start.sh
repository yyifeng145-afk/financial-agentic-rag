#!/bin/bash
# ========================================
# 快速启动脚本 (Linux/macOS)
# ========================================

set -e

echo "========================================"
echo "金融研报与市场异动多智能体分析系统"
echo "========================================"

# 检查 .env
if [ ! -f .env ]; then
    echo "⚠️  .env 文件不存在，从模板创建..."
    cp .env.example .env
    echo "📝 请编辑 .env 文件填入 OPENAI_API_KEY"
    echo "   vim .env"
    exit 1
fi

# 检查 API Key
if ! grep -q "sk-" .env 2>/dev/null; then
    echo "⚠️  OPENAI_API_KEY 未配置，请编辑 .env 文件"
    exit 1
fi

# 安装依赖
echo ""
echo "📦 安装依赖..."
pip install -e "." -q 2>/dev/null || pip install -e . 2>/dev/null

# 初始化
echo ""
echo "🗄️  初始化数据库..."
python scripts/init_db.py

# 导入种子数据
echo ""
echo "🌱 导入种子数据..."
python scripts/seed_data.py

echo ""
echo "========================================"
echo "🚀 启动服务"
echo "========================================"
echo ""
echo "请在两个终端中分别运行:"
echo ""
echo "  终端1 (API):  uvicorn server.app:app --reload --port 8000"
echo "  终端2 (UI):   streamlit run ui/app.py --server.port 8501"
echo ""
echo "或使用 Docker:"
echo "  docker-compose up -d"
echo ""
echo "访问:"
echo "  API 文档: http://localhost:8000/docs"
echo "  Web 界面: http://localhost:8501"
echo "========================================"
