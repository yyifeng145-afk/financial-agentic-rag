# 📊 金融研报与市场异动多智能体分析系统

> **Agentic RAG**: LangGraph + OpenAI + ChromaDB

一个基于多智能体架构（Multi-Agent）和检索增强生成（RAG）的金融分析平台。系统通过 5 个协作 Agent 自动完成：研报解析 → 知识检索 → 异动检测 → 交叉分析 → 报告生成。

---

## ✨ 核心特性

- **多智能体协同**: 基于 LangGraph 的 Supervisor-Worker 架构，5 个专业 Agent 各司其职
- **研报 RAG 管线**: PDF 解析 → LLM 结构化提取 → 语义分块 → ChromaDB 向量化存储 → 混合检索
- **多维异动检测**: 规则引擎（涨跌幅/量比/布林带/换手率）+ Isolation Forest 机器学习
- **交叉验证分析**: 研报观点 × 市场异动时序关联，自动发现信号
- **一键式部署**: FastAPI + Streamlit + Docker Compose

---

## 🏗️ 系统架构

```
用户界面 (Streamlit:8501)
        │
FastAPI 服务层 (:8000)
        │
LangGraph 多智能体编排引擎
├── Supervisor (路由调度)
├── DocParser Agent (研报解析)
├── Retriever Agent (RAG 检索)
├── DataFetch Agent (行情+异动)
├── CrossAnalyzer Agent (交叉分析)
└── ReportWriter Agent (报告生成)
        │
数据层: ChromaDB + SQLite + AKShare
```

---

## 🚀 快速开始

### 前置要求

- Python 3.10+
- [OpenAI API Key](https://platform.openai.com/)

### 1. 克隆项目

```bash
git clone https://github.com/yourname/financial-agentic-rag.git
cd financial-agentic-rag
```

### 2. 安装依赖

```bash
pip install -e .
```

### 3. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，填入你的 OPENAI_API_KEY
```

### 4. 初始化 & 导入种子数据

```bash
python scripts/init_db.py
python scripts/seed_data.py    # 可选：导入示例研报数据
```

### 5. 启动服务

**终端 1 — API 服务:**
```bash
uvicorn server.app:app --reload --port 8000
```

**终端 2 — Web 界面:**
```bash
streamlit run ui/app.py --server.port 8501
```

**或使用 Docker:**
```bash
docker-compose up -d
```

### 6. 访问

- **Web 界面**: http://localhost:8501
- **API 文档**: http://localhost:8000/docs

---

## 🛠️ 使用方式

### Web 界面

1. **研报上传**: 上传 PDF 研报 → 自动解析入库
2. **智能分析**: 输入分析需求 + 股票代码 → 多 Agent 协同分析 → 生成报告
3. **异动监控**: 输入股票代码 → 检测近期异动信号
4. **知识检索**: 语义搜索已入库的研报内容

### 命令行

```bash
# 分析特定股票
python main.py --query "分析贵州茅台近期走势" --codes 600519

# 多只股票对比
python main.py --codes 600519,000858 --days 30

# 上传研报并分析
python main.py --file uploads/report.pdf --codes 600519
```

### API 调用

```python
import requests

# 异动检测
resp = requests.post("http://localhost:8000/api/anomaly", json={
    "stock_codes": ["600519", "000858"],
    "days": 60
})
print(resp.json())

# 完整分析
resp = requests.post("http://localhost:8000/api/analyze", json={
    "query": "分析茅台近期表现",
    "stock_codes": ["600519"],
    "fetch_days": 30
})
print(resp.json()["report"])
```

---

## 📁 项目结构

```
financial-agentic-rag/
├── agents/                  # 智能体
│   ├── doc_parser.py        #   研报解析
│   ├── retriever.py         #   RAG 检索
│   ├── data_fetch.py        #   行情+异动检测
│   ├── cross_analyzer.py    #   交叉分析
│   └── report_writer.py     #   报告生成
├── workflow/
│   └── graph.py             # LangGraph 编排引擎
├── server/
│   └── app.py               # FastAPI 服务
├── ui/
│   └── app.py               # Streamlit 前端
├── scripts/
│   ├── init_db.py           # 初始化脚本
│   └── seed_data.py         # 种子数据
├── tests/
│   └── test_all.py          # 测试套件
├── config.py                # 全局配置
├── main.py                  # CLI 入口
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── .env.example
```

---

## 🧪 运行测试

```bash
pytest tests/ -v
```

---

## 🔧 技术栈

| 组件 | 技术 |
|------|------|
| Agent 编排 | LangGraph (StateGraph) |
| LLM | GPT-4o (OpenAI API) |
| 向量数据库 | ChromaDB |
| 异动检测 | 规则引擎 + scikit-learn IsolationForest |
| 市场数据 | AKShare (A股数据) |
| 后端 | FastAPI |
| 前端 | Streamlit |
| 部署 | Docker Compose |

---

## 📄 许可证

MIT License

---

*本系统仅供学习研究使用，不构成任何投资建议。*
