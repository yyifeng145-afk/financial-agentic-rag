"""
Streamlit 前端界面
金融研报与市场异动多智能体分析系统

功能页面:
  1. 智能分析 - 完整多智能体分析流程
  2. 异动监控 - 独立异动检测
  3. 知识库检索 - 研报 RAG 检索
  4. 研报上传 - 上传并解析研报
"""

import json
import time
from datetime import datetime

import requests
import streamlit as st

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 配置
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="金融研报×市场异动 | Agentic RAG",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── 自定义样式 ──
st.markdown("""
<style>
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 20px;
        border-radius: 8px 8px 0 0;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #667eea11, #764ba211);
        padding: 12px;
        border-radius: 8px;
        border-left: 3px solid #667eea;
    }
    .signal-high { color: #dc3545; font-weight: bold; }
    .signal-medium { color: #fd7e14; }
    .signal-low { color: #6c757d; }
</style>
""", unsafe_allow_html=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 工具函数
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def api_call(method: str, endpoint: str, **kwargs) -> dict | None:
    """安全的 API 调用封装"""
    url = f"{API_BASE}{endpoint}"
    try:
        if method == "GET":
            resp = requests.get(url, params=kwargs.get("params"), timeout=120)
        elif method == "POST":
            if "files" in kwargs:
                resp = requests.post(url, files=kwargs["files"], timeout=120)
            else:
                resp = requests.post(url, json=kwargs.get("json"), timeout=120)
        else:
            return None

        if resp.ok:
            return resp.json()
        else:
            st.error(f"API 错误 ({resp.status_code}): {resp.text[:300]}")
            return None
    except requests.ConnectionError:
        st.error("⚠️ 无法连接到后端服务，请确保 API 服务已启动 (uvicorn server.app:app --port 8000)")
        return None
    except requests.Timeout:
        st.error("⚠️ 请求超时，分析任务可能需要较长时间")
        return None


def severity_badge(severity: str) -> str:
    """异动严重程度徽章"""
    colors = {"high": "🔴", "medium": "🟡", "low": "⚪"}
    return colors.get(severity, "⚪")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 页面头部
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

st.title("📊 金融研报与市场异动多智能体分析系统")
st.caption("Agentic RAG | LangGraph + Claude + ChromaDB")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 侧边栏
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

with st.sidebar:
    st.header("⚙️ 系统配置")

    # 服务状态检查
    status = api_call("GET", "/api/status")
    if status:
        st.success("✅ 后端服务运行中")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("知识库文档", status.get("vector_db_count", 0))
        with col2:
            api_ok = "✅" if status.get("api_key_configured") else "❌"
            st.metric("API Key", api_ok)
    else:
        st.error("❌ 后端服务未运行")
        st.code("cd financial-agentic-rag\nuvicorn server.app:app --port 8000", language="bash")

    st.divider()

    # 常用股票代码
    st.subheader("📌 常用配置")
    stock_input = st.text_input(
        "股票代码 (逗号分隔)",
        value="600519,000858,601318",
        help="示例: 600519(茅台), 000858(五粮液), 601318(中国平安)",
    )
    fetch_days = st.slider("行情天数", 10, 180, 60)

    st.divider()

    st.subheader("📖 使用说明")
    st.markdown("""
    1. **上传研报** → 系统自动解析入库
    2. **智能问答** → 基于知识库问答
    3. **智能分析** → 输入需求, 多Agent协同
    4. **异动监控** → 输入代码, 检测异动
    5. **知识检索** → 搜索已入库的研报
    """)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Tab 页面
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

tab_analyze, tab_anomaly, tab_search, tab_qa, tab_upload, tab_report = st.tabs([
    "🔍 智能分析",
    "⚡ 异动监控",
    "📚 知识库检索",
    "💬 智能问答",
    "📄 研报上传",
    "📝 历史报告",
])


# ── Tab 1: 智能分析 ──

with tab_analyze:
    st.subheader("多智能体协同分析")
    st.markdown("输入分析需求，系统将自动编排多个 Agent 协同完成分析。")

    query = st.text_area(
        "分析需求",
        placeholder="例如: 分析贵州茅台近期的市场表现，结合已有研报给出综合研判",
        height=100,
    )

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        codes_for_analysis = st.text_input(
            "分析标的 (可选，逗号分隔)",
            value=stock_input,
            key="analyze_codes",
        )
    with col2:
        analysis_days = st.number_input("行情天数", 10, 180, fetch_days, key="analyze_days")
    with col3:
        st.write("")  # 占位
        st.write("")
        run_btn = st.button("🚀 开始分析", type="primary", use_container_width=True)

    if run_btn and query:
        codes = [c.strip() for c in codes_for_analysis.split(",") if c.strip()]

        with st.spinner("🤖 多智能体协同分析中... (预计 30-90 秒)"):
            progress = st.progress(0, text="Supervisor 路由中...")
            time.sleep(0.5)
            progress.progress(10, text="Agent 执行中...")

            result = api_call("POST", "/api/analyze", json={
                "query": query,
                "stock_codes": codes,
                "fetch_days": analysis_days,
            })

            progress.progress(100, text="分析完成!")

        if result:
            # 执行摘要
            st.success(
                f"✅ 分析完成! 会话={result.get('session_id')} | "
                f"迭代={result.get('iterations', 0)}次"
            )

            # Agent 执行日志
            with st.expander("🔧 Agent 执行日志", expanded=False):
                for msg in result.get("messages", []):
                    st.text(msg)

            # 关键指标卡片
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("解析研报", len(result.get("parsed_reports", [])))
            with col2:
                st.metric("异动信号", len(result.get("anomaly_signals", [])))
            with col3:
                analysis = result.get("cross_analysis", [{}])
                if analysis:
                    judgment = analysis[0].get("overall_judgment", {})
                    st.metric("综合研判", judgment.get("direction", "N/A"))
                else:
                    st.metric("综合研判", "N/A")
            with col4:
                if analysis:
                    st.metric("置信度", judgment.get("confidence", "N/A"))
                else:
                    st.metric("置信度", "N/A")

            st.divider()

            # 最终报告
            report = result.get("report", "")
            if report:
                st.markdown(report)
                # 保存到 session
                if "reports_history" not in st.session_state:
                    st.session_state["reports_history"] = []
                st.session_state["reports_history"].append({
                    "timestamp": datetime.now().isoformat(),
                    "query": query,
                    "report": report,
                    "session_id": result.get("session_id"),
                })

                st.download_button(
                    "📥 下载报告 (Markdown)",
                    report,
                    file_name=f"分析报告_{datetime.now().strftime('%Y%m%d_%H%M')}.md",
                    mime="text/markdown",
                )
            else:
                st.warning("未生成报告文本")

            # 异动信号详情
            signals = result.get("anomaly_signals", [])
            if signals:
                with st.expander(f"⚡ 异动信号详情 ({len(signals)} 条)", expanded=False):
                    for s in signals[:20]:
                        badge = severity_badge(s["severity"])
                        st.markdown(
                            f"{badge} **{s['date']}** | `{s['stock_code']}` | "
                            f"{s['description']} | 类型: `{s['type']}`"
                        )

    elif run_btn and not query:
        st.warning("请输入分析需求")


# ── Tab 2: 异动监控 ──

with tab_anomaly:
    st.subheader("⚡ 市场异动信号检测")
    st.markdown("输入股票代码，检测近期价格、成交量、技术指标的异常变化。")

    col1, col2 = st.columns([3, 1])
    with col1:
        anomaly_codes = st.text_input(
            "股票代码 (逗号分隔)",
            value=stock_input,
            key="anomaly_codes",
        )
    with col2:
        anomaly_days = st.number_input("检测天数", 10, 180, fetch_days, key="anomaly_days")

    if st.button("🔍 开始检测", key="anomaly_btn"):
        codes = [c.strip() for c in anomaly_codes.split(",") if c.strip()]
        if not codes:
            st.warning("请输入至少一个股票代码")
        else:
            with st.spinner("正在获取行情数据并检测异动..."):
                result = api_call("POST", "/api/anomaly", json={
                    "stock_codes": codes,
                    "days": anomaly_days,
                })

            if result:
                signals = result.get("signals", [])
                market = result.get("market_data", {})

                # 行情概览
                st.subheader("📈 行情概览")
                cols = st.columns(min(len(market), 4))
                for i, (code, data) in enumerate(market.items()):
                    with cols[i % len(cols)]:
                        if "error" in data:
                            st.error(f"{code}: {data['error']}")
                        else:
                            change_5d = data.get("price_change_5d", 0)
                            st.metric(
                                code,
                                f"¥{data.get('latest_price', 'N/A')}",
                                delta=f"{change_5d:+.1f}% (5日)" if change_5d else None,
                            )

                st.divider()

                # 异动信号
                if signals:
                    high = [s for s in signals if s["severity"] == "high"]
                    medium = [s for s in signals if s["severity"] == "medium"]
                    low = [s for s in signals if s["severity"] == "low"]

                    st.subheader(f"异动信号总览 ({len(signals)} 条)")

                    if high:
                        st.error(f"🔴 高度异动 ({len(high)} 条)")
                        for s in high:
                            st.markdown(
                                f"  🔴 **{s['date']}** | `{s['stock_code']}` | "
                                f"**{s['description']}** | `{s['type']}`"
                            )

                    if medium:
                        st.warning(f"🟡 中度异动 ({len(medium)} 条)")
                        for s in medium[:15]:
                            st.markdown(
                                f"  🟡 **{s['date']}** | `{s['stock_code']}` | "
                                f"{s['description']} | `{s['type']}`"
                            )

                    if low:
                        with st.expander(f"⚪ 低度异动 ({len(low)} 条)"):
                            for s in low[:10]:
                                st.markdown(
                                    f"  ⚪ {s['date']} | `{s['stock_code']}` | "
                                    f"{s['description']}"
                                )
                else:
                    st.info("🟢 未检测到异动信号，市场表现正常")


# ── Tab 3: 知识库检索 ──

with tab_search:
    st.subheader("📚 研报知识库语义检索")
    st.markdown("搜索已入库的研报内容，支持自然语言查询。")

    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        search_q = st.text_input(
            "搜索内容",
            placeholder="例如: 白酒行业竞争格局分析",
            key="search_q",
        )
    with col2:
        search_code = st.text_input("筛选代码", value="", key="search_code")
    with col3:
        search_k = st.number_input("返回数量", 1, 20, 5, key="search_k")

    if search_q:
        result = api_call("GET", "/api/search", params={
            "q": search_q,
            "stock_code": search_code,
            "top_k": search_k,
        })

        if result:
            chunks = result.get("results", [])
            if chunks:
                st.success(f"找到 {len(chunks)} 条相关结果")
                for i, chunk in enumerate(chunks):
                    meta = chunk.get("metadata", {})
                    score = chunk.get("relevance_score", 0)
                    with st.expander(
                        f"#{i+1} | 相关度: {score:.3f} | "
                        f"{meta.get('source', '未知')} | {meta.get('company', '')}",
                        expanded=(i == 0),
                    ):
                        st.markdown(chunk.get("content", ""))
                        st.caption(
                            f"股票: {meta.get('stock_code', 'N/A')} | "
                            f"评级: {meta.get('rating', 'N/A')} | "
                            f"日期: {meta.get('publish_date', 'N/A')} | "
                            f"行业: {meta.get('industry', 'N/A')}"
                        )
            else:
                st.info("未找到相关结果。请先上传研报以填充知识库。")


# ── Tab 4: 智能问答 ──

with tab_qa:
    st.subheader("💬 基于知识库的智能问答")
    st.markdown("基于已入库的研报内容，AI 自动检索相关知识并生成专业回答。支持多轮对话。")

    # 初始化聊天历史
    if "qa_messages" not in st.session_state:
        st.session_state["qa_messages"] = []

    # 配置区
    col1, col2 = st.columns([1, 3])
    with col1:
        qa_stock = st.text_input("限定股票代码 (可选)", value="", key="qa_stock",
                                  help="留空搜索全部知识库，填入代码只搜索该股票相关研报")
        qa_top_k = st.slider("检索片段数", 3, 10, 5, key="qa_topk")

        if st.button("🗑️ 清空对话", key="qa_clear"):
            st.session_state["qa_messages"] = []
            st.rerun()

    with col2:
        # 显示聊天历史
        chat_container = st.container(height=400)
        with chat_container:
            if not st.session_state["qa_messages"]:
                st.markdown(
                    "<div style='text-align:center; color:#666; padding:60px 20px;'>"
                    "💡 试试问我：<br>"
                    "「五粮液的核心竞争优势是什么？」<br>"
                    "「毛利率和净利润表现如何？」<br>"
                    "「主要的风险因素有哪些？」"
                    "</div>",
                    unsafe_allow_html=True,
                )
            else:
                for msg in st.session_state["qa_messages"]:
                    if msg["role"] == "user":
                        st.markdown(f"**🧑 你:** {msg['content']}")
                    else:
                        st.markdown(f"**🤖 AI:** {msg['content']}")
                        # 显示来源
                        sources = msg.get("sources", [])
                        if sources:
                            with st.expander(f"📎 参考来源 ({len(sources)} 条)", expanded=False):
                                for j, src in enumerate(sources):
                                    meta = src.get("metadata", {})
                                    st.caption(
                                        f"#{j+1} | 相关度: {src.get('relevance_score', 0):.2f} | "
                                        f"{meta.get('source', '未知')} | "
                                        f"{meta.get('company', '')} | "
                                        f"{meta.get('publish_date', '')}"
                                    )
                                    st.markdown(
                                        f"<small>{src.get('content', '')[:200]}...</small>",
                                        unsafe_allow_html=True,
                                    )
                    st.divider()

        # 输入框
        qa_question = st.chat_input("输入你的问题...", key="qa_input")

        if qa_question:
            # 添加用户消息
            st.session_state["qa_messages"].append({
                "role": "user",
                "content": qa_question,
            })

            # 构建历史对话（只传文本，不传 sources）
            history_for_api = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state["qa_messages"][:-1]  # 不包括当前这条
            ]

            with st.spinner("🔍 检索知识库 + 生成回答中..."):
                result = api_call("POST", "/api/qa", json={
                    "question": qa_question,
                    "stock_code": qa_stock,
                    "top_k": qa_top_k,
                    "chat_history": history_for_api,
                })

            if result:
                answer = result.get("answer", "抱歉，生成回答时出错了。")
                sources = result.get("sources", [])

                st.session_state["qa_messages"].append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })
            else:
                st.session_state["qa_messages"].append({
                    "role": "assistant",
                    "content": "⚠️ 无法连接后端服务，请检查 API 是否正常运行。",
                    "sources": [],
                })

            st.rerun()


# ── Tab 5: 研报上传 ──

with tab_upload:
    st.subheader("📄 研报上传与解析")
    st.markdown("上传券商研报 PDF，系统将自动提取结构化信息并存入知识库。")

    uploaded_file = st.file_uploader(
        "选择研报文件",
        type=["pdf", "txt", "md"],
        help="支持 PDF、TXT、Markdown 格式",
    )

    if uploaded_file:
        st.info(f"已选择: {uploaded_file.name} ({uploaded_file.size / 1024:.1f} KB)")

        if st.button("📤 上传并解析", type="primary"):
            with st.spinner("正在上传并解析研报..."):
                result = api_call(
                    "POST",
                    "/api/upload",
                    files={"file": (uploaded_file.name, uploaded_file, "application/octet-stream")},
                )

            if result:
                st.success(f"✅ 解析完成! 文件ID: {result.get('file_id')}")

                # 展示解析结果
                parsed = result.get("parsed_info", [])
                if parsed:
                    info = parsed[0]
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("标题", info.get("title", "N/A"))
                    with col2:
                        st.metric("评级", info.get("rating", "N/A"))
                    with col3:
                        st.metric("目标价", info.get("target_price", "N/A"))

                    st.markdown("**核心观点:**")
                    for view in info.get("core_views", []):
                        st.markdown(f"- {view}")

                    st.markdown("**风险因素:**")
                    for risk in info.get("risk_factors", []):
                        st.markdown(f"- {risk}")

                    with st.expander("查看完整解析 JSON"):
                        st.json(info)

                for msg in result.get("messages", []):
                    st.caption(msg)


# ── Tab 5: 历史报告 ──

with tab_report:
    st.subheader("📝 历史分析报告")

    history = st.session_state.get("reports_history", [])
    if history:
        for i, item in enumerate(reversed(history)):
            with st.expander(
                f"📄 {item['timestamp'][:16]} | {item['query'][:50]}...",
                expanded=(i == 0),
            ):
                st.markdown(item["report"])
                st.download_button(
                    "📥 下载",
                    item["report"],
                    file_name=f"report_{item['session_id']}.md",
                    mime="text/markdown",
                    key=f"dl_{i}",
                )
    else:
        st.info("暂无历史报告。请在「智能分析」页面执行分析后，报告将自动保存在此。")