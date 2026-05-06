"""
LangGraph 多智能体编排引擎
核心: Supervisor-Worker 模式
流程: Supervisor 根据状态动态路由 → Worker Agent 执行 → 回到 Supervisor 决策下一步

Agent 列表:
  - doc_parser:      研报解析
  - retriever:       RAG 检索
  - data_fetch:      市场数据与异动检测
  - cross_analyzer:  交叉分析
  - report_writer:   报告生成
"""

import json
import logging
import operator
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, StateGraph

from agents.doc_parser import DocParserAgent
from agents.retriever import RetrieverAgent
from agents.data_fetch import DataFetchAgent
from agents.cross_analyzer import CrossAnalyzerAgent
from agents.report_writer import ReportWriterAgent
from config import LLM_MODEL, MAX_ITERATIONS

logger = logging.getLogger(__name__)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 全局共享 State 定义
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class AgentState(TypedDict):
    """所有 Agent 共享的状态"""
    # 消息日志 (append-only)
    messages: Annotated[list[str], operator.add]

    # 用户输入
    user_query: str
    uploaded_file: str                 # 上传文件路径
    stock_codes_override: list[str]    # 用户手动指定的股票代码

    # 各 Agent 产出
    parsed_reports: list[dict]         # 研报解析结果
    retrieved_chunks: list[dict]       # RAG 检索片段
    market_data: dict                  # 行情数据
    anomaly_signals: list[dict]        # 异动信号
    cross_analysis: list[dict]         # 交叉分析结论
    final_report: str                  # 最终报告

    # 流程控制
    current_agent: str                 # 当前/下一个 Agent
    workflow_stage: str                # 流程阶段
    error_log: Annotated[list[str], operator.add]
    iteration_count: int               # 防无限循环计数
    fetch_days: int                    # 行情获取天数


def make_initial_state(
    user_query: str = "",
    uploaded_file: str = "",
    stock_codes: list[str] | None = None,
    fetch_days: int = 60,
) -> AgentState:
    """创建初始 state 的工厂函数"""
    return AgentState(
        messages=[],
        user_query=user_query,
        uploaded_file=uploaded_file,
        stock_codes_override=stock_codes or [],
        parsed_reports=[],
        retrieved_chunks=[],
        market_data={},
        anomaly_signals=[],
        cross_analysis=[],
        final_report="",
        current_agent="",
        workflow_stage="init",
        error_log=[],
        iteration_count=0,
        fetch_days=fetch_days,
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Supervisor: 基于规则的确定性路由器
# (比 LLM 路由更稳定、更快、更省 token)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def supervisor_route(state: AgentState) -> dict:
    """
    Supervisor 路由逻辑 - 确定性规则引擎:
    根据当前 state 中各字段是否已填充来决定下一步。
    """
    iteration = state.get("iteration_count", 0) + 1

    # 安全阀: 超过最大迭代次数 → 强制结束
    if iteration > MAX_ITERATIONS:
        logger.warning(f"达到最大迭代次数 {MAX_ITERATIONS}, 强制结束")
        return {
            "current_agent": "FINISH",
            "iteration_count": iteration,
            "messages": [f"[Supervisor] 迭代 #{iteration}: 达到上限, 结束"],
        }

    stage = state.get("workflow_stage", "init")
    has_file = bool(state.get("uploaded_file"))
    has_parsed = bool(state.get("parsed_reports"))
    has_retrieved = bool(state.get("retrieved_chunks"))
    has_market = bool(state.get("market_data"))
    has_signals = bool(state.get("anomaly_signals"))
    has_analysis = bool(state.get("cross_analysis"))
    has_report = bool(state.get("final_report"))
    has_stock_codes = has_parsed or bool(state.get("stock_codes_override"))

    # 决策树 (优先级从高到低)
    if has_report:
        next_agent = "FINISH"
        reason = "报告已生成"
    elif has_analysis and not has_report:
        next_agent = "report_writer"
        reason = "交叉分析完成 → 生成报告"
    elif (has_parsed or has_retrieved) and has_signals and not has_analysis:
        next_agent = "cross_analyzer"
        reason = "研报+异动就绪 → 交叉分析"
    elif has_file and not has_parsed:
        next_agent = "doc_parser"
        reason = "有文件待解析 → 研报解析"
    elif has_parsed and not has_retrieved:
        next_agent = "retriever"
        reason = "研报已解析 → 检索相关知识"
    elif has_stock_codes and not has_market:
        next_agent = "data_fetch"
        reason = "有股票代码但无行情 → 获取数据"
    elif not has_file and not has_parsed and has_stock_codes:
        # 用户只给了股票代码，没上传研报
        if not has_market:
            next_agent = "data_fetch"
            reason = "仅有股票代码 → 直接获取数据"
        elif has_signals and not has_analysis:
            next_agent = "cross_analyzer"
            reason = "异动数据就绪 → 分析"
        else:
            next_agent = "report_writer"
            reason = "数据就绪 → 生成报告"
    else:
        # 兜底: 如果什么都没有，尝试检索
        if state.get("user_query"):
            next_agent = "retriever"
            reason = "仅有 query → 尝试检索"
        else:
            next_agent = "FINISH"
            reason = "无可用数据, 结束"

    logger.info(f"[Supervisor] 迭代 #{iteration}: {reason} → {next_agent}")
    return {
        "current_agent": next_agent,
        "iteration_count": iteration,
        "messages": [f"[Supervisor] 迭代 #{iteration}: {reason} → {next_agent}"],
    }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 工作流构建
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def build_workflow(llm_client, chroma_collection):
    """
    构建完整的 LangGraph 多智能体工作流

    Parameters:
        llm_client: openai.OpenAI 实例
        chroma_collection: ChromaDB Collection 实例

    Returns:
        CompiledGraph: 可直接 invoke 的工作流
    """

    # 初始化各 Agent
    doc_parser = DocParserAgent(llm_client, chroma_collection)
    retriever = RetrieverAgent(chroma_collection)
    data_fetch = DataFetchAgent()
    cross_analyzer = CrossAnalyzerAgent(llm_client)
    report_writer = ReportWriterAgent(llm_client)

    # 节点函数（包装 Agent.run，捕获异常）
    def _safe_run(agent, name: str):
        def node_fn(state: AgentState) -> dict:
            try:
                return agent.run(state)
            except Exception as e:
                logger.error(f"[{name}] 执行异常: {e}", exc_info=True)
                return {
                    "error_log": [f"[{name}] Error: {str(e)}"],
                    "messages": [f"[{name}] 执行失败: {str(e)}"],
                }
        return node_fn

    # 条件路由函数
    def route_next(state: AgentState) -> str:
        return state.get("current_agent", "FINISH")

    # ── 构建图 ──

    graph = StateGraph(AgentState)

    # 添加节点
    graph.add_node("supervisor", supervisor_route)
    graph.add_node("doc_parser", _safe_run(doc_parser, "DocParser"))
    graph.add_node("retriever", _safe_run(retriever, "Retriever"))
    graph.add_node("data_fetch", _safe_run(data_fetch, "DataFetch"))
    graph.add_node("cross_analyzer", _safe_run(cross_analyzer, "CrossAnalyzer"))
    graph.add_node("report_writer", _safe_run(report_writer, "ReportWriter"))

    # 入口: 先经过 Supervisor
    graph.set_entry_point("supervisor")

    # Supervisor → 各 Agent 的条件边
    graph.add_conditional_edges(
        "supervisor",
        route_next,
        {
            "doc_parser": "doc_parser",
            "retriever": "retriever",
            "data_fetch": "data_fetch",
            "cross_analyzer": "cross_analyzer",
            "report_writer": "report_writer",
            "FINISH": END,
        },
    )

    # 各 Agent 执行完 → 回到 Supervisor
    for name in ["doc_parser", "retriever", "data_fetch", "cross_analyzer", "report_writer"]:
        graph.add_edge(name, "supervisor")

    # 编译
    compiled = graph.compile()
    logger.info("LangGraph 工作流编译完成")
    return compiled
