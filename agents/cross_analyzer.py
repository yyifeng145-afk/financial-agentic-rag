"""
交叉分析 Agent
职责: 将研报核心观点 × 市场异动信号进行关联分析
输出: 观点验证、异动解读、信号关联、风险提示、综合研判
"""

import json
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

ANALYSIS_PROMPT = """你是资深金融分析师。请基于以下多源数据进行深度交叉分析。

===== 数据输入 =====

{context}

===== 分析任务 =====

请完成以下 5 项分析，严格以 JSON 格式返回（不要用 ```json 包裹）：

{{
    "viewpoint_validation": [
        {{"view": "研报中的某个观点", "validated": true或false, "evidence": "市场数据支撑或反驳的依据"}}
    ],
    "anomaly_interpretation": [
        {{"signal": "异动信号描述", "explanation": "结合研报信息给出的合理解释"}}
    ],
    "correlations": [
        {{"finding": "发现的关联", "significance": "high/medium/low"}}
    ],
    "risk_warnings": ["风险点1", "风险点2"],
    "overall_judgment": {{
        "direction": "bullish/bearish/neutral",
        "confidence": "high/medium/low",
        "summary": "一句话综合判断"
    }}
}}

注意：
- 每个数组至少包含 1 项
- 用具体数据支撑你的判断
- 如果数据不足以判断，如实标注 confidence 为 low
"""


class CrossAnalyzerAgent:
    """研报×市场交叉分析 Agent"""

    def __init__(self, llm_client):
        self.llm = llm_client

    def _build_context(self, state: dict) -> str:
        """将 state 中的各类数据组装为分析上下文"""
        parts: list[str] = []

        # 研报核心观点
        for report in state.get("parsed_reports", []):
            views = "; ".join(report.get("core_views", [])[:5])
            risks = "; ".join(report.get("risk_factors", [])[:3])
            parts.append(
                f"【研报】{report.get('source', '未知')} - {report.get('target_company', '未知')}\n"
                f"  评级: {report.get('rating', 'N/A')} | 目标价: {report.get('target_price', 'N/A')}\n"
                f"  核心观点: {views}\n"
                f"  风险因素: {risks}"
            )

        # 市场行情摘要
        for code, data in state.get("market_data", {}).items():
            if isinstance(data, dict) and "error" not in data:
                parts.append(
                    f"【行情】{code}: 最新价={data.get('latest_price')}, "
                    f"5日涨跌={data.get('price_change_5d', 'N/A')}%, "
                    f"20日涨跌={data.get('price_change_20d', 'N/A')}%"
                )

        # 异动信号（取最近 15 条）
        for sig in state.get("anomaly_signals", [])[:15]:
            parts.append(
                f"【异动】{sig['date']} {sig['stock_code']} "
                f"{sig['type']}: {sig['description']} (severity={sig['severity']})"
            )

        # 检索到的历史研报片段（取前 5 条）
        for chunk in state.get("retrieved_chunks", [])[:5]:
            meta = chunk.get("metadata", {})
            content_preview = chunk.get("content", "")[:250]
            parts.append(
                f"【历史研报片段】({meta.get('source', '')}, {meta.get('publish_date', '')}): "
                f"{content_preview}"
            )

        if not parts:
            return "数据不足，无法进行交叉分析。"

        return "\n\n".join(parts)

    def run(self, state: dict) -> dict:
        """Agent 主入口"""
        context = self._build_context(state)

        # 至少有研报或异动数据才进行分析
        has_reports = bool(state.get("parsed_reports"))
        has_signals = bool(state.get("anomaly_signals"))
        has_chunks = bool(state.get("retrieved_chunks"))

        if not (has_reports or has_signals or has_chunks):
            return {
                "cross_analysis": [],
                "workflow_stage": "analyzed",
                "messages": ["[CrossAnalyzer] 数据不足，跳过交叉分析"],
            }

        # 调用 LLM 执行分析
        from agents.llm_client import chat_completion

        raw = chat_completion(
            client=self.llm,
            prompt=ANALYSIS_PROMPT.format(context=context),
            max_tokens=3000,
            temperature=0.2,
        )

        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

        try:
            analysis = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("交叉分析 JSON 解析失败")
            analysis = {
                "raw_analysis": raw[:1000],
                "overall_judgment": {
                    "direction": "neutral",
                    "confidence": "low",
                    "summary": "分析数据格式异常，请查看原始输出",
                },
            }

        logger.info(
            f"交叉分析完成: direction={analysis.get('overall_judgment', {}).get('direction')}"
        )

        return {
            "cross_analysis": [analysis],
            "workflow_stage": "analyzed",
            "messages": [
                f"[CrossAnalyzer] 分析完成, "
                f"综合研判: {analysis.get('overall_judgment', {}).get('summary', 'N/A')}"
            ],
        }