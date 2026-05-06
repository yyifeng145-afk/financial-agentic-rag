"""
报告生成 Agent
职责: 将全部分析结果整合为结构化 Markdown 分析报告
"""

import json
import logging
import re
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)

REPORT_PROMPT = """你是专业的金融研究报告撰写人。请基于以下分析数据，
生成一份结构完整、数据翔实的 Markdown 分析报告。

===== 分析数据 =====

【研报解析结果】
{parsed_reports}

【市场行情数据】
{market_data}

【异动信号 (按时间倒序)】
{anomaly_signals}

【交叉分析结论】
{cross_analysis}

【相关历史研报检索】
{retrieved_summary}

===== 报告格式要求 =====

# [标的名称] 多智能体综合分析报告

> 生成时间：{timestamp}
> 数据来源：券商研报 × 市场行情 × AI 交叉分析

## 一、研报核心观点速览

用表格列出各机构评级、目标价、核心逻辑。

## 二、近期市场异动分析

时间线形式列出异动事件（标注严重程度），并给出解读。

## 三、研报 × 市场交叉验证

哪些研报观点被市场印证？哪些被证伪？给出具体数据依据。

## 四、关联信号与潜在催化剂

列出发现的关联信号，并标注其重要性(高/中/低)。

## 五、风险提示

用编号列出关键风险因素。

## 六、综合研判

给出最终结论、置信度、建议关注点。

---
*本报告由 Agentic RAG 多智能体系统自动生成，仅供研究参考，不构成投资建议。*

===== 注意 =====
- 使用精确数据，不要编造数字
- 如果某部分数据缺失，如实标注"数据不足"
- 保持客观中性的分析语调
- 重要结论标注数据来源
"""


class ReportWriterAgent:
    """分析报告生成 Agent"""

    def __init__(self, llm_client):
        self.llm = llm_client

    @staticmethod
    def _safe_json(obj: Any, max_len: int = 3000) -> str:
        """将对象转为 JSON 字符串，截断过长内容"""
        try:
            s = json.dumps(obj, ensure_ascii=False, indent=1, default=str)
        except Exception:
            s = str(obj)
        if len(s) > max_len:
            s = s[:max_len] + "\n... (已截断)"
        return s

    def run(self, state: dict) -> dict:
        """Agent 主入口"""

        # 构建检索摘要
        retrieved_summary = ""
        for chunk in state.get("retrieved_chunks", [])[:5]:
            meta = chunk.get("metadata", {})
            retrieved_summary += (
                f"- [{meta.get('source', '未知')}, {meta.get('publish_date', '')}] "
                f"{chunk.get('content', '')[:200]}\n"
            )

        if not retrieved_summary:
            retrieved_summary = "暂无历史研报检索结果"

        # 截取异动信号（最多 15 条）
        signals = state.get("anomaly_signals", [])[:15]

        prompt_filled = REPORT_PROMPT.format(
            parsed_reports=self._safe_json(state.get("parsed_reports", [])),
            market_data=self._safe_json(state.get("market_data", {})),
            anomaly_signals=self._safe_json(signals),
            cross_analysis=self._safe_json(state.get("cross_analysis", [])),
            retrieved_summary=retrieved_summary,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M"),
        )

        from agents.llm_client import chat_completion

        report = chat_completion(
            client=self.llm,
            prompt=prompt_filled,
            max_tokens=4096,
            temperature=0.3,
        )

        logger.info(f"报告生成完成, 长度={len(report)} 字符")

        return {
            "final_report": report,
            "workflow_stage": "completed",
            "messages": [f"[ReportWriter] 报告生成完成 ({len(report)} 字符)"],
        }