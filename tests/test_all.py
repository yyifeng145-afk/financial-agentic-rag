"""
测试套件 - 验证各 Agent 和工作流
运行: pytest tests/ -v
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DocParser Agent 测试
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestDocParser:
    def test_chunk_text_basic(self):
        from agents.doc_parser import DocParserAgent

        text = "段落一内容。\n\n段落二内容。\n\n段落三内容。"
        chunks = DocParserAgent.chunk_text(text, chunk_size=100, overlap=10)
        assert len(chunks) >= 1
        assert all(isinstance(c, str) for c in chunks)

    def test_chunk_text_long_paragraph(self):
        from agents.doc_parser import DocParserAgent

        long_text = "A" * 2000
        chunks = DocParserAgent.chunk_text(long_text, chunk_size=500, overlap=50)
        assert len(chunks) >= 4
        # 每个块不超过 chunk_size
        for c in chunks:
            assert len(c) <= 500

    def test_chunk_text_empty(self):
        from agents.doc_parser import DocParserAgent

        chunks = DocParserAgent.chunk_text("", chunk_size=500, overlap=50)
        assert chunks == []

    def test_run_missing_file(self):
        from agents.doc_parser import DocParserAgent

        mock_llm = MagicMock()
        mock_collection = MagicMock()
        agent = DocParserAgent(mock_llm, mock_collection)

        result = agent.run({"uploaded_file": "/nonexistent/file.pdf"})
        assert "error_log" in result


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DataFetch Agent 测试
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestDataFetch:
    def test_normalize_stock_code(self):
        from agents.data_fetch import DataFetchAgent

        assert DataFetchAgent._normalize_stock_code("sh600519") == "600519"
        assert DataFetchAgent._normalize_stock_code("600519.SH") == "600519"
        assert DataFetchAgent._normalize_stock_code("SZ000858") == "000858"
        assert DataFetchAgent._normalize_stock_code("600519") == "600519"

    def test_detect_anomalies_empty(self):
        from agents.data_fetch import DataFetchAgent
        import pandas as pd

        agent = DataFetchAgent()
        signals = agent.detect_anomalies(pd.DataFrame(), "600519")
        assert signals == []

    def test_detect_anomalies_with_data(self):
        from agents.data_fetch import DataFetchAgent
        import pandas as pd
        import numpy as np
        from datetime import datetime, timedelta

        agent = DataFetchAgent()

        # 构造测试数据
        dates = [datetime(2025, 1, 1) + timedelta(days=i) for i in range(30)]
        data = {
            "date": dates,
            "open": [100 + i * 0.5 for i in range(30)],
            "close": [100 + i * 0.5 for i in range(30)],
            "high": [101 + i * 0.5 for i in range(30)],
            "low": [99 + i * 0.5 for i in range(30)],
            "volume": [1000000] * 30,
            "turnover": [100000000] * 30,
            "amplitude": [2.0] * 30,
            "change_pct": [0.5] * 30,
            "change_amount": [0.5] * 30,
            "turnover_rate": [1.0] * 30,
        }
        # 制造一个异动点
        data["change_pct"][25] = 9.5  # 涨停
        data["volume"][25] = 5000000  # 放量
        data["turnover_rate"][25] = 15.0  # 高换手

        df = pd.DataFrame(data)
        signals = agent.detect_anomalies(df, "600519")

        # 应该至少检测到价格和量的异动
        types = [s["type"] for s in signals]
        assert "price_spike" in types

    def test_run_no_codes(self):
        from agents.data_fetch import DataFetchAgent

        agent = DataFetchAgent()
        result = agent.run({"parsed_reports": [], "stock_codes_override": []})
        assert result["anomaly_signals"] == []

    def test_summarize_market(self):
        from agents.data_fetch import DataFetchAgent
        import pandas as pd
        from datetime import datetime, timedelta

        dates = [datetime(2025, 1, 1) + timedelta(days=i) for i in range(25)]
        df = pd.DataFrame({
            "date": dates,
            "close": [100 + i for i in range(25)],
        })

        summary = DataFetchAgent.summarize_market(df, "600519")
        assert summary["stock_code"] == "600519"
        assert summary["latest_price"] == 124.0
        assert "price_change_5d" in summary


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Retriever Agent 测试
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestRetriever:
    def test_run_empty_collection(self):
        from agents.retriever import RetrieverAgent

        mock_collection = MagicMock()
        mock_collection.count.return_value = 0

        agent = RetrieverAgent(mock_collection)
        result = agent.run({"user_query": "茅台分析", "parsed_reports": []})
        assert result["retrieved_chunks"] == []

    def test_rerank_ordering(self):
        from agents.retriever import RetrieverAgent

        agent = RetrieverAgent(MagicMock())

        chunks = [
            {"content": "A", "relevance_score": 0.5, "metadata": {}},
            {"content": "B", "relevance_score": 0.9, "metadata": {}},
            {"content": "C", "relevance_score": 0.7, "metadata": {}},
        ]
        result = agent.rerank(chunks, top_k=2)
        assert result[0]["content"] == "B"
        assert result[1]["content"] == "C"
        assert len(result) == 2


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Workflow 测试
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestWorkflow:
    def test_make_initial_state(self):
        from workflow.graph import make_initial_state

        state = make_initial_state(
            user_query="分析茅台",
            stock_codes=["600519"],
            fetch_days=30,
        )
        assert state["user_query"] == "分析茅台"
        assert state["stock_codes_override"] == ["600519"]
        assert state["fetch_days"] == 30
        assert state["iteration_count"] == 0
        assert state["workflow_stage"] == "init"

    def test_supervisor_route_new_file(self):
        from workflow.graph import supervisor_route

        state = {
            "uploaded_file": "/tmp/report.pdf",
            "parsed_reports": [],
            "retrieved_chunks": [],
            "market_data": {},
            "anomaly_signals": [],
            "cross_analysis": [],
            "final_report": "",
            "workflow_stage": "init",
            "iteration_count": 0,
            "stock_codes_override": [],
        }
        result = supervisor_route(state)
        assert result["current_agent"] == "doc_parser"

    def test_supervisor_route_after_parse(self):
        from workflow.graph import supervisor_route

        state = {
            "uploaded_file": "",
            "parsed_reports": [{"stock_code": "600519"}],
            "retrieved_chunks": [],
            "market_data": {},
            "anomaly_signals": [],
            "cross_analysis": [],
            "final_report": "",
            "workflow_stage": "parsed",
            "iteration_count": 1,
            "stock_codes_override": [],
        }
        result = supervisor_route(state)
        # 解析完应该去检索或获取数据
        assert result["current_agent"] in ("retriever", "data_fetch")

    def test_supervisor_max_iterations(self):
        from workflow.graph import supervisor_route
        from config import MAX_ITERATIONS

        state = {
            "uploaded_file": "",
            "parsed_reports": [],
            "retrieved_chunks": [],
            "market_data": {},
            "anomaly_signals": [],
            "cross_analysis": [],
            "final_report": "",
            "workflow_stage": "init",
            "iteration_count": MAX_ITERATIONS,
            "stock_codes_override": [],
        }
        result = supervisor_route(state)
        assert result["current_agent"] == "FINISH"

    def test_supervisor_route_to_report(self):
        from workflow.graph import supervisor_route

        state = {
            "uploaded_file": "",
            "parsed_reports": [{"stock_code": "600519"}],
            "retrieved_chunks": [{"content": "test"}],
            "market_data": {"600519": {}},
            "anomaly_signals": [{"type": "price_spike"}],
            "cross_analysis": [{"overall_judgment": {"direction": "bullish"}}],
            "final_report": "",
            "workflow_stage": "analyzed",
            "iteration_count": 3,
            "stock_codes_override": [],
        }
        result = supervisor_route(state)
        assert result["current_agent"] == "report_writer"

    def test_supervisor_route_finish(self):
        from workflow.graph import supervisor_route

        state = {
            "uploaded_file": "",
            "parsed_reports": [],
            "retrieved_chunks": [],
            "market_data": {},
            "anomaly_signals": [],
            "cross_analysis": [],
            "final_report": "# 报告内容",
            "workflow_stage": "completed",
            "iteration_count": 5,
            "stock_codes_override": [],
        }
        result = supervisor_route(state)
        assert result["current_agent"] == "FINISH"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
