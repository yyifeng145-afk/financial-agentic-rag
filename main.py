"""
命令行入口 - 直接运行分析
用法:
  python main.py --query "分析贵州茅台" --codes 600519
  python main.py --codes 600519,000858 --days 30
  python main.py --file uploads/report.pdf
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import chromadb

from config import OPENAI_API_KEY, CHROMA_DIR, COLLECTION_NAME
from agents.llm_client import create_llm_client
from workflow.graph import build_workflow, make_initial_state

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("main")


def main():
    parser = argparse.ArgumentParser(description="金融研报与市场异动多智能体分析系统")
    parser.add_argument("--query", "-q", type=str, default="", help="分析需求")
    parser.add_argument("--codes", "-c", type=str, default="", help="股票代码,逗号分隔")
    parser.add_argument("--file", "-f", type=str, default="", help="研报文件路径")
    parser.add_argument("--days", "-d", type=int, default=60, help="行情天数")
    parser.add_argument("--output", "-o", type=str, default="", help="报告输出路径")

    args = parser.parse_args()

    # 校验
    if not OPENAI_API_KEY:
        print("❌ 错误: OPENAI_API_KEY 未配置")
        print("   请在 .env 文件或环境变量中设置 OPENAI_API_KEY")
        sys.exit(1)

    if not args.query and not args.file and not args.codes:
        print("❌ 请至少提供 --query, --file, 或 --codes 参数")
        parser.print_help()
        sys.exit(1)

    # 初始化
    llm = create_llm_client()
    from agents.embedding import get_chroma_collection
    collection = get_chroma_collection()

    # 构建工作流
    workflow = build_workflow(llm, collection)

    # 准备 state
    stock_codes = [c.strip() for c in args.codes.split(",") if c.strip()] if args.codes else []
    query = args.query or f"分析 {','.join(stock_codes)} 的市场表现"

    state = make_initial_state(
        user_query=query,
        uploaded_file=args.file,
        stock_codes=stock_codes,
        fetch_days=args.days,
    )

    # 运行
    print("=" * 60)
    print("🚀 金融研报与市场异动多智能体分析系统")
    print("=" * 60)
    print(f"  查询: {query}")
    if stock_codes:
        print(f"  标的: {', '.join(stock_codes)}")
    if args.file:
        print(f"  文件: {args.file}")
    print(f"  天数: {args.days}")
    print("=" * 60)
    print()

    result = workflow.invoke(state)

    # 输出执行日志
    print("─── Agent 执行日志 ───")
    for msg in result.get("messages", []):
        print(f"  {msg}")
    print()

    # 输出异动信号摘要
    signals = result.get("anomaly_signals", [])
    if signals:
        print(f"─── 异动信号 ({len(signals)} 条) ───")
        for s in signals[:10]:
            severity_icon = {"high": "🔴", "medium": "🟡", "low": "⚪"}.get(s["severity"], "⚪")
            print(f"  {severity_icon} {s['date']} | {s['stock_code']} | {s['description']}")
        if len(signals) > 10:
            print(f"  ... 还有 {len(signals) - 10} 条")
        print()

    # 输出报告
    report = result.get("final_report", "")
    if report:
        print("─── 分析报告 ───")
        print(report)
        print()

        # 保存到文件
        output_path = args.output or f"report_{'-'.join(stock_codes) or 'analysis'}.md"
        Path(output_path).write_text(report, encoding="utf-8")
        print(f"📄 报告已保存至: {output_path}")
    else:
        print("⚠️ 未生成报告")

    # 输出错误日志
    errors = result.get("error_log", [])
    if errors:
        print()
        print("─── 错误日志 ───")
        for e in errors:
            print(f"  ❌ {e}")


if __name__ == "__main__":
    main()