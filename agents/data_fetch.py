"""
市场数据采集与异动检测 Agent
职责:
  1. 通过 AKShare 获取 A 股历史行情
  2. 多维度异动检测: 规则引擎 + Isolation Forest ML
  3. 输出结构化异动信号列表
"""

import logging
import re
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from config import ANOMALY_THRESHOLDS, DEFAULT_FETCH_DAYS

logger = logging.getLogger(__name__)


class DataFetchAgent:
    """市场数据采集与异动检测 Agent"""

    def __init__(self):
        self.thresholds = ANOMALY_THRESHOLDS

    # ── 数据获取 ──

    @staticmethod
    def _normalize_stock_code(code: str) -> str:
        """标准化股票代码: 去除前缀、保留6位数字"""
        code = code.strip()
        code = re.sub(r"^(sh|sz|SH|SZ|bj|BJ)", "", code)
        code = re.sub(r"\.(SH|SZ|BJ|sh|sz|bj)$", "", code)
        digits = re.findall(r"\d+", code)
        return digits[0] if digits else code

    def fetch_stock_data(self, stock_code: str, days: int = DEFAULT_FETCH_DAYS) -> pd.DataFrame:
        """获取个股日线行情数据"""
        try:
            import akshare as ak
        except ImportError:
            logger.error("akshare 未安装，请运行 pip install akshare")
            return pd.DataFrame()

        code = self._normalize_stock_code(stock_code)
        end_date = datetime.now().strftime("%Y%m%d")
        start_date = (datetime.now() - timedelta(days=days + 10)).strftime("%Y%m%d")

        try:
            df = ak.stock_zh_a_hist(
                symbol=code,
                period="daily",
                start_date=start_date,
                end_date=end_date,
                adjust="qfq",
            )
        except Exception as e:
            logger.warning(f"AKShare 获取数据失败 ({code}): {e}")
            return pd.DataFrame()

        if df.empty:
            return df

        # 统一列名
        col_map = {
            "日期": "date", "开盘": "open", "收盘": "close",
            "最高": "high", "最低": "low", "成交量": "volume",
            "成交额": "turnover", "振幅": "amplitude",
            "涨跌幅": "change_pct", "涨跌额": "change_amount",
            "换手率": "turnover_rate",
        }
        df = df.rename(columns=col_map)
        # 兼容英文列名版本
        expected = ["date", "open", "close", "high", "low", "volume",
                     "turnover", "amplitude", "change_pct", "change_amount", "turnover_rate"]
        if not all(c in df.columns for c in expected[:6]):
            df.columns = expected[: len(df.columns)]

        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)

        # 只保留最近 days 天
        df = df.tail(days).reset_index(drop=True)
        logger.info(f"获取行情: {code}, {len(df)} 条记录")
        return df

    # ── 异动检测引擎 ──

    def detect_anomalies(self, df: pd.DataFrame, stock_code: str) -> list[dict]:
        """多维度异动检测，返回信号列表"""
        if df.empty or len(df) < 5:
            return []

        signals: list[dict] = []
        code = self._normalize_stock_code(stock_code)

        # ━━ 1. 价格异动: 涨跌幅超阈值 ━━
        if "change_pct" in df.columns:
            threshold = self.thresholds["price_change_pct"]
            mask = df["change_pct"].abs() >= threshold
            for _, row in df[mask].iterrows():
                pct = float(row["change_pct"])
                signals.append({
                    "type": "price_spike",
                    "stock_code": code,
                    "date": row["date"].strftime("%Y-%m-%d"),
                    "value": round(pct, 2),
                    "description": f"{'涨' if pct > 0 else '跌'}{abs(pct):.1f}%",
                    "severity": "high" if abs(pct) >= 8 else "medium",
                })

        # ━━ 2. 量比异动: 成交量 / MA5 ━━
        if "volume" in df.columns and len(df) >= 6:
            df = df.copy()
            df["vol_ma5"] = df["volume"].rolling(5, min_periods=1).mean()
            df["volume_ratio"] = df["volume"] / df["vol_ma5"].replace(0, np.nan)
            vol_mask = df["volume_ratio"] >= self.thresholds["volume_ratio"]
            for _, row in df[vol_mask].dropna(subset=["volume_ratio"]).iterrows():
                vr = float(row["volume_ratio"])
                signals.append({
                    "type": "volume_surge",
                    "stock_code": code,
                    "date": row["date"].strftime("%Y-%m-%d"),
                    "value": round(vr, 2),
                    "description": f"量比 {vr:.1f}x",
                    "severity": "high" if vr >= 5 else "medium",
                })

        # ━━ 3. 布林带突破 ━━
        window = self.thresholds["bollinger_window"]
        if "close" in df.columns and len(df) >= window + 1:
            df["ma"] = df["close"].rolling(window).mean()
            df["std"] = df["close"].rolling(window).std()
            df["upper"] = df["ma"] + self.thresholds["bollinger_std"] * df["std"]
            df["lower"] = df["ma"] - self.thresholds["bollinger_std"] * df["std"]

            bb_mask = (df["close"] > df["upper"]) | (df["close"] < df["lower"])
            for _, row in df[bb_mask].dropna(subset=["upper", "lower"]).iterrows():
                direction = "突破上轨" if row["close"] > row["upper"] else "跌破下轨"
                signals.append({
                    "type": "bollinger_breakout",
                    "stock_code": code,
                    "date": row["date"].strftime("%Y-%m-%d"),
                    "value": round(float(row["close"]), 2),
                    "description": f"布林带{direction}, 收盘 {row['close']:.2f}",
                    "severity": "medium",
                })

        # ━━ 4. 换手率异常 ━━
        if "turnover_rate" in df.columns:
            tr_mask = df["turnover_rate"] >= self.thresholds["turnover_rate"]
            for _, row in df[tr_mask].iterrows():
                signals.append({
                    "type": "high_turnover",
                    "stock_code": code,
                    "date": row["date"].strftime("%Y-%m-%d"),
                    "value": round(float(row["turnover_rate"]), 2),
                    "description": f"换手率 {row['turnover_rate']:.1f}%",
                    "severity": "medium",
                })

        # ━━ 5. Isolation Forest 机器学习异常检测 ━━
        feature_cols = [c for c in ["change_pct", "volume", "turnover_rate", "amplitude"]
                        if c in df.columns]
        if feature_cols and len(df) >= 20:
            try:
                from sklearn.ensemble import IsolationForest

                features = df[feature_cols].dropna()
                if len(features) >= 20:
                    normalized = (features - features.mean()) / features.std().replace(0, 1)
                    iso = IsolationForest(
                        contamination=self.thresholds["isolation_contamination"],
                        random_state=42,
                        n_estimators=100,
                    )
                    preds = iso.fit_predict(normalized)
                    anomaly_idx = features.index[preds == -1]

                    for idx in anomaly_idx:
                        row = df.loc[idx]
                        signals.append({
                            "type": "ml_anomaly",
                            "stock_code": code,
                            "date": row["date"].strftime("%Y-%m-%d"),
                            "value": None,
                            "description": "ML模型检测到多维度联合异常",
                            "severity": "low",
                        })
            except ImportError:
                logger.warning("scikit-learn 未安装，跳过 ML 异常检测")

        # 去重 + 排序
        signals.sort(key=lambda x: x["date"], reverse=True)
        seen = set()
        unique = []
        for s in signals:
            key = (s["type"], s["date"], s["stock_code"])
            if key not in seen:
                seen.add(key)
                unique.append(s)

        logger.info(f"异动检测完成: {code}, {len(unique)} 条信号")
        return unique

    # ── 辅助: 生成行情摘要 ──

    @staticmethod
    def summarize_market(df: pd.DataFrame, stock_code: str) -> dict:
        """生成行情数据的简要摘要"""
        if df.empty:
            return {"stock_code": stock_code, "error": "无数据"}

        latest = df.iloc[-1]
        summary = {
            "stock_code": stock_code,
            "latest_price": round(float(latest["close"]), 2),
            "latest_date": latest["date"].strftime("%Y-%m-%d"),
        }

        if len(df) >= 6:
            summary["price_change_5d"] = round(
                (float(df.iloc[-1]["close"]) / float(df.iloc[-6]["close"]) - 1) * 100, 2
            )
        if len(df) >= 21:
            summary["price_change_20d"] = round(
                (float(df.iloc[-1]["close"]) / float(df.iloc[-21]["close"]) - 1) * 100, 2
            )
        if "change_pct" in df.columns:
            summary["max_daily_gain"] = round(float(df["change_pct"].max()), 2)
            summary["max_daily_loss"] = round(float(df["change_pct"].min()), 2)

        return summary

    # ── Agent 主入口 ──

    def run(self, state: dict) -> dict:
        """
        获取市场数据 + 异动检测
        stock_codes 来源: 已解析研报 / 用户手动指定
        """
        # 收集要分析的股票代码
        stock_codes = list(state.get("stock_codes_override", []))

        if not stock_codes:
            for report in state.get("parsed_reports", []):
                code = report.get("stock_code")
                if code:
                    stock_codes.append(code)

        if not stock_codes:
            return {
                "market_data": {},
                "anomaly_signals": [],
                "workflow_stage": "data_fetched",
                "messages": ["[DataFetch] 没有要分析的股票代码"],
            }

        # 去重
        stock_codes = list(dict.fromkeys(stock_codes))

        all_signals = []
        all_market = {}
        days = state.get("fetch_days", DEFAULT_FETCH_DAYS)

        for code in stock_codes:
            df = self.fetch_stock_data(code, days=days)
            if df.empty:
                all_market[code] = {"error": f"无法获取 {code} 的行情数据"}
                continue

            all_market[code] = self.summarize_market(df, code)
            signals = self.detect_anomalies(df, code)
            all_signals.extend(signals)

        return {
            "market_data": all_market,
            "anomaly_signals": all_signals,
            "workflow_stage": "data_fetched",
            "messages": [
                f"[DataFetch] 获取了 {len(stock_codes)} 只股票行情, "
                f"发现 {len(all_signals)} 条异动信号"
            ],
        }
