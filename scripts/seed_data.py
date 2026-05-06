"""
种子数据导入脚本
用于测试: 将一份示例研报文本写入知识库

运行: python scripts/seed_data.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chromadb
from config import CHROMA_DIR, COLLECTION_NAME

SAMPLE_REPORT = {
    "title": "贵州茅台2024年年报点评：业绩稳健增长，品牌护城河持续加深",
    "source": "示例券商研究所",
    "publish_date": "2025-04-15",
    "analyst": "张三",
    "target_company": "贵州茅台",
    "stock_code": "600519",
    "rating": "买入",
    "target_price": 1950,
    "current_price": 1580,
    "industry": "白酒",
    "core_views": [
        "2024年公司实现营收1738亿元，同比增长16.2%，净利润862亿元，同比增长15.4%",
        "飞天茅台批发价格保持稳定，渠道库存处于合理水平",
        "i茅台平台贡献收入突破220亿，数字化转型成效显著",
        "系列酒增速超预期，茅台1935放量明显",
        "分红率持续提升，股东回报意识增强",
    ],
    "risk_factors": [
        "宏观经济下行影响高端白酒需求",
        "白酒消费税改革政策不确定性",
        "渠道库存累积风险",
        "年轻消费群体白酒消费意愿下降",
    ],
    "key_catalysts": [
        "春节旺季动销数据",
        "股东大会分红方案",
        "直营渠道占比提升",
    ],
}

SAMPLE_CHUNKS = [
    "贵州茅台2024年实现营业收入1738.03亿元，同比增长16.2%；归母净利润862.29亿元，同比增长15.4%。"
    "其中Q4单季度营收541亿元，同比增长12.8%，净利润263亿元，同比增长11.5%，四季度增速有所放缓但仍保持双位数增长。",

    "飞天茅台批发价格在2024年底至2025年初期间保持在2200-2350元区间，较2023年同期基本持平。"
    "渠道库存约2-3周，处于历史合理水平。公司通过i茅台平台精准调控投放节奏，有效维护了价格体系稳定性。",

    "i茅台数字营销平台2024年贡献收入突破220亿元，占公司总营收的12.7%。注册用户超5800万，"
    "日均访问量1200万+。平台不仅成为重要销售渠道，更构建了庞大的消费者数据资产，为精准营销和产品迭代提供数据支撑。",

    "系列酒板块2024年营收突破240亿元，同比增长28%，远超茅台酒板块增速。其中茅台1935实现营收约80亿元，"
    "同比增长35%，成为500-1000元价格带的标杆产品。公司持续推进'双轮驱动'战略，系列酒对业绩增量贡献加大。",

    "从估值角度看，当前公司PE(TTM)约22倍，处于近五年估值中枢偏下水平。考虑到公司确定性极强的业绩增长、"
    "行业龙头地位、以及持续提升的分红率（2024年分红率提升至75%），当前估值具有较高的安全边际。"
    "给予2025年25倍PE估值，对应目标价1950元，维持'买入'评级。",

    "风险提示：1）宏观经济下行超预期，高端白酒消费场景减少；2）白酒消费税改革推进，增加企业税负；"
    "3）渠道库存超预期累积，批发价格承压；4）年轻消费群体白酒渗透率持续下降，长期需求增长放缓。",
]


def seed():
    print("导入种子数据...")

    from agents.embedding import get_chroma_collection
    collection = get_chroma_collection()

    ids = []
    documents = []
    metadatas = []

    for i, chunk in enumerate(SAMPLE_CHUNKS):
        chunk_id = f"600519_2025-04-15_{i}"
        ids.append(chunk_id)
        documents.append(chunk)
        metadatas.append({
            "source": SAMPLE_REPORT["source"],
            "stock_code": SAMPLE_REPORT["stock_code"],
            "company": SAMPLE_REPORT["target_company"],
            "rating": SAMPLE_REPORT["rating"],
            "publish_date": SAMPLE_REPORT["publish_date"],
            "industry": SAMPLE_REPORT["industry"],
            "chunk_index": i,
        })

    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    print(f"  ✅ 写入 {len(ids)} 个文本块")
    print(f"  ✅ 知识库总量: {collection.count()}")
    print()
    print("种子数据导入完成! 现在可以在知识库检索中搜索 '茅台' 相关内容。")


if __name__ == "__main__":
    seed()