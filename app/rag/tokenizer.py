"""Domain-aware Chinese tokenizer for Guangxi traditional villages & architecture."""

from __future__ import annotations

import re

DOMAIN_TERMS = sorted(
    {
        # 6 Corridors
        "湘桂古道", "潇贺古道", "黔桂古道", "西江黄金水道", "西江黄金水道主航道",
        "滇桂商道", "海上丝绸之路", "茶马古道",
        # Cities & Ethnic Groups
        "桂林市", "贺州市", "柳州市", "梧州市", "北海市", "防城港市", "钦州市",
        "贵港市", "玉林市", "百色市", "河池市", "来宾市", "崇左市", "南宁市",
        "桂林", "贺州", "柳州", "梧州", "北海", "钦州", "贵港", "玉林", "百色", "河池", "来宾", "崇左", "南宁",
        "富川", "三江", "全州", "灵川", "兴安", "阳朔", "恭城", "昭平", "钟山", "融水", "金秀", "南丹", "合浦", "涠洲岛",
        "汉族", "壮族", "侗族", "瑶族", "苗族", "仫佬族", "毛南族", "回族", "京族", "客家", "白裤瑶", "广府",
        # Architecture & Heritage Terms
        "干栏建筑", "干栏式", "吊脚楼", "鼓楼", "风雨桥", "马头墙", "镬耳山墙", "封火山墙",
        "硬山顶", "悬山顶", "歇山顶", "穿斗式", "抬梁式", "混合式", "榫卯", "斗拱",
        "三间两廊", "三合院", "四合院", "三合天井", "四合天井", "天井", "青砖黛瓦",
        "宗祠", "祠堂", "古戏台", "门楼", "牌坊", "炮楼", "碉楼", "围屋", "骑楼",
        "文昌阁", "魁星楼", "书院", "庙宇", "古桥", "石板路", "青石板", "夯土",
        "珊瑚石", "火山岩", "粮仓", "排水系统", "明暗沟", "风水", "向心团块状",
        "湘赣式", "桂北民居", "岭南民居", "传统村落", "选址格局", "平面布局", "木构架",
    },
    key=len,
    reverse=True,
)

STOPWORDS = {
    "的", "了", "在", "是", "和", "与", "及", "等", "为", "有", "中", "上", "下",
    "以", "对", "于", "而", "也", "都", "就", "被", "将", "把", "从", "向", "到",
    "什么", "哪些", "怎么", "如何", "请问", "一下", "一下吗", "有什么", "介绍",
}


def tokenize_zh(text: str, extra_terms: set[str] | None = None) -> list[str]:
    """
    Produces high-precision tokens combining:
    1. Exact domain & village compound terms (longest match)
    2. ASCII / alphanumeric tokens (e.g. p.281, QPS, SQL)
    3. Chinese character bigrams for robust recall on unseen terms
    """
    if not text:
        return []
    lowered = text.lower()
    tokens: list[str] = []

    # 1. Domain lexicon hits (boosted by exact presence)
    for term in DOMAIN_TERMS:
        if term in text:
            tokens.append(term)
    if extra_terms:
        for term in extra_terms:
            if len(term) >= 2 and term in text:
                tokens.append(term)

    # 2. Alphanumeric words
    for w in re.findall(r"[a-z0-9_]+", lowered):
        if len(w) >= 2:
            tokens.append(w)

    # 3. CJK spans -> bigrams (+ unigrams for 1-char spans)
    for span in re.findall(r"[\u4e00-\u9fff]+", text):
        if len(span) == 1:
            if span not in STOPWORDS:
                tokens.append(span)
        else:
            for i in range(len(span) - 1):
                bg = span[i : i + 2]
                if bg not in STOPWORDS:
                    tokens.append(bg)
            # Also include 3-grams for 3+ char architecture/village names
            if len(span) >= 3:
                for i in range(len(span) - 2):
                    tokens.append(span[i : i + 3])

    return tokens
