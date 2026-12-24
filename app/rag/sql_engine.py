"""
Safe parameterized SQL query engine over the structured `villages` table.
Handles exact counts, corridor/city/county/ethnic/dynasty/architecture filters,
and exact book/page lookups with zero SQL injection and zero LLM hallucination.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db.models import Village
from app.ingestion.pdf_parser import ARCH_TAG_KEYWORDS, ETHNIC_PATTERNS, GUANGXI_CITIES

CORRIDORS = [
    "湘桂古道",
    "潇贺古道",
    "黔桂古道",
    "西江黄金水道主航道",
    "滇桂商道",
    "海上丝绸之路",
]

CORRIDOR_ALIASES = {
    "西江": "西江黄金水道主航道",
    "西江黄金水道": "西江黄金水道主航道",
    "海丝": "海上丝绸之路",
    "茶马古道": "滇桂商道",
}

DYNASTIES = ["唐", "宋", "元", "明", "清", "民国"]


@dataclass
class ExtractedFilters:
    corridor: str | None = None
    city: str | None = None
    county: str | None = None
    ethnic: list[str] = field(default_factory=list)
    dynasty: str | None = None
    arch_tag: str | None = None
    village_name: str | None = None
    volume: str | None = None
    is_count_query: bool = False
    is_list_query: bool = False
    is_page_lookup: bool = False
    matched_terms: list[str] = field(default_factory=list)


def extract_sql_filters(query: str, known_villages: set[str], known_counties: set[str]) -> ExtractedFilters:
    f = ExtractedFilters()

    for vol in ("上册", "中册", "下册"):
        if vol in query:
            f.volume = vol
            f.matched_terms.append(vol)
            break

    for c in CORRIDORS:
        if c in query:
            f.corridor = c
            f.matched_terms.append(c)
            break
    if not f.corridor:
        for alias, canonical in CORRIDOR_ALIASES.items():
            if alias in query:
                f.corridor = canonical
                f.matched_terms.append(canonical)
                break

    for city in GUANGXI_CITIES:
        short = city.rstrip("市")
        if city in query or short in query:
            f.city = city
            f.matched_terms.append(city)
            break

    # Match county (longest first)
    for county in sorted(known_counties, key=len, reverse=True):
        short_c = county.replace("各族自治县", "").replace("瑶族自治县", "").replace("侗族自治县", "").replace("苗族自治县", "")
        if county in query or (len(short_c) >= 2 and short_c in query):
            f.county = county
            f.matched_terms.append(county)
            break

    for eth in ETHNIC_PATTERNS:
        if eth in query or (len(eth) == 2 and eth[0] in ("侗", "壮", "瑶", "苗") and f"{eth[0]}族" in query):
            if eth not in f.ethnic:
                f.ethnic.append(eth)
                f.matched_terms.append(eth)

    for dyn in DYNASTIES:
        if f"{dyn}代" in query or f"{dyn}朝" in query or (dyn == "明" and "明清" in query):
            f.dynasty = dyn
            f.matched_terms.append(dyn)
            break

    for tag in sorted(ARCH_TAG_KEYWORDS, key=len, reverse=True):
        if tag in query:
            f.arch_tag = tag
            f.matched_terms.append(tag)
            break

    # Exact village match (longest first)
    for vname in sorted(known_villages, key=len, reverse=True):
        if len(vname) >= 2 and vname in query:
            f.village_name = vname
            f.matched_terms.append(vname)
            break

    f.is_count_query = any(k in query for k in ("多少个", "几个", "共有多少", "总数", "数量", "统计", "收录了多少"))
    f.is_list_query = any(k in query for k in ("有哪些", "列出", "清单", "名单", "包含哪些", "收录了哪些"))
    f.is_page_lookup = any(k in query for k in ("第几页", "哪一册", "哪一页", "页码", "在哪个通道", "属于哪个"))
    return f


def query_villages_sql(db: Session, f: ExtractedFilters, limit: int = 30) -> tuple[int, list[Village]]:
    q = db.query(Village)
    if f.volume:
        q = q.filter(Village.volume == f.volume)
    if f.corridor:
        q = q.filter(Village.corridor == f.corridor)
    if f.city:
        q = q.filter(Village.city == f.city)
    if f.county:
        q = q.filter(Village.county == f.county)
    if f.ethnic:
        from sqlalchemy import or_
        q = q.filter(or_(*(Village.ethnic_groups.contains(e) for e in f.ethnic)))
    if f.dynasty:
        q = q.filter(Village.dynasty.contains(f.dynasty))
    if f.arch_tag:
        q = q.filter(Village.architecture_tags.contains(f.arch_tag))
    if f.village_name:
        q = q.filter(Village.name.contains(f.village_name))

    total = q.count()
    rows = q.order_by(Village.volume.asc(), Village.start_page.asc()).limit(limit).all()
    return total, rows


def get_corridor_summary_sql(db: Session) -> list[dict[str, object]]:
    rows = (
        db.query(Village.corridor, Village.volume, func.count(Village.id))
        .group_by(Village.corridor, Village.volume)
        .order_by(func.count(Village.id).desc())
        .all()
    )
    return [{"corridor": c, "volume": v, "count": int(cnt)} for c, v, cnt in rows]
