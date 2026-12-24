"""
Structured PDF parser for the 3-volume《广西传统村落》(上册 / 中册 / 下册, 1,832 pages).

Extracts:
1. Structured village rows (`villages` table) from all 6 cultural corridors' numbered directory tables
   plus automatic enrichment of city, county, town, ethnic groups, founding dynasty, and architecture tags.
2. Contextualized overlapping text chunks (`chunks` table) preserving exact volume & physical PDF page
   numbers for zero-hallucination citation grounding.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import fitz
from sqlalchemy import delete

from app.config import get_settings
from app.db.models import PassageChunk, Village
from app.db.session import get_session, init_db

# Exact 6 cultural corridors across the 3 volumes
VOLUME_SPECS = [
    {
        "filename": "广西传统村落上册20250309.pdf",
        "volume": "上册",
        "corridors": [
            {"name": "广西传统村落总述", "chapter_start": 6, "chapter_end": 124, "index_pages": []},
            {"name": "湘桂古道", "chapter_start": 125, "chapter_end": 582, "index_pages": [277, 278, 279]},
        ],
    },
    {
        "filename": "广西传统村落中册20250309.pdf",
        "volume": "中册",
        "corridors": [
            {"name": "潇贺古道", "chapter_start": 4, "chapter_end": 296, "index_pages": [76, 77, 78]},
            {"name": "黔桂古道", "chapter_start": 297, "chapter_end": 635, "index_pages": [402, 403, 404]},
        ],
    },
    {
        "filename": "广西传统村落下册20250309.pdf",
        "volume": "下册",
        "corridors": [
            {"name": "西江黄金水道主航道", "chapter_start": 4, "chapter_end": 238, "index_pages": [67, 68, 69]},
            {"name": "滇桂商道", "chapter_start": 239, "chapter_end": 360, "index_pages": [297, 298]},
            {"name": "海上丝绸之路", "chapter_start": 361, "chapter_end": 615, "index_pages": [436, 437]},
        ],
    },
]

GUANGXI_CITIES = [
    "南宁市", "柳州市", "桂林市", "梧州市", "北海市", "防城港市", "钦州市",
    "贵港市", "玉林市", "百色市", "贺州市", "河池市", "来宾市", "崇左市",
]

COUNTY_TO_CITY = {
    "全州县": "桂林市", "兴安县": "桂林市", "灵川县": "桂林市", "阳朔县": "桂林市",
    "临桂区": "桂林市", "临桂县": "桂林市", "灌阳县": "桂林市", "资源县": "桂林市",
    "龙胜各族自治县": "桂林市", "龙胜县": "桂林市", "平乐县": "桂林市", "荔浦市": "桂林市",
    "荔浦县": "桂林市", "恭城瑶族自治县": "桂林市", "恭城县": "桂林市", "永福县": "桂林市",
    "富川瑶族自治县": "贺州市", "钟山县": "贺州市", "昭平县": "贺州市", "八步区": "贺州市",
    "平桂区": "贺州市",
    "三江侗族自治县": "柳州市", "融水苗族自治县": "柳州市", "融安县": "柳州市",
    "柳城县": "柳州市", "鹿寨县": "柳州市",
    "金秀瑶族自治县": "来宾市", "象州县": "来宾市", "武宣县": "来宾市", "忻城县": "来宾市",
    "南丹县": "河池市", "环江毛南族自治县": "河池市", "罗城仫佬族自治县": "河池市",
    "宜州区": "河池市", "天峨县": "河池市", "凤山县": "河池市", "巴马瑶族自治县": "河池市",
    "靖西市": "百色市", "那坡县": "百色市", "德保县": "百色市", "凌云县": "百色市",
    "乐业县": "百色市", "田林县": "百色市", "隆林各族自治县": "百色市", "西林县": "百色市",
    "合浦县": "北海市", "银海区": "北海市", "海城区": "北海市", "铁山港区": "北海市",
    "灵山县": "钦州市", "浦北县": "钦州市", "钦南区": "钦州市", "钦北区": "钦州市",
    "上思县": "防城港市", "东兴市": "防城港市", "防城区": "防城港市",
    "长洲区": "梧州市", "龙圩区": "梧州市", "苍梧县": "梧州市", "藤县": "梧州市", "蒙山县": "梧州市",
    "岑溪市": "梧州市", "桂平市": "贵港市", "平南县": "贵港市", "港北区": "贵港市",
    "容县": "玉林市", "陆川县": "玉林市", "博白县": "玉林市", "兴业县": "玉林市", "北流市": "玉林市",
    "江南区": "南宁市", "邕宁区": "南宁市", "横州市": "南宁市", "横县": "南宁市", "宾阳县": "南宁市",
    "上林县": "南宁市", "马山县": "南宁市", "隆安县": "南宁市",
    "江州区": "崇左市", "扶绥县": "崇左市", "宁明县": "崇左市", "龙州县": "崇左市",
    "大新县": "崇左市", "天等县": "崇左市", "凭祥市": "崇左市",
}

ETHNIC_PATTERNS = ["汉族", "壮族", "侗族", "瑶族", "苗族", "仫佬族", "毛南族", "回族", "京族", "客家"]

DYNASTY_PATTERNS = [
    ("唐", r"唐代|唐朝|贞观|开元|天宝"),
    ("宋", r"北宋|南宋|宋代|宋朝|淳熙|嘉定|景德|绍兴|乾道"),
    ("元", r"元代|元朝|至正|至元"),
    ("明", r"明代|明朝|明初|明末|洪武|永乐|宣德|成化|弘治|正德|嘉靖|隆庆|万历|崇祯"),
    ("清", r"清代|清朝|清初|清末|顺治|康熙|雍正|乾隆|嘉庆|道光|咸丰|同治|光绪|宣统"),
    ("民国", r"民国"),
]

ARCH_TAG_KEYWORDS = [
    "干栏建筑", "鼓楼", "风雨桥", "马头墙", "镬耳山墙", "封火山墙", "宗祠", "祠堂",
    "天井", "穿斗式", "抬梁式", "骑楼", "门楼", "牌坊", "古戏台", "炮楼", "碉楼",
    "围屋", "三合院", "四合院", "青砖黛瓦", "石板路", "夯土", "木构", "吊脚楼",
    "水井", "古桥", "文昌阁", "魁星楼", "书院", "庙宇",
]


@dataclass
class RawVillageEntry:
    corridor: str
    volume: str
    full_label: str
    book_page: int
    pdf_page: int


def _clean_page_text(raw: str) -> str:
    lines = []
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        # Skip running page headers, watermarks, and standalone page numbers
        if s.startswith("广西传统村落") and len(s) < 60:
            continue
        if re.match(r"^(上册|中册|下册)：.+", s) and len(s) < 40:
            continue
        if s in ("勿删此行",) or "GXUPDl.review" in s:
            continue
        if re.fullmatch(r"\d{1,3}", s) and len(lines) <= 2:
            continue
        lines.append(s)

    # Reflow broken PDF hard-wraps inside Chinese prose while preserving section headings
    paragraphs: list[str] = []
    buf = ""
    for s in lines:
        is_heading = bool(re.match(r"^([一二三四五六七八九十]+、|\d+[\.、]|（[一二三四五六七八九十\d]+）|第[一二三四五六七八九十]+章|图[A-Z\d-]+)", s))
        if is_heading:
            if buf:
                paragraphs.append(buf)
                buf = ""
            paragraphs.append(s)
        else:
            if buf and not buf.endswith(("。", "！", "？", "：", "；")):
                buf += s
            else:
                if buf:
                    paragraphs.append(buf)
                buf = s
    if buf:
        paragraphs.append(buf)

    text = "\n".join(paragraphs)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def is_noise_or_directory_page(raw_text: str, volume: str, page: int, index_pages: set[int]) -> bool:
    """Rejects TOC pages, corridor village directory pages, and end-of-volume 附表 roster tables."""
    if page in index_pages:
        return True
    if page <= 5 and ("目录" in raw_text or len(re.findall(r"[\.·…]{4,}\s*\d+", raw_text)) >= 3):
        return True
    if "附表" in raw_text[:120] or ("广西批次" in raw_text and "国家批次" in raw_text):
        return True
    if "传统村落一览表" in raw_text[:160]:
        return True
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    periods = len(re.findall(r"[。！？]", raw_text))
    batch_or_num = sum(1 for ln in lines if re.fullmatch(r"\d{1,3}|/|一|二|三|四|五|六", ln))
    if batch_or_num >= 8 and periods <= 1:
        return True
    if len(re.findall(r"[\.·…]{4,}\s*\d{1,3}", raw_text)) >= 4 and periods <= 1:
        return True
    return False


def is_caption_only_chunk(text: str) -> bool:
    """Rejects chunks consisting almost entirely of figure captions (图A-1-2 ... 来源：xxx摄)."""
    fig_hits = len(re.findall(r"图[A-Z\d]+[-－]\d+", text))
    periods = len(re.findall(r"[。！？]", text))
    return fig_hits >= 3 and periods <= 1 and len(text) < 360


def _parse_location(full_label: str) -> tuple[str, str, str, str]:
    """Splits full village entry like '贺州市富川瑶族自治县朝东镇秀水村' into (city, county, town, village_name)."""
    clean = re.sub(r"\s+", "", full_label)
    city = ""
    rest = clean
    for c in GUANGXI_CITIES:
        if rest.startswith(c):
            city = c
            rest = rest[len(c):]
            break

    county = ""
    m_county = re.match(
        r"^([^县市区]+(?:各族自治县|瑶族自治县|侗族自治县|苗族自治县|毛南族自治县|仫佬族自治县|自治县|县|市|区))(.*)$",
        rest,
    )
    if m_county:
        county = m_county.group(1)
        rest = m_county.group(2)
        if not city and county in COUNTY_TO_CITY:
            city = COUNTY_TO_CITY[county]

    town = ""
    m_town = re.match(r"^([^镇乡]+(?:民族乡|瑶族乡|侗族乡|苗族乡|镇|乡|街道))(.*)$", rest)
    if m_town:
        town = m_town.group(1)
        rest = m_town.group(2)

    village_name = rest or clean
    return city, county, town, village_name


def _detect_page_offset(doc: fitz.Document, sample_pdf_page: int) -> int:
    """Computes pdf_page - printed_book_page offset around sample_pdf_page (1-indexed)."""
    for pno in range(max(1, sample_pdf_page - 1), min(len(doc), sample_pdf_page + 5)):
        lines = [ln.strip() for ln in doc[pno - 1].get_text().splitlines() if ln.strip()][:6]
        has_header = any("广西传统村落" in ln for ln in lines[:3])
        if not has_header:
            continue
        for ln in lines[:5]:
            m = re.match(r"^(\d{1,3})$", ln) or re.search(r"广西传统村落.*?(\d{1,3})\s*$", ln)
            if m:
                printed = int(m.group(1))
                if 1 <= printed <= 700 and abs(pno - printed) <= 30:
                    return pno - printed
    return 0


def _extract_corridor_villages(
    doc: fitz.Document,
    volume: str,
    corridor_name: str,
    index_pages: list[int],
    chapter_end: int,
) -> list[Village]:
    if not index_pages:
        return []

    offset = _detect_page_offset(doc, index_pages[0])
    entries: list[RawVillageEntry] = []
    seen_labels: set[str] = set()

    for pno in index_pages:
        if pno > len(doc):
            continue
        text = doc[pno - 1].get_text()
        # Match numbered entries like "-1- 全州县永岁镇井头村..........276"
        for m in re.finditer(r"-\s*\d+\s*-\s*([^\n\.·…]+?)[\.·…\s]{2,}(\d{1,3})\b", text):
            label = re.sub(r"\s+", "", m.group(1)).strip()
            book_page = int(m.group(2))
            if not label or label in seen_labels:
                continue
            seen_labels.add(label)
            pdf_page = max(1, min(len(doc), book_page + offset))
            entries.append(
                RawVillageEntry(
                    corridor=corridor_name,
                    volume=volume,
                    full_label=label,
                    book_page=book_page,
                    pdf_page=pdf_page,
                )
            )

    entries.sort(key=lambda e: e.pdf_page)
    villages: list[Village] = []

    for idx, entry in enumerate(entries):
        next_start = entries[idx + 1].pdf_page if idx + 1 < len(entries) else chapter_end
        end_page = max(entry.pdf_page, min(len(doc), next_start - 1 if idx + 1 < len(entries) else chapter_end))
        # Cap scan window per village to 14 pages to avoid overshooting on last entry
        scan_end = min(end_page, entry.pdf_page + 12)
        body_parts = [_clean_page_text(doc[p - 1].get_text()) for p in range(entry.pdf_page, scan_end + 1)]
        combined = "\n".join(body_parts)

        city, county, town, vname = _parse_location(entry.full_label)

        ethnics = [et for et in ETHNIC_PATTERNS if et in combined or et in entry.full_label]
        dynasties = [d for d, pat in DYNASTY_PATTERNS if re.search(pat, combined[:2500])]
        arch_tags = [tag for tag in ARCH_TAG_KEYWORDS if tag in combined]

        # Build concise clean summary from first substantive paragraph
        summary_lines = [
            ln for ln in combined.splitlines()
            if len(ln) >= 24 and not ln.startswith(("图", "表", "（", "("))
        ]
        summary = "".join(summary_lines[:3])[:260]

        villages.append(
            Village(
                name=vname,
                full_label=entry.full_label,
                corridor=corridor_name,
                volume=volume,
                city=city,
                county=county,
                town=town,
                ethnic_groups=",".join(ethnics[:4]),
                dynasty=",".join(dynasties[:3]),
                architecture_tags=",".join(arch_tags[:10]),
                start_page=entry.pdf_page,
                end_page=end_page,
                summary=summary,
            )
        )

    return villages


def _split_into_chunks(text: str, max_chars: int = 460, overlap: int = 80) -> list[str]:
    if len(text) <= max_chars:
        return [text] if len(text) >= 40 else []

    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + max_chars)
        if end < n:
            # Prefer breaking on Chinese sentence boundary
            cut = max(text.rfind("。", start + 180, end), text.rfind("\n", start + 180, end))
            if cut > start:
                end = cut + 1
        piece = text[start:end].strip()
        if len(piece) >= 40:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 160)
    return chunks


def ingest_real_pdfs(books_dir: Path | None = None) -> dict[str, int]:
    """Parses all 3 Guangxi Traditional Village PDFs into SQL villages + contextualized chunks."""
    settings = get_settings()
    src_dir = books_dir or settings.raw_books_dir
    init_db()

    all_villages: list[Village] = []
    all_chunks: list[PassageChunk] = []

    for spec in VOLUME_SPECS:
        pdf_path = src_dir / spec["filename"]
        if not pdf_path.exists():
            raise FileNotFoundError(f"Missing PDF: {pdf_path}")

        doc = fitz.open(pdf_path)
        volume = spec["volume"]

        # 1. Extract structured villages for each corridor in this volume
        vol_villages: list[Village] = []
        for corr in spec["corridors"]:
            vs = _extract_corridor_villages(
                doc=doc,
                volume=volume,
                corridor_name=corr["name"],
                index_pages=corr["index_pages"],
                chapter_end=min(len(doc), corr["chapter_end"]),
            )
            vol_villages.extend(vs)
        all_villages.extend(vol_villages)

        # Build quick page -> village lookup
        page_to_village: dict[int, Village] = {}
        for v in vol_villages:
            for p in range(v.start_page, min(len(doc), v.end_page) + 1):
                page_to_village[p] = v

        # Collect all directory/index pages in this volume to exclude from RAG prose chunks
        vol_index_pages: set[int] = set()
        for corr in spec["corridors"]:
            vol_index_pages.update(corr["index_pages"])

        # 2. Extract contextualized prose chunks (skipping TOC, directory index, and 附表 pages)
        for pno in range(1, len(doc) + 1):
            raw = doc[pno - 1].get_text()
            if is_noise_or_directory_page(raw, volume, pno, vol_index_pages):
                continue
            cleaned = _clean_page_text(raw)
            if len(cleaned) < 50:
                continue

            # Identify corridor
            corridor_name = ""
            for corr in spec["corridors"]:
                if corr["chapter_start"] <= pno <= corr["chapter_end"]:
                    corridor_name = corr["name"]
                    break

            v = page_to_village.get(pno)
            vname = v.name if v else ""
            city = v.city if v else ""
            header = f"《广西传统村落·{volume}》| {corridor_name}"
            if vname:
                header += f" | {city}{vname}"
            header += f" | p.{pno}"

            pieces = _split_into_chunks(cleaned, max_chars=460, overlap=80)
            for idx, piece in enumerate(pieces):
                if is_caption_only_chunk(piece):
                    continue
                all_chunks.append(
                    PassageChunk(
                        chunk_uid=f"{volume}-p{pno:04d}-c{idx:02d}",
                        volume=volume,
                        corridor=corridor_name,
                        chapter=corridor_name,
                        village_name=vname,
                        city=city,
                        page=pno,
                        content=piece,
                        contextual_header=header,
                    )
                )

    with get_session() as db:
        db.execute(delete(PassageChunk))
        db.execute(delete(Village))
        db.commit()

        db.bulk_save_objects(all_villages)
        # Insert chunks in batches for speed
        batch_size = 1000
        for i in range(0, len(all_chunks), batch_size):
            db.bulk_save_objects(all_chunks[i : i + batch_size])
            db.commit()

    return {"villages": len(all_villages), "chunks": len(all_chunks)}


if __name__ == "__main__":
    stats = ingest_real_pdfs()
    print(f"✅ Parsed 3 PDFs -> villages={stats['villages']}, chunks={stats['chunks']}")
