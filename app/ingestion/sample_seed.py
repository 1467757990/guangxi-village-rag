"""
Public-safe sample dataset seed for anyone cloning the GitHub repo without the copyrighted PDFs.
Provides 12 representative Guangxi traditional villages across all 6 cultural corridors + rich chunks.
"""

from sqlalchemy import delete

from app.db.models import PassageChunk, Village
from app.db.session import get_session, init_db

SAMPLE_VILLAGES = [
    dict(
        name="井头村", full_label="桂林市全州县永岁镇井头村", corridor="湘桂古道", volume="上册",
        city="桂林市", county="全州县", town="永岁镇", ethnic_groups="汉族", dynasty="明,清",
        architecture_tags="宗祠,镬耳山墙,天井,古戏台,青砖黛瓦", start_page=280, end_page=287,
        summary="位于湘桂古道全州段，始建于明清，留存六甲宗祠与武举人民居，具镬耳山墙、条石天井与戏台。",
    ),
    dict(
        name="江头村", full_label="桂林市灵川县九屋镇江头村", corridor="湘桂古道", volume="上册",
        city="桂林市", county="灵川县", town="九屋镇", ethnic_groups="汉族", dynasty="宋,明,清",
        architecture_tags="青砖黛瓦,马头墙,宗祠,天井,穿斗式,排水系统", start_page=440, end_page=448,
        summary="爱莲文化名村，宋代周敦颐后裔聚居地，保留完好明清桂北民居建筑群、青石板巷道与明暗沟排水系统。",
    ),
    dict(
        name="长岗岭村", full_label="桂林市灵川县灵田镇长岗岭村", corridor="湘桂古道", volume="上册",
        city="桂林市", county="灵川县", town="灵田镇", ethnic_groups="汉族", dynasty="宋,明,清",
        architecture_tags="青砖黛瓦,马头墙,古商道,门楼,宗祠", start_page=435, end_page=439,
        summary="湘桂古商道重要驿站聚落，街巷沿古道展开，兼具商贸铺面与桂北合院住宅特征。",
    ),
    dict(
        name="秀水村", full_label="贺州市富川瑶族自治县朝东镇秀水村", corridor="潇贺古道", volume="中册",
        city="贺州市", county="富川瑶族自治县", town="朝东镇", ethnic_groups="汉族,瑶族", dynasty="唐,宋,明,清",
        architecture_tags="门楼,古戏台,宗祠,三合院,青砖黛瓦,牌坊", start_page=78, end_page=86,
        summary="潇贺古道状元村，建村逾千年，完整保存历代状元楼、宋代建筑遗存、清代门楼与湘赣式三合天井民居。",
    ),
    dict(
        name="福溪村", full_label="贺州市富川瑶族自治县朝东镇福溪村", corridor="潇贺古道", volume="中册",
        city="贺州市", county="富川瑶族自治县", town="朝东镇", ethnic_groups="瑶族,汉族", dynasty="宋,明,清",
        architecture_tags="门楼,风雨桥,宗祠,石板路,天井", start_page=87, end_page=94,
        summary="潇贺古道重要节点，村内以十三座古门楼串联水系与巷道，融合中原礼制与瑶乡营造智慧。",
    ),
    dict(
        name="岔山村", full_label="贺州市富川瑶族自治县朝东镇岔山村", corridor="潇贺古道", volume="中册",
        city="贺州市", county="富川瑶族自治县", town="朝东镇", ethnic_groups="瑶族,汉族", dynasty="明,清",
        architecture_tags="古商道,风雨桥,石板路,青砖黛瓦", start_page=102, end_page=108,
        summary="潇贺古道入桂第一村，典型商贸主导型村落，商铺沿青石古道两侧排布。",
    ),
    dict(
        name="平岩村", full_label="柳州市三江侗族自治县林溪镇平岩村", corridor="黔桂古道", volume="中册",
        city="柳州市", county="三江侗族自治县", town="林溪镇", ethnic_groups="侗族", dynasty="明,清",
        architecture_tags="干栏建筑,鼓楼,风雨桥,穿斗式,吊脚楼,木构", start_page=404, end_page=412,
        summary="程阳八寨核心村落之一，依山傍水呈组团分布，以全木穿斗榫卯干栏民居、鼓楼与风雨桥闻名。",
    ),
    dict(
        name="高友村", full_label="柳州市三江侗族自治县林溪镇高友村", corridor="黔桂古道", volume="中册",
        city="柳州市", county="三江侗族自治县", town="林溪镇", ethnic_groups="侗族", dynasty="明,清",
        architecture_tags="干栏建筑,鼓楼,吊脚楼,木构,古戏台", start_page=413, end_page=419,
        summary="高坡山地侗族聚落，民居顺等高线架空层叠，完整保留鼓楼坪与木构吊脚楼群。",
    ),
    dict(
        name="泗洲村", full_label="梧州市长洲区长洲镇泗洲村", corridor="西江黄金水道主航道", volume="下册",
        city="梧州市", county="长洲区", town="长洲镇", ethnic_groups="汉族", dynasty="明,清",
        architecture_tags="宗祠,三间两廊,青砖黛瓦,镬耳山墙", start_page=70, end_page=76,
        summary="西江江心岛传统村落，受广府文化与水运商贸影响，民居多采用岭南三间两廊与镬耳山墙形制。",
    ),
    dict(
        name="扬美村", full_label="南宁市江南区江西镇扬美村", corridor="西江黄金水道主航道", volume="下册",
        city="南宁市", county="江南区", town="江西镇", ethnic_groups="汉族,壮族", dynasty="宋,明,清",
        architecture_tags="魁星楼,门楼,青砖黛瓦,骑楼,宗祠", start_page=110, end_page=118,
        summary="左江水运商埠古镇村落，保留金马街、临江街古门楼、魁星楼及明清商贸街区格局。",
    ),
    dict(
        name="巴哈屯", full_label="河池市南丹县里湖瑶族乡巴哈屯", corridor="滇桂商道", volume="下册",
        city="河池市", county="南丹县", town="里湖瑶族乡", ethnic_groups="瑶族", dynasty="清",
        architecture_tags="干栏建筑,木构,粮仓,吊脚楼", start_page=298, end_page=304,
        summary="白裤瑶典型山地聚落，保留高脚防潮粮仓与顺坡木构干栏民居，展现喀斯特山区生态适应智慧。",
    ),
    dict(
        name="盛塘村", full_label="北海市海城区涠洲镇盛塘村", corridor="海上丝绸之路", volume="下册",
        city="北海市", county="海城区", town="涠洲镇", ethnic_groups="汉族,客家", dynasty="清",
        architecture_tags="珊瑚石砌筑,教堂,向心团块状,骑楼", start_page=450, end_page=458,
        summary="涠洲岛海岛传统村落，呈现以天主教堂为核心的向心团块状布局，善用当地珊瑚石与火山岩防台风砌筑。",
    ),
]

SAMPLE_CHUNKS = [
    ("上册", "湘桂古道", "江头村", "桂林市", 442,
     "江头村位于桂林市灵川县，是湘桂古道沿线极具代表性的桂北明清民居村落。村落平面讲究礼制秩序，巷道以青石板铺砌，暗沟与明渠串联水塘形成高效排水防涝体系；民居以青砖黛瓦、穿斗式木构与高耸马头墙为显著特征，兼具防火与防风功能。"),
    ("上册", "湘桂古道", "井头村", "桂林市", 281,
     "全州县永岁镇井头村六甲宗祠门上设4个门簪，采用镬耳山墙并嵌有翘角雕饰与蟠龙浮雕；天井全用条石圈砌，梁架构件雕刻精美，祠堂内建有约80平方米的古戏台，是村民节庆演戏与议事的核心公共空间。"),
    ("中册", "潇贺古道", "秀水村", "贺州市", 80,
     "潇贺古道沿线传统湘赣式民居以一进院落的“三合天井型”为基本单元，“四合天井型”为其衍化形式。富川秀水村背山面水，以天井采光通风并收集雨水，结合宗祠、门楼与状元文化遗存体现中原与岭南文化交融。"),
    ("中册", "黔桂古道", "平岩村", "柳州市", 406,
     "三江平岩村属于黔桂古道侗族传统村落，民居为全木穿斗式干栏吊脚楼，不用一钉一铆而以榫卯咬合；底层架空既适应山地坡度又利于通风防潮与饲养牲畜，二层为起居火塘空间，村内以鼓楼与风雨桥为精神与交通中心。"),
    ("下册", "西江黄金水道主航道", "泗洲村", "梧州市", 72,
     "西江黄金水道沿线受广府建筑文化深刻影响，清末民居与大型宅院多采用“三间两廊”平面布局，正堂居中、两侧厢房围合小天井，外墙高砌青砖并配镬耳封火山墙，既防潮隔热又适应岭南高温多雨气候。"),
    ("下册", "滇桂商道", "巴哈屯", "河池市", 300,
     "滇桂商道南丹白裤瑶村落依喀斯特山地修建，民居采用架空干栏木构，并在村外成群布置独立高脚防鼠防潮木粮仓，柱础加设陶罐或光滑木盘阻断鼠患，体现极高的乡土生态营造智慧。"),
    ("下册", "海上丝绸之路", "盛塘村", "北海市", 452,
     "北海涠洲岛盛塘村是广西罕见的海岛传统村落，整体呈向心团块状布局，以珊瑚石砌筑的百年教堂为核心，传统民居沿道路两侧延伸，建筑就地取材采用火山岩与珊瑚石厚墙体以抵御南海台风侵袭。"),
    ("上册", "广西传统村落总述", "", "", 11,
     "本丛书依据自然地理与历史交通脉络，将广西传统村落划分为六大文化通道：湘桂古道、潇贺古道、黔桂古道、西江黄金水道主航道、滇桂商道与海上丝绸之路，呈现中原汉文化、岭南广府文化与壮侗瑶苗多元民族建筑的融合演变。"),
]


def seed_sample_data() -> dict[str, int]:
    init_db()
    with get_session() as db:
        db.execute(delete(PassageChunk))
        db.execute(delete(Village))
        db.commit()

        for v in SAMPLE_VILLAGES:
            db.add(Village(**v))
        for idx, (vol, corr, vname, city, page, content) in enumerate(SAMPLE_CHUNKS):
            header = f"《广西传统村落·{vol}》| {corr}" + (f" | {city}{vname}" if vname else "") + f" | p.{page}"
            db.add(
                PassageChunk(
                    chunk_uid=f"sample-{idx:03d}",
                    volume=vol,
                    corridor=corr,
                    chapter=corr,
                    village_name=vname,
                    city=city,
                    page=page,
                    content=content,
                    contextual_header=header,
                )
            )
        db.commit()
    return {"villages": len(SAMPLE_VILLAGES), "chunks": len(SAMPLE_CHUNKS)}


if __name__ == "__main__":
    print("✅ Seeded sample data:", seed_sample_data())
