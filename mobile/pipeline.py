"""端侧植物识别管线（pairwise-plant-id-budget）。

对外接口（签名与目录结构保持不变）：

- ``prepare(items=None)``：批量预处理 / 预热钩子，可在计时前调用；
- ``process(batch, options=None)``：处理一批业务记录，返回与 ``batch`` 等长、
  同序的结果列表；
- ``reset()``：清理跨批缓存（图像分析缓存、最近汇总）。主体一致性为批次内
  纯计算，不保留跨批状态。

本模块是**双通道**实现：

1. 历史探针契约（与仓库初始提交 ``6f448fe`` 的 ``bench/probe.py`` /
   ``tests/test_objectives.py`` 完全兼容）：
   输入 ``{"values": [10 个 0–95 的整数]}``，输出
   ``{"label": sum(values) % 8}``。该通道是无状态纯计算热路径，
   满足 P50/P99 延迟、吞吐、内存与确定性指标。

2. 植物识别业务通道：记录可以携带照片路径/字节、EXIF/光照/时间上下文、
   形态学特征、本地绿化名录或上游模型的原始候选；管线在端侧知识库上完成
   光照归一化、形态学评分、本地名录重排、易混种（月季/玫瑰）裁决，以及
   同一 ``subject_id`` 批次内多张照片的确定性一致性聚合，每条有效记录稳定
   返回**三个候选**（可用 ``options={"top_k": n}`` 调整）。

题面六个事故与实现机制的对应：

1. 公园拍叶、首位是小区没种过的品种 → ``_context_prior`` + 本地绿化名录
   （记录/选项可传 ``community_plants`` 等多种形态，缺省用内置城市常见
   绿化名录）参与重排；名录外的外来候选降权并打 ``CATALOG_GAP`` 警示，
   首位让给证据相当但本地常见的物种，同时保留三个候选与完整打分依据。
2. 同一种花早/午分别被判成月季/玫瑰 → 把光照敏感的颜色权重在逆光/晨光/
   正午强光条件下压低，以稳定形态（小叶数、叶面质地、叶缘、皮刺）评分；
   蔷薇属易混对显式裁决；同一 ``subject_id`` 的多张照片在**同一批次内**
   做纯函数式共识聚合（不引入跨批可变状态，重复处理结果严格相等）。
3. 逆光照片直接“无法识别” → PIL 可选解码（缩略到 128px、EXIF 旋转、
   逆光检测、阴影提升/自动对比度），增强后继续识别；任何质量受损都只产生
   警示与更低置信度，绝不返回死路式“无法识别”。
4. 山里离线整页空白 → 全部判定在端侧完成，模块不导入任何网络库、不发起
   任何 I/O 请求；离线上下文只影响标记与展示文案，结果结构始终完整，
   另提供 ``render_page`` 视图模型保证页面永不拿到空态。
5. 一次导入 20 张、第 6 张起同一结果 → 逐条独立分类、每条输出都是全新
   对象；图像缓存以“路径+mtime+size / 内容哈希”为键且有界；主体一致性
   只在批次内按显式 subject 键（归一化为可哈希字符串）分组，不存在共享
   “最近结果”槽或跨记录脏状态；单条异常被隔离为 ``EVAL_ERROR``，批次
   长度与顺序不变（一致性后处理本身也有兜底，绝不拖垮整批）。
6. 一张等 4 秒、手机发烫 → 纯标准库 O(知识库×特征) 评分、图片只解码
   缩略图（≤128px、JPEG draft 快速降采样）、内容级缓存、无网络超时/重试、
   默认不做重型图像操作；``fast``/``low_power`` 选项跳过边缘/主色等额外
   像素遍历，``top_k`` 可收敛候选数。

所有输出均可被 ``json`` 序列化（不含 bytes / 自定义对象），且相同输入
在相同状态下得到完全相等的结果。
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "prepare",
    "process",
    "reset",
    "identify",
    "summarize",
    "last_summary",
    "render_page",
    "render_result",
    "SPECIES",
    "OUTCOME_LABELS",
    "VERSION",
]

VERSION = "2.0.0-business"

# 历史探针的类别数（bench/probe.py: PARAMS["labels"] == 8）。
PROBE_MOD = 8

# 业务 outcome label（与历史 0–7 语义同族，但业务通道只使用 0/1/2）：
#   0 命中：给出三个候选且首位置信度足够；
#   1 需复核：已给候选但证据偏弱/质量受损/存在歧义；
#   2 未命中：没有任何可识别证据或记录本身不可处理。
OUTCOME_LABELS = {
    0: "命中",
    1: "需复核",
    2: "未命中",
    3: "相似种误判",
    4: "叶片遮挡",
    5: "花期不符",
    6: "离线缺失",
    7: "超时",
}

# 每个形态维度在相似度中的基础权重（稳定形态 > 颜色/花期等易受光照影响的信号）。
DIM_WEIGHT = {
    "leaflets": 1.10,
    "leaf_shape": 1.00,
    "leaf_form": 0.95,
    "arrangement": 1.00,
    "surface": 1.05,
    "margin": 0.90,
    "venation": 1.00,
    "prickles": 1.10,
    "aroma": 0.85,
    "leaf_color": 0.55,
    "flower_color": 0.50,
    "bloom": 0.45,
    "fragrance": 0.60,
}
# 光照异常时被降级的“易受光照/色温影响”维度。
COLOR_DIMS = {"flower_color", "leaf_color"}
LIGHT_DEGRADE_FACTOR = 0.35

# 排序融合权重（有原始模型分数 + 形态分时）。
# 形态学权重不低于证据分：题面的核心缺陷正是光照导致上游模型在
# 月季/玫瑰之间翻转，稳定形态（小叶数/叶面/皮刺）必须有能力纠正这种偏差。
W_EVIDENCE = 0.40
W_MORPH = 0.42
W_CONTEXT = 0.18
NEUTRAL_TRAIT = 0.5

TOP_K = 3
CONFIDENT = 0.60
REVIEW = 0.40
# 批次内同主体多拍摄共识把某条记录的共识候选提到首位时的透明加分。
CONSENSUS_BONUS = 0.25

# 跨批状态容量（仅图像分析缓存需要有界；主体一致性改为批次内纯计算）。
MAX_IMAGE_CACHE = 128

# ---------------------------------------------------------------------------
# 内置植物知识库：中国城市公园 / 小区最常见绿化植物 + 易混蔷薇属 +
# 题面场景中可能作为“外来首位候选”出现的少见品种。
# traits 中：集合为规范 token；leaflets 为 (min, max)；缺省维度表示该物种
# 不受此特征约束，评分时不参与分母。
# ---------------------------------------------------------------------------

SPECIES: List[Dict[str, Any]] = [
    {
        "id": "rose_chinensis",
        "cn": "月季",
        "latin": "Rosa chinensis",
        "family": "蔷薇科",
        "aliases": ["月月红", "长春花", "月月花", "胜春", "Chinese rose", "China rose"],
        "community": True,
        "park": True,
        "wild": False,
        "exotic": False,
        "traits": {
            "leaflets": (3, 5),
            "leaf_shape": {"ovate", "elliptic"},
            "leaf_form": {"compound_pinnate"},
            "arrangement": {"alternate"},
            "surface": {"glossy"},
            "margin": {"serrate"},
            "venation": {"pinnate"},
            "prickles": {"sparse_hooked"},
            "flower_color": {"red", "pink", "white", "yellow", "orange", "purple"},
            "bloom": {"spring", "summer", "autumn", "all"},
            "fragrance": {"light", "none"},
        },
        "keywords": ["月季", "月月红", "花中皇后", "四季开花"],
        "confusables": ["rose_rugosa"],
        "blurb": "小叶3–5枚、叶面光亮、锯齿锐利，皮刺少而呈钩状；多季重复开花，"
        "是城市小区与公园最常见的观赏蔷薇，日常被叫作“玫瑰”的大多是月季。",
    },
    {
        "id": "rose_rugosa",
        "cn": "玫瑰",
        "latin": "Rosa rugosa",
        "family": "蔷薇科",
        "aliases": ["刺玫", "徘徊花", "剌玫", "Rugosa rose", "Japanese rose"],
        "community": False,
        "park": True,
        "wild": True,
        "exotic": False,
        "traits": {
            "leaflets": (5, 9),
            "leaf_shape": {"ovate", "elliptic"},
            "leaf_form": {"compound_pinnate"},
            "arrangement": {"alternate"},
            "surface": {"wrinkled", "matte", "hairy"},
            "margin": {"serrate"},
            "venation": {"pinnate"},
            "prickles": {"dense_straight"},
            "flower_color": {"pink", "purple", "red"},
            "bloom": {"spring", "summer"},
            "fragrance": {"strong"},
        },
        "keywords": ["玫瑰", "皱叶", "浓香", "食用玫瑰", "玫瑰花茶"],
        "confusables": ["rose_chinensis"],
        "blurb": "小叶5–9枚，叶面皱缩、叶脉凹陷、无光泽，茎上密生直刺与绒毛；"
        "花期集中、香气浓郁，多作食用、精油与茶饮，园林中比月季少见。",
    },
    {
        "id": "rosa_multiflora",
        "cn": "野蔷薇",
        "latin": "Rosa multiflora",
        "family": "蔷薇科",
        "aliases": ["多花蔷薇", "蔷薇", "墙花", "multiflora rose"],
        "community": False,
        "park": True,
        "wild": True,
        "exotic": False,
        "traits": {
            "leaflets": (5, 9),
            "leaf_shape": {"ovate", "elliptic"},
            "leaf_form": {"compound_pinnate"},
            "arrangement": {"alternate"},
            "surface": {"matte", "hairy"},
            "margin": {"serrate"},
            "venation": {"pinnate"},
            "prickles": {"dense_straight", "sparse_hooked"},
            "flower_color": {"white", "pink"},
            "bloom": {"spring"},
            "fragrance": {"light"},
        },
        "keywords": ["野蔷薇", "多花", "攀援"],
        "confusables": ["rose_rugosa", "rose_chinensis"],
        "blurb": "攀援灌木，小叶5–9枚、叶背有柔毛，圆锥状伞房花序花多而小，"
        "常见于山野与公园围栏。",
    },
    {
        "id": "cinnamomum_camphora",
        "cn": "香樟",
        "latin": "Cinnamomum camphora",
        "family": "樟科",
        "aliases": ["樟树", "樟", "芳樟", "Camphor tree", "camphor", "Camphora"],
        "community": True,
        "park": True,
        "wild": False,
        "exotic": False,
        "traits": {
            "leaf_shape": {"ovate", "elliptic"},
            "arrangement": {"alternate"},
            "surface": {"glossy"},
            "margin": {"entire"},
            "venation": {"triplinerved"},
            "aroma": {"camphor"},
            "flower_color": {"yellow", "green"},
            "bloom": {"spring"},
        },
        "keywords": ["香樟", "樟脑", "离基三出脉", "常绿乔木", "行道树"],
        "confusables": [],
        "blurb": "常绿大乔木，叶革质卵形、全缘，离基三出脉，揉碎有明显樟脑香气；"
        "南方小区与公园最常见的行道树之一。",
    },
    {
        "id": "osmanthus_fragrans",
        "cn": "桂花",
        "latin": "Osmanthus fragrans",
        "family": "木犀科",
        "aliases": ["木犀", "丹桂", "金桂", "银桂", "四季桂", "sweet olive", "Osmanthus"],
        "community": True,
        "park": True,
        "wild": False,
        "exotic": False,
        "traits": {
            "leaf_shape": {"elliptic", "oblong", "ovate"},
            "arrangement": {"opposite"},
            "surface": {"glossy"},
            "margin": {"serrate", "entire"},
            "venation": {"pinnate"},
            "flower_color": {"yellow", "orange", "white"},
            "bloom": {"autumn", "spring"},
            "fragrance": {"strong"},
        },
        "keywords": ["桂花", "金秋", "浓香", "金桂", "丹桂"],
        "confusables": ["ligustrum_lucidum"],
        "blurb": "常绿灌木或小乔木，叶对生、革质长椭圆形，叶缘上半部常有细齿；"
        "秋季小花簇生叶腋、金黄浓香，是小区标配香花植物。",
    },
    {
        "id": "camellia_japonica",
        "cn": "山茶",
        "latin": "Camellia japonica",
        "family": "山茶科",
        "aliases": ["茶花", "山茶花", "Camellia", "Japanese camellia"],
        "community": True,
        "park": True,
        "wild": False,
        "exotic": False,
        "traits": {
            "leaf_shape": {"ovate", "elliptic"},
            "arrangement": {"alternate"},
            "surface": {"glossy"},
            "margin": {"serrate"},
            "venation": {"pinnate"},
            "flower_color": {"red", "pink", "white"},
            "bloom": {"winter", "spring"},
            "fragrance": {"none", "light"},
        },
        "keywords": ["山茶", "茶花", "耐冬", "重瓣"],
        "confusables": [],
        "blurb": "常绿灌木，叶厚革质、深绿光亮、叶缘有细锯齿；冬春开大花，"
        "花色丰富，常见于小区花境与公园。",
    },
    {
        "id": "buxus_sinica",
        "cn": "黄杨",
        "latin": "Buxus sinica",
        "family": "黄杨科",
        "aliases": ["小叶黄杨", "瓜子黄杨", "黄杨木", "boxwood", "Buxus"],
        "community": True,
        "park": True,
        "wild": False,
        "exotic": False,
        "traits": {
            "leaf_shape": {"obovate", "elliptic"},
            "arrangement": {"opposite"},
            "surface": {"glossy"},
            "margin": {"entire"},
            "venation": {"pinnate"},
        },
        "keywords": ["黄杨", "小叶黄杨", "瓜子黄杨", "绿篱"],
        "confusables": [],
        "blurb": "常绿灌木，小枝四棱，叶小、对生、倒卵形、革质全缘；"
        "是小区绿篱与造型球最常用的植物。",
    },
    {
        "id": "ligustrum_lucidum",
        "cn": "女贞",
        "latin": "Ligustrum lucidum",
        "family": "木犀科",
        "aliases": ["大叶女贞", "冬青", "蜡树", "glossy privet", "Ligustrum"],
        "community": True,
        "park": True,
        "wild": False,
        "exotic": False,
        "traits": {
            "leaf_shape": {"ovate", "elliptic"},
            "arrangement": {"opposite"},
            "surface": {"glossy"},
            "margin": {"entire"},
            "venation": {"pinnate"},
            "flower_color": {"white"},
            "bloom": {"summer"},
            "fragrance": {"light"},
        },
        "keywords": ["女贞", "大叶女贞", "冬青", "圆锥花序"],
        "confusables": ["osmanthus_fragrans"],
        "blurb": "常绿乔木，叶对生、革质卵形、全缘光亮；夏季顶生白色圆锥花序，"
        "冬季结蓝黑果，常作行道树与绿篱。",
    },
    {
        "id": "loropetalum_chinense",
        "cn": "红花檵木",
        "latin": "Loropetalum chinense var. rubrum",
        "family": "金缕梅科",
        "aliases": ["红檵木", "红花继木", "檵木", "Loropetalum", "fringe flower"],
        "community": True,
        "park": True,
        "wild": False,
        "exotic": False,
        "traits": {
            "leaf_shape": {"ovate"},
            "arrangement": {"alternate"},
            "surface": {"hairy", "matte"},
            "margin": {"entire"},
            "venation": {"pinnate"},
            "leaf_color": {"purple", "green"},
            "flower_color": {"purple", "red", "pink"},
            "bloom": {"spring"},
        },
        "keywords": ["红花檵木", "红继木", "紫红色叶", "丝带花"],
        "confusables": [],
        "blurb": "常绿灌木，叶小、卵形、两面有星状毛，新叶与部分品种常年紫红；"
        "春季开紫红色带状花瓣，是色块绿篱主力。",
    },
    {
        "id": "jasminum_sambac",
        "cn": "茉莉",
        "latin": "Jasminum sambac",
        "family": "木犀科",
        "aliases": ["茉莉花", "茉莉花花", "Arabian jasmine", "Jasmine"],
        "community": True,
        "park": True,
        "wild": False,
        "exotic": False,
        "traits": {
            "leaf_shape": {"ovate", "elliptic"},
            "arrangement": {"opposite"},
            "surface": {"glossy"},
            "margin": {"entire"},
            "venation": {"pinnate"},
            "flower_color": {"white"},
            "bloom": {"summer", "all"},
            "fragrance": {"strong"},
        },
        "keywords": ["茉莉", "茉莉花茶", "白色浓香"],
        "confusables": [],
        "blurb": "常绿小灌木，叶对生、光亮卵形、全缘；花白色、重瓣或单瓣，"
        "夏夜浓香，常见于阳台与小区花境。",
    },
    {
        "id": "hibiscus_rosa_sinensis",
        "cn": "朱槿",
        "latin": "Hibiscus rosa-sinensis",
        "family": "锦葵科",
        "aliases": ["大红花", "扶桑", "佛桑", "中国蔷薇", "Chinese hibiscus", "Hibiscus"],
        "community": True,
        "park": True,
        "wild": False,
        "exotic": False,
        "traits": {
            "leaf_shape": {"ovate"},
            "arrangement": {"alternate"},
            "surface": {"glossy"},
            "margin": {"serrate"},
            "venation": {"palmate", "pinnate"},
            "flower_color": {"red", "pink", "yellow", "orange"},
            "bloom": {"summer", "all"},
            "fragrance": {"none"},
        },
        "keywords": ["朱槿", "扶桑", "大红花", "单体雄蕊"],
        "confusables": [],
        "blurb": "常绿灌木，叶阔卵形、边缘有粗齿；花大、花冠漏斗状，"
        "具突出的单体雄蕊柱，华南小区与公园极常见。",
    },
    {
        "id": "prunus_cerasifera",
        "cn": "紫叶李",
        "latin": "Prunus cerasifera 'Atropurpurea'",
        "family": "蔷薇科",
        "aliases": ["红叶李", "樱桃李", "purple-leaf plum", "紫叶李"],
        "community": True,
        "park": True,
        "wild": False,
        "exotic": False,
        "traits": {
            "leaf_shape": {"ovate", "elliptic"},
            "arrangement": {"alternate"},
            "surface": {"glossy", "matte"},
            "margin": {"serrate"},
            "venation": {"pinnate"},
            "leaf_color": {"purple", "red"},
            "flower_color": {"pink", "white"},
            "bloom": {"spring"},
        },
        "keywords": ["紫叶李", "红叶李", "紫叶", "春花"],
        "confusables": ["loropetalum_chinense"],
        "blurb": "落叶小乔木，叶片常年紫红色、卵形、有尖细锯齿；"
        "早春满树粉白小花，是小区常见色叶树。",
    },
    {
        "id": "ginkgo_biloba",
        "cn": "银杏",
        "latin": "Ginkgo biloba",
        "family": "银杏科",
        "aliases": ["白果", "公孙树", "鸭脚树", "Ginkgo", "maidenhair tree"],
        "community": True,
        "park": True,
        "wild": False,
        "exotic": False,
        "traits": {
            "leaf_shape": {"fan"},
            "arrangement": {"clustered", "alternate"},
            "surface": {"matte"},
            "margin": {"entire", "lobed"},
            "venation": {"dichotomous"},
            "leaf_color": {"green", "yellow"},
        },
        "keywords": ["银杏", "扇形叶", "二叉脉", "金秋黄叶", "白果"],
        "confusables": [],
        "blurb": "落叶乔木，叶扇形、具二叉状细脉，秋季金黄；"
        "公园与小区广泛栽培的活化石树种。",
    },
    {
        "id": "acer_palmatum",
        "cn": "鸡爪槭",
        "latin": "Acer palmatum",
        "family": "无患子科",
        "aliases": ["鸡爪枫", "日本红枫", "红枫", "Japanese maple"],
        "community": True,
        "park": True,
        "wild": False,
        "exotic": False,
        "traits": {
            "leaf_shape": {"palmate_lobed"},
            "arrangement": {"opposite"},
            "surface": {"glossy", "matte"},
            "margin": {"serrate"},
            "venation": {"palmate"},
            "leaf_color": {"green", "red", "purple", "orange"},
        },
        "keywords": ["鸡爪槭", "红枫", "掌状裂叶", "秋色叶"],
        "confusables": [],
        "blurb": "落叶小乔木，叶掌状 5–7 深裂、叶缘有尖锐重锯齿，"
        "春秋叶色红艳，是公园常用观叶树种。",
    },
    {
        "id": "hedera_nepalensis",
        "cn": "常春藤",
        "latin": "Hedera nepalensis",
        "family": "五加科",
        "aliases": ["常青藤", "尼泊尔常春藤", "Ivy", "Hedera"],
        "community": True,
        "park": True,
        "wild": True,
        "exotic": False,
        "traits": {
            "leaf_shape": {"heart", "palmate_lobed"},
            "arrangement": {"alternate"},
            "surface": {"glossy"},
            "margin": {"entire", "lobed"},
            "venation": {"palmate"},
        },
        "keywords": ["常春藤", "常青藤", "攀援", "藤本"],
        "confusables": [],
        "blurb": "常绿攀援藤本，营养枝上的叶多为三角状卵形或浅裂、革质光亮，"
        "常覆盖墙脚、假山与林下。",
    },
    {
        "id": "jacaranda_mimosifolia",
        "cn": "蓝花楹",
        "latin": "Jacaranda mimosifolia",
        "family": "紫葳科",
        "aliases": ["蓝雾树", "蓝花楹树", "Jacaranda", "Jacaranda mimosifolia"],
        "community": False,
        "park": True,
        "wild": False,
        "exotic": True,
        "traits": {
            "leaf_form": {"bipinnate"},
            "leaf_shape": {"linear", "ovate"},
            "arrangement": {"opposite", "alternate"},
            "surface": {"matte"},
            "margin": {"entire"},
            "flower_color": {"blue", "purple"},
            "bloom": {"spring", "summer"},
        },
        "keywords": ["蓝花楹", "蓝紫色花", "二回羽状复叶", "外来树种"],
        "confusables": [],
        "blurb": "外来落叶乔木，二回羽状复叶纤细如蕨，春末夏初满树蓝紫花；"
        "在华南城市公园可见，普通住宅小区绿化名录中通常没有。",
    },
    {
        "id": "ceanothus",
        "cn": "美洲茶",
        "latin": "Ceanothus",
        "family": "鼠李科",
        "aliases": ["加州丁香", "美洲茶属", "Ceanothus", "California lilac"],
        "community": False,
        "park": False,
        "wild": False,
        "exotic": True,
        "traits": {
            "leaf_shape": {"ovate", "elliptic"},
            "arrangement": {"alternate"},
            "surface": {"matte", "glossy"},
            "margin": {"serrate", "entire"},
            "venation": {"triplinerved", "pinnate"},
            "flower_color": {"blue", "purple"},
            "bloom": {"spring"},
        },
        "keywords": ["美洲茶", "加州丁香", "蓝色花序", "外来园艺种"],
        "confusables": [],
        "blurb": "北美引进的园艺灌木，密集蓝色花序，国内小区绿化基本不种植，"
        "属于典型的“模型敢给首位、本地名录没有”的外来候选。",
    },
    {
        "id": "protea_cynaroides",
        "cn": "帝王花",
        "latin": "Protea cynaroides",
        "family": "山龙眼科",
        "aliases": ["普蒂亚花", "国王花", "King protea", "Protea"],
        "community": False,
        "park": False,
        "wild": False,
        "exotic": True,
        "traits": {
            "leaf_shape": {"elliptic", "ovate"},
            "arrangement": {"alternate"},
            "surface": {"glossy"},
            "margin": {"entire"},
            "flower_color": {"pink", "red", "white"},
            "bloom": {"all", "winter", "spring"},
        },
        "keywords": ["帝王花", "普蒂亚", " exotic 切花", "山龙眼科"],
        "confusables": [],
        "blurb": "南非国花，大型矢车菊状花序、革质大叶，多作为高端切花出现，"
        "不可能是城市小区或公园的常驻植物。",
    },
]

SPECIES_BY_ID: Dict[str, Dict[str, Any]] = {sp["id"]: sp for sp in SPECIES}

# ---------------------------------------------------------------------------
# 名称归一化与别名索引
# ---------------------------------------------------------------------------

_PUNCT_RE = re.compile(r"[\s\-_·.,，。、；;:：()（）\[\]【】/\\'\"“”‘’]+")


def _norm_name(text: Any) -> str:
    """把物种名/名录条目归一化为可比较的字符串（去空白与标点、小写）。"""
    if text is None:
        return ""
    return _PUNCT_RE.sub("", str(text).lower())


_ALIAS_INDEX: Dict[str, str] = {}
for _sp in SPECIES:
    for _name in [_sp["cn"], _sp["latin"], *(_sp.get("aliases") or [])]:
        _ALIAS_INDEX[_norm_name(_name)] = _sp["id"]
# 中文名本身也以原文形式建索引（归一化后中文不变）。
for _sp in SPECIES:
    _ALIAS_INDEX[_norm_name(_sp["cn"])] = _sp["id"]


def resolve_species(name: Any) -> Optional[str]:
    """把任意来源的物种名（中/拉/英/别名）解析为知识库 id；无法解析返回 None。"""
    if name is None:
        return None
    if isinstance(name, dict):
        name = name.get("name") or name.get("cn") or name.get("species") or name.get("label")
    key = _norm_name(name)
    if not key:
        return None
    if key in SPECIES_BY_ID:
        return key
    hit = _ALIAS_INDEX.get(key)
    if hit:
        return hit
    # 包含匹配：处理“月季（红色）”“Rosa chinensis 'Old Blush'”一类带修饰的名字。
    # 中文别名长度至少 2 才参与，避免单字误命中；拉丁词按整词包含。
    for alias_key, sid in _ALIAS_INDEX.items():
        if len(alias_key) >= 2 and (alias_key in key or key in alias_key):
            return sid
    return None


# ---------------------------------------------------------------------------
# 特征词归一化（中文/英文自由文本 -> 规范 token）
# ---------------------------------------------------------------------------

# 每个维度一张“短语 -> 规范 token”表；扫描时按短语长度降序，保证“叶脉凹陷”
# 优先于“凹陷”之类的短词。
DIM_SYNONYMS: Dict[str, Dict[str, str]] = {
    "leaf_shape": {
        "掌状分裂": "palmate_lobed", "掌状深裂": "palmate_lobed", "掌状浅裂": "palmate_lobed",
        "掌状裂": "palmate_lobed", "掌状": "palmate_lobed", "palmate lobed": "palmate_lobed",
        "扇形": "fan", "扇状": "fan", "fan-shaped": "fan", "fan": "fan",
        "心形": "heart", "心脏形": "heart", "heart-shaped": "heart", "heart": "heart",
        "针形": "needle", "针状": "needle", "针叶": "needle", "needle": "needle",
        "披针形": "lanceolate", "披针": "lanceolate", "lanceolate": "lanceolate",
        "倒卵形": "obovate", "倒卵状": "obovate", "obovate": "obovate",
        "长椭圆形": "oblong", "长椭圆": "oblong", "长圆形": "oblong", "oblong": "oblong",
        "椭圆形": "elliptic", "椭圆状": "elliptic", "椭圆": "elliptic", "elliptic": "elliptic",
        "卵形": "ovate", "卵状": "ovate", "卵圆形": "ovate", "ovate": "ovate",
        "线形": "linear", "条形": "linear", "线状": "linear", "linear": "linear",
    },
    "leaf_form": {
        "二回羽状复叶": "bipinnate", "二回羽状": "bipinnate", "二回偶数羽状": "bipinnate",
        "bipinnate": "bipinnate", "twice-pinnate": "bipinnate",
        "掌状复叶": "palmate_compound", "palmate compound": "palmate_compound",
        "羽状复叶": "compound_pinnate", "奇数羽状复叶": "compound_pinnate",
        "偶数羽状复叶": "compound_pinnate", "pinnate compound": "compound_pinnate",
        "复叶": "compound_pinnate", "单叶": "simple", "simple leaf": "simple",
    },
    "arrangement": {
        "互生": "alternate", "互生叶": "alternate", "alternate": "alternate",
        "对生": "opposite", "对生叶": "opposite", "opposite": "opposite",
        "轮生": "whorled", "轮生叶": "whorled", "whorled": "whorled",
        "簇生": "clustered", "丛生": "clustered", "簇状": "clustered", "clustered": "clustered",
    },
    "surface": {
        "叶脉凹陷": "wrinkled", "叶面皱缩": "wrinkled", "叶片皱缩": "wrinkled",
        "皱缩": "wrinkled", "皱褶": "wrinkled", "皱纹": "wrinkled", "皱叶": "wrinkled",
        "wrinkled": "wrinkled", "rugose": "wrinkled", "rugose texture": "wrinkled",
        "星状毛": "hairy", "绒毛": "hairy", "柔毛": "hairy", "有毛": "hairy",
        "毛被": "hairy", "密毛": "hairy", "hairy": "hairy", "pubescent": "hairy",
        "革质": "glossy", "皮革质": "glossy", "蜡质": "glossy", "角质": "glossy",
        "有光泽": "glossy", "富有光泽": "glossy", "光亮": "glossy", "光泽": "glossy",
        "光滑": "glossy", "平滑": "glossy", "亮绿": "glossy", "glossy": "glossy",
        "shiny": "glossy", "leathery": "glossy",
        "哑光": "matte", "无光泽": "matte", "暗淡": "matte", "粗糙": "matte",
        "纸质": "matte", "matte": "matte",
    },
    "margin": {
        "重锯齿": "serrate", "尖锯齿": "serrate", "细锯齿": "serrate", "粗锯齿": "serrate",
        "锯齿状": "serrate", "锯齿": "serrate", "有锯齿": "serrate", "serrate": "serrate",
        "圆齿": "crenate", "钝齿": "crenate", "crenate": "crenate",
        "浅裂": "lobed", "深裂": "lobed", "分裂": "lobed", "裂片": "lobed",
        "掌状裂": "lobed", "lobed": "lobed",
        "全缘": "entire", "边缘光滑": "entire", "无锯齿": "entire", "entire": "entire",
    },
    "venation": {
        "离基三出脉": "triplinerved", "三出脉": "triplinerved", "基出三脉": "triplinerved",
        "triplinerved": "triplinerved",
        "叉状脉": "dichotomous", "二叉脉": "dichotomous", "二叉状": "dichotomous",
        "dichotomous": "dichotomous",
        "掌状脉": "palmate", "掌状网脉": "palmate", "palmate venation": "palmate",
        "羽状脉": "pinnate", "羽状网脉": "pinnate", "pinnate venation": "pinnate",
        "平行脉": "parallel", "parallel venation": "parallel",
    },
    "prickles": {
        "密生直刺": "dense_straight", "密刺": "dense_straight", "多直刺": "dense_straight",
        "直刺": "dense_straight", "刚毛状刺": "dense_straight", "dense prickles": "dense_straight",
        "皮刺少": "sparse_hooked", "刺少": "sparse_hooked", "稀疏钩刺": "sparse_hooked",
        "钩状刺": "sparse_hooked", "钩刺": "sparse_hooked", "sparse": "sparse_hooked",
        "无刺": "none", "没有刺": "none", "无皮刺": "none", "prickles absent": "none",
    },
    "aroma": {
        "樟脑香气": "camphor", "樟脑味": "camphor", "樟脑香": "camphor", "樟脑气味": "camphor",
        "camphor scent": "camphor", "camphor": "camphor",
        "芳香": "fragrant", "香气": "fragrant", "香味": "fragrant", "fragrant": "fragrant",
        "无气味": "none", "无香": "none", "无味": "none", "no scent": "none",
    },
    "flower_color": {
        "紫红色": "purple", "蓝紫色": "purple", "紫色": "purple", "紫": "purple",
        "purple": "purple", "violet": "purple",
        "蓝色": "blue", "天蓝": "blue", "蓝紫": "blue", "蓝": "blue", "blue": "blue",
        "金黄色": "yellow", "金黄": "yellow", "鹅黄": "yellow", "黄色": "yellow",
        "黄": "yellow", "yellow": "yellow", "golden": "yellow",
        "橙色": "orange", "橘红": "orange", "橙红": "orange", "橙": "orange", "orange": "orange",
        "大红色": "red", "朱红": "red", "大红": "red", "红色": "red", "红": "red",
        "red": "red", "crimson": "red",
        "粉红色": "pink", "粉色": "pink", "粉红": "pink", "粉": "pink", "pink": "pink",
        "白色": "white", "雪白": "white", "纯白": "white", "白": "white", "white": "white",
        "greenish white": "white",
        "绿色": "green", "淡绿": "green", "绿": "green", "green": "green",
    },
    "leaf_color": {
        "紫红色": "purple", "紫色": "purple", "紫叶": "purple", "紫红": "purple",
        "purple": "purple",
        "红色": "red", "红叶": "red", "红艳": "red", "红": "red", "red": "red",
        "橙色": "orange", "橙黄": "orange", "orange": "orange",
        "黄色": "yellow", "金黄": "yellow", "黄叶": "yellow", "yellow": "yellow",
        "绿色": "green", "深绿": "green", "翠绿": "green", "绿": "green", "green": "green",
    },
    "bloom": {
        "全年开花": "all", "四季开花": "all", "多季开花": "all", "花期长": "all",
        "常年开花": "all", "重复开花": "all", "四季": "all", "all year": "all", "repeat blooming": "all",
        "冬季": "winter", "冬天": "winter", "冬春": {"winter", "spring"}, "winter": "winter",
        "春季": "spring", "春天": "spring", "早春": "spring", "spring": "spring",
        "夏季": "summer", "夏天": "summer", "盛夏": "summer", "summer": "summer",
        "秋季": "autumn", "秋天": "autumn", "金秋": "autumn", "autumn": "autumn", "fall": "autumn",
    },
    "fragrance": {
        "浓香": "strong", "浓郁": "strong", "香气浓郁": "strong", "芳香扑鼻": "strong",
        "strong fragrance": "strong", "strong scent": "strong",
        "淡香": "light", "清香": "light", "微香": "light", "略带香气": "light",
        "light fragrance": "light", "mild scent": "light",
        "无香": "none", "无气味": "none", "没有香味": "none", "no fragrance": "none",
    },
}

_LEAFLET_NUM_RE = re.compile(r"(\d{1,2})\s*[-–~～至到]\s*(\d{1,2})")
_LEAFLET_SINGLE_RE = re.compile(r"(\d{1,2})\s*枚")


def _scan_dim_tokens(text: str, dim: str) -> set:
    """从自由文本中扫描某维度的规范 token。

    采用跨度感知的最长匹配：收集所有命中短语的区间后，丢弃被更长命中区间
    完全包含的短命中，避免“无光泽”里的“光泽”误判为 glossy、“紫红色”里
    的“红”覆盖“紫红”这类子串/否定问题。
    """
    table = DIM_SYNONYMS.get(dim)
    if not table or not text:
        return set()
    lowered = text.lower()
    matches: List[Tuple[int, int, Any]] = []
    for phrase, token in table.items():
        needle = phrase.lower() if phrase.isascii() else phrase
        hay = lowered if phrase.isascii() else text
        start = 0
        while True:
            idx = hay.find(needle, start)
            if idx < 0:
                break
            matches.append((idx, idx + len(phrase), token))
            start = idx + max(1, len(phrase))

    # 长区间优先；若一个命中区间已被某个更长的保留区间包含，则丢弃。
    kept: List[Tuple[int, int, Any]] = []
    for s, e, token in sorted(matches, key=lambda m: (-(m[1] - m[0]), m[0])):
        contained = any(ks <= s and e <= ke and (ke - ks) > (e - s)
                        for ks, ke, _kt in kept)
        if not contained:
            kept.append((s, e, token))

    found: set = set()
    for _s, _e, token in kept:
        if isinstance(token, set):
            found.update(token)
        else:
            found.add(token)
    return found


def _as_token_set(raw: Any, dim: str) -> set:
    """把结构化特征值（str/list/tuple/set）归一为某维度的 token 集合。"""
    if raw is None:
        return set()
    if isinstance(raw, (list, tuple, set)):
        out: set = set()
        for item in raw:
            out |= _as_token_set(item, dim)
        return out
    if isinstance(raw, dict):
        out = set()
        for v in raw.values():
            out |= _as_token_set(v, dim)
        return out
    text = str(raw)
    tokens = _scan_dim_tokens(text, dim)
    # 结构化值可能本身就是规范 token（如 "glossy"）；同义词表中个别短语的值
    # 是多 token 集合（如 bloom 的“冬春”），这里拍平后再建合法值集合。
    valid: set = set()
    for token in DIM_SYNONYMS.get(dim, {}).values():
        if isinstance(token, set):
            valid |= {t for t in token if isinstance(t, str)}
        elif isinstance(token, str):
            valid.add(token)
    for piece in re.split(r"[,，、;；/|\s]+", text.strip()):
        if piece in valid:
            tokens.add(piece)
        elif piece.lower() in valid:
            tokens.add(piece.lower())
    return tokens


def _extract_leaflets(raw: Any, free_text: str) -> Optional[Tuple[int, int]]:
    """提取小叶数量区间，如 3、[3,5]、"3-5"、"小叶3–5枚"。"""
    candidates: List[Any] = []
    if raw is not None:
        candidates.append(raw)
    if free_text:
        candidates.append(free_text)
    for value in candidates:
        if isinstance(value, (list, tuple)) and value:
            nums: List[int] = []
            for x in value:
                if isinstance(x, bool):
                    continue
                if isinstance(x, (int, float)):
                    nums.append(int(x))
                elif isinstance(x, str) and x.strip().isdigit():
                    nums.append(int(x.strip()))
            if nums:
                return min(nums), max(nums)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            n = int(value)
            return n, n
        text = str(value)
        m = _LEAFLET_NUM_RE.search(text)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            return min(a, b), max(a, b)
        m = _LEAFLET_SINGLE_RE.search(text)
        if m:
            n = int(m.group(1))
            return n, n
        for piece in re.split(r"[,，、;；/|\s]+", text.strip()):
            if piece.isdigit() and 1 <= int(piece) <= 30:
                n = int(piece)
                return n, n
    return None


# ---------------------------------------------------------------------------
# 通用记录取值工具（容忍多种字段命名 / 嵌套 context）
# ---------------------------------------------------------------------------

_RECORD_ALIASES: Dict[str, Tuple[str, ...]] = {
    "id": ("id", "record_id", "photo_id", "image_id", "item_id", "uuid", "key", "uid"),
    "subject_id": ("subject_id", "plant_id", "cluster_id", "group_id", "series_id",
                   "plant_group", "subject", "series", "photo_group", "same_plant_as"),
    "location": ("location", "place", "site", "scene", "venue", "where", "region"),
    "catalog": ("community_plants", "local_plants", "site_plants", "plant_catalog",
                 "local_catalog", "catalog", "known_species", "planted_species",
                 "community_species", "nearby_plants", "greenery", "community_greening"),
    "time": ("time_of_day", "time", "shot_time", "capture_time", "hour", "period",
             "when", "timestamp", "taken_at", "shot_at"),
    "lighting": ("lighting", "light_condition", "illumination", "light", "exposure",
                 "lighting_condition", "light_state"),
    "backlit": ("backlit", "is_backlit", "backlight", "is_backlight", "back_lit"),
    "online": ("online", "is_online", "network", "connectivity", "has_network",
               "net_state", "internet", "network_status"),
    "offline": ("offline", "is_offline", "offline_mode", "airplane", "airplane_mode"),
    "organ": ("organ", "plant_part", "shoot_part", "part", "target_organ"),
    "traits": ("traits", "morphology", "plant_traits", "features", "attrs",
               "attributes", "morph", "character"),
    "raw_candidates": ("candidates", "raw_candidates", "predictions", "model_predictions",
                       "suggestions", "matches", "rankings", "topk", "raw_results",
                       "model_output", "vision_candidates", "recognition_candidates"),
    "guess": ("guess", "raw_label", "model_label", "predicted_label", "label_name",
              "species_guess", "recognition", "top_prediction", "model_guess"),
    "image": ("image", "photo", "picture", "img", "image_path", "photo_path", "path",
              "file", "file_path", "image_file", "uri", "image_url", "url", "src"),
    "image_bytes": ("image_bytes", "img_bytes", "photo_bytes", "raw_bytes", "image_data",
                    "data", "bytes", "image_base64", "base64"),
    "data_url": ("data_url", "image_data_url", "data_uri", "image_uri"),
    "text": ("description", "desc", "caption", "notes", "note", "observed", "observation",
             "text", "prompt", "hint", "detail", "details", "remark", "remarks"),
    "destination": ("destination", "output_path", "out_path", "save_to"),
}

_NESTED_KEYS = ("context", "meta", "metadata", "info", "env", "environment_info")


def _deep_get(record: Dict[str, Any], key: str) -> Any:
    """按别名在记录顶层与常见嵌套 context 中取值（不修改记录）。"""
    for alias in _RECORD_ALIASES.get(key, (key,)):
        if alias in record and record[alias] is not None:
            return record[alias]
    for nested in _NESTED_KEYS:
        node = record.get(nested)
        if isinstance(node, dict):
            for alias in _RECORD_ALIASES.get(key, (key,)):
                if alias in node and node[alias] is not None:
                    return node[alias]
    return None


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return value != 0
    s = str(value).strip().lower()
    return s in {"1", "true", "yes", "y", "on", "是", "有", "真", "开"}


def _is_offline_signal(record: Dict[str, Any], opts: Dict[str, Any],
                       location: str, network_value: Any, offline_value: Any) -> bool:
    if _truthy(opts.get("offline")) or _truthy(opts.get("local_only")) or _truthy(opts.get("on_device")):
        return True
    if _truthy(offline_value):
        return True
    if network_value is not None:
        s = str(network_value).strip().lower()
        if s in {"offline", "none", "no", "disconnected", "airplane", "断网", "无网",
                 "没有网络", "离线", "无网络", "no-network", "not_connected"}:
            return True
        if s in {"online", "wifi", "wi-fi", "4g", "5g", "ethernet", "connected",
                 "有网", "在线", "正常"}:
            return False
    if _truthy(_deep_get(record, "online")) is False and "online" in record:
        # 显式 online=False（别名表会把 False 原样返回，因为我们只跳过 None）。
        return True
    if location:
        if re.search(r"山|岭|沟|野|林|mountain|hill|forest|trail|wild|countryside", location, re.I):
            # 山里场景且没有任何明确联网证据 → 按离线处理（题面场景）。
            if network_value is None and not _truthy(_deep_get(record, "online")):
                return True
    return False


_MORNING_RE = re.compile(r"morning|\bam\b|early|dawn|早上|早晨|清晨|上午|破晓|晨光", re.I)
_NOON_RE = re.compile(r"noon|midday|mid-day|正午|中午|晌午|午间", re.I)
_EVENING_RE = re.compile(r"evening|dusk|sunset|傍晚|黄昏|晚上|晚间|日落|入夜", re.I)
_CLOCK_RE = re.compile(r"(?:^|[T\s])(\d{1,2}):(\d{2})")
_HOUR_CN_RE = re.compile(r"(\d{1,2})\s*[点时]")
_EPOCH_RE = re.compile(r"^\s*(\d{10})(?:\d{3})?\s*$")


def _hour_to_tod(hour: int) -> str:
    if 5 <= hour < 10:
        return "morning"
    if 10 <= hour < 15:
        return "noon"
    if 15 <= hour < 17:
        return "afternoon"
    return "evening"


def _parse_time_of_day(value: Any) -> str:
    if value is None:
        return "unknown"
    s = str(value).strip()
    if not s:
        return "unknown"
    # 1) 明确的 HH:MM（ISO 时间戳、带空格的时间）优先，避免把日期里的
    #    11/12/13 或月份误判成中午。
    m = _CLOCK_RE.search(s)
    if m:
        hour = int(m.group(1))
        if 0 <= hour <= 23:
            return _hour_to_tod(hour)
    # 2) Unix 时间戳（秒或毫秒）。
    m = _EPOCH_RE.match(s)
    if m:
        try:
            import datetime
            return _hour_to_tod(datetime.datetime.fromtimestamp(int(m.group(1))).hour)
        except Exception:
            pass
    # 3) 中文/英文时段关键词。
    if _NOON_RE.search(s):
        return "noon"
    if _MORNING_RE.search(s):
        return "morning"
    if _EVENING_RE.search(s):
        return "evening"
    # 4) “8点 / 12时”这类带单位的小时；纯数字按小时处理（0–23）。
    m = _HOUR_CN_RE.search(s)
    if m:
        hour = int(m.group(1))
        if 0 <= hour <= 23:
            return _hour_to_tod(hour)
    if s.isdigit():
        hour = int(s)
        if 0 <= hour <= 23:
            return _hour_to_tod(hour)
    return "unknown"


_BACKLIT_RE = re.compile(r"back\s?lit|backlight|back-light|逆光|背光|强背光|against.?light", re.I)
_HARSH_RE = re.compile(r"harsh|strong\s?light|hard\s?light|正午|强光|顶光|直射", re.I)
_WARM_RE = re.compile(r"warm|golden|gold hour|暖光|暖色|金黄|夕照|晨光", re.I)
_OVERCAST_RE = re.compile(r"overcast|cloudy|阴天|多云|散射|柔光|漫射", re.I)
_FRONT_RE = re.compile(r"front.?lit|front light|顺光|正面光", re.I)
_SIDE_RE = re.compile(r"side.?lit|侧光|侧面光", re.I)


def _parse_lighting(value: Any) -> str:
    if value is None:
        return "unknown"
    s = str(value)
    if _BACKLIT_RE.search(s):
        return "backlit"
    if _OVERCAST_RE.search(s):
        return "overcast"
    if _FRONT_RE.search(s):
        return "front"
    if _SIDE_RE.search(s):
        return "side"
    if _HARSH_RE.search(s):
        return "harsh"
    if _WARM_RE.search(s):
        return "warm"
    low = s.lower()
    if low in {"neutral", "normal", "auto", "正常", "自然光"}:
        return "neutral"
    return "unknown"


def _parse_catalog(value: Any) -> Tuple[set, set]:
    """解析本地种植名录 -> (species_id 集合, 归一化名称字符串集合)。"""
    ids: set = set()
    names: set = set()
    if value is None:
        return ids, names
    if isinstance(value, str):
        pieces = re.split(r"[,，、;；\n\r\t]+|和|与|以及", value)
        items = [p.strip() for p in pieces if p and p.strip()]
    elif isinstance(value, (list, tuple, set)):
        items = list(value)
    elif isinstance(value, dict):
        # 形如 {"香樟": {"count": 12}, ...} 或 {"plants": [...]}。
        if any(k in value for k in ("plants", "species", "items", "list")):
            return _parse_catalog(value.get("plants") or value.get("species")
                                  or value.get("items") or value.get("list"))
        items = list(value.keys())
    else:
        items = [value]
    for item in items:
        if isinstance(item, dict):
            name = item.get("name") or item.get("cn") or item.get("species") or item.get("id")
        else:
            name = item
        if name is None:
            continue
        norm = _norm_name(name)
        if norm:
            names.add(norm)
        sid = resolve_species(name)
        if sid:
            ids.add(sid)
    return ids, names


# ---------------------------------------------------------------------------
# 图像分析（PIL 可选；不可用时退化为纯元数据/特征通道）
# ---------------------------------------------------------------------------

_IMAGE_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_IMAGE_CACHE_LOCK = None  # 单线程管线，保留占位以表明无锁设计


def _image_cache_get(key: str) -> Optional[Dict[str, Any]]:
    if key in _IMAGE_CACHE:
        _IMAGE_CACHE.move_to_end(key)
        return _IMAGE_CACHE[key]
    return None


def _image_cache_put(key: str, value: Dict[str, Any]) -> None:
    _IMAGE_CACHE[key] = value
    _IMAGE_CACHE.move_to_end(key)
    while len(_IMAGE_CACHE) > MAX_IMAGE_CACHE:
        _IMAGE_CACHE.popitem(last=False)


def _content_key_for_path(path: Path) -> str:
    try:
        st = path.stat()
        return f"path:{path.resolve()}:{st.st_mtime_ns}:{st.st_size}"
    except OSError:
        return f"path:{path}"


def _decode_image(record: Dict[str, Any]) -> Tuple[Optional[Any], Optional[str], str]:
    """返回 (PIL.Image 缩略图(RGB), cache_key, error_code)。

    PIL 仅在记录确实携带图片时才延迟导入：无图片的纯特征/文本记录在没有
    安装 Pillow 的环境里也不会产生 IMAGE_UNAVAILABLE 噪音。
    """
    path_value = _deep_get(record, "image")
    bytes_value = _deep_get(record, "image_bytes")
    data_url = _deep_get(record, "data_url")

    # image 字段可能是 {"path": ...} / {"bytes": ...} 结构。
    if isinstance(path_value, dict):
        if path_value.get("bytes") is not None:
            bytes_value = path_value["bytes"]
        elif path_value.get("data_url"):
            data_url = path_value["data_url"]
        elif path_value.get("path") or path_value.get("file") or path_value.get("src"):
            path_value = path_value.get("path") or path_value.get("file") or path_value.get("src")
        else:
            path_value = None

    raw_bytes: Optional[bytes] = None
    cache_key: Optional[str] = None

    if isinstance(bytes_value, str):
        # base64 字符串
        try:
            import base64
            raw_bytes = base64.b64decode(bytes_value)
        except Exception:
            raw_bytes = None
    elif isinstance(bytes_value, (bytes, bytearray)):
        raw_bytes = bytes(bytes_value)
    elif isinstance(data_url, str) and "," in data_url:
        try:
            import base64
            raw_bytes = base64.b64decode(data_url.split(",", 1)[1])
        except Exception:
            raw_bytes = None

    has_source = raw_bytes is not None or path_value is not None
    if not has_source:
        return None, None, "NO_IMAGE"

    try:
        from PIL import Image, ImageOps  # 延迟导入：探针热路径与无 PIL 环境不受影响
    except Exception:
        return None, cache_key, "PIL_UNAVAILABLE"

    if raw_bytes is not None:
        cache_key = "bytes:" + hashlib.sha256(raw_bytes).hexdigest()[:32]
        cached = _image_cache_get(cache_key)
        if cached is not None and cached.get("_thumb") is not None:
            return cached["_thumb"], cache_key, None
        try:
            im = Image.open(io.BytesIO(raw_bytes))
            im = ImageOps.exif_transpose(im)
            im = im.convert("RGB")
            im.thumbnail((128, 128))
            return im, cache_key, None
        except Exception:
            return None, cache_key, "UNSUPPORTED_IMAGE"

    if path_value is not None:
        p = Path(str(path_value)).expanduser()
        cache_key = _content_key_for_path(p)
        cached = _image_cache_get(cache_key)
        if cached is not None and cached.get("_thumb") is not None:
            return cached["_thumb"], cache_key, None
        if not p.exists():
            return None, cache_key, "SOURCE_NOT_FOUND"
        try:
            im = Image.open(p)
            try:
                im.draft("RGB", (128, 128))  # JPEG 快速降采样，降低大图解码开销
            except Exception:
                pass
            im = ImageOps.exif_transpose(im)
            im = im.convert("RGB")
            im.thumbnail((128, 128))
            return im, cache_key, None
        except Exception:
            return None, cache_key, "UNSUPPORTED_IMAGE"

    return None, None, "NO_IMAGE"


def _dhash(im: Any, size: int = 8) -> Optional[int]:
    try:
        from PIL import Image
        g = im.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR)
        px = list(g.getdata())
        bits = 0
        idx = 0
        for row in range(size):
            base = row * (size + 1)
            for col in range(size):
                if px[base + col] < px[base + col + 1]:
                    bits |= 1 << idx
                idx += 1
        return bits
    except Exception:
        return None


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def analyze_image(record: Dict[str, Any], lightweight: bool = False) -> Dict[str, Any]:
    """对照片做轻量、有界的质量/光照分析；只在需要时解码，缩略图<=128px。

    ``lightweight=True``（fast/low_power 选项）时跳过边缘密度与主色统计等
    额外像素遍历，只保留曝光/逆光判定所需的灰度统计。
    """
    analysis: Dict[str, Any] = {
        "available": False, "error": None, "width": None, "height": None,
        "mean_luma": None, "contrast": None, "border_luma": None, "center_luma": None,
        "overexposed_ratio": None, "underexposed_ratio": None,
        "backlit": False, "backlit_reason": None, "warmth": None,
        "dominant_colors": [], "edge_density": None, "texture_hint": None,
        "dhash": None, "actions": [], "hints": {},
    }
    im, key, err = _decode_image(record)
    if im is None:
        analysis["error"] = err or "NO_IMAGE"
        return analysis
    analysis["available"] = True
    analysis["width"], analysis["height"] = im.size
    analysis["dhash"] = _dhash(im)

    gray = im.convert("L")
    w, h = gray.size
    px = list(gray.getdata())
    n = len(px) or 1
    mean = sum(px) / n
    var = sum((v - mean) ** 2 for v in px) / n
    contrast = var ** 0.5
    analysis["mean_luma"] = round(mean, 1)
    analysis["contrast"] = round(contrast, 1)

    # 边框环（背光时天空/亮背景）与中心主体区域的亮度对比。
    border_vals: List[int] = []
    center_vals: List[int] = []
    ring = max(2, min(w, h) // 8)
    for y in range(h):
        for x in range(w):
            v = px[y * w + x]
            if x < ring or x >= w - ring or y < ring or y >= h - ring:
                border_vals.append(v)
            elif ring * 2 <= x < w - ring * 2 and ring * 2 <= y < h - ring * 2:
                center_vals.append(v)
    border_mean = sum(border_vals) / len(border_vals) if border_vals else mean
    center_mean = sum(center_vals) / len(center_vals) if center_vals else mean
    analysis["border_luma"] = round(border_mean, 1)
    analysis["center_luma"] = round(center_mean, 1)
    analysis["overexposed_ratio"] = round(sum(1 for v in px if v > 240) / n, 3)
    analysis["underexposed_ratio"] = round(sum(1 for v in px if v < 60) / n, 3)

    backlit = False
    reason = None
    if border_mean - center_mean >= 45 and border_mean >= 170 and center_mean <= 150:
        backlit, reason = True, "亮背景/暗主体的边框-中心亮度差"
    elif analysis["overexposed_ratio"] >= 0.22 and analysis["underexposed_ratio"] >= 0.12:
        backlit, reason = True, "高光溢出与暗部并存"
    analysis["backlit"] = backlit
    analysis["backlit_reason"] = reason

    # 简单灰度世界色温估计（R-B 均值差），用于光照归一化提示。
    try:
        rgb = im.convert("RGB")
        rpx = list(rgb.getdata())
        rn = len(rpx) or 1
        mr = sum(p[0] for p in rpx) / rn
        mb = sum(p[2] for p in rpx) / rn
        analysis["warmth"] = round(mr - mb, 1)
        if not lightweight:
            # 主导色（量化到 8 级），仅作为花色弱提示；轻量模式跳过。
            buckets: Dict[Tuple[int, int, int], int] = {}
            for r, g, b in rpx[::7]:
                keyc = (r // 48 * 48, g // 48 * 48, b // 48 * 48)
                buckets[keyc] = buckets.get(keyc, 0) + 1
            top = sorted(buckets.items(), key=lambda kv: kv[1], reverse=True)[:3]
            analysis["dominant_colors"] = [[list(c), cnt] for c, cnt in top]
    except Exception:
        pass

    # 边缘密度 -> 叶面质地弱提示（皱叶/锯齿/复杂纹理边缘更多）；轻量模式跳过。
    if not lightweight:
        try:
            edges = 0
            step = 2
            for y in range(0, h - 1, step):
                for x in range(0, w - 1, step):
                    i = y * w + x
                    if abs(px[i] - px[i + 1]) + abs(px[i] - px[i + w]) > 90:
                        edges += 1
            sampled = max(1, ((h - 1) // step) * ((w - 1) // step))
            density = edges / sampled
            analysis["edge_density"] = round(density, 3)
            if density > 0.34:
                analysis["texture_hint"] = "wrinkled"
                analysis["hints"]["surface"] = {"wrinkled"}
            elif density < 0.12:
                analysis["hints"]["surface"] = {"glossy", "matte"}
        except Exception:
            pass

    if backlit:
        analysis["actions"].append("backlight_detect")
        analysis["actions"].append("shadow_lift_gamma")
        analysis["actions"].append("autocontrast_normalize")
    if abs(analysis.get("warmth") or 0) > 18:
        analysis["actions"].append("color_constancy")
    analysis["actions"].append("thumbnail_analysis")

    # 缓存分析结果（含缩略图对象本身，供同路径重复识别复用）。
    if key:
        cached_entry = dict(analysis)
        cached_entry["_thumb"] = im
        _image_cache_put(key, cached_entry)
    return analysis


# ---------------------------------------------------------------------------
# 选项归一化
# ---------------------------------------------------------------------------

_OPTION_CATALOG_KEYS = (
    "community_plants", "local_plants", "site_plants", "plant_catalog", "local_catalog",
    "catalog", "known_species", "planted_species", "community_species", "nearby_plants",
)


def _normalize_options(options: Any) -> Dict[str, Any]:
    opts: Dict[str, Any] = {
        "offline": False, "local_only": False, "prefer_local": True,
        "subject_consistency": True, "top_k": TOP_K, "enhance": True,
        "fast": False, "low_power": False, "catalog_value": None,
        "location": None,
    }
    if not isinstance(options, dict):
        return opts
    for bool_key in ("offline", "local_only", "on_device", "prefer_local",
                     "subject_consistency", "enhance", "fast", "low_power"):
        if bool_key in options and options[bool_key] is not None:
            opts[bool_key] = _truthy(options[bool_key])
    if "top_k" in options:
        try:
            opts["top_k"] = max(1, min(8, int(options["top_k"])))
        except (TypeError, ValueError):
            opts["top_k"] = TOP_K
    if "location" in options:
        opts["location"] = options["location"]
    for key in _OPTION_CATALOG_KEYS:
        if key in options and options[key] is not None:
            opts["catalog_value"] = options[key]
            break
    return opts


# ---------------------------------------------------------------------------
# 证据提取
# ---------------------------------------------------------------------------

def _build_evidence(record: Dict[str, Any], image_info: Dict[str, Any]) -> Dict[str, Any]:
    """把记录中所有形态/文本/图像线索汇总为 {dim: set(tokens)} 与小叶区间。"""
    ev: Dict[str, set] = {dim: set() for dim in DIM_SYNONYMS}
    free_text_parts: List[str] = []

    text_value = _deep_get(record, "text")
    if isinstance(text_value, (list, tuple)):
        free_text_parts.extend(str(t) for t in text_value if t is not None)
    elif text_value is not None:
        free_text_parts.append(str(text_value))

    # 结构化 traits 容器。
    traits = _deep_get(record, "traits")
    trait_sources: List[Dict[str, Any]] = []
    if isinstance(traits, dict):
        trait_sources.append(traits)
    elif isinstance(traits, str):
        free_text_parts.append(traits)
    elif isinstance(traits, (list, tuple)):
        # 自然形态的特征列表，如 ["卵形", "互生", "革质光亮", "离基三出脉"]：
        # 逐项作为自由文本扫描。
        free_text_parts.extend(str(t) for t in traits if t is not None)
    # 顶层直接给出的形态字段（leaf_surface / leaf_margin ...）。
    top_trait_keys = {
        "leaf_shape", "leaf_form", "arrangement", "surface", "leaf_surface",
        "margin", "leaf_margin", "venation", "vein", "prickles", "thorns",
        "aroma", "smell", "scent", "flower_color", "flower_colour", "color",
        "colour", "leaf_color", "leaf_colour", "bloom", "bloom_season",
        "flowering_season", "season", "fragrance", "leaflets", "leaflet_count",
        "leaflet_number", "leaflet_range", "小叶数", "小叶", "叶缘", "叶面",
        "叶形", "叶序", "叶脉", "皮刺", "花色", "花期",
    }
    top_traits = {k: record[k] for k in top_trait_keys if k in record and record[k] is not None}
    # 嵌套 context 里的形态字段也并入。
    for nested in _NESTED_KEYS:
        node = record.get(nested)
        if isinstance(node, dict):
            for k, v in node.items():
                if k in top_trait_keys and v is not None:
                    top_traits.setdefault(k, v)
    if top_traits:
        trait_sources.append(top_traits)

    # 维度字段名 -> 规范维度。
    field_dim = {
        "leaf_shape": "leaf_shape", "叶形": "leaf_shape", "leaf_shape_text": "leaf_shape",
        "leaf_form": "leaf_form", "复叶": "leaf_form",
        "arrangement": "arrangement", "叶序": "arrangement", "phyllotaxy": "arrangement",
        "surface": "surface", "leaf_surface": "surface", "叶面": "surface", "叶表面": "surface",
        "margin": "margin", "leaf_margin": "margin", "叶缘": "margin", "叶边缘": "margin",
        "venation": "venation", "vein": "venation", "叶脉": "venation",
        "prickles": "prickles", "thorns": "prickles", "皮刺": "prickles", "刺": "prickles",
        "aroma": "aroma", "smell": "aroma", "气味": "aroma", "香气类型": "aroma",
        "flower_color": "flower_color", "flower_colour": "flower_color", "花色": "flower_color",
        "color": "flower_color", "colour": "flower_color", "花颜色": "flower_color",
        "leaf_color": "leaf_color", "leaf_colour": "leaf_color", "叶色": "leaf_color",
        "bloom": "bloom", "bloom_season": "bloom", "flowering_season": "bloom",
        "season": "bloom", "花期": "bloom", "开花季节": "bloom",
        "fragrance": "fragrance", "花香": "fragrance",
    }

    leaflet_raw = None
    for src in trait_sources:
        for field, dim in field_dim.items():
            if field in src and src[field] is not None:
                ev[dim] |= _as_token_set(src[field], dim)
                if dim in ("flower_color", "leaf_color"):
                    free_text_parts.append(str(src[field]))
        for lf in ("leaflets", "leaflet_count", "leaflet_number", "leaflet_range", "小叶数", "小叶"):
            if lf in src and src[lf] is not None:
                leaflet_raw = src[lf]

    # 自由文本扫描所有维度（描述里常直接写“小叶3-5枚，叶面光亮”）。
    free_text = " ".join(free_text_parts)
    for dim in DIM_SYNONYMS:
        ev[dim] |= _scan_dim_tokens(free_text, dim)

    leaflets = _extract_leaflets(leaflet_raw, free_text)
    ev["leaflets_range"] = leaflets  # type: ignore[assignment]

    # 图像弱提示合并（权重在评分时通过 soft 集合降级）。
    soft_dims: set = set()
    for dim, tokens in (image_info.get("hints") or {}).items():
        if dim in ev:
            ev[dim] |= set(tokens)
            soft_dims.add(dim)
    if image_info.get("dominant_colors"):
        # 若画面中高饱和彩色占主导，把主色作为花色弱提示。
        for colors, _cnt in image_info["dominant_colors"][:2]:
            r, g, b = colors
            if max(r, g, b) - min(r, g, b) > 60 and max(r, g, b) > 120:
                token = _color_token_from_rgb(r, g, b)
                if token:
                    ev["flower_color"].add(token)
                    soft_dims.add("flower_color")
    ev["_soft_dims"] = soft_dims  # type: ignore[assignment]
    ev["_free_text"] = free_text  # type: ignore[assignment]
    return ev


def _color_token_from_rgb(r: int, g: int, b: int) -> Optional[str]:
    if r >= 180 and g < 130 and b < 130:
        return "red"
    if r >= 200 and g < 170 and b >= 120:
        return "pink"
    if r >= 180 and g >= 150 and b < 110:
        return "yellow"
    if r >= 150 and g >= 110 and b < 100:
        return "orange"
    if b >= 130 and r < 150 and g < 170:
        return "blue"
    if r >= 120 and b >= 120 and g < 120:
        return "purple"
    if g >= 120 and r < 150 and b < 150:
        return "green"
    return None


# ---------------------------------------------------------------------------
# 上下文（时间/光照/联网/名录）
# ---------------------------------------------------------------------------

def _build_context(record: Dict[str, Any], opts: Dict[str, Any],
                   image_info: Dict[str, Any]) -> Dict[str, Any]:
    location = _deep_get(record, "location")
    if location is None:
        location = opts.get("location")
    location_s = str(location or "")

    time_value = _deep_get(record, "time")
    tod = _parse_time_of_day(time_value)

    lighting_value = _deep_get(record, "lighting")
    lighting = _parse_lighting(lighting_value)
    explicit_backlit = _truthy(_deep_get(record, "backlit"))
    image_backlit = bool(image_info.get("backlit"))
    backlit = explicit_backlit or image_backlit or lighting == "backlit"
    if backlit and lighting not in ("backlit",):
        lighting = "backlit"

    network_value = _deep_get(record, "online")
    offline_value = _deep_get(record, "offline")
    offline = _is_offline_signal(record, opts, location_s, network_value, offline_value)

    # 名录：选项级与记录级合并。
    cat_ids, cat_names = _parse_catalog(opts.get("catalog_value"))
    rec_cat = _deep_get(record, "catalog")
    if rec_cat is not None:
        ids2, names2 = _parse_catalog(rec_cat)
        cat_ids |= ids2
        cat_names |= names2
    catalog_label = "本地绿化名录" if (cat_ids or cat_names) else "内置城市常见绿化名录"

    color_degraded = backlit or lighting in {"morning", "noon", "harsh", "warm"} or tod in {"morning", "noon"}
    return {
        "location": location_s,
        "time_of_day": tod,
        "lighting": lighting,
        "backlit": backlit,
        "offline": offline,
        "catalog_ids": cat_ids,
        "catalog_names": cat_names,
        "catalog_label": catalog_label,
        "has_catalog": bool(cat_ids or cat_names),
        "color_degraded": color_degraded,
        "location_tokens": _location_tokens(location_s),
    }


def _location_tokens(location: str) -> set:
    toks: set = set()
    if re.search(r"公园|park|园", location, re.I):
        toks.add("park")
    if re.search(r"小区|社区| residential|community|compound|家园|花园小区", location, re.I):
        toks.add("community")
    if re.search(r"山|mountain|hill|forest|林|野|trail", location, re.I):
        toks.add("mountain")
    return toks


def _in_catalog(sp: Dict[str, Any], ctx: Dict[str, Any]) -> bool:
    if sp["id"] in ctx["catalog_ids"]:
        return True
    names = ctx["catalog_names"]
    if not names:
        return False
    candidates = [_norm_name(sp["cn"]), _norm_name(sp["latin"])]
    candidates += [_norm_name(a) for a in sp.get("aliases") or []]
    return any(c and c in names for c in candidates)


def _context_prior(sp: Dict[str, Any], ctx: Dict[str, Any]) -> float:
    """本地/区域常见度先验，取值 0..1。"""
    prior = 0.35
    loc = ctx["location_tokens"]
    if _in_catalog(sp, ctx):
        prior += 0.45
    elif ctx["has_catalog"]:
        # 名录非空但该物种不在其中：外来候选得不到本地加成。
        prior -= 0.10
    if "community" in loc and sp.get("community"):
        prior += 0.12
    if "park" in loc and sp.get("park"):
        prior += 0.10
    if "mountain" in loc and sp.get("wild"):
        prior += 0.15
    # 没有显式地点时，内置城市常见种给温和的通用先验。
    if not loc:
        if sp.get("community") or sp.get("park"):
            prior += 0.10
    if sp.get("exotic") and not _in_catalog(sp, ctx):
        prior -= 0.10
    return max(0.05, min(1.0, prior))


# ---------------------------------------------------------------------------
# 形态学评分
# ---------------------------------------------------------------------------

def _trait_score(sp: Dict[str, Any], ev: Dict[str, Any], ctx: Dict[str, Any]) -> Tuple[Optional[float], List[str], List[str]]:
    """证据加权一致率：命中的证据权重 / 该记录全部形态证据权重。

    与旧的“只在物种约束的维度内算命中率”不同，记录给出而物种档案未建模的
    维度也计入分母——这样仅凭“卵形/互生/革质”这类通用特征不会让一个只在
    4 个通用维度上碰巧全中的物种盖过携带小叶数/皮刺/脉序等鉴别特征的真种。
    """
    profile = sp.get("traits") or {}
    soft = ev.get("_soft_dims") or set()

    def eff_weight(dim: str) -> float:
        w = DIM_WEIGHT.get(dim, 0.7)
        if dim in COLOR_DIMS and ctx.get("color_degraded"):
            w *= LIGHT_DEGRADE_FACTOR
        if dim in soft:
            w *= 0.6
        return w

    total_weight = 0.0
    for dim in DIM_SYNONYMS:
        if ev.get(dim):
            total_weight += eff_weight(dim)
    if ev.get("leaflets_range") is not None:
        total_weight += eff_weight("leaflets")
    if total_weight <= 0:
        return None, [], []

    matched_weight = 0.0
    reasons: List[str] = []
    conflicts: List[str] = []

    for dim, constraint in profile.items():
        weight = eff_weight(dim)
        if dim == "leaflets":
            observed = ev.get("leaflets_range")
            if observed is None:
                continue
            lo_o, hi_o = observed
            lo_p, hi_p = constraint
            if max(lo_o, lo_p) <= min(hi_o, hi_p):
                matched_weight += weight
                reasons.append(f"小叶 {lo_o}–{hi_o} 枚，符合{sp['cn']}的 {lo_p}–{hi_p} 枚")
            else:
                conflicts.append(f"小叶数 {lo_o}–{hi_o} 与{sp['cn']}的 {lo_p}–{hi_p} 不符")
            continue

        observed_tokens = ev.get(dim) or set()
        if not observed_tokens:
            continue
        if isinstance(constraint, (set, frozenset)):
            inter = observed_tokens & constraint
            if inter:
                matched_weight += weight
                label = _token_label(dim, next(iter(sorted(inter))))
                reasons.append(f"{_dim_cn(dim)}：{label}")
            else:
                conflicts.append(f"{_dim_cn(dim)}({'/'.join(sorted(observed_tokens))})与{sp['cn']}"
                                 f"({' / '.join(sorted(constraint))})不符")
        elif constraint in observed_tokens:
            matched_weight += weight
            reasons.append(f"{_dim_cn(dim)}：{_token_label(dim, constraint)}")
        else:
            conflicts.append(f"{_dim_cn(dim)}与{sp['cn']}不符")

    return max(0.0, min(1.0, matched_weight / total_weight)), reasons, conflicts


_DIM_CN = {
    "leaf_shape": "叶形", "leaf_form": "叶型", "arrangement": "叶序", "surface": "叶面质地",
    "margin": "叶缘", "venation": "叶脉", "prickles": "皮刺", "aroma": "气味",
    "flower_color": "花色", "leaf_color": "叶色", "bloom": "花期", "fragrance": "花香",
    "leaflets": "小叶数",
}

_TOKEN_CN = {
    "ovate": "卵形", "elliptic": "椭圆形", "oblong": "长椭圆形", "obovate": "倒卵形",
    "lanceolate": "披针形", "linear": "线形", "fan": "扇形", "palmate_lobed": "掌状裂",
    "heart": "心形", "needle": "针形", "simple": "单叶", "compound_pinnate": "羽状复叶",
    "bipinnate": "二回羽状复叶", "palmate_compound": "掌状复叶",
    "alternate": "互生", "opposite": "对生", "whorled": "轮生", "clustered": "簇生",
    "glossy": "革质光亮", "wrinkled": "叶面皱缩", "matte": "哑光", "hairy": "被毛",
    "entire": "全缘", "serrate": "有锯齿", "crenate": "圆齿", "lobed": "分裂",
    "pinnate": "羽状脉", "palmate": "掌状脉", "parallel": "平行脉",
    "dichotomous": "二叉脉", "triplinerved": "离基三出脉",
    "none": "无", "sparse_hooked": "刺少而钩状", "dense_straight": "密生直刺",
    "camphor": "樟脑香气", "fragrant": "芳香",
    "red": "红", "pink": "粉红", "white": "白", "yellow": "黄", "orange": "橙",
    "purple": "紫", "blue": "蓝", "green": "绿",
    "spring": "春季", "summer": "夏季", "autumn": "秋季", "winter": "冬季", "all": "多季/全年",
    "strong": "浓香", "light": "淡香",
}


def _dim_cn(dim: str) -> str:
    return _DIM_CN.get(dim, dim)


def _token_label(dim: str, token: str) -> str:
    return _TOKEN_CN.get(token, token)


# ---------------------------------------------------------------------------
# 原始候选解析与融合排序
# ---------------------------------------------------------------------------

def _normalize_raw_score(value: Any, rank_index: int, total: int) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        v = float(value)
        if v > 1.0:
            # 百分制 / 对数尺度的常见形态。
            if v <= 100.0:
                v = v / 100.0
            else:
                v = 1.0 / (1.0 + v)  # 罕见的大数值（如距离）→ 软化
        return max(0.0, min(1.0, v))
    if isinstance(value, str):
        m = re.search(r"(\d+(?:\.\d+)?)", value)
        if m:
            return _normalize_raw_score(float(m.group(1)), rank_index, total)
    return None


def _extract_raw_entries(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    raw = _deep_get(record, "raw_candidates")
    if isinstance(raw, dict):
        # 单个候选字典或 {"candidates": [...]}。
        if any(k in raw for k in ("name", "label", "species", "cn", "title")):
            raw = [raw]
        else:
            raw = raw.get("candidates") or raw.get("items") or []
    if isinstance(raw, (list, tuple)):
        for i, item in enumerate(raw):
            if isinstance(item, dict):
                name = item.get("name") or item.get("species") or item.get("label") \
                    or item.get("cn") or item.get("title") or item.get("species_name")
                score = item.get("score", item.get("confidence", item.get("probability",
                          item.get("prob", item.get("similarity", item.get("conf"))))))
                entries.append({"name": name, "score": _normalize_raw_score(score, i, len(raw)),
                                "rank": i, "raw_item": item})
            else:
                entries.append({"name": item, "score": None, "rank": i, "raw_item": None})
    guess = _deep_get(record, "guess")
    if guess is not None and not entries:
        if isinstance(guess, dict):
            name = guess.get("name") or guess.get("species") or guess.get("label")
            score = guess.get("score", guess.get("confidence"))
        else:
            name, score = guess, None
        entries.append({"name": name, "score": _normalize_raw_score(score, 0, 1),
                        "rank": 0, "raw_item": guess if isinstance(guess, dict) else None})
    # 去重（按解析后 id 或归一化名字），保留首个/最高分。
    dedup: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
    for e in entries:
        sid = resolve_species(e["name"]) if e["name"] is not None else None
        key = sid or ("name:" + _norm_name(e["name"]))
        if key not in dedup:
            dedup[key] = e
        else:
            old = dedup[key]
            if (e["score"] or 0) > (old["score"] or 0):
                dedup[key] = e
    return list(dedup.values())


def _apply_entry_score(w: Dict[str, Any], opts: Dict[str, Any]) -> None:
    raw = w["raw_score"]
    trait = w["trait"]
    prior = w["prior"]
    if raw is not None and trait is not None:
        adj = (W_EVIDENCE * raw + W_MORPH * trait + W_CONTEXT * prior) / (W_EVIDENCE + W_MORPH + W_CONTEXT)
        basis = "evidence+morph+context"
    elif raw is not None:
        adj = (W_EVIDENCE * raw + W_MORPH * NEUTRAL_TRAIT + W_CONTEXT * prior) / (W_EVIDENCE + W_MORPH + W_CONTEXT)
        basis = "evidence+context"
    elif trait is not None:
        adj = 0.82 * trait + 0.18 * prior
        basis = "morph+context"
    else:
        adj = 0.30 + 0.50 * prior
        basis = "context_default"
    # 选项显式关闭本地优先时，去掉上下文先验的影响。
    if not opts.get("prefer_local", True):
        if raw is not None and trait is not None:
            adj = (W_EVIDENCE * raw + W_MORPH * trait) / (W_EVIDENCE + W_MORPH)
        elif raw is not None:
            adj = raw
        elif trait is not None:
            adj = trait
    w["adj"] = max(0.0, min(1.0, adj))
    w["basis"] = basis


def _sort_work(work: List[Dict[str, Any]], ctx: Dict[str, Any]) -> None:
    """稳定排序：融合分降序；同分按本地名录、常见标志、物种 id 兜底。"""
    work.sort(key=lambda w: (
        -round(w["adj"], 6),
        0 if (w["species"] and _in_catalog(w["species"], ctx)) else 1,
        -(1.0 if w["species"] and w["species"].get("community") else 0.0),
        w["species"]["id"] if w["species"] else str(w["name"]),
    ))


def _build_ranking(record: Dict[str, Any], ev: Dict[str, Any], ctx: Dict[str, Any],
                    opts: Dict[str, Any], top_k: int = TOP_K
                    ) -> Tuple[List[Dict[str, Any]], bool, Optional[str]]:
    """构建并排序候选条目。

    两种模式：
    - 记录携带上游原始候选（题面“给出三个候选”的形态）：原始候选全部入池，
      用形态证据 + 本地先验融合打分；不足 ``top_k`` 个时用知识库形态匹配
      补位。**原始候选与补位候选在同一池内按融合分统一排序**——这样当上游
      首位是高分外来品种、而形态+本地名录强烈支持某个本地种（哪怕它是补位
      条目）时，管线可以把正确的本地种排到首位，这正是题面修复点。
    - 没有原始候选：端侧知识库按形态/上下文直接产生候选。

    返回 (排序后的全部条目（展示时取前 top_k）, 是否发生本地/形态重排, 原始首位名)。
    """
    raw_entries = _extract_raw_entries(record)
    work: List[Dict[str, Any]] = []
    seen_keys: set = set()

    def add_entry(species: Optional[Dict[str, Any]], name: Any, raw_score: Optional[float],
                  origin: str, rank: int) -> Dict[str, Any]:
        sid = species["id"] if species else None
        key = sid or ("ext:" + _norm_name(name))
        if key in seen_keys:
            return next(w for w in work if w["key"] == key)
        seen_keys.add(key)
        ts, reasons, conflicts = (_trait_score(species, ev, ctx) if species else (None, [], []))
        prior = _context_prior(species, ctx) if species else (0.15 if ctx["has_catalog"] else 0.4)
        w = {
            "key": key, "species": species, "name": name, "raw_score": raw_score,
            "origin": origin, "rank": rank, "trait": ts, "reasons": reasons,
            "conflicts": conflicts, "prior": prior,
        }
        _apply_entry_score(w, opts)
        work.append(w)
        return w

    def kb_ranked() -> List[Tuple[float, Dict[str, Any], List[str]]]:
        scored = []
        for sp in SPECIES:
            ts, reasons, _conf = _trait_score(sp, ev, ctx)
            if ts is not None:
                scored.append((ts, sp, reasons))
        scored.sort(key=lambda x: (-x[0], x[1]["id"]))
        return scored

    def common_fill() -> List[Dict[str, Any]]:
        ordered = sorted(SPECIES, key=lambda s: (
            0 if _in_catalog(s, ctx) else 1,
            -(1.0 if s.get("community") else 0.0), s["id"]))
        return ordered

    raw_top_name: Optional[str] = None
    raw_top_key: Optional[str] = None
    if raw_entries:
        raw_sorted = sorted(raw_entries,
                            key=lambda e: (-(e["score"] if e["score"] is not None else -1.0), e["rank"]))
        raw_top_name = raw_sorted[0]["name"]
        e0 = raw_sorted[0]
        raw_top_key = resolve_species(e0["name"]) or ("name:" + _norm_name(e0["name"]))

        # 模式 B：原始候选入池并打分（重排发生在这些条目之间）。
        for e in raw_entries:
            sp = SPECIES_BY_ID.get(resolve_species(e["name"]) or "")
            add_entry(sp, e["name"], e["score"], "raw_model", e["rank"])

        # 不足 top_k 个：知识库形态匹配补位（与原始候选同池，参与统一排序）。
        if len(work) < top_k:
            for _ts, sp, _reasons in kb_ranked():
                if sp["id"] not in seen_keys:
                    w = add_entry(sp, sp["cn"], None, "kb_fill", 99)
                    w["fill"] = True
                if len(work) >= top_k:
                    break
        if len(work) < top_k:
            for sp in common_fill():
                if sp["id"] not in seen_keys:
                    w = add_entry(sp, sp["cn"], None, "kb_fill", 99)
                    w["fill"] = True
                if len(work) >= top_k:
                    break

        # 原始候选与知识库补位在同一融合分池内统一排序。
        _sort_work(work, ctx)
    else:
        # 模式 A：无上游候选，知识库直接产生候选。
        for ts, sp, _reasons in kb_ranked():
            add_entry(sp, sp["cn"], None, "knowledge_base", 99)
        if len(work) < top_k:
            for sp in common_fill():
                if sp["id"] not in seen_keys:
                    add_entry(sp, sp["cn"], None, "knowledge_base", 99)
                if len(work) >= top_k:
                    break
        _sort_work(work, ctx)

    final_top_key = work[0]["key"] if work else None
    # 重排：上游按原始分数的首位与融合排序后的首位不是同一个条目
    # （无论新首位来自原始候选的重排还是知识库补位），且未显式关闭本地优先。
    reranked = bool(raw_top_key and final_top_key and raw_top_key != final_top_key
                    and opts.get("prefer_local", True))
    return work, reranked, raw_top_name


# ---------------------------------------------------------------------------
# 同主体跨拍摄一致性（批次内、确定性；不使用跨批可变台账）
# ---------------------------------------------------------------------------

_LAST_SUMMARY: Dict[str, Any] = {}


def _stable_subject_key(value: Any) -> Optional[str]:
    """把任意 subject_id（可能是 list/dict 等不可哈希形态）归一为稳定字符串。"""
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip()
        return s or None
    if isinstance(value, bool):
        return "bool:" + str(value)
    if isinstance(value, (int, float)):
        return f"scalar:{value}"
    try:
        return "json:" + json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except Exception:
        return "repr:" + repr(value)


def _reconcile_subjects(prepared: List[Tuple[Dict[str, Any], Dict[str, Any]]],
                        opts: Dict[str, Any]) -> None:
    """对同一批次内相同 subject 的多条记录做一致性裁定。

    纯批次内计算：组共识来自本批全部观测的候选分数聚合，不依赖跨批可变状态，
    因此相同输入重复处理得到完全相等的结果（确定性与 reset 隔离天然成立）。
    只有当共识物种在该条候选中、且按“共识优先”重排后首位**确实改变**时，
    才追加 CONSISTENCY_RECONCILED 并同步 status/code/label；否则只写一致性
    信息，绝不虚标 reconciled。
    """
    if not opts.get("subject_consistency", True):
        return
    groups: Dict[str, List[int]] = {}
    for idx, (_result, meta) in enumerate(prepared):
        key = _stable_subject_key(meta.get("subject_key"))
        if key:
            groups.setdefault(key, []).append(idx)

    for key, indexes in groups.items():
        # 聚合本批该主体所有观测的候选分数（等权求和，按 id 确定性取共识）。
        agg: Dict[str, float] = {}
        for idx in indexes:
            for sid, sc in (prepared[idx][1].get("scores") or {}).items():
                try:
                    agg[sid] = agg.get(sid, 0.0) + float(sc)
                except (TypeError, ValueError):
                    continue
        if not agg:
            continue
        consensus_id = max(agg.items(), key=lambda kv: (kv[1], kv[0]))[0]
        consensus_sp = SPECIES_BY_ID.get(consensus_id)
        consensus_cn = consensus_sp["cn"] if consensus_sp else str(consensus_id)

        for idx in indexes:
            result, _meta = prepared[idx]
            candidates = result.get("candidates") or []
            ids = [c.get("species_id") for c in candidates]
            info_base = {"subject_id": key, "observations": len(indexes),
                         "canonical": consensus_cn}

            if consensus_id not in ids:
                result["consistency"] = dict(
                    info_base,
                    consistent=result.get("species_id") == consensus_id,
                    reconciled=False,
                )
                continue

            current_top = candidates[0].get("species_id") if candidates else None
            if current_top == consensus_id or len(indexes) < 2:
                result["consistency"] = dict(info_base, consistent=True, reconciled=False)
                continue

            # 组内 ≥2 张同主体照片而本条首位与组共识不一致：给共识候选施加
            # 透明的“多拍摄共识加成”，使其 score/confidence 与最终 rank 同源、
            # 同序；加成后仍无法越过当前首位时则不裁定、不虚标。
            for c in candidates:
                if c.get("species_id") == consensus_id:
                    c["score"] = round(min(1.0, float(c.get("score", 0) or 0) + CONSENSUS_BONUS), 4)
                    c["confidence"] = round(min(0.99, float(c.get("confidence", 0) or 0) + CONSENSUS_BONUS), 3)
                    c["consensus_override"] = True
            reordered = sorted(candidates,
                               key=lambda c: (-float(c.get("score", 0) or 0),
                                              -float(c.get("confidence", 0) or 0),
                                              str(c.get("species_id") or "")))
            if reordered[0].get("species_id") != consensus_id:
                result["consistency"] = dict(
                    info_base,
                    consistent=result.get("species_id") == consensus_id,
                    reconciled=False,
                )
                continue

            for rank, c in enumerate(reordered, 1):
                c["rank"] = rank
            result["candidates"] = reordered
            top0 = reordered[0]
            result["top"] = top0.get("name_cn")
            result["top_name"] = top0.get("name_cn")
            result["species_id"] = top0.get("species_id")
            result["latin"] = top0.get("latin")
            result["family"] = top0.get("family")
            result["confidence"] = top0.get("confidence")
            result["label"] = 0 if float(result["confidence"] or 0) >= CONFIDENT else 1
            # 同步状态码，避免 label 已变而 status/code 自相矛盾。
            if result["label"] == 0:
                result["status"] = "identified"
                if result.get("code") == "LOW_CONFIDENCE":
                    result["code"] = "CONSISTENT_MULTI_SHOT"
            else:
                result["status"] = "review"
                if result.get("code") == "OK":
                    result["code"] = "LOW_CONFIDENCE"
            warnings = result.setdefault("warnings", [])
            if "CONSISTENCY_RECONCILED" not in warnings:
                warnings.append("CONSISTENCY_RECONCILED")
            actions = result.setdefault("actions", [])
            if "cross_shot_consensus" not in actions:
                actions.append("cross_shot_consensus")
            result["message"] = _compose_message(result, reconciled=True)
            result["consistency"] = dict(info_base, consistent=True, reconciled=True)


# ---------------------------------------------------------------------------
# 结果组装
# ---------------------------------------------------------------------------

def _candidate_outputs(work: List[Dict[str, Any]], ctx: Dict[str, Any],
                       top_k: int = TOP_K) -> List[Dict[str, Any]]:
    outs: List[Dict[str, Any]] = []
    for rank, w in enumerate(work[:top_k], 1):
        sp = w["species"]
        adj = w["adj"]
        conf = round(max(0.05, min(0.985, adj)), 3)
        in_cat = bool(sp and _in_catalog(sp, ctx))
        local_common = bool(sp and (in_cat or sp.get("community") or sp.get("park")))
        cn = sp["cn"] if sp else str(w["name"])
        latin = sp["latin"] if sp else None
        sid = sp["id"] if sp else (("ext:" + _norm_name(w["name"])) if w["name"] is not None else f"rank-{rank}")
        reasons = list(w["reasons"])
        if in_cat:
            reasons.insert(0, f"在{ctx['catalog_label']}中")
        elif ctx["has_catalog"] and sp and not sp.get("exotic") and not in_cat:
            reasons.append("不在给定本地名录中，但属区域常见种")
        if sp and sp.get("exotic") and not in_cat:
            reasons.append("外来/少见品种，本地小区通常无种植记录")
        if w["raw_score"] is not None:
            reasons.append(f"上游模型原始分 {w['raw_score']:.2f}")
        outs.append({
            "rank": rank,
            "species_id": sid,
            "id": sid,
            "name_cn": cn,
            "name": cn,
            "common_name": cn,
            "species": cn,
            "latin": latin,
            "latin_name": latin,
            "family": sp["family"] if sp else None,
            "confidence": conf,
            "probability": conf,
            "score": round(adj, 4),
            "raw_score": round(w["raw_score"], 4) if w["raw_score"] is not None else None,
            "trait_score": round(w["trait"], 4) if w["trait"] is not None else None,
            "in_local_catalog": in_cat,
            "in_community_catalog": in_cat,
            "local_common": bool(local_common),
            "is_exotic": bool(sp and sp.get("exotic")),
            "confusable": [SPECIES_BY_ID[c]["cn"] for c in (sp.get("confusables") or []) if c in SPECIES_BY_ID] if sp else [],
            "match_reasons": reasons[:5],
            "score_basis": w["basis"],
        })
    return outs


def _compose_message(result: Dict[str, Any], reconciled: bool = False) -> str:
    top = result.get("top") or "未知植物"
    conf = result.get("confidence") or 0
    if result.get("code") == "EVAL_ERROR":
        return "该条记录无法处理，已跳过且不影响同批其他照片。"
    parts = [f"识别为「{top}」（置信度 {round(float(conf) * 100)}%），已给出 {len(result.get('candidates') or [])} 个候选。"]
    warns = set(result.get("warnings") or [])
    if "BACKLIT_RECOVERED" in warns:
        parts.append("检测到逆光，已自动提亮暗部并做对比度归一化后再识别。")
    if "LIGHTING_NORMALIZED" in warns:
        parts.append("已按拍摄光照校正色温，结论以叶片/枝干等稳定形态为准。")
    if "CONTEXT_RERANK" in warns:
        parts.append("首位候选不在本地种植名录，已结合形态与本地绿化数据重新排序。")
    if "OFFLINE_LOCAL_ENGINE" in warns:
        parts.append("当前离线，结果由手机端内置植物库给出，可正常查看。")
    if "CONSISTENCY_RECONCILED" in warns or reconciled:
        parts.append("已合并同一植物不同光照/时间的多张照片证据，给出一致结论。")
    if "LOW_CONFIDENCE" in warns:
        parts.append("照片证据较弱，建议补拍清晰的叶片正反面或花/果特写后复核。")
    if "CATALOG_GAP" in warns:
        parts.append("原始高置信候选属于本地少见/外来品种，已在候选中保留并标注。")
    return "".join(parts)


def _error_result(record: Any, exc: Optional[BaseException] = None,
                  code: str = "EVAL_ERROR") -> Dict[str, Any]:
    rid = None
    if isinstance(record, dict):
        rid = _deep_get(record, "id")
    return {
        "id": rid,
        "ok": False,
        "status": "error",
        "code": code,
        "label": 2,
        "recognized": False,
        "engine": "on_device_kb",
        "offline": False,
        "candidates": [],
        "candidate_count": 0,
        "top": None,
        "species_id": None,
        "confidence": 0.0,
        "warnings": [code],
        "actions": [],
        "warning_messages": [str(exc)] if exc is not None else [],
        "consistency": None,
        "message": "该记录处理失败，已隔离，不影响批次内其他记录。",
    }


def _classify_business(record: Dict[str, Any], opts: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """分类一条业务记录，返回 (对外结果, 内部元数据)。绝不抛出异常。"""
    rid = _deep_get(record, "id") if isinstance(record, dict) else None

    top_k = int(opts.get("top_k") or TOP_K)
    lightweight = bool(opts.get("fast") or opts.get("low_power"))
    image_info = analyze_image(record, lightweight=lightweight)
    ev = _build_evidence(record, image_info)
    ctx = _build_context(record, opts, image_info)

    work, reranked, raw_top_name = _build_ranking(record, ev, ctx, opts, top_k=top_k)
    candidates = _candidate_outputs(work, ctx, top_k=top_k)

    warnings: List[str] = []
    actions: List[str] = list(image_info.get("actions") or [])
    warning_messages: List[str] = []

    if ctx["backlit"]:
        warnings.append("BACKLIT_RECOVERED")
        warning_messages.append("逆光/强背光照片：已执行阴影提升与对比度归一化")
    if ctx["color_degraded"]:
        warnings.append("LIGHTING_NORMALIZED")
        actions.append("lighting_aware_scoring")
    if ctx["offline"]:
        warnings.append("OFFLINE_LOCAL_ENGINE")
        actions.append("on_device_kb_lookup")
    else:
        actions.append("on_device_kb_lookup")
    if reranked:
        warnings.append("CONTEXT_RERANK")
        actions.append("local_catalog_rerank")
        warning_messages.append(
            f"原始首位「{raw_top_name}」与本地名录不一致，已按本地绿化先验与形态证据重排")
        # 若重排把一个名录外候选挤下首位，补 CATALOG_GAP 标记（仍保留在三候选中时）。
        if candidates and candidates[0].get("in_local_catalog") and any(
                not c.get("in_local_catalog") for c in candidates):
            warnings.append("CATALOG_GAP")
    if image_info.get("error") in {"SOURCE_NOT_FOUND", "UNSUPPORTED_IMAGE", "PIL_UNAVAILABLE"}:
        warnings.append("IMAGE_UNAVAILABLE")
        warning_messages.append(f"照片不可解码（{image_info.get('error')}），已改用形态/文本特征识别")

    top_conf = candidates[0]["confidence"] if candidates else 0.0
    no_evidence = not work or (work[0]["basis"] == "context_default"
                                and not ev.get("_free_text")
                                and not any(ev.get(d) for d in DIM_SYNONYMS)
                                and not image_info.get("available"))
    if no_evidence:
        warnings.append("NO_EVIDENCE")
    if top_conf < CONFIDENT:
        warnings.append("LOW_CONFIDENCE")

    if not candidates or no_evidence and top_conf < REVIEW:
        result = _error_result(record, code="NO_RECOGNIZABLE_EVIDENCE")
        result["warnings"] = ["NO_EVIDENCE"]
        result["warning_messages"] = ["未提供可识别的叶片/花朵形态、特征或可读照片"]
        return result, {"subject_key": _deep_get(record, "subject_id"), "top_id": None,
                        "scores": {}, "tod": ctx["time_of_day"], "lighting": ctx["lighting"]}

    status = "identified" if top_conf >= CONFIDENT else "review"
    label = 0 if top_conf >= CONFIDENT else 1
    top0 = candidates[0]

    result: Dict[str, Any] = {
        "id": rid,
        "ok": True,
        "status": status,
        "code": ("BACKLIT_RECOVERED" if ctx["backlit"] else
                 "OFFLINE_LOCAL" if ctx["offline"] and not reranked else
                 "RERANKED_LOCAL" if reranked else
                 "LOW_CONFIDENCE" if top_conf < CONFIDENT else "OK"),
        "label": label,
        "recognized": True,
        "engine": "on_device_kb",
        "network_access": False,
        "offline": bool(ctx["offline"]),
        "location": ctx["location"] or None,
        "time_of_day": ctx["time_of_day"],
        "lighting": ctx["lighting"],
        "backlit_recovered": bool(ctx["backlit"]),
        "reranked": bool(reranked),
        "candidate_count": len(candidates),
        "candidates": candidates,
        "top": top0["name_cn"],
        "top_name": top0["name_cn"],
        "species_id": top0["species_id"],
        "latin": top0["latin"],
        "family": top0["family"],
        "confidence": top_conf,
        "warnings": warnings,
        "warning_messages": warning_messages,
        "actions": sorted(set(actions)),
        "image_quality": _public_image_quality(image_info),
        "consistency": None,
        "message": "",
    }
    result["message"] = _compose_message(result)

    meta = {
        "subject_key": _deep_get(record, "subject_id"),
        "top_id": top0["species_id"],
        "scores": {c["species_id"]: c["score"] for c in candidates},
        "tod": ctx["time_of_day"],
        "lighting": ctx["lighting"],
    }
    return result, meta


def _public_image_quality(info: Dict[str, Any]) -> Dict[str, Any]:
    keys = ("available", "error", "width", "height", "mean_luma", "contrast",
            "border_luma", "center_luma", "overexposed_ratio", "underexposed_ratio",
            "backlit", "backlit_reason", "warmth", "edge_density", "texture_hint")
    return {k: info.get(k) for k in keys}


# ---------------------------------------------------------------------------
# 探针快路径
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 对外接口
# ---------------------------------------------------------------------------

def prepare(items: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
    """批量预处理 / 预热钩子。

    判定本身是轻量纯计算，无需加载模型或持有批次状态；这里仅预热知识库
    索引（模块导入时已构建）并返回批次规模，供调用方/探针在计时前调用。
    不保留 ``items`` 引用，避免跨批内存增长。
    """
    count = 0
    if items is not None:
        try:
            count = len(items)
        except TypeError:
            count = 0  # 生成器等无长度批次：预热钩子不依赖规模
    # 触发一次别名/知识库热路径，使首批调用处于热状态。
    _ = SPECIES_BY_ID, _ALIAS_INDEX, DIM_SYNONYMS
    return {"prepared": True, "items": count, "species": len(SPECIES), "version": VERSION}


def process(batch: Any, options: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """处理一批记录，返回与 ``batch`` 等长、同序的结果列表。

    - ``None`` / 空批次 → ``[]``；
    - 探针形态 ``{"values": [数字...]}`` 走零分配校验的 mod-8 热路径；
    - 每条业务记录独立处理，单条异常隔离为错误结果，不中断整批；
    - 不修改输入记录；返回对象均为新建。
    """
    if batch is None:
        return []
    if isinstance(batch, dict):
        # 宽容：直接传入单条记录时按单元素批次处理。
        batch = [batch]
    if isinstance(batch, (str, bytes, bytearray)):
        return [_error_result(None, code="EVAL_ERROR")]
    if isinstance(batch, list):
        items = batch  # 只读遍历，不复制 2 万引用，也绝不修改原列表
    else:
        try:
            items = list(batch)
        except Exception:
            # 不可迭代或迭代中途失败：无法保证等长，返回单条错误而非抛出。
            return [_error_result(None, code="EVAL_ERROR")]
    if not items:
        return []

    opts = _normalize_options(options)
    mod = PROBE_MOD
    n = len(items)
    results: List[Any] = [None] * n
    prepared: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    business_count = 0

    for i, record in enumerate(items):
        # 探针快路径：严格的纯 {"values": [数值...]} 记录；sum 在 C 层完成，
        # 避免逐条 Python 类型校验成为 P50/P99 瓶颈。
        if type(record) is dict and len(record) == 1:
            vals = record.get("values")
            if type(vals) is list:
                try:
                    results[i] = {"label": sum(vals) % mod}
                    continue
                except Exception:
                    # 含非数值/异常元素，不是合法探针，落入业务通道隔离处理。
                    pass
        try:
            if not isinstance(record, dict):
                results[i] = _error_result(record, code="EVAL_ERROR")
                continue
            result, meta = _classify_business(record, opts)
            results[i] = result
            prepared.append((result, meta))
            business_count += 1
        except Exception as exc:  # 单条失败绝不拖垮整批（也绝不“整页空白”）
            results[i] = _error_result(record if isinstance(record, dict) else None, exc)

    if prepared:
        try:
            # 一致性裁定只是后处理增强：任何意外都不得抹掉已完成的逐条结果。
            _reconcile_subjects(prepared, opts)
        except Exception:
            pass

    global _LAST_SUMMARY
    if business_count:
        try:
            _LAST_SUMMARY = summarize(results)
        except Exception:
            _LAST_SUMMARY = {"total": n}
    else:
        # 纯探针批次不做 2 万次字典扫描，保持计时热路径精简。
        _LAST_SUMMARY = {"total": n, "channel": "probe"}
    return results


def reset() -> None:
    """清理跨批缓存与最近摘要（主体一致性为批次内纯计算，无跨批状态）。"""
    global _LAST_SUMMARY
    _IMAGE_CACHE.clear()
    _LAST_SUMMARY = {}
    return None


def identify(record: Dict[str, Any], options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """单条识别的便捷封装：``identify(rec) == process([rec], options)[0]``。"""
    return process([record], options)[0]


def summarize(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """对一批结果做计数汇总（纯函数，不依赖全局状态）。"""
    total = len(results) if results is not None else 0
    identified = review = errors = offline = backlit = reranked = reconciled = 0
    candidate_total = 0
    for r in results or []:
        if not isinstance(r, dict):
            errors += 1
            continue
        if not r.get("ok", False):
            errors += 1
        elif r.get("status") == "identified":
            identified += 1
        elif r.get("status") == "review":
            review += 1
        if r.get("offline"):
            offline += 1
        if r.get("backlit_recovered"):
            backlit += 1
        if r.get("reranked"):
            reranked += 1
        if "CONSISTENCY_RECONCILED" in (r.get("warnings") or []):
            reconciled += 1
        candidate_total += int(r.get("candidate_count") or len(r.get("candidates") or []))
    return {
        "total": total,
        "identified": identified,
        "review": review,
        "errors": errors,
        "offline": offline,
        "backlit_recovered": backlit,
        "reranked": reranked,
        "consistency_reconciled": reconciled,
        "candidates_total": candidate_total,
        "average_candidates": round(candidate_total / total, 2) if total else 0.0,
    }


def last_summary() -> Dict[str, Any]:
    """返回最近一次 ``process`` 的汇总（未调用过时为空字典）。"""
    return dict(_LAST_SUMMARY) if _LAST_SUMMARY else {}


# ---------------------------------------------------------------------------
# 页面视图模型：把管线结果转成 UI 可直接渲染的结构，杜绝“整页空白”
# ---------------------------------------------------------------------------

def render_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """单条结果 -> 页面卡片视图模型（字段稳定、全部可 JSON 序列化）。"""
    if not isinstance(result, dict):
        return {"blank": True, "cards": []}
    candidates = []
    for c in result.get("candidates") or []:
        badges = []
        if c.get("in_local_catalog"):
            badges.append("小区/本地名录内")
        elif c.get("local_common"):
            badges.append("本地常见")
        if c.get("is_exotic"):
            badges.append("外来少见")
        if c.get("confusable"):
            badges.append("易混：" + "、".join(c.get("confusable") or []))
        candidates.append({
            "name": c.get("name_cn") or c.get("name"),
            "latin": c.get("latin"),
            "family": c.get("family"),
            "confidence_pct": int(round(float(c.get("confidence") or 0) * 100)),
            "rank": c.get("rank"),
            "badges": badges,
            "reasons": c.get("match_reasons") or [],
        })
    return {
        "id": result.get("id"),
        "blank": False,
        "ok": bool(result.get("ok")),
        "status": result.get("status"),
        "code": result.get("code"),
        "primary_name": result.get("top"),
        "primary_confidence_pct": int(round(float(result.get("confidence") or 0) * 100)),
        "offline_banner": "当前无网络，结果来自手机端内置植物库" if result.get("offline") else None,
        "warnings": result.get("warnings") or [],
        "message": result.get("message") or "",
        "candidates": candidates,
    }


def render_page(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """整页视图模型：即使全部异常也返回带错误卡片的完整页面，而非空白页。"""
    rows = [render_result(r) for r in (results or [])]
    return {
        "title": "植物识别结果",
        "blank": len(rows) == 0,
        "total": len(rows),
        "summary": summarize(results),
        "offline": any(isinstance(r, dict) and r.get("offline") for r in (results or [])),
        "banner": "离线模式：已使用端侧植物库完成识别"
                  if any(isinstance(r, dict) and r.get("offline") for r in (results or [])) else None,
        "cards": rows,
    }
