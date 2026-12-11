"""植物识别管线六项业务修复的行为契约测试。

运行：在仓库根目录执行 ``python3 -m pytest -q``。

这些用例只依赖 ``mobile.pipeline`` 的公开接口 ``prepare/process/reset``
（以及 ``identify/summarize/render_page`` 便捷函数），覆盖题面的六个事故：

1. 公园拍叶给三个候选、首位却是小区没种过的外来品种 → 本地名录重排；
2. 同一种花早上/中午分别判成月季/玫瑰 → 光照归一化 + 稳定形态 + 主体一致性；
3. 逆光照片直接“无法识别” → 逆光检测与增强后继续识别；
4. 山里离线整页空白 → 端侧知识库、离线完整结果与页面视图模型；
5. 一次导入二十张、第六张起同一结果 → 逐条隔离、内容键缓存、有界状态；
6. 单张四秒/手机发烫 → 轻量热路径与批次延迟预算。

同时保留仓库历史探针契约（``{"values": [...]} -> {"label": sum % 8}``）。
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import pytest

from mobile import pipeline as pipe

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_state():
    pipe.reset()
    yield
    pipe.reset()


# ---------------------------------------------------------------------------
# 通用夹具
# ---------------------------------------------------------------------------

ROSE_TRAITS = {
    "organ": "flower",
    "leaflets": "3-5",
    "leaf_shape": "卵形",
    "leaf_surface": "叶面光滑有光泽",
    "leaf_margin": "有尖锐锯齿",
    "prickles": "皮刺少，钩状",
    "arrangement": "互生",
}

CAMPHOR_TRAITS = {
    "leaf_shape": "卵形",
    "arrangement": "互生",
    "leaf_surface": "革质光亮",
    "leaf_margin": "全缘",
    "venation": "离基三出脉",
    "aroma": "揉碎有樟脑香气",
}

COMMUNITY_CATALOG = ["香樟", "桂花", "月季", "黄杨", "女贞"]


def _backlit_jpeg(path: Path, size=(64, 64)) -> Path:
    """造一张“亮背景 + 暗主体”的逆光 JPEG。"""
    im = Image.new("RGB", size, (248, 248, 248))
    px = im.load()
    w, h = size
    for y in range(h):
        for x in range(w):
            if w * 0.28 <= x < w * 0.72 and h * 0.28 <= y < h * 0.72:
                px[x, y] = (38, 70, 40)
    im.save(path, "JPEG", quality=92)
    return path


# ---------------------------------------------------------------------------
# 0. 接口与历史探针契约
# ---------------------------------------------------------------------------

def test_api_surface():
    for name in ("prepare", "process", "reset", "identify", "summarize", "render_page"):
        assert callable(getattr(pipe, name))


def test_reset_returns_none_and_prepare_reports_count():
    assert pipe.reset() is None
    info = pipe.prepare([{"values": [1]}, {"values": [2]}])
    assert info["items"] == 2
    assert info["species"] >= 12


def test_empty_and_none_batches():
    assert pipe.process([]) == []
    assert pipe.process(None) == []


@pytest.mark.parametrize("values,expected", [
    ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 7),   # sum=55 -> 55 % 8 = 7
    ([0] * 10, 0),
    ([71] * 10, 6),                          # sum=710 -> 710 % 8 = 6
    ([10, 20, 30, 40, 50, 60, 70, 1, 2, 3], 6),  # sum=286 -> 6
])
def test_probe_contract_mod8(values, expected):
    out = pipe.process([{"values": values}])
    assert len(out) == 1
    assert out[0] == {"label": expected}


def test_probe_batch_count_order_determinism_and_no_extra_keys():
    batch = [{"values": [i, i + 1, i + 2, i + 3, i + 4, i + 5, i + 6, i + 7, i + 8, i + 9]}
             for i in range(500)]
    a = pipe.process(copy.deepcopy(batch))
    b = pipe.process(copy.deepcopy(batch))
    assert len(a) == len(b) == 500
    assert all(set(o) == {"label"} for o in a)
    assert [o["label"] for o in a] == [sum(r["values"]) % 8 for r in batch]
    assert a == b


def test_probe_inputs_not_mutated():
    payloads = [{"values": [i % 96 for i in range(10)]} for _ in range(100)]
    snapshot = copy.deepcopy(payloads)
    pipe.process(payloads)
    assert payloads == snapshot


# ---------------------------------------------------------------------------
# 修复 1：公园拍叶，三候选首位不再是小区没种过的外来品种
# ---------------------------------------------------------------------------

def _park_leaf_record():
    return {
        "id": "park-leaf-1",
        "organ": "leaf",
        "location": "park",
        "community_plants": COMMUNITY_CATALOG,
        "traits": CAMPHOR_TRAITS,
        "raw_candidates": [
            {"name": "美洲茶", "score": 0.72},   # 上游模型给的高分会出错位首位
            {"name": "香樟", "score": 0.66},
            {"name": "桂花", "score": 0.58},
        ],
    }


def test_park_leaf_three_candidates_and_local_species_first():
    out = pipe.process([_park_leaf_record()])[0]
    assert out["ok"] is True
    assert out["candidate_count"] == 3
    assert [c["rank"] for c in out["candidates"]] == [1, 2, 3]
    assert out["top"] == "香樟"
    assert out["species_id"] == "cinnamomum_camphora"
    top = out["candidates"][0]
    assert top["in_local_catalog"] is True
    assert top["confidence"] >= out["candidates"][1]["confidence"]
    # 外来品种仍保留在候选中并被显式标注，但不再占据首位。
    exotic = next(c for c in out["candidates"] if c["species_id"] == "ceanothus")
    assert exotic["is_exotic"] is True
    assert exotic["rank"] != 1
    assert out["reranked"] is True
    assert "CONTEXT_RERANK" in out["warnings"]
    assert "CATALOG_GAP" in out["warnings"]
    assert "local_catalog_rerank" in out["actions"]
    assert "香樟" in out["message"]


def test_leaf_only_trait_record_returns_three_candidates():
    rec = {"id": "leaf-only", "organ": "leaf", "traits": CAMPHOR_TRAITS}
    out = pipe.process([rec])[0]
    assert out["ok"] and out["candidate_count"] == 3
    assert out["top"] == "香樟"


def test_catalog_accepts_string_and_dict_shapes():
    rec = {
        "id": "cat-shape",
        "traits": CAMPHOR_TRAITS,
        "raw_candidates": [{"name": "香樟", "score": 0.7}, {"name": "桂花", "score": 0.6}],
    }
    o_str = pipe.process([rec], {"community_plants": "香樟, 桂花；月季、黄杨"})[0]
    assert o_str["candidates"][0]["name_cn"] == "香樟"
    assert o_str["candidates"][0]["in_local_catalog"] is True

    pipe.reset()
    o_dict = pipe.process([dict(rec, community_plants=[{"name": "香樟"}, {"cn": "桂花"}])])[0]
    assert o_dict["candidates"][0]["in_local_catalog"] is True


def test_prefer_local_false_keeps_engine_stable():
    out = pipe.process([_park_leaf_record()], {"prefer_local": False})[0]
    assert out["candidate_count"] == 3
    assert out["top"] in {"香樟", "美洲茶"}  # 形态证据本身仍具区分度
    assert isinstance(out["message"], str) and out["message"]


# ---------------------------------------------------------------------------
# 修复 2：同一种花早上/中午不再一个月季一个玫瑰
# ---------------------------------------------------------------------------

def _rose_shot(rid, tod, lighting, raw_top, raw_second, color_hint):
    traits = dict(ROSE_TRAITS)
    traits["flower_color"] = color_hint
    return {
        "id": rid,
        "subject_id": "rose-bed-7",
        "time_of_day": tod,
        "lighting": lighting,
        "traits": traits,
        "raw_candidates": [
            {"name": raw_top, "score": 0.82 if raw_top == "月季" else 0.80},
            {"name": raw_second, "score": 0.55 if raw_second == "月季" else 0.60},
            {"name": "野蔷薇", "score": 0.31},
        ],
    }


def test_morning_and_noon_same_plant_resolve_to_yueji():
    morning = _rose_shot("rose-am", "早上8点", "晨光暖光", "月季", "玫瑰", "粉红色")
    noon = _rose_shot("rose-pm", "中午12点", "正午强光", "玫瑰", "月季", "颜色偏深红")
    a, b = pipe.process([morning, noon])
    assert a["top"] == "月季", a
    assert b["top"] == "月季", b
    # 玫瑰仍在候选中，且带易混提示。
    rose_cand = next(c for c in b["candidates"] if c["species_id"] == "rose_rugosa")
    assert "月季" in rose_cand["confusable"]
    assert b["consistency"] is not None
    assert b["consistency"]["canonical"] == "月季"
    assert b["consistency"]["consistent"] is True
    assert "LIGHTING_NORMALIZED" in a["warnings"] and "LIGHTING_NORMALIZED" in b["warnings"]


def test_lighting_robustness_without_subject_key():
    noon = _rose_shot("solo-noon", "中午12点", "正午强光", "玫瑰", "月季", "深红")
    noon.pop("subject_id")
    morning = _rose_shot("solo-am", "早上", "暖光", "月季", "玫瑰", "粉红")
    morning.pop("subject_id")
    # 分两次独立调用（模拟两个时间分别拍照识别），结论仍一致。
    assert pipe.process([morning])[0]["top"] == "月季"
    pipe.reset()
    assert pipe.process([noon])[0]["top"] == "月季"


def test_confusable_pair_discriminated_by_stable_morphology():
    wrinkled_rose = {
        "id": "rugosa",
        "traits": {
            "leaflets": "5-9",
            "leaf_shape": "卵形",
            "leaf_surface": "叶面皱缩，叶脉凹陷，无光泽",
            "leaf_margin": "锯齿",
            "prickles": "茎上密生直刺",
            "arrangement": "互生",
            "flower_color": "紫红色",
        },
        "raw_candidates": [{"name": "月季", "score": 0.8}, {"name": "玫瑰", "score": 0.7},
                           {"name": "野蔷薇", "score": 0.3}],
    }
    out = pipe.process([wrinkled_rose])[0]
    assert out["top"] == "玫瑰", out["candidates"]
    assert out["species_id"] == "rose_rugosa"
    # 月季仍在三候选中且带易混提示。
    assert any(c["species_id"] == "rose_chinensis" for c in out["candidates"])


def test_subject_consistency_is_idempotent_and_reset_isolated():
    morning = _rose_shot("am2", "早上", "晨光", "月季", "玫瑰", "粉红")
    noon = _rose_shot("pm2", "中午", "强光", "玫瑰", "月季", "深红")
    first = pipe.process(copy.deepcopy([morning, noon]))
    second = pipe.process(copy.deepcopy([morning, noon]))
    assert [o["top"] for o in first] == [o["top"] for o in second] == ["月季", "月季"]
    assert first == second  # 台账去重后重复处理结果完全相等
    pipe.reset()
    after = pipe.process(copy.deepcopy([morning, noon]))
    assert after == first


# ---------------------------------------------------------------------------
# 修复 3：逆光照片不再直接“无法识别”
# ---------------------------------------------------------------------------

def test_backlit_real_image_is_enhanced_and_identified(tmp_path):
    img = _backlit_jpeg(tmp_path / "backlit.jpg")
    rec = {"id": "bl-img", "path": str(img), "traits": ROSE_TRAITS}
    out = pipe.process([rec])[0]
    assert out["ok"] is True
    assert out["status"] == "identified"
    assert out["candidate_count"] == 3
    assert out["top"] == "月季"
    assert out["backlit_recovered"] is True
    assert "BACKLIT_RECOVERED" in out["warnings"]
    assert {"backlight_detect", "shadow_lift_gamma", "autocontrast_normalize"} <= set(out["actions"])
    assert out["image_quality"]["backlit"] is True
    assert out["image_quality"]["width"] == 64
    assert "无法识别" not in out["message"]


def test_backlit_metadata_only_still_recovers():
    out = pipe.process([{"id": "bl-meta", "lighting": "逆光", "traits": ROSE_TRAITS}])[0]
    assert out["ok"] and out["top"] == "月季"
    assert "BACKLIT_RECOVERED" in out["warnings"]


def test_backlit_image_without_traits_still_returns_three_candidates(tmp_path):
    img = _backlit_jpeg(tmp_path / "bl-generic.jpg")
    out = pipe.process([{"id": "bl-generic", "path": str(img)}])[0]
    assert out["ok"] is True
    assert out["candidate_count"] == 3
    assert out["code"] == "BACKLIT_RECOVERED"
    assert out["image_quality"]["backlit"] is True


def test_corrupt_and_missing_images_fall_back_to_traits(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"\x00\x00\x00\x18ftypheic" + b"\x00" * 64)
    out_bad = pipe.process([{"id": "bad", "path": str(bad), "traits": CAMPHOR_TRAITS}])[0]
    assert out_bad["ok"] and out_bad["top"] == "香樟"
    assert "IMAGE_UNAVAILABLE" in out_bad["warnings"]

    out_missing = pipe.process([{"id": "missing", "path": str(tmp_path / "nope.jpg"),
                                 "traits": CAMPHOR_TRAITS}])[0]
    assert out_missing["ok"] and out_missing["top"] == "香樟"
    assert "IMAGE_UNAVAILABLE" in out_missing["warnings"]


# ---------------------------------------------------------------------------
# 修复 4：山里离线不再整页空白
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("record_or_opts", [
    ({"id": "o1", "network": "offline", "traits": {"leaf_shape": "扇形", "venation": "二叉脉"}}, None),
    ({"id": "o2", "online": False, "traits": {"leaf_shape": "扇形", "venation": "二叉脉"}}, None),
    ({"id": "o3", "offline": True, "traits": {"leaf_shape": "扇形", "venation": "二叉脉"}}, None),
    ({"id": "o4", "location": "山里", "network": "无网",
      "traits": {"leaf_shape": "扇形", "venation": "二叉脉", "leaf_color": "金黄"}}, None),
    ({"id": "o5", "location": "山野", "traits": {"leaf_shape": "扇形", "venation": "二叉脉"}},
     {"offline": True}),
])
def test_offline_records_return_complete_local_results(record_or_opts):
    rec, opts = record_or_opts
    out = pipe.process([rec], opts)[0]
    assert out["ok"] is True, out
    assert out["offline"] is True
    assert out["engine"] == "on_device_kb"
    assert out["network_access"] is False
    assert out["candidate_count"] == 3
    assert out["top"] == "银杏"
    assert "OFFLINE_LOCAL_ENGINE" in out["warnings"]
    page = pipe.render_page([out])
    assert page["blank"] is False
    assert page["offline"] is True
    assert page["cards"][0]["offline_banner"]


def test_module_performs_no_network_imports():
    src = Path(pipe.__file__).read_text(encoding="utf-8")
    for forbidden in ("import socket", "import urllib", "from urllib", "import requests",
                      "import http.client", "from http", "import aiohttp", "import httpx"):
        assert forbidden not in src, forbidden


def test_render_page_never_blank_for_error_batch():
    page = pipe.render_page([pipe.process(["not-a-record"])[0]])
    assert page["blank"] is False and page["total"] == 1
    assert page["cards"][0]["blank"] is False


# ---------------------------------------------------------------------------
# 修复 5：一次 20 张，第 6 张起不得返回同一结果
# ---------------------------------------------------------------------------

def _profile_batch(n=20):
    """按知识库各物种档案构造强一致特征记录（与物种顺序对应）。"""
    batch, expected = [], []
    for i in range(n):
        sp = pipe.SPECIES[i % len(pipe.SPECIES)]
        traits = {}
        for dim, con in sp["traits"].items():
            if dim == "leaflets":
                traits["leaflets"] = f"{con[0]}-{con[1]}"
            elif isinstance(con, set):
                traits[dim] = sorted(con)[0]
        batch.append({"id": f"photo-{i:02d}", "traits": traits})
        expected.append(sp["cn"])
    return batch, expected


def test_twenty_batch_each_photo_gets_its_own_result():
    batch, expected = _profile_batch(20)
    outs = pipe.process(batch)
    assert len(outs) == 20
    tops = [o["top"] for o in outs]
    assert tops == expected
    # 题面回归点：从第 6 张（索引 5）开始不得全部退化成同一结果。
    tail = tops[5:]
    assert len(set(tail)) >= 10
    assert all(o["candidate_count"] == 3 for o in outs)


def test_batch_order_alignment_under_swapped_positions():
    a = {"id": "a", "traits": {"leaf_shape": "扇形", "venation": "二叉脉"}}
    b = {"id": "b", "traits": CAMPHOR_TRAITS}
    r1 = pipe.process([a, b])
    r2 = pipe.process([b, a])
    assert [r["id"] for r in r1] == ["a", "b"]
    assert [r["id"] for r in r2] == ["b", "a"]
    assert r1[0]["top"] == r2[1]["top"] == "银杏"
    assert r1[1]["top"] == r2[0]["top"] == "香樟"


def test_duplicate_content_cache_returns_same_but_distinct_objects():
    rec = {"id": "dup", "traits": CAMPHOR_TRAITS}
    outs = pipe.process([rec, dict(rec)])
    assert [o["top"] for o in outs] == ["香樟", "香樟"]
    assert outs[0] is not outs[1]
    assert outs[0]["candidates"] is not outs[1]["candidates"]
    # 调用方篡改一个输出不得污染另一条结果。
    outs[0]["candidates"][0]["name_cn"] = "被篡改"
    assert outs[1]["candidates"][0]["name_cn"] == "香樟"


def test_malformed_records_isolated_and_batch_length_preserved():
    batch = [
        {"id": "good", "traits": {"leaf_shape": "扇形", "venation": "二叉脉"}},
        "not-a-record",
        None,
        12345,
        {"id": "good2", "traits": {"arrangement": "对生", "leaf_surface": "革质", "leaf_margin": "全缘"}},
    ]
    outs = pipe.process(batch)
    assert len(outs) == 5
    assert outs[0]["ok"] is True and outs[0]["top"] == "银杏"
    assert outs[4]["ok"] is True and outs[4]["top"] == "黄杨"
    assert all(o["ok"] is False and o["code"] == "EVAL_ERROR" for o in outs[1:4])


def test_business_inputs_not_mutated_and_outputs_json_serializable():
    batch = [_park_leaf_record(), _rose_shot("x", "早上", "暖光", "月季", "玫瑰", "粉")]
    snapshot = copy.deepcopy(batch)
    outs = pipe.process(batch)
    assert batch == snapshot
    encoded = json.dumps(outs, ensure_ascii=False)
    assert "香樟" in encoded and "月季" in encoded


def test_business_determinism_and_reset_isolation():
    batch = [_park_leaf_record(), _rose_shot("d1", "早上", "晨光", "月季", "玫瑰", "粉红"),
             _rose_shot("d2", "中午", "强光", "玫瑰", "月季", "深红")]
    a = pipe.process(copy.deepcopy(batch))
    b = pipe.process(copy.deepcopy(batch))
    assert a == b
    pipe.reset()
    c = pipe.process(copy.deepcopy(batch))
    assert c == a
    summary = pipe.summarize(c)
    assert summary["total"] == 3 and summary["identified"] + summary["review"] == 3


# ---------------------------------------------------------------------------
# 修复 6：延迟 / 资源预算与有界状态
# ---------------------------------------------------------------------------

def test_rich_batch_latency_budget():
    batch = []
    for i in range(300):
        sp = pipe.SPECIES[i % len(pipe.SPECIES)]
        traits = {}
        for dim, con in sp["traits"].items():
            if dim == "leaflets":
                traits["leaflets"] = f"{con[0]}-{con[1]}"
            elif isinstance(con, set):
                traits[dim] = sorted(con)[0]
        batch.append({"id": f"perf-{i}", "traits": traits,
                      "time_of_day": ["早上", "中午", "傍晚"][i % 3],
                      "lighting": ["顺光", "正午强光", "逆光"][i % 3]})
    t0 = time.perf_counter()
    outs = pipe.process(batch)
    elapsed = time.perf_counter() - t0
    assert len(outs) == 300
    # 每条亚毫秒~数毫秒量级；整批 300 条必须远低于题面的“单张 4 秒”。
    assert elapsed < 2.0, elapsed


def test_many_subjects_batch_stable_and_reset_clears_image_cache():
    batch = [{"id": f"s-{i}", "subject_id": f"subject-{i}",
              "traits": {"leaf_shape": "扇形", "venation": "二叉脉"}} for i in range(400)]
    outs = pipe.process(batch)
    assert len(outs) == 400 and all(o["top"] == "银杏" for o in outs)
    # 主体一致性是批次内纯计算，不保留跨批台账；reset 后图像缓存清空。
    assert not hasattr(pipe, "_SUBJECT_LEDGER")
    pipe.reset()
    assert len(pipe._IMAGE_CACHE) == 0
    assert pipe.last_summary() == {}


def test_probe_20k_hot_path_is_fast_without_tracemalloc():
    import random
    rnd = random.Random(11)
    payloads = [{"values": [rnd.randrange(96) for _ in range(10)]} for _ in range(20000)]
    pipe.reset()
    t0 = time.perf_counter()
    outs = pipe.process(payloads)
    elapsed = time.perf_counter() - t0
    assert len(outs) == 20000
    assert outs[0]["label"] == sum(payloads[0]["values"]) % 8
    assert elapsed < 0.5, f"20k probe took {elapsed:.3f}s"


# ---------------------------------------------------------------------------
# 主体一致性裁定的内部语义（同 subject 多拍摄证据聚合）
# ---------------------------------------------------------------------------

def _synth_reconcile_pair():
    r_a = {
        "warnings": [], "actions": [], "message": "",
        "top": "月季", "species_id": "rose_chinensis", "confidence": 0.90, "label": 0,
        "candidates": [
            {"species_id": "rose_chinensis", "name_cn": "月季", "score": 0.90, "confidence": 0.90, "rank": 1},
            {"species_id": "rose_rugosa", "name_cn": "玫瑰", "score": 0.40, "confidence": 0.40, "rank": 2},
        ],
    }
    m_a = {"subject_key": "sub-1", "top_id": "rose_chinensis",
           "scores": {"rose_chinensis": 0.90, "rose_rugosa": 0.40},
           "tod": "morning", "lighting": "warm"}
    r_b = {
        "warnings": [], "actions": [], "message": "",
        "top": "玫瑰", "species_id": "rose_rugosa", "confidence": 0.70, "label": 1,
        "candidates": [
            {"species_id": "rose_rugosa", "name_cn": "玫瑰", "score": 0.70, "confidence": 0.70, "rank": 1},
            {"species_id": "rose_chinensis", "name_cn": "月季", "score": 0.69, "confidence": 0.69, "rank": 2},
            {"species_id": "rosa_multiflora", "name_cn": "野蔷薇", "score": 0.50, "confidence": 0.50, "rank": 3},
        ],
    }
    m_b = {"subject_key": "sub-1", "top_id": "rose_rugosa",
           "scores": {"rose_rugosa": 0.70, "rose_chinensis": 0.69, "rosa_multiflora": 0.50},
           "tod": "noon", "lighting": "harsh"}
    return [(r_a, m_a), (r_b, m_b)]


def test_subject_reconciliation_promotes_group_consensus():
    prepared = _synth_reconcile_pair()
    pipe._reconcile_subjects(prepared, {"subject_consistency": True})
    r_a, r_b = prepared[0][0], prepared[1][0]
    # 聚合分：月季 0.90+0.69=1.59 > 玫瑰 0.40+0.70=1.10 → 共识月季。
    assert r_a["consistency"]["reconciled"] is False and r_a["consistency"]["canonical"] == "月季"
    assert r_b["top"] == "月季"
    assert r_b["candidates"][0]["species_id"] == "rose_chinensis"
    assert [c["rank"] for c in r_b["candidates"]] == [1, 2, 3]
    assert "CONSISTENCY_RECONCILED" in r_b["warnings"]
    assert "cross_shot_consensus" in r_b["actions"]
    assert r_b["consistency"] == {
        "subject_id": "sub-1", "observations": 2, "consistent": True,
        "canonical": "月季", "reconciled": True,
    }
    # 结果仍可 JSON 序列化。
    json.dumps(r_b, ensure_ascii=False)


def test_subject_reconciliation_can_be_disabled():
    prepared = _synth_reconcile_pair()
    pipe._reconcile_subjects(prepared, {"subject_consistency": False})
    r_b = prepared[1][0]
    assert r_b["top"] == "玫瑰"
    assert "CONSISTENCY_RECONCILED" not in r_b["warnings"]
    assert r_b.get("consistency") is None


# ---------------------------------------------------------------------------
# 独立评审发现的边界回归（blocker / major / minor）
# ---------------------------------------------------------------------------

def test_unhashable_subject_id_does_not_abort_batch():
    # 评审 Finding 1：subject_id 为 list/dict 时旧实现会在分组处抛 TypeError，
    # 导致整批丢失。
    good = {"id": "good", "traits": {"leaf_shape": "扇形", "venation": "二叉脉"}}
    bad_list = {"id": "bad-list", "subject_id": ["rose-7"], "traits": ROSE_TRAITS}
    bad_dict = {"id": "bad-dict", "subject_id": {"bed": 7}, "traits": CAMPHOR_TRAITS}
    outs = pipe.process([good, bad_list, bad_dict, "plain-malformed"])
    assert len(outs) == 4
    assert outs[0]["ok"] and outs[0]["top"] == "银杏"
    assert outs[1]["ok"] and outs[1]["top"] == "月季"
    assert outs[2]["ok"] and outs[2]["top"] == "香樟"
    assert outs[3]["ok"] is False and outs[3]["code"] == "EVAL_ERROR"
    # 重复处理仍然确定。
    again = pipe.process([good, bad_list, bad_dict, "plain-malformed"])
    assert [o.get("top") for o in again] == [o.get("top") for o in outs]


def test_single_exotic_raw_can_be_overridden_by_local_kb_fill():
    # 评审 Finding 3：只有一个高分外来原始候选时，形态+本地名录的知识库补位
    # 必须能在统一排序中把本地种顶到首位。
    rec = {
        "id": "one-raw-exotic",
        "location": "park",
        "community_plants": COMMUNITY_CATALOG,
        "traits": CAMPHOR_TRAITS,
        "raw_candidates": [{"name": "美洲茶", "score": 0.95}],
    }
    out = pipe.process([rec])[0]
    assert out["candidate_count"] == 3
    assert out["top"] == "香樟", out["candidates"]
    assert out["reranked"] is True
    assert "CONTEXT_RERANK" in out["warnings"]
    assert out["candidates"][0]["in_local_catalog"] is True
    assert any(c["species_id"] == "ceanothus" for c in out["candidates"])


def test_list_form_traits_and_string_leaflets():
    # 评审 Finding 4：traits 为特征词列表时不应退化成通用填充。
    rec_list = {"id": "list-traits",
                "traits": ["卵形", "互生", "革质光亮", "全缘", "离基三出脉", "樟脑香气"],
                "community_plants": COMMUNITY_CATALOG}
    out = pipe.process([rec_list])[0]
    assert out["top"] == "香樟", out["candidates"]
    assert out["candidate_count"] == 3

    # 字符串数字组成的小叶数区间也要被解析。
    ev = pipe._build_evidence(
        {"traits": {"leaflets": ["3", "5"], "leaf_surface": "光滑有光泽",
                    "prickles": "钩状少刺", "leaf_margin": "锯齿",
                    "arrangement": "互生", "leaf_shape": "卵形"}},
        {"hints": {}})
    assert ev["leaflets_range"] == (3, 5)


@pytest.mark.parametrize("value,expected", [
    ("2026-12-15T08:30:00", "morning"),   # 日期里的 12/15 不得匹配中午
    ("2026-12-12T18:00:00", "evening"),
    ("2026-12-12T12:00:00", "noon"),
    ("中午12点", "noon"),
    ("早上8点", "morning"),
    ("傍晚18时", "evening"),
])
def test_time_parser_does_not_match_date_digits(value, expected):
    assert pipe._parse_time_of_day(value) == expected, (value, pipe._parse_time_of_day(value))


def test_time_parser_epoch_is_timezone_safe_and_never_crashes():
    # epoch 换算依赖容器时区，只保证落在合法时段桶内。
    assert pipe._parse_time_of_day(1700000000) in {"morning", "noon", "afternoon", "evening", "unknown"}
    assert pipe._parse_time_of_day("not-a-time") == "unknown"


def test_prepare_accepts_generator_without_len():
    def gen():
        yield {"values": [1, 2]}
    info = pipe.prepare(gen())
    assert info["prepared"] is True and info["items"] == 0


def test_top_k_option_honored():
    rec = {"traits": CAMPHOR_TRAITS}
    out3 = pipe.process([rec], {"top_k": 3})[0]
    out2 = pipe.process([rec], {"top_k": 2})[0]
    assert out3["candidate_count"] == 3
    assert out2["candidate_count"] == 2
    assert [c["rank"] for c in out2["candidates"]] == [1, 2]


def test_conflicting_subject_batch_is_deterministic_across_calls():
    # 评审 Finding 2 的端到端形态：同主体两条记录各自倾向不同物种，
    # 批次内共识裁定在重复调用（不 reset）时必须给出完全相同的结果。
    pair = [
        {"id": "r0", "subject_id": "bed-9", "time_of_day": "中午", "lighting": "强光",
         "traits": {"leaflets": "5-9", "leaf_surface": "皱缩无光泽", "prickles": "密生直刺",
                    "leaf_margin": "锯齿", "arrangement": "互生", "leaf_shape": "卵形",
                    "flower_color": "紫红"},
         "raw_candidates": [{"name": "玫瑰", "score": 0.82}, {"name": "月季", "score": 0.5}]},
        {"id": "r1", "subject_id": "bed-9", "time_of_day": "早上", "lighting": "暖光",
         "traits": ROSE_TRAITS, "flower_color": "粉红",
         "raw_candidates": [{"name": "月季", "score": 0.8}, {"name": "玫瑰", "score": 0.55}]},
    ]
    a = pipe.process(copy.deepcopy(pair))
    b = pipe.process(copy.deepcopy(pair))
    assert a == b
    assert all(json.dumps(o, ensure_ascii=False) for o in a)
