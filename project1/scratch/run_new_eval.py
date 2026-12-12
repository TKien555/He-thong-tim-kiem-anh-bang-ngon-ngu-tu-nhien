# -*- coding: utf-8 -*-
"""
run_new_eval.py — Chạy bộ thực nghiệm mới toàn diện trên project1
và xuất toàn bộ bảng số liệu + dữ liệu biểu đồ.
Bật HF_HUB_OFFLINE=1 để không bị chờ mạng khi chạy trong sandbox.
"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import json
import pickle
import sys
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    ANNOTATIONS_DIR, CANDIDATE_N, CLIP_CATEGORY_PRIOR_WEIGHT,
    DEFAULT_CLIP_WEIGHT, DEFAULT_TEMPLATE, FAISS_INDEX_FILE,
    IMAGE_EMBEDDING_CACHE, OUTPUT_DIR, PROMPT_TEMPLATES, TOP_CATEGORIES,
    WEIGHT_CONFIGS,
)
from evaluate import (
    CUSTOM_QUERIES_C, TOPIC_TEMPLATES_B, build_query_set_A, build_query_set_B,
    build_query_set_C, load_topic_relevance, mrr, precision_at_k, recall_at_k,
)
from indexing import build_index
from search import (
    _BLIP_PAIR_CACHE, _BLIP_VEC_CACHE, _clip_category_prior, _zscore,
    compute_blip_itm_itc, encode_query, get_blip_itm, get_en_text_model,
    get_vi_text_model, minmax_normalize, retrieve_candidates, search_and_rerank,
)
from translation import translate_query

np.random.seed(42)


def bootstrap_ci(vals, n_boot=2000, alpha=0.05):
    arr = np.asarray(vals, dtype="float64")
    if len(arr) == 0:
        return (0.0, 0.0)
    idx = np.random.randint(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo = float(np.percentile(means, 100 * (alpha / 2)))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return lo, hi


def main():
    t_start = perf_counter()
    print("1. Nạp chỉ mục và metadata...")
    _, emb_matrix, faiss_index, meta = build_index()
    topic_rel = load_topic_relevance(meta)

    set_A_300 = build_query_set_A(meta, n_per_category=30)
    set_A_60  = build_query_set_A(meta, n_per_category=6)
    set_A_10  = build_query_set_A(meta, n_per_category=1)
    set_B_30  = build_query_set_B(meta, topic_rel)
    set_C_40  = build_query_set_C(meta, topic_rel)

    print(f"   Set A_300={len(set_A_300)}, A_60={len(set_A_60)}, B_30={len(set_B_30)}, C_40={len(set_C_40)}")

    # Nạp tune_scores.pkl (60 truy vấn Set A đã chấm BLIP ITM + ITC ở N=50, category_adjusted)
    tune_path = OUTPUT_DIR / "tune_scores.pkl"
    tune_rows = pickle.load(open(tune_path, "rb"))
    print(f"   Đã nạp tune_scores.pkl: {len(tune_rows)} truy vấn")

    id_to_label = dict(zip(meta["image_id"].astype(int), meta["label"]))
    q_to_cat = {q["query_en"]: q["expected_label"] for q in set_A_60}

    results = {}

    # =========================================================================
    # EXP 1: 5 cấu hình trọng số CLIP / BLIP trên Set A (60 caption, N=50)
    # và đối chiếu 3 cơ chế kết hợp điểm (Min-Max ITM Prob, Z-score ITM Logit, Z-score CLIP + ITC + ITM)
    # =========================================================================
    print("2. Chạy Exp 1: 5 cấu hình trọng số trên Set A (60 caption) & Fusion Ablation...")
    exp1_setA = []
    fusion_ablation = []

    for cfg_name, wc_dict in WEIGHT_CONFIGS.items():
        cw = wc_dict["clip_weight"]
        bw = wc_dict["blip_weight"]

        for fusion_mode in ["minmax_prob", "zscore_itm_only", "zscore_itm_itc"]:
            r1_list, r5_list, r10_list, mrr_list, p5_label_list, p5_ann_list, hard_neg_list = [], [], [], [], [], [], []
            rank_shifts = []

            for r in tune_rows:
                c = r["category_adjusted"].copy()
                target = int(r["target"])
                cat = q_to_cat.get(r["q"], id_to_label.get(target, "other"))
                rel_ann = topic_rel.get(cat, {target})

                clip_s = c["clip_score"].values.astype("float32")
                itm_s  = c["itm"].values.astype("float32")
                itc_s  = c["itc"].values.astype("float32")
                prob_s = 1.0 / (1.0 + np.exp(-itm_s))

                if cw == 1.0:
                    final_s = minmax_normalize(clip_s)
                elif fusion_mode == "minmax_prob":
                    final_s = cw * minmax_normalize(clip_s) + (1.0 - cw) * prob_s
                elif fusion_mode == "zscore_itm_only":
                    w_c = 0.3 * cw
                    final_s = w_c * _zscore(clip_s) + (1.0 - w_c) * _zscore(itm_s)
                else:
                    w_c = 0.3 * cw
                    rest = 1.0 - w_c
                    final_s = w_c * _zscore(clip_s) + (rest / 3.0) * _zscore(itc_s) + (rest * 2.0 / 3.0) * _zscore(itm_s)

                order = np.argsort(-final_s, kind="stable")
                ids = c["image_id"].values[order].astype(int)

                clip_hits = np.where(c["image_id"].values.astype(int) == target)[0]
                clip_rk = int(clip_hits[0] + 1) if len(clip_hits) else 999

                hits = np.where(ids == target)[0]
                rk = int(hits[0] + 1) if len(hits) else 999

                r1_list.append(1.0 if rk == 1 else 0.0)
                r5_list.append(1.0 if rk <= 5 else 0.0)
                r10_list.append(1.0 if rk <= 10 else 0.0)
                mrr_list.append(1.0 / rk if rk <= 50 else 0.0)

                top5_ids = ids[:5]
                top5_lbls = [id_to_label.get(x, "other") for x in top5_ids]
                p5_label_list.append(sum(1 for l in top5_lbls if l == cat) / 5.0)
                p5_ann_list.append(sum(1 for x in top5_ids if x in rel_ann) / 5.0)
                hard_neg_list.append(sum(1 for l in top5_lbls if l != cat and l != "other") / 5.0)

                rank_shifts.append({
                    "query": r["q"],
                    "target": target,
                    "category": cat,
                    "clip_rank": clip_rk,
                    "final_rank": rk,
                    "shift": (clip_rk - rk) if (clip_rk <= 50 and rk <= 50) else 0,
                    "top1_id": int(ids[0]),
                    "clip_top1_id": int(c["image_id"].values[0]),
                })

            ci_r1 = bootstrap_ci(r1_list)
            ci_r5 = bootstrap_ci(r5_list)
            ci_mrr = bootstrap_ci(mrr_list)

            entry = {
                "config": cfg_name,
                "clip_weight": cw,
                "blip_weight": bw,
                "fusion_mode": fusion_mode,
                "R@1": round(float(np.mean(r1_list)), 4),
                "R@1_ci": [round(ci_r1[0], 4), round(ci_r1[1], 4)],
                "R@5": round(float(np.mean(r5_list)), 4),
                "R@5_ci": [round(ci_r5[0], 4), round(ci_r5[1], 4)],
                "R@10": round(float(np.mean(r10_list)), 4),
                "MRR": round(float(np.mean(mrr_list)), 4),
                "MRR_ci": [round(ci_mrr[0], 4), round(ci_mrr[1], 4)],
                "P@5_label": round(float(np.mean(p5_label_list)), 4),
                "P@5_coco_ann": round(float(np.mean(p5_ann_list)), 4),
                "Confuser@5": round(float(np.mean(hard_neg_list)), 4),
                "CandidateHit@50": round(float(np.mean([1.0 if x["clip_rank"] <= 50 else 0.0 for x in rank_shifts])), 4),
                "rank_shifts": rank_shifts if (fusion_mode == "zscore_itm_itc" and cfg_name in ["CLIP-only", "BLIP-heavy"]) else [],
            }
            fusion_ablation.append({k: v for k, v in entry.items() if k != "rank_shifts"})
            if fusion_mode == "zscore_itm_itc":
                exp1_setA.append(entry)

    results["exp1_setA_60"] = exp1_setA
    results["fusion_ablation_60"] = fusion_ablation

    # =========================================================================
    # EXP 2: Khảo sát theo số ứng viên N = 10, 20, 30, 50 trên Set A (60 caption)
    # =========================================================================
    print("3. Chạy Exp 2: Khảo sát số ứng viên N = 10, 20, 30, 50 trên Set A (60 caption)...")
    exp_N_60 = []
    for n_cand in [10, 20, 30, 50]:
        for cfg_name in ["CLIP-only", "CLIP-heavy", "Balanced", "BLIP-heavy", "BLIP-only"]:
            cw = WEIGHT_CONFIGS[cfg_name]["clip_weight"]
            r1_l, r5_l, mrr_l, hit_l, hn_l = [], [], [], [], []
            for r in tune_rows:
                c = r["category_adjusted"].iloc[:n_cand].copy()
                target = int(r["target"])
                cat = q_to_cat.get(r["q"], id_to_label.get(target, "other"))
                clip_s = c["clip_score"].values.astype("float32")
                itm_s  = c["itm"].values.astype("float32")
                itc_s  = c["itc"].values.astype("float32")
                if cw == 1.0:
                    final_s = minmax_normalize(clip_s)
                else:
                    w_c = 0.3 * cw
                    rest = 1.0 - w_c
                    final_s = w_c * _zscore(clip_s) + (rest / 3.0) * _zscore(itc_s) + (rest * 2.0 / 3.0) * _zscore(itm_s)
                order = np.argsort(-final_s, kind="stable")
                ids = c["image_id"].values[order].astype(int)
                hits = np.where(ids == target)[0]
                rk = int(hits[0] + 1) if len(hits) else 999
                hit_l.append(1.0 if rk <= n_cand else 0.0)
                r1_l.append(1.0 if rk == 1 else 0.0)
                r5_l.append(1.0 if rk <= 5 else 0.0)
                mrr_l.append(1.0 / rk if rk <= n_cand else 0.0)
                top5_lbls = [id_to_label.get(x, "other") for x in ids[:5]]
                hn_l.append(sum(1 for l in top5_lbls if l != cat and l != "other") / 5.0)
            exp_N_60.append({
                "N": n_cand,
                "config": cfg_name,
                "clip_weight": cw,
                "CandidateHit": round(float(np.mean(hit_l)), 4),
                "R@1": round(float(np.mean(r1_l)), 4),
                "R@5": round(float(np.mean(r5_l)), 4),
                "MRR": round(float(np.mean(mrr_l)), 4),
                "Confuser@5": round(float(np.mean(hn_l)), 4),
            })
    results["exp_N_60"] = exp_N_60

    # =========================================================================
    # EXP 3: Khảo sát 7 Prompt Templates trên Set A (300 caption) & Set B (30 chủ đề) ở Tầng 1 CLIP
    # =========================================================================
    print("4. Chạy Exp 3: Khảo sát 7 Prompt Templates trên Set A (300 caption) và Set B (30 chủ đề)...")
    E = emb_matrix.astype("float32")
    all_ids = meta["image_id"].values.astype(int)
    gt_A300 = np.array([int(q["expected_image_id"]) for q in set_A_300])
    gi_A300 = np.array([np.where(all_ids == g)[0][0] for g in gt_A300])

    exp_templates = []
    for tmpl_key in PROMPT_TEMPLATES:
        vecs_A = np.vstack([encode_query(q["query_en"], "en", tmpl_key, use_cache=True) for q in set_A_300])
        sc_A = vecs_A @ E.T
        target_sc = sc_A[np.arange(len(vecs_A)), gi_A300][:, None]
        ranks_A = (sc_A > target_sc).sum(axis=1) + 1

        vecs_B = np.vstack([encode_query(q["query_en"], "en", tmpl_key, use_cache=True) for q in set_B_30])
        sc_B = vecs_B @ E.T
        b_r1, b_r5, b_p5, b_mrr = [], [], [], []
        for qi, q in enumerate(set_B_30):
            top50_idx = np.argsort(-sc_B[qi])[:50]
            top50_ids = all_ids[top50_idx].tolist()
            rel = q["relevant_ids"]
            b_r1.append(recall_at_k(top50_ids, rel, 1))
            b_r5.append(recall_at_k(top50_ids, rel, 5))
            b_p5.append(precision_at_k(top50_ids, rel, 5))
            b_mrr.append(mrr(top50_ids, rel))

        ranks_A60 = ranks_A.reshape(10, 30)[:, :6].ravel()

        exp_templates.append({
            "template": tmpl_key,
            "A300_R@1": round(float(np.mean(ranks_A == 1)), 4),
            "A300_R@5": round(float(np.mean(ranks_A <= 5)), 4),
            "A300_R@10": round(float(np.mean(ranks_A <= 10)), 4),
            "A300_Hit@20": round(float(np.mean(ranks_A <= 20)), 4),
            "A300_Hit@50": round(float(np.mean(ranks_A <= 50)), 4),
            "A300_Hit@100": round(float(np.mean(ranks_A <= 100)), 4),
            "A300_MRR@50": round(float(np.mean(np.where(ranks_A <= 50, 1.0 / ranks_A, 0.0))), 4),
            "A300_MRR_full": round(float(np.mean(1.0 / ranks_A)), 4),
            "A60_R@1": round(float(np.mean(ranks_A60 == 1)), 4),
            "A60_R@5": round(float(np.mean(ranks_A60 <= 5)), 4),
            "A60_Hit@20": round(float(np.mean(ranks_A60 <= 20)), 4),
            "A60_Hit@50": round(float(np.mean(ranks_A60 <= 50)), 4),
            "A60_MRR@50": round(float(np.mean(np.where(ranks_A60 <= 50, 1.0 / ranks_A60, 0.0))), 4),
            "B30_R@1": round(float(np.mean(b_r1)), 4),
            "B30_R@5": round(float(np.mean(b_r5)), 4),
            "B30_P@5": round(float(np.mean(b_p5)), 4),
            "B30_MRR": round(float(np.mean(b_mrr)), 4),
        })
    results["exp_templates"] = exp_templates

    # =========================================================================
    # EXP 3B: Khảo sát hệ số Category Prior Weight w_prior in [0.0..0.8] trên 300 caption
    # =========================================================================
    print("5. Chạy Exp 3B: Khảo sát hệ số Category Prior Weight trên 300 caption...")
    V_ens = np.vstack([encode_query(q["query_en"], "en", "ensemble", use_cache=True) for q in set_A_300])
    prior_vec = _clip_category_prior()
    prior_ablation = []
    for wp in [0.0, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80]:
        V_adj = V_ens - wp * prior_vec
        V_adj = V_adj / np.linalg.norm(V_adj, axis=1, keepdims=True)
        sc = V_adj @ E.T
        tsc = sc[np.arange(len(V_adj)), gi_A300][:, None]
        rks = (sc > tsc).sum(axis=1) + 1
        prior_ablation.append({
            "prior_weight": wp,
            "A300_R@1": round(float(np.mean(rks == 1)), 4),
            "A300_R@5": round(float(np.mean(rks <= 5)), 4),
            "A300_Hit@20": round(float(np.mean(rks <= 20)), 4),
            "A300_Hit@50": round(float(np.mean(rks <= 50)), 4),
            "A300_Hit@100": round(float(np.mean(rks <= 100)), 4),
            "A300_MRR@50": round(float(np.mean(np.where(rks <= 50, 1.0 / rks, 0.0))), 4),
        })
    results["prior_ablation"] = prior_ablation

    # =========================================================================
    # EXP 4: Đánh giá Set B (30 câu chủ đề) & Đa ngôn ngữ EN/VI trên Set C (20 cặp câu)
    # =========================================================================
    print("6. Chạy Exp 4: Đánh giá Set B (30 câu) và Đa ngôn ngữ EN/VI trên Set C (20 cặp câu)...")
    set_B_clip = []
    for q in set_B_30:
        cands = retrieve_candidates(q["query_en"], faiss_index, meta, candidate_n=50, lang="en", template_key="category_adjusted")
        ids = cands["image_id"].astype(int).tolist()
        rel = q["relevant_ids"]
        set_B_clip.append({
            "query_id": q["query_id"],
            "category": q["expected_label"],
            "R@1": recall_at_k(ids, rel, 1),
            "R@5": recall_at_k(ids, rel, 5),
            "P@5": precision_at_k(ids, rel, 5),
            "MRR": mrr(ids, rel),
        })
    results["set_B_30_clip"] = {
        "R@1": round(float(np.mean([x["R@1"] for x in set_B_clip])), 4),
        "R@5": round(float(np.mean([x["R@5"] for x in set_B_clip])), 4),
        "P@5": round(float(np.mean([x["P@5"] for x in set_B_clip])), 4),
        "MRR": round(float(np.mean([x["MRR"] for x in set_B_clip])), 4),
        "per_category_P@5": {
            cat: round(float(np.mean([x["P@5"] for x in set_B_clip if x["category"] == cat])), 4)
            for cat in TOP_CATEGORIES
        }
    }

    with (ANNOTATIONS_DIR / "instances_val2017.json").open(encoding="utf-8") as f:
        inst_data = json.load(f)
    horse_cat_ids = [c["id"] for c in inst_data["categories"] if c["name"] == "horse"]
    indexed_set = set(meta["image_id"].astype(int))
    horse_rel = {a["image_id"] for a in inst_data["annotations"] if a["category_id"] in horse_cat_ids and a["image_id"] in indexed_set}

    c_pairs = []
    for idx, (en_q, vi_q, lbl) in enumerate(CUSTOM_QUERIES_C):
        rel = horse_rel if lbl == "other" else topic_rel[lbl]
        c_pairs.append({
            "idx": idx,
            "en": en_q,
            "vi": vi_q,
            "label": "horse (other)" if lbl == "other" else lbl,
            "is_top10": lbl != "other",
            "relevant_ids": rel,
        })

    print("   Dịch 20 câu tiếng Việt Bộ C bằng EnViT5...")
    vi_translations = {}
    trans_times_ms = []
    for item in c_pairs:
        t0 = perf_counter()
        tr = translate_query(item["vi"], "vi")
        dt = (perf_counter() - t0) * 1000.0
        vi_translations[item["idx"]] = tr
        trans_times_ms.append(dt)

    # Pre-warm _BLIP_VEC_CACHE từ các ảnh hay xuất hiện của Bộ C (N=10 cho nhanh, vì 20 câu × 10 ảnh = tối đa 200 ảnh)
    print("   Chấm điểm 7 chiến lược ngôn ngữ trên Bộ C (20 cặp truy vấn, N=10 cho BLIP)...")
    lang_strategies = []

    def eval_c_strategy(name, get_ranked_ids_fn):
        r1_all, r5_all, p5_all, mrr_all = [], [], [], []
        r1_19, r5_19, p5_19, mrr_19 = [], [], [], []
        lat_ms = []
        per_q = []
        for item in c_pairs:
            t0 = perf_counter()
            ranked_ids = get_ranked_ids_fn(item)
            dt = (perf_counter() - t0) * 1000.0
            lat_ms.append(dt)
            rel = item["relevant_ids"]
            r1 = recall_at_k(ranked_ids, rel, 1)
            r5 = recall_at_k(ranked_ids, rel, 5)
            p5 = precision_at_k(ranked_ids, rel, 5)
            m  = mrr(ranked_ids, rel)
            r1_all.append(r1); r5_all.append(r5); p5_all.append(p5); mrr_all.append(m)
            if item["is_top10"]:
                r1_19.append(r1); r5_19.append(r5); p5_19.append(p5); mrr_19.append(m)
            per_q.append({
                "idx": item["idx"], "en": item["en"], "vi": item["vi"],
                "translated_en": vi_translations.get(item["idx"], ""),
                "label": item["label"], "R@1": r1, "R@5": r5, "P@5": p5, "MRR": round(m, 4),
                "top5_ids": ranked_ids[:5],
            })
        print(f"     -> {name}: All20 P@5={np.mean(p5_all):.4f} R@1={np.mean(r1_all):.4f} MRR={np.mean(mrr_all):.4f} ({np.mean(lat_ms):.1f} ms)")
        return {
            "strategy": name,
            "all20_R@1": round(float(np.mean(r1_all)), 4),
            "all20_R@5": round(float(np.mean(r5_all)), 4),
            "all20_P@5": round(float(np.mean(p5_all)), 4),
            "all20_MRR": round(float(np.mean(mrr_all)), 4),
            "top19_R@1": round(float(np.mean(r1_19)), 4),
            "top19_R@5": round(float(np.mean(r5_19)), 4),
            "top19_P@5": round(float(np.mean(p5_19)), 4),
            "top19_MRR": round(float(np.mean(mrr_19)), 4),
            "avg_latency_ms": round(float(np.mean(lat_ms)), 2),
            "per_query": per_q,
        }

    # S1: VI Raw -> English CLIP
    lang_strategies.append(eval_c_strategy(
        "S1: VI trực tiếp vào CLIP tiếng Anh (Đối chứng)",
        lambda item: retrieve_candidates(item["vi"], faiss_index, meta, candidate_n=10, lang="en", template_key="plain", use_cache=False)["image_id"].astype(int).tolist()
    ))
    # S2: VI -> Multilingual CLIP-only
    lang_strategies.append(eval_c_strategy(
        "S2: VI → Multilingual CLIP-only (Tầng 1 trực tiếp)",
        lambda item: retrieve_candidates(item["vi"], faiss_index, meta, candidate_n=10, lang="vi", template_key="category_adjusted", use_cache=False)["image_id"].astype(int).tolist()
    ))
    # S3: VI -> EnViT5 -> English CLIP-only
    lang_strategies.append(eval_c_strategy(
        "S3: VI → Dịch tự động EnViT5 → English CLIP-only",
        lambda item: retrieve_candidates(vi_translations[item["idx"]], faiss_index, meta, candidate_n=10, lang="en", template_key="category_adjusted", use_cache=False)["image_id"].astype(int).tolist()
    ))
    # S4: VI -> Multilingual CLIP + BLIP-heavy (EnViT5 translation, N=10)
    lang_strategies.append(eval_c_strategy(
        "S4: VI → Multilingual CLIP + BLIP-heavy (dịch EnViT5, N=10)",
        lambda item: search_and_rerank(item["vi"], vi_translations[item["idx"]], faiss_index, meta, candidate_n=10, top_k=5, clip_weight=0.35, lang="vi", template_key="category_adjusted", use_cache=True)[1]["image_id"].astype(int).tolist()
    ))
    # S5: VI -> Multilingual CLIP + BLIP-heavy (Manual EN reference, N=10)
    lang_strategies.append(eval_c_strategy(
        "S5: VI → Multilingual CLIP + BLIP-heavy (EN tham chiếu, N=10)",
        lambda item: search_and_rerank(item["vi"], item["en"], faiss_index, meta, candidate_n=10, top_k=5, clip_weight=0.35, lang="vi", template_key="category_adjusted", use_cache=True)[1]["image_id"].astype(int).tolist()
    ))
    # S6: EN -> English CLIP-only (N=10)
    lang_strategies.append(eval_c_strategy(
        "S6: EN gốc → English CLIP-only (Tầng 1, N=10)",
        lambda item: retrieve_candidates(item["en"], faiss_index, meta, candidate_n=10, lang="en", template_key="category_adjusted", use_cache=False)["image_id"].astype(int).tolist()
    ))
    # S7: EN -> English CLIP + BLIP-heavy (N=10)
    lang_strategies.append(eval_c_strategy(
        "S7: EN gốc → English CLIP + BLIP-heavy (2 tầng, N=10)",
        lambda item: search_and_rerank(item["en"], item["en"], faiss_index, meta, candidate_n=10, top_k=5, clip_weight=0.35, lang="en", template_key="category_adjusted", use_cache=True)[1]["image_id"].astype(int).tolist()
    ))

    results["exp_lang_C"] = lang_strategies
    results["vi_translations"] = [
        {"idx": item["idx"], "vi": item["vi"], "en_ref": item["en"], "en_envit5": vi_translations[item["idx"]], "trans_ms": round(trans_times_ms[i], 1)}
        for i, item in enumerate(c_pairs)
    ]

    # =========================================================================
    # EXP 5: Đo Latency thực tế (Cold / Cached Vision) và So sánh cấu trúc chỉ mục FAISS
    # =========================================================================
    print("7. Chạy Exp 5: Đo Latency thực tế và Benchmark FAISS FlatIP vs HNSW...")
    vecs_300 = np.vstack([encode_query(q["query_en"], "en", "category_adjusted", use_cache=True) for q in set_A_300])

    t0 = perf_counter()
    for _ in range(10):
        _, idx_flat = faiss_index.search(vecs_300, 50)
    flat_ms_per_q = ((perf_counter() - t0) / (10 * len(vecs_300))) * 1000.0

    hnsw_index = faiss.IndexHNSWFlat(512, 32, faiss.METRIC_INNER_PRODUCT)
    hnsw_index.hnsw.efConstruction = 64
    hnsw_index.hnsw.efSearch = 64
    hnsw_index.add(E)

    t0 = perf_counter()
    for _ in range(10):
        _, idx_hnsw = hnsw_index.search(vecs_300, 50)
    hnsw_ms_per_q = ((perf_counter() - t0) / (10 * len(vecs_300))) * 1000.0

    overlap_top5 = np.mean([len(set(idx_flat[i, :5]) & set(idx_hnsw[i, :5])) / 5.0 for i in range(len(vecs_300))])
    overlap_top50 = np.mean([len(set(idx_flat[i, :50]) & set(idx_hnsw[i, :50])) / 50.0 for i in range(len(vecs_300))])

    t_encode_en_list = []
    t_faiss_list = []
    t_blip_20_cold = []
    t_blip_20_cached_vec = []

    for q in set_A_10[:3]:
        t0 = perf_counter()
        encode_query(q["query_en"], "en", "category_adjusted", use_cache=False)
        t_encode_en_list.append((perf_counter() - t0) * 1000.0)

        t0 = perf_counter()
        c20 = retrieve_candidates(q["query_en"], faiss_index, meta, candidate_n=20, lang="en", template_key="category_adjusted", use_cache=False)
        t_faiss_list.append((perf_counter() - t0) * 1000.0)

        _BLIP_VEC_CACHE.clear()
        _BLIP_PAIR_CACHE.clear()
        t0 = perf_counter()
        compute_blip_itm_itc(c20["image_path"].tolist(), q["query_en"], use_cache=False)
        t_blip_20_cold.append((perf_counter() - t0) * 1000.0)

        _BLIP_PAIR_CACHE.clear()
        t0 = perf_counter()
        compute_blip_itm_itc(c20["image_path"].tolist(), q["query_en"], use_cache=False)
        t_blip_20_cached_vec.append((perf_counter() - t0) * 1000.0)

    emb_mb = IMAGE_EMBEDDING_CACHE.stat().st_size / (1024 ** 2)
    idx_mb = FAISS_INDEX_FILE.stat().st_size / (1024 ** 2)

    results["system_perf"] = {
        "faiss_flat_ms_per_query": round(flat_ms_per_q, 4),
        "faiss_hnsw_ms_per_query": round(hnsw_ms_per_q, 4),
        "hnsw_overlap_top5": round(float(overlap_top5), 4),
        "hnsw_overlap_top50": round(float(overlap_top50), 4),
        "encode_query_en_ms_mean": round(float(np.mean(t_encode_en_list)), 2),
        "retrieve_total_ms_mean": round(float(np.mean(t_faiss_list)), 2),
        "blip_20_cold_ms_mean": round(float(np.mean(t_blip_20_cold)), 2),
        "blip_20_per_img_cold_ms": round(float(np.mean(t_blip_20_cold) / 20.0), 2),
        "blip_20_cached_vision_ms_mean": round(float(np.mean(t_blip_20_cached_vec)), 2),
        "blip_20_per_img_cached_vision_ms": round(float(np.mean(t_blip_20_cached_vec) / 20.0), 2),
        "envit5_trans_ms_mean": round(float(np.mean(trans_times_ms[1:])), 2),
        "embeddings_npz_MiB": round(emb_mb, 2),
        "faiss_index_MiB": round(idx_mb, 2),
        "total_index_MiB": round(emb_mb + idx_mb, 2),
        "total_eval_runtime_s": round(perf_counter() - t_start, 2),
    }

    out_json = OUTPUT_DIR / "new_eval_metrics.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✅ Đã lưu toàn bộ số liệu mới vào: {out_json}")
    print(f"⏱️ Tổng thời gian chạy: {results['system_perf']['total_eval_runtime_s']} giây")


if __name__ == "__main__":
    main()
