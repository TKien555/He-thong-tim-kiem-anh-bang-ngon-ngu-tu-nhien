# -*- coding: utf-8 -*-
"""
evaluate.py — Đánh giá hệ thống tìm kiếm ảnh COCO:
  - Bộ A (caption): 300 truy vấn, ground truth là chính ảnh đó → Recall@1, Recall@5, MRR
  - Bộ B (chủ đề):  30 truy vấn 10 chủ đề × 3 cách diễn đạt → Precision@5, Recall@5
  - Bộ C (tự viết): 20 cặp truy vấn EN/VI, chấm theo chủ đề → Precision@5
  - Thí nghiệm theo trọng số, số ứng viên và mẫu prompt
  - Xuất results_summary.csv và vẽ biểu đồ
"""

import sys
import csv
import json
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    ANNOTATIONS_DIR, CANDIDATE_N, CANDIDATE_N_LIST, DEFAULT_CLIP_WEIGHT, DEFAULT_TEMPLATE,
    EVAL_TOP_K, OUTPUT_DIR, PROMPT_TEMPLATES, RESULTS_DETAIL_CSV,
    RESULTS_SUMMARY_CSV, TOP_CATEGORIES, WEIGHT_CONFIGS,
)
from indexing import build_index
from search import search_and_rerank

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ===========================================================================
# Metric helpers
# ===========================================================================
def recall_at_k(ranked_ids: list, relevant_ids: set, k: int) -> float:
    return float(any(rid in relevant_ids for rid in ranked_ids[:k]))


def precision_at_k(ranked_ids: list, relevant_ids: set, k: int) -> float:
    return sum(rid in relevant_ids for rid in ranked_ids[:k]) / max(k, 1)


def mrr(ranked_ids: list, relevant_ids: set) -> float:
    for rank, rid in enumerate(ranked_ids, start=1):
        if rid in relevant_ids:
            return 1.0 / rank
    return 0.0


# ===========================================================================
# Bộ truy vấn A — Caption queries
# ===========================================================================
def build_query_set_A(metadata_df: pd.DataFrame, n_per_category: int = 30) -> list[dict]:
    """
    Chọn n_per_category ảnh cho mỗi category trong TOP_CATEGORIES.
    Dùng caption COCO đầu tiên làm câu truy vấn.
    Ground truth = chính image_id đó.
    """
    rows = []
    for cat in TOP_CATEGORIES:
        cat_df = metadata_df[metadata_df["label"] == cat]
        # Lấy tối đa n_per_category ảnh có caption
        cat_df = cat_df[cat_df["captions"].fillna("") != ""].head(n_per_category)
        for _, row in cat_df.iterrows():
            first_caption = str(row["captions"]).split(" | ")[0].strip()
            if not first_caption:
                continue
            rows.append({
                "set":         "A",
                "query_id":    f"A_{row['image_id']}",
                "query_en":    first_caption,
                "query_vi":    "",           # không có bản tiếng Việt cho bộ A
                "lang":        "en",
                "expected_image_id": int(row["image_id"]),
                "expected_label":    cat,
                "relevant_ids": {int(row["image_id"])},  # 1 đáp án
            })
    return rows


# ===========================================================================
# Bộ truy vấn B — Chủ đề (Topic queries)
# ===========================================================================
TOPIC_TEMPLATES_B = {
    "dog":      ["a dog", "a puppy or dog playing", "canine in a photo"],
    "cat":      ["a cat", "a domestic cat or kitten", "feline animal"],
    "pizza":    ["a pizza", "a slice of pizza with toppings", "round pizza dish"],
    "train":    ["a train", "a locomotive on tracks", "railway vehicle"],
    "bus":      ["a bus", "a large public bus", "city transit bus"],
    "airplane": ["an airplane", "a plane flying or at airport", "aircraft in photo"],
    "giraffe":  ["a giraffe", "a tall giraffe animal", "giraffe with long neck"],
    "bed":      ["a bed", "a bedroom bed with pillows", "sleeping bed furniture"],
    "laptop":   ["a laptop", "a laptop computer on desk", "notebook computer"],
    "bicycle":  ["a bicycle", "a bike or cycling", "two-wheeled bicycle"],
}


def load_topic_relevance(metadata_df: pd.DataFrame) -> dict[str, set[int]]:
    """Lấy toàn bộ ảnh có đối tượng thuộc chủ đề trong chỉ mục COCO."""
    path = ANNOTATIONS_DIR / "instances_val2017.json"
    with path.open(encoding="utf-8") as file:
        instances = json.load(file)
    indexed_ids = set(metadata_df["image_id"].astype(int))
    relevant = {category: set() for category in TOP_CATEGORIES}
    categories = {
        item["id"]: item["name"]
        for item in instances["categories"] if item["name"] in relevant
    }
    for annotation in instances["annotations"]:
        category = categories.get(annotation["category_id"])
        image_id = annotation["image_id"]
        if category and image_id in indexed_ids:
            relevant[category].add(image_id)
    return relevant


def build_query_set_B(
    metadata_df: pd.DataFrame, topic_relevance: dict[str, set[int]] | None = None,
) -> list[dict]:
    if topic_relevance is None:
        topic_relevance = load_topic_relevance(metadata_df)
    rows = []
    for cat, templates in TOPIC_TEMPLATES_B.items():
        relevant_ids = topic_relevance[cat]
        for tmpl in templates:
            rows.append({
                "set":           "B",
                "query_id":      f"B_{cat}_{templates.index(tmpl)}",
                "query_en":      tmpl,
                "query_vi":      "",
                "lang":          "en",
                "expected_image_id": None,
                "expected_label":    cat,
                "relevant_ids":  relevant_ids,
            })
    return rows


# ===========================================================================
# Bộ truy vấn C — Tự viết (Complex queries) + phiên bản tiếng Việt
# ===========================================================================
CUSTOM_QUERIES_C = [
    # EN query                                              | VI query                                        | label
    ("a man riding a horse on a beach",                    "một người đang cưỡi ngựa trên bãi biển",         "other"),
    ("children playing with a dog in a park",              "trẻ em đang chơi với chó trong công viên",        "dog"),
    ("a cat sitting on top of a laptop",                   "một con mèo ngồi trên laptop",                    "cat"),
    ("two dogs running in a field",                        "hai con chó đang chạy trên cánh đồng",            "dog"),
    ("an airplane flying over the ocean",                  "một chiếc máy bay bay qua đại dương",             "airplane"),
    ("a pizza with pepperoni on a wooden table",           "một chiếc pizza pepperoni trên bàn gỗ",           "pizza"),
    ("a giraffe and zebra in the same frame",              "một con hươu cao cổ và ngựa vằn cùng khung hình", "giraffe"),
    ("a yellow school bus on a city street",               "một chiếc xe bus màu vàng trên phố",              "bus"),
    ("a person sleeping on a bed with white sheets",       "một người đang ngủ trên giường ga trắng",         "bed"),
    ("a laptop open next to a coffee cup",                 "một chiếc laptop mở cạnh tách cà phê",            "laptop"),
    ("a blue bicycle parked in front of a shop",           "một chiếc xe đạp xanh đậu trước cửa hàng",       "bicycle"),
    ("a steam train going through a tunnel",               "một đoàn tàu hơi nước đi qua hầm",               "train"),
    ("a group of cats lying in the sun",                   "một nhóm mèo đang nằm phơi nắng",                "cat"),
    ("a small dog carrying a stick in its mouth",          "một con chó nhỏ ngậm cành cây trong miệng",      "dog"),
    ("a large pizza shared by a family",                   "một chiếc pizza lớn của cả gia đình",             "pizza"),
    ("an airplane at night with lights on",                "một chiếc máy bay vào ban đêm với đèn sáng",      "airplane"),
    ("a child riding a bicycle with training wheels",      "một đứa trẻ đi xe đạp có bánh phụ",              "bicycle"),
    ("a tall giraffe eating leaves from a tree",           "một con hươu cao cổ đang ăn lá cây",              "giraffe"),
    ("a modern laptop with a colorful screen wallpaper",   "một chiếc laptop hiện đại với hình nền màu sắc",  "laptop"),
    ("a double-decker bus at a tourist attraction",        "một chiếc xe bus 2 tầng tại điểm du lịch",       "bus"),
]


def build_query_set_C(
    metadata_df: pd.DataFrame, topic_relevance: dict[str, set[int]] | None = None,
) -> list[dict]:
    if topic_relevance is None:
        topic_relevance = load_topic_relevance(metadata_df)
    rows = []
    for i, (en, vi, lbl) in enumerate(CUSTOM_QUERIES_C):
        relevant_ids = topic_relevance.get(lbl, set())

        # English version
        rows.append({
            "set":           "C",
            "query_id":      f"C_{i:02d}_en",
            "query_en":      en,
            "query_vi":      "",
            "lang":          "en",
            "expected_image_id": None,
            "expected_label":    lbl,
            "relevant_ids":  relevant_ids,
        })
        # Vietnamese version (multilingual CLIP)
        rows.append({
            "set":           "C",
            "query_id":      f"C_{i:02d}_vi",
            "query_en":      en,          # dùng cho BLIP-ITM
            "query_vi":      vi,
            "lang":          "vi",
            "expected_image_id": None,
            "expected_label":    lbl,
            "relevant_ids":  relevant_ids,
        })
    return rows


# ===========================================================================
# Chạy một truy vấn → metrics
# ===========================================================================
def run_one_query(
    q: dict,
    faiss_index,
    metadata_df: pd.DataFrame,
    candidate_n: int = CANDIDATE_N,
    top_k: int = EVAL_TOP_K,
    clip_weight: float = DEFAULT_CLIP_WEIGHT,
    template_key: str = DEFAULT_TEMPLATE,
    use_cache: bool = True,
) -> dict:
    """
    Chạy pipeline tìm kiếm cho một query, trả về dict metric.
    """
    query_text = q["query_vi"] if q["lang"] == "vi" and q["query_vi"] else q["query_en"]
    query_en   = q["query_en"]  # cho BLIP

    t0 = perf_counter()
    try:
        topk_df, all_cands, timing = search_and_rerank(
            query_text=query_text,
            query_en=query_en,
            faiss_index=faiss_index,
            metadata_df=metadata_df,
            candidate_n=candidate_n,
            top_k=top_k,
            clip_weight=clip_weight,
            lang=q["lang"],
            template_key=template_key,
            use_cache=use_cache,
        )
    except Exception as e:
        return {
            "query_id": q["query_id"], "set": q["set"],
            "query_en": q["query_en"], "lang": q["lang"],
            "expected_label": q.get("expected_label", ""),
            "recall_at_1": float("nan"), "recall_at_5": float("nan"),
            "precision_at_5": float("nan"), "mrr": float("nan"),
            "candidate_hit": float("nan"), "top5_labels": "", "top5_ids": "",
            "retrieval_s": 0.0, "reranking_s": 0.0, "total_s": perf_counter() - t0,
            "error": str(e),
        }

    ranked_ids   = topk_df["image_id"].astype(int).tolist()
    ranked_labels = topk_df["label"].tolist()
    all_ranked_ids = all_cands["image_id"].astype(int).tolist()
    relevant_ids = q.get("relevant_ids", set())

    # For set A: 1 ground truth image
    if q["set"] == "A" and q.get("expected_image_id"):
        relevant_ids = {int(q["expected_image_id"])}

    # Metrics
    r1 = recall_at_k(ranked_ids, relevant_ids, 1) if relevant_ids else float("nan")
    r5 = recall_at_k(ranked_ids, relevant_ids, 5) if relevant_ids else float("nan")
    p5 = precision_at_k(ranked_ids, relevant_ids, 5) if relevant_ids else float("nan")
    m  = mrr(all_ranked_ids, relevant_ids) if relevant_ids else float("nan")
    candidate_hit = float(not relevant_ids.isdisjoint(all_ranked_ids)) if relevant_ids else float("nan")

    return {
        "query_id":       q["query_id"],
        "set":            q["set"],
        "query_en":       q["query_en"],
        "query_text":     query_text,
        "lang":           q["lang"],
        "expected_label": q.get("expected_label", ""),
        "recall_at_1":    round(r1, 4),
        "recall_at_5":    round(r5, 4),
        "precision_at_5": round(p5, 4),
        "mrr":            round(m, 4),
        "candidate_hit":  candidate_hit,
        "retrieval_s":    timing["retrieval_s"],
        "reranking_s":    timing["reranking_s"],
        "total_s":        timing["total_s"],
        "top5_labels":    "|".join(ranked_labels[:5]),
        "top5_ids":       "|".join(str(x) for x in ranked_ids[:5]),
    }


# ===========================================================================
# Lưới thí nghiệm
# ===========================================================================
def run_grid_experiment(
    faiss_index,
    metadata_df: pd.DataFrame,
    query_sets: list[dict],
    experiment_name: str = "baseline",
    candidate_n: int = CANDIDATE_N,
    clip_weight: float = DEFAULT_CLIP_WEIGHT,
    template_key: str = DEFAULT_TEMPLATE,
    use_cache: bool = True,
    subset_size: int | None = None,
) -> pd.DataFrame:
    """
    Chạy pipeline trên query_sets với 1 cấu hình.
    subset_size: lấy mẫu để chạy nhanh nếu cần.
    """
    if subset_size:
        import random
        queries = random.sample(query_sets, min(subset_size, len(query_sets)))
    else:
        queries = query_sets

    rows = []
    for q in tqdm(queries, desc=f"[{experiment_name}] Đánh giá"):
        row = run_one_query(
            q, faiss_index, metadata_df,
            candidate_n=candidate_n, top_k=EVAL_TOP_K,
            clip_weight=clip_weight, template_key=template_key,
            use_cache=use_cache,
        )
        row["experiment"] = experiment_name
        row["candidate_n"] = candidate_n
        row["clip_weight"] = clip_weight
        row["template_key"] = template_key
        rows.append(row)

    return pd.DataFrame(rows)


def compute_summary(df: pd.DataFrame, experiment: str, config_name: str,
                    candidate_n: int, clip_weight: float, template_key: str,
                    index_mb: float) -> dict:
    """Tóm tắt metric từ 1 lần chạy."""
    a = df[df["set"] == "A"]
    b = df[df["set"] == "B"]
    c = df[df["set"] == "C"]

    return {
        "experiment":    experiment,
        "config":        config_name,
        "N":             candidate_n,
        "template":      template_key,
        "clip_weight":   clip_weight,
        "blip_weight":   round(1.0 - clip_weight, 2),
        # Set A
        "A_Recall@1":    round(a["recall_at_1"].mean(), 4) if len(a) else float("nan"),
        "A_Recall@5":    round(a["recall_at_5"].mean(), 4) if len(a) else float("nan"),
        "A_MRR":         round(a["mrr"].mean(), 4) if len(a) else float("nan"),
        "A_CandidateHit": round(a["candidate_hit"].mean(), 4),
        # Set B
        "B_Precision@5": round(b["precision_at_5"].mean(), 4) if len(b) else float("nan"),
        "B_Recall@5":    round(b["recall_at_5"].mean(), 4) if len(b) else float("nan"),
        "C_Precision@5": round(c["precision_at_5"].mean(), 4),
        # Latency (trung bình tổng bộ)
        "latency_retrieval_s": round(df["retrieval_s"].mean(), 4),
        "latency_rerank_s":    round(df["reranking_s"].mean(), 4),
        "latency_total_s":     round(df["total_s"].mean(), 4),
        "index_MB":      round(index_mb, 2),
        "n_queries":     len(df),
        "n_errors":      int(df["error"].notna().sum()) if "error" in df else 0,
    }


# ===========================================================================
# Phân tích lỗi (10 truy vấn thành công / thất bại)
# ===========================================================================
def analyze_errors(detail_df: pd.DataFrame, n_good: int = 5, n_bad: int = 5) -> pd.DataFrame:
    """
    Chọn n_good truy vấn tốt nhất và n_bad tệ nhất từ bộ A/B.
    Tiêu chí: recall_at_5 để xếp hạng.
    """
    sub = detail_df[detail_df["set"].isin(["A", "B"])].dropna(subset=["recall_at_5"])
    good = sub.nlargest(n_good, "recall_at_5")[
        ["query_id", "set", "query_en", "expected_label",
         "recall_at_1", "recall_at_5", "mrr", "top5_labels"]
    ]
    bad = sub.nsmallest(n_bad, "recall_at_5")[
        ["query_id", "set", "query_en", "expected_label",
         "recall_at_1", "recall_at_5", "mrr", "top5_labels"]
    ]
    good["outcome"] = "SUCCESS"
    bad["outcome"]  = "FAILURE"
    return pd.concat([good, bad], ignore_index=True)


# ===========================================================================
# Vẽ biểu đồ
# ===========================================================================
def plot_recall_vs_weight(summary_df: pd.DataFrame):
    """Biểu đồ Recall@5 theo CLIP_WEIGHT."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    weight_data = summary_df[summary_df["experiment"].str.startswith("weight_")].copy()
    weight_data = weight_data.sort_values("clip_weight")

    ax = axes[0]
    ax.plot(weight_data["clip_weight"], weight_data["A_Recall@5"], marker="o", label="Set A Recall@5")
    ax.plot(weight_data["clip_weight"], weight_data["A_MRR"],       marker="s", label="Set A MRR")
    ax.plot(weight_data["clip_weight"], weight_data["B_Precision@5"], marker="^", label="Set B Precision@5")
    ax.set_xlabel("CLIP_WEIGHT (w_clip)")
    ax.set_ylabel("Metric")
    ax.set_title("Metric theo CLIP_WEIGHT (N cố định, template mặc định)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    ax2.plot(weight_data["clip_weight"], weight_data["latency_total_s"], marker="D", color="red")
    ax2.set_xlabel("CLIP_WEIGHT (w_clip)")
    ax2.set_ylabel("Avg Latency (s)")
    ax2.set_title("Latency tổng theo CLIP_WEIGHT")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out = OUTPUT_DIR / "figure_recall_vs_weight.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"🖼️  Đã lưu biểu đồ: {out.name}")


def plot_recall_vs_N(summary_df: pd.DataFrame):
    """Biểu đồ Recall@5 theo số ứng viên N."""
    n_data = summary_df[summary_df["experiment"].str.startswith("N_")].sort_values("N")

    if n_data.empty:
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(n_data["N"], n_data["A_Recall@5"], marker="o", label="Set A Recall@5")
    ax.plot(n_data["N"], n_data["latency_rerank_s"], marker="s", linestyle="--", label="Rerank Latency (s)")
    ax.set_xlabel("Candidate N")
    ax.set_ylabel("Value")
    ax.set_title("Recall@5 và Rerank Latency theo số ứng viên N")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = OUTPUT_DIR / "figure_recall_vs_N.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"🖼️  Đã lưu biểu đồ: {out.name}")


def plot_template_comparison(summary_df: pd.DataFrame):
    """Biểu đồ so sánh các prompt template."""
    tmpl_data = summary_df[summary_df["experiment"].str.startswith("tmpl_")]
    if tmpl_data.empty:
        return

    tmpl_data = tmpl_data.sort_values("A_Recall@5", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(tmpl_data["template"], tmpl_data["A_Recall@5"], color="#4C72B0")
    ax.set_xlabel("Set A Recall@5")
    ax.set_title("So sánh Prompt Template (Recall@5)")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    out = OUTPUT_DIR / "figure_template_comparison.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"🖼️  Đã lưu biểu đồ: {out.name}")


def plot_summary_heatmap(summary_df: pd.DataFrame):
    """Heatmap tổng quan metric theo cấu hình."""
    pivot = summary_df.pivot_table(
        index="config", columns="N", values="A_Recall@5"
    )
    if pivot.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlGnBu")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"N={n}" for n in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title("Heatmap Recall@5 (config × N)")
    plt.colorbar(im, ax=ax)
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=9)
    plt.tight_layout()
    out = OUTPUT_DIR / "figure_heatmap.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"🖼️  Đã lưu biểu đồ: {out.name}")


# ===========================================================================
# Hard-negative analysis (điểm cộng)
# ===========================================================================
def hard_negative_analysis(detail_df: pd.DataFrame, metadata_df: pd.DataFrame) -> pd.DataFrame:
    """
    Với mỗi truy vấn bộ A/B, kiểm tra ảnh sai có CLIP rank cao (hard negative)
    có bị BLIP đẩy xuống không.
    """
    rows = []
    for _, row in detail_df[detail_df["set"] == "A"].iterrows():
        top5 = str(row.get("top5_labels", "")).split("|")
        expected = str(row.get("expected_label", ""))
        hard_neg = sum(1 for l in top5 if l != expected and l != "other")
        rows.append({
            "query_id":    row["query_id"],
            "expected":    expected,
            "top5_labels": "|".join(top5),
            "n_hard_neg_top5": hard_neg,
            "hit@5":       row.get("recall_at_5", 0.0),
        })
    return pd.DataFrame(rows)


# ===========================================================================
# Main evaluation runner
# ===========================================================================
def run_full_evaluation():
    print("=" * 70)
    print("📊 ĐÁNH GIÁ ĐẦY ĐỦ — Project 1: Tìm kiếm ảnh COCO")
    print("=" * 70)

    # Khởi tạo index
    image_model, image_embeddings, faiss_index, metadata_df = build_index()

    # Tính kích thước index
    from config import IMAGE_EMBEDDING_CACHE as EMB_FILE, FAISS_INDEX_FILE as IDX_FILE
    index_mb = sum(
        f.stat().st_size / 1024**2
        for f in [EMB_FILE, IDX_FILE] if f.exists()
    )

    # Tạo bộ truy vấn
    print("\n📋 Tạo bộ truy vấn A, B, C ...")
    set_A = build_query_set_A(metadata_df, n_per_category=30)
    topic_relevance = load_topic_relevance(metadata_df)
    set_B = build_query_set_B(metadata_df, topic_relevance)
    set_C = build_query_set_C(metadata_df, topic_relevance)
    sampled_a = build_query_set_A(metadata_df, n_per_category=6)

    print(f"   Bộ A: {len(set_A)} truy vấn | Bộ B: {len(set_B)} | Bộ C: {len(set_C)}")

    all_detail_rows = []
    summary_rows    = []

    # -----------------------------------------------------------------------
    # Thí nghiệm 1: So sánh 5 cấu hình trọng số (N cố định, template mặc định)
    # -----------------------------------------------------------------------
    print("\n🔬 Thí nghiệm 1: Cấu hình trọng số")
    for config_name, wc in WEIGHT_CONFIGS.items():
        cw = wc["clip_weight"]
        print(f"   → {config_name} (clip_weight={cw})")
        df = run_grid_experiment(
            faiss_index, metadata_df, set_A + set_B,
            experiment_name=f"weight_{config_name}",
            candidate_n=CANDIDATE_N,
            clip_weight=cw,
            template_key=DEFAULT_TEMPLATE,
            use_cache=True,
        )
        all_detail_rows.append(df)
        s = compute_summary(df, f"weight_{config_name}", config_name,
                            CANDIDATE_N, cw, DEFAULT_TEMPLATE, index_mb)
        summary_rows.append(s)

    # -----------------------------------------------------------------------
    # Thí nghiệm 2: So sánh Candidate N (trọng số tốt nhất từ exp 1)
    # -----------------------------------------------------------------------
    print("\n🔬 Thí nghiệm 2: Candidate N")
    best_weight_config = "BLIP-heavy"
    best_cw = WEIGHT_CONFIGS[best_weight_config]["clip_weight"]
    for n in CANDIDATE_N_LIST:
        print(f"   → N={n}")
        df = run_grid_experiment(
            faiss_index, metadata_df, sampled_a + set_B,
            experiment_name=f"N_{n}",
            candidate_n=n,
            clip_weight=best_cw,
            template_key=DEFAULT_TEMPLATE,
            use_cache=True,
        )
        all_detail_rows.append(df)
        s = compute_summary(df, f"N_{n}", best_weight_config,
                            n, best_cw, DEFAULT_TEMPLATE, index_mb)
        summary_rows.append(s)

    # -----------------------------------------------------------------------
    # Thí nghiệm 3: So sánh Prompt Template
    # -----------------------------------------------------------------------
    print("\n🔬 Thí nghiệm 3: Prompt Template")
    for tmpl_name in PROMPT_TEMPLATES:
        print(f"   → template: {tmpl_name}")
        df = run_grid_experiment(
            faiss_index, metadata_df, sampled_a + set_B,
            experiment_name=f"tmpl_{tmpl_name}",
            candidate_n=CANDIDATE_N,
            clip_weight=best_cw,
            template_key=tmpl_name,
            use_cache=True,
        )
        all_detail_rows.append(df)
        s = compute_summary(df, f"tmpl_{tmpl_name}", best_weight_config,
                            CANDIDATE_N, best_cw, tmpl_name, index_mb)
        summary_rows.append(s)

    # -----------------------------------------------------------------------
    # Thí nghiệm 4: So sánh Tiếng Việt / Tiếng Anh (bộ C)
    # -----------------------------------------------------------------------
    print("\n🔬 Thí nghiệm 4: Tiếng Việt vs Tiếng Anh (bộ C)")
    df_c = run_grid_experiment(
        faiss_index, metadata_df, set_C,
        experiment_name="lang_comparison",
        candidate_n=CANDIDATE_N,
        clip_weight=best_cw,
        template_key=DEFAULT_TEMPLATE,
        use_cache=True,
    )
    all_detail_rows.append(df_c)

    # Tóm tắt theo ngôn ngữ cho bộ C
    for lang in ["en", "vi"]:
        sub = df_c[df_c["lang"] == lang]
        s = compute_summary(sub, f"lang_{lang}", best_weight_config,
                            CANDIDATE_N, best_cw, DEFAULT_TEMPLATE, index_mb)
        s["experiment"] = f"C_lang_{lang}"
        summary_rows.append(s)

    # -----------------------------------------------------------------------
    # Gộp và lưu kết quả
    # -----------------------------------------------------------------------
    detail_df  = pd.concat(all_detail_rows, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows)

    detail_df.to_csv(RESULTS_DETAIL_CSV,  index=False)
    summary_df.to_csv(RESULTS_SUMMARY_CSV, index=False)
    print(f"\n💾 Đã lưu: {RESULTS_DETAIL_CSV.name}  ({len(detail_df)} dòng)")
    print(f"💾 Đã lưu: {RESULTS_SUMMARY_CSV.name} ({len(summary_df)} dòng)")

    # -----------------------------------------------------------------------
    # Phân tích lỗi ≥ 10 truy vấn
    # -----------------------------------------------------------------------
    print("\n📝 Phân tích lỗi (10 truy vấn thành công / thất bại):")
    error_df = analyze_errors(detail_df)
    error_path = OUTPUT_DIR / "error_analysis.csv"
    error_df.to_csv(error_path, index=False)
    print(error_df[["query_id", "outcome", "query_en", "expected_label",
                    "recall_at_5", "top5_labels"]].to_string(index=False))
    print(f"\n💾 Đã lưu phân tích lỗi → {error_path.name}")

    # Hard-negative analysis
    hn_df = hard_negative_analysis(detail_df, metadata_df)
    hn_path = OUTPUT_DIR / "hard_negative_analysis.csv"
    hn_df.to_csv(hn_path, index=False)

    # -----------------------------------------------------------------------
    # Vẽ biểu đồ
    # -----------------------------------------------------------------------
    print("\n📈 Vẽ biểu đồ ...")
    plot_recall_vs_weight(summary_df)
    plot_recall_vs_N(summary_df)
    plot_template_comparison(summary_df)
    plot_summary_heatmap(summary_df)

    # -----------------------------------------------------------------------
    # Hiển thị bảng tóm tắt
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("📊 BẢNG TÓM TẮT KẾT QUẢ ĐÁNH GIÁ")
    print("=" * 70)
    display_cols = [
        "config", "N", "template", "clip_weight",
        "A_Recall@1", "A_Recall@5", "A_MRR",
        "A_CandidateHit", "B_Precision@5", "C_Precision@5", "latency_total_s", "n_errors"
    ]
    print(summary_df[display_cols].to_string(index=False))

    return summary_df, detail_df


def compare_defaults(per_topic: int, topic_variants: int, baseline: str) -> None:
    _, _, index, metadata = build_index()
    queries = build_query_set_A(metadata, n_per_category=per_topic)
    queries += [q for q in build_query_set_B(metadata)
                if int(q["query_id"].rsplit("_", 1)[1]) < topic_variants]

    baseline_n, baseline_template = (20, "a_photo_of") if baseline == "initial" else (50, "ensemble")
    summaries = []
    for name, n, template in [
        (baseline, baseline_n, baseline_template),
        ("current", CANDIDATE_N, DEFAULT_TEMPLATE),
    ]:
        detail = run_grid_experiment(
            index, metadata, queries, experiment_name=name, candidate_n=n,
            clip_weight=DEFAULT_CLIP_WEIGHT, template_key=template,
        )
        summaries.append(compute_summary(detail, name, name, n, DEFAULT_CLIP_WEIGHT, template, 0))
    columns = [
        "config", "N", "template", "A_Recall@1", "A_Recall@5", "A_MRR",
        "A_CandidateHit", "B_Precision@5", "n_queries", "n_errors",
    ]
    if topic_variants == 0:
        columns.remove("B_Precision@5")
    print(pd.DataFrame(summaries)[columns].to_string(index=False))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Đánh giá tìm kiếm ảnh COCO")
    parser.add_argument("--compare", action="store_true", help="So sánh cấu hình cũ và mới trên cùng tập")
    parser.add_argument("--per-topic", type=int, choices=range(1, 31), default=30)
    parser.add_argument("--topic-variants", type=int, choices=range(4), default=3,
                        help="Số cách diễn đạt mỗi chủ đề ở bộ B, dùng 0 để chỉ đo caption")
    parser.add_argument("--baseline", choices=["initial", "top50"], default="initial",
                        help="Cấu hình đối chiếu cho --compare")
    args = parser.parse_args()
    if args.compare:
        compare_defaults(args.per_topic, args.topic_variants, args.baseline)
    else:
        run_full_evaluation()
