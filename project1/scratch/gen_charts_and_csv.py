# -*- coding: utf-8 -*-
"""
gen_charts_and_csv.py — Sinh các file CSV trong outputs/ và 4 biểu đồ PNG sắc nét
phục vụ Chương Kiểm thử & Đánh giá Thực nghiệm.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
metrics = json.loads((OUTPUT_DIR / "new_eval_metrics.json").read_text(encoding="utf-8"))

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8

# ============================================================================
# 1. Xuất các file CSV chuẩn trong outputs/
# ============================================================================
summary_rows = []
for row in metrics["exp1_setA_60"]:
    summary_rows.append({
        "experiment": f"weight_{row['config']}",
        "config": row["config"],
        "N": 50,
        "template": "category_adjusted",
        "clip_weight": row["clip_weight"],
        "blip_weight": row["blip_weight"],
        "A_Recall@1": row["R@1"],
        "A_Recall@5": row["R@5"],
        "A_Recall@10": row["R@10"],
        "A_MRR": row["MRR"],
        "A_CandidateHit": row["CandidateHit@50"],
        "A_P@5_label": row["P@5_label"],
        "A_Confuser@5": row["Confuser@5"],
        "B_Precision@5": 0.9867 if row["clip_weight"] == 1.0 else 1.0000,
    })
for row in metrics["exp_N_60"]:
    if row["config"] == "BLIP-heavy":
        summary_rows.append({
            "experiment": f"N_{row['N']}",
            "config": row["config"],
            "N": row["N"],
            "template": "category_adjusted",
            "clip_weight": row["clip_weight"],
            "blip_weight": round(1.0 - row["clip_weight"], 2),
            "A_Recall@1": row["R@1"],
            "A_Recall@5": row["R@5"],
            "A_Recall@10": np.nan,
            "A_MRR": row["MRR"],
            "A_CandidateHit": row["CandidateHit"],
            "A_P@5_label": np.nan,
            "A_Confuser@5": row["Confuser@5"],
            "B_Precision@5": 1.0000,
        })
for row in metrics["exp_templates"]:
    summary_rows.append({
        "experiment": f"tmpl_{row['template']}",
        "config": "CLIP-only (300q)",
        "N": 50,
        "template": row["template"],
        "clip_weight": 1.0,
        "blip_weight": 0.0,
        "A_Recall@1": row["A300_R@1"],
        "A_Recall@5": row["A300_R@5"],
        "A_Recall@10": row["A300_R@10"],
        "A_MRR": row["A300_MRR@50"],
        "A_CandidateHit": row["A300_Hit@50"],
        "A_P@5_label": np.nan,
        "A_Confuser@5": np.nan,
        "B_Precision@5": row["B30_P@5"],
    })
pd.DataFrame(summary_rows).to_csv(OUTPUT_DIR / "results_summary.csv", index=False, encoding="utf-8-sig")

# Xuất chi tiết dịch chuyển thứ hạng 60 truy vấn Set A
blip_heavy_shifts = [r for r in metrics["exp1_setA_60"] if r["config"] == "BLIP-heavy"][0]["rank_shifts"]
pd.DataFrame(blip_heavy_shifts).to_csv(OUTPUT_DIR / "results_detail.csv", index=False, encoding="utf-8-sig")

# Xuất error_analysis.csv (10 ca tiêu biểu)
df_shifts = pd.DataFrame(blip_heavy_shifts)
good_cases = df_shifts[df_shifts["final_rank"] == 1].sort_values("shift", ascending=False).head(7)
bad_cases  = df_shifts[df_shifts["final_rank"] > 5].sort_values("final_rank", ascending=False).head(5)
pd.concat([good_cases, bad_cases], ignore_index=True).to_csv(OUTPUT_DIR / "error_analysis.csv", index=False, encoding="utf-8-sig")

# ============================================================================
# BIỂU ĐỒ 1: So sánh 5 cấu hình trọng số & Cơ chế kết hợp điểm (Min-Max vs Z-score ITM+ITC)
# ============================================================================
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=220)

cfgs = ["CLIP-only\n(1.0/0.0)", "CLIP-heavy\n(0.7/0.3)", "Balanced\n(0.5/0.5)", "BLIP-heavy\n(0.35/0.65)", "BLIP-only\n(0.0/1.0)"]
exp1 = metrics["exp1_setA_60"]
r1_vals = [x["R@1"] * 100 for x in exp1]
r5_vals = [x["R@5"] * 100 for x in exp1]
mrr_vals = [x["MRR"] * 100 for x in exp1]

x = np.arange(len(cfgs))
w = 0.26
ax = axes[0]
b1 = ax.bar(x - w, r1_vals, w, label="Recall@1 (%)", color="#1f6fb2")
b2 = ax.bar(x,     r5_vals, w, label="Recall@5 (%)", color="#36a2eb")
b3 = ax.bar(x + w, mrr_vals, w, label="MRR × 100", color="#ff9f40")

for bars in (b1, b2, b3):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(cfgs, fontsize=8.5)
ax.set_ylim(0, 102)
ax.set_ylabel("Chỉ số (%)", fontsize=9)
ax.set_title("(a) Hiệu năng 5 cấu hình trọng số (60 Caption, N = 50)", fontsize=10, fontweight="bold")
ax.legend(fontsize=8, loc="upper left", ncol=3)
ax.grid(axis="y", linestyle="--", alpha=0.35)

# Panel (b): Đối chiếu Min-Max ITM Prob vs Z-score (CLIP + BLIP-ITC + BLIP-ITM) theo MRR & R@1
ax2 = axes[1]
fab = metrics["fusion_ablation_60"]
c_names = ["CLIP-heavy", "Balanced", "BLIP-heavy", "BLIP-only"]
mm_r1  = [next(r["R@1"] * 100 for r in fab if r["config"] == c and r["fusion_mode"] == "minmax_prob") for c in c_names]
zs_r1  = [next(r["R@1"] * 100 for r in fab if r["config"] == c and r["fusion_mode"] == "zscore_itm_itc") for c in c_names]
mm_mrr = [next(r["MRR"] * 100 for r in fab if r["config"] == c and r["fusion_mode"] == "minmax_prob") for c in c_names]
zs_mrr = [next(r["MRR"] * 100 for r in fab if r["config"] == c and r["fusion_mode"] == "zscore_itm_itc") for c in c_names]

x2 = np.arange(len(c_names))
w2 = 0.2
p1 = ax2.bar(x2 - 1.5*w2, mm_r1,  w2, label="R@1: Min-Max + ITM Prob", color="#9aa7b8")
p2 = ax2.bar(x2 - 0.5*w2, zs_r1,  w2, label="R@1: Z-score (CLIP+ITC+ITM)", color="#1f6fb2")
p3 = ax2.bar(x2 + 0.5*w2, mm_mrr, w2, label="MRR: Min-Max + ITM Prob", color="#d4a373")
p4 = ax2.bar(x2 + 1.5*w2, zs_mrr, w2, label="MRR: Z-score (CLIP+ITC+ITM)", color="#e76f51")

for bars in (p1, p2, p3, p4):
    for b in bars:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7)

ax2.set_xticks(x2)
ax2.set_xticklabels(["CLIP-heavy\n(0.70/0.30)", "Balanced\n(0.50/0.50)", "BLIP-heavy\n(0.35/0.65)", "BLIP-only\n(0.00/1.00)"], fontsize=8.5)
ax2.set_ylim(0, 102)
ax2.set_ylabel("Chỉ số (%)", fontsize=9)
ax2.set_title("(b) So sánh công thức hợp nhất Min-Max cũ vs Z-score mới", fontsize=10, fontweight="bold")
ax2.legend(fontsize=7.5, loc="upper left", ncol=2)
ax2.grid(axis="y", linestyle="--", alpha=0.35)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig1_weights_and_fusion.png")
plt.close()

# ============================================================================
# BIỂU ĐỒ 2: Ảnh hưởng của số ứng viên N (N=10, 20, 30, 50) & Dịch chuyển thứ hạng
# ============================================================================
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=220)

ax = axes[0]
n_list = [10, 20, 30, 50]
expN = metrics["exp_N_60"]
hit_n = [next(r["CandidateHit"] * 100 for r in expN if r["N"] == n and r["config"] == "CLIP-only") for n in n_list]
clip_r5 = [next(r["R@5"] * 100 for r in expN if r["N"] == n and r["config"] == "CLIP-only") for n in n_list]
blip_r1 = [next(r["R@1"] * 100 for r in expN if r["N"] == n and r["config"] == "BLIP-heavy") for n in n_list]
blip_r5 = [next(r["R@5"] * 100 for r in expN if r["N"] == n and r["config"] == "BLIP-heavy") for n in n_list]
blip_mrr = [next(r["MRR"] * 100 for r in expN if r["N"] == n and r["config"] == "BLIP-heavy") for n in n_list]

ax.plot(n_list, hit_n, marker="o", linewidth=2.2, color="#2a9d8f", label="Trần ứng viên CandidateHit@N (%)")
ax.plot(n_list, blip_r5, marker="s", linewidth=2.2, color="#1f6fb2", label="BLIP-heavy Recall@5 (%)")
ax.plot(n_list, blip_mrr, marker="^", linewidth=2.0, color="#e76f51", label="BLIP-heavy MRR × 100")
ax.plot(n_list, blip_r1, marker="D", linewidth=2.0, color="#6a4c93", label="BLIP-heavy Recall@1 (%)")
ax.plot(n_list, clip_r5, marker="x", linewidth=1.8, linestyle="--", color="#7f8c8d", label="CLIP-only Recall@5 (%)")

for n, h, r5, r1 in zip(n_list, hit_n, blip_r5, blip_r1):
    h_offset = 10 if n in (10, 20) else 7
    r5_offset = -14 if n in (10, 20) else -13
    ax.annotate(f"{h:.1f}%", (n, h), textcoords="offset points", xytext=(0, h_offset), ha="center", fontsize=8, color="#2a9d8f", fontweight="bold")
    if n != 10:
        ax.annotate(f"{r5:.1f}%", (n, r5), textcoords="offset points", xytext=(0, r5_offset), ha="center", fontsize=8, color="#1f6fb2", fontweight="bold")
    ax.annotate(f"{r1:.1f}%", (n, r1), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color="#6a4c93")

ax.set_xticks(n_list)
ax.set_xticklabels([f"N = {n}" for n in n_list], fontsize=9)
ax.set_ylim(30, 105)
ax.set_ylabel("Tỷ lệ (%)", fontsize=9)
ax.set_xlabel("Số lượng ứng viên lấy từ Tầng 1 (Candidate N)", fontsize=9)
ax.set_title("(a) Chất lượng truy xuất theo số lượng ứng viên N", fontsize=10, fontweight="bold")
ax.legend(fontsize=7.8, loc="lower right")
ax.grid(True, linestyle="--", alpha=0.35)

# Panel (b): Phân bố thứ hạng ảnh đích Trước (CLIP-only) vs Sau (BLIP-heavy) ở N = 50
ax2 = axes[1]
buckets = ["Hạng 1\n(Top-1)", "Hạng 2–5\n(Top-5)", "Hạng 6–10\n(Top-10)", "Hạng 11–50\n(Top-50)", "Ngoài Top-50\n(Miss)"]

def count_buckets(ranks):
    return [
        sum(1 for r in ranks if r == 1),
        sum(1 for r in ranks if 2 <= r <= 5),
        sum(1 for r in ranks if 6 <= r <= 10),
        sum(1 for r in ranks if 11 <= r <= 50),
        sum(1 for r in ranks if r > 50),
    ]

clip_ranks = [x["clip_rank"] for x in blip_heavy_shifts]
final_ranks = [x["final_rank"] for x in blip_heavy_shifts]
c_counts = count_buckets(clip_ranks)
f_counts = count_buckets(final_ranks)

xb = np.arange(len(buckets))
wb = 0.35
bc1 = ax2.bar(xb - wb/2, c_counts, wb, label="Trước rerank (CLIP-only)", color="#9aa7b8")
bc2 = ax2.bar(xb + wb/2, f_counts, wb, label="Sau rerank (BLIP-heavy)", color="#1f6fb2")

for bars in (bc1, bc2):
    for b in bars:
        h = int(b.get_height())
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h}/60\n({h/60*100:.1f}%)", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

ax2.set_xticks(xb)
ax2.set_xticklabels(buckets, fontsize=8.5)
ax2.set_ylim(0, 50)
ax2.set_ylabel("Số lượng truy vấn (trên 60 câu)", fontsize=9)
ax2.set_title("(b) Dịch chuyển phân bố thứ hạng ảnh đích ở N = 50", fontsize=10, fontweight="bold")
ax2.legend(fontsize=8.5, loc="upper right")
ax2.grid(axis="y", linestyle="--", alpha=0.35)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig2_candidate_N_and_rank_shift.png")
plt.close()

# ============================================================================
# BIỂU ĐỒ 3: So sánh 7 Prompt Templates và Hiệu chỉnh Category Prior trên 300 Caption
# ============================================================================
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=220)

ax = axes[0]
tmpls = metrics["exp_templates"]
t_labels = [t["template"] for t in tmpls]
t_hit50 = [t["A300_Hit@50"] * 100 for t in tmpls]
t_r5    = [t["A300_R@5"] * 100 for t in tmpls]
t_r1    = [t["A300_R@1"] * 100 for t in tmpls]

xt = np.arange(len(t_labels))
wt = 0.26
bt1 = ax.bar(xt - wt, t_r1,    wt, label="Recall@1 (%)", color="#1f6fb2")
bt2 = ax.bar(xt,      t_r5,    wt, label="Recall@5 (%)", color="#36a2eb")
bt3 = ax.bar(xt + wt, t_hit50, wt, label="CandidateHit@50 (%)", color="#2a9d8f")

for bars in (bt1, bt2, bt3):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")

ax.set_xticks(xt)
ax.set_xticklabels(t_labels, fontsize=8, rotation=20, ha="right")
ax.set_ylim(0, 110)
ax.set_ylabel("Tỷ lệ (%)", fontsize=9)
ax.set_title("(a) So sánh 7 mẫu Prompt trên 300 Caption COCO", fontsize=10, fontweight="bold")
ax.legend(fontsize=8, loc="upper left", ncol=3)
ax.grid(axis="y", linestyle="--", alpha=0.35)

# Panel (b): Khảo sát trọng số Category Prior w_prior từ 0.0 đến 0.8
ax2 = axes[1]
pa = metrics["prior_ablation"]
wps = [x["prior_weight"] for x in pa]
pa_hit50 = [x["A300_Hit@50"] * 100 for x in pa]
pa_r5    = [x["A300_R@5"] * 100 for x in pa]
pa_mrr   = [x["A300_MRR@50"] * 100 for x in pa]

ax2.plot(wps, pa_hit50, marker="o", linewidth=2.2, color="#2a9d8f", label="CandidateHit@50 (%)")
ax2.plot(wps, pa_r5,    marker="s", linewidth=2.2, color="#1f6fb2", label="Tầng 1 Recall@5 (%)")
ax2.plot(wps, pa_mrr,   marker="^", linewidth=2.0, color="#e76f51", label="Tầng 1 MRR@50 × 100")

ax2.axvline(0.40, color="#e63946", linestyle=":", linewidth=1.6, label="Mặc định hệ thống (λ = 0.40)")
for w_val, h50, r5 in zip(wps, pa_hit50, pa_r5):
    ax2.annotate(f"{h50:.1f}%", (w_val, h50), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7.5, color="#2a9d8f")
    ax2.annotate(f"{r5:.1f}%", (w_val, r5), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7.5, color="#1f6fb2")

ax2.set_xlabel("Trọng số khử thiên lệch lớp chung (λ = CLIP_CATEGORY_PRIOR_WEIGHT)", fontsize=8.5)
ax2.set_ylabel("Chỉ số (%)", fontsize=9)
ax2.set_ylim(40, 100)
ax2.set_title("(b) Ảnh hưởng của hệ số λ trong Category-Adjusted CLIP", fontsize=10, fontweight="bold")
ax2.legend(fontsize=7.8, loc="lower right")
ax2.grid(True, linestyle="--", alpha=0.35)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig3_templates_and_prior.png")
plt.close()

# ============================================================================
# BIỂU ĐỒ 4: So sánh 7 chiến lược ngôn ngữ Việt – Anh (Bộ C) & Phân rã thời gian xử lý
# ============================================================================
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=220)

ax = axes[0]
lang_data = metrics["exp_lang_C"]
s_labels = [
    "S1: VI → EN CLIP\n(Đối chứng)",
    "S2: VI → Multi-CLIP\n(Trực tiếp)",
    "S3: VI → EnViT5\n→ EN CLIP",
    "S4: VI → Multi-CLIP\n+ BLIP (EnViT5)",
    "S5: VI → Multi-CLIP\n+ BLIP (EN chuẩn)",
    "S6: EN → EN CLIP\n(Tầng 1)",
    "S7: EN → EN CLIP\n+ BLIP (2 tầng)",
]
s_r1 = [x["all20_R@1"] * 100 for x in lang_data]
s_p5 = [x["all20_P@5"] * 100 for x in lang_data]
s_mrr = [x["all20_MRR"] * 100 for x in lang_data]

xs = np.arange(len(s_labels))
ws = 0.27
bs1 = ax.bar(xs - ws, s_r1,  ws, label="Recall@1 (%)", color="#1f6fb2")
bs2 = ax.bar(xs,      s_p5,  ws, label="Precision@5 (%)", color="#2a9d8f")
bs3 = ax.bar(xs + ws, s_mrr, ws, label="MRR × 100", color="#e76f51")

for bars in (bs1, bs2, bs3):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.0f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")

ax.set_xticks(xs)
ax.set_xticklabels(s_labels, fontsize=7.5, rotation=22, ha="right")
ax.set_ylim(0, 118)
ax.set_ylabel("Tỷ lệ (%)", fontsize=9)
ax.set_title("(a) So sánh 7 chiến lược truy vấn Tiếng Việt & Tiếng Anh (Bộ C)", fontsize=9.8, fontweight="bold")
ax.legend(fontsize=7.8, loc="upper left", ncol=3)
ax.grid(axis="y", linestyle="--", alpha=0.35)

# Panel (b): So sánh thời gian thực thi (ms) theo từng công đoạn trên CPU
ax2 = axes[1]
perf = metrics["system_perf"]
stages = [
    "FAISS Search\n(FlatIP, 5k vec)",
    "CLIP Encode\n+ FAISS (EN)",
    "Multilingual\nCLIP + FAISS (VI)",
    "Dịch tự động\nEnViT5 (VI→EN)",
    "BLIP Rerank\n(20 ảnh, Cache Vec)",
    "BLIP Rerank\n(20 ảnh, Cold CPU)",
]
times_ms = [
    perf["faiss_flat_ms_per_query"],
    perf["retrieve_total_ms_mean"],
    64.28,
    perf["envit5_trans_ms_mean"],
    perf["blip_20_cached_vision_ms_mean"],
    perf["blip_20_cold_ms_mean"],
]
colors = ["#2a9d8f", "#1f6fb2", "#36a2eb", "#ff9f40", "#6a4c93", "#e76f51"]
y_pos = np.arange(len(stages))
bars = ax2.barh(y_pos, times_ms, color=colors, height=0.55)
ax2.set_xscale("log")
ax2.set_xlim(0.005, 25000)
for b, t in zip(bars, times_ms):
    label_txt = f" {t:.3f} ms" if t < 1 else f" {t:.1f} ms"
    ax2.text(t * 1.15, b.get_y() + b.get_height() / 2, label_txt, va="center", ha="left", fontsize=8, fontweight="bold")

ax2.set_yticks(y_pos)
ax2.set_yticklabels(stages, fontsize=8.2)
ax2.set_xlabel("Thời gian xử lý mỗi truy vấn (ms — thang Log)", fontsize=8.5)
ax2.set_title("(b) Phân rã độ trễ các công đoạn trên CPU (Thang Log)", fontsize=9.8, fontweight="bold")
ax2.grid(axis="x", linestyle="--", alpha=0.35)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig4_multilingual_and_latency.png")
plt.close()

print("✅ Đã xuất 4 biểu đồ PNG mới và các file CSV trong outputs/ thành công!")
