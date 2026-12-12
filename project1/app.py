# -*- coding: utf-8 -*-
"""
app.py — Giao diện Gradio cho Project 1: Tìm kiếm ảnh COCO bằng ngôn ngữ tự nhiên.

Tính năng:
  Tab 1 — Text Search:
    • Nhập truy vấn Tiếng Việt hoặc Tiếng Anh
    • Chọn K (5 hoặc 10), cấu hình trọng số, prompt template, ngôn ngữ
    • Chế độ CLIP-only vs CLIP + BLIP rerank
    • Hiển thị gallery ảnh Top-K, bảng điểm đầy đủ, timing

  Tab 2 — Image-to-Image Search (điểm cộng):
    • Upload ảnh → tìm ảnh tương tự trong kho COCO
    • Hiển thị gallery + điểm

  Tab 3 — Hybrid Search (điểm cộng):
    • Kết hợp ảnh upload + câu truy vấn văn bản
    • Điều chỉnh alpha (tỉ trọng text vs image)
"""

import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import gradio as gr
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    CANDIDATE_N, DEFAULT_TEMPLATE, PROMPT_TEMPLATES, WEIGHT_CONFIGS,
)
from indexing import build_index
from search import search_and_rerank, search_by_image, search_hybrid
from translation import translate_query

# ---------------------------------------------------------------------------
# Khởi tạo index (1 lần khi khởi động)
# ---------------------------------------------------------------------------
print("⏳ Khởi tạo index COCO ...")
_image_model, _image_embeddings, _faiss_index, _metadata_df = build_index()
print("✅ Sẵn sàng!")

WEIGHT_CHOICES = list(WEIGHT_CONFIGS.keys())
TEMPLATE_CHOICES = list(PROMPT_TEMPLATES.keys())
LANG_CHOICES = [("Tiếng Anh (CLIP gốc)", "en"), ("Tiếng Việt (Multilingual CLIP)", "vi")]


# ---------------------------------------------------------------------------
# Helper: load và hiển thị ảnh với caption
# ---------------------------------------------------------------------------
def _gallery_items(topk_df: pd.DataFrame) -> list[tuple]:
    items = []
    for _, row in topk_df.iterrows():
        rank = int(row.get("final_rank", row.get("clip_rank", 0)))
        label = str(row.get("label", ""))
        clip_s  = float(row.get("clip_score", 0))
        blip_s  = float(row.get("blip_score", 0))
        final_s = float(row.get("final_score", clip_s))
        caption = (
            f"#{rank} {label} | "
            f"CLIP={clip_s:.3f} BLIP={blip_s:.3f} Final={final_s:.3f}"
        )
        items.append((row["image_path"], caption))
    return items


def _topk_table(topk_df: pd.DataFrame) -> pd.DataFrame:
    cols = []
    for c in ["final_rank", "clip_rank", "rank_change", "image_id",
              "label", "clip_score", "blip_score", "final_score", "captions"]:
        if c in topk_df.columns:
            cols.append(c)
    return topk_df[cols].round(4) if cols else topk_df


def _search_timing(timing: dict) -> str:
    details = (
        f"⏱️ Retrieval={timing['retrieval_s']:.3f}s | "
        f"Rerank={timing['reranking_s']:.3f}s | Total={timing['total_s']:.3f}s | "
        f"BLIP: {'đã chạy' if timing['blip_used'] else 'bỏ qua'}"
    )
    if timing["translation_failed"]:
        return f"{details}\n⚠️ Tạm thời không dịch được truy vấn tự động."
    if timing["translation"]:
        target = "EN" if timing["lang"] == "vi" else "VI"
        return f"{details}\nBản {target}: {timing['translation']}"
    return details


# ---------------------------------------------------------------------------
# Tab 1: Text Search
# ---------------------------------------------------------------------------
def text_search(
    query: str,
    lang: str,
    top_k: int,
    weight_config: str,
    template_key: str,
    candidate_n: int,
    show_translation: bool = False,
):
    query = (query or "").strip()
    if not query:
        return "⚠️ Vui lòng nhập câu truy vấn.", [], pd.DataFrame(), ""

    try:
        topk_df, _, timing = search_and_rerank(
            query_text=query,
            query_en="",
            faiss_index=_faiss_index,
            metadata_df=_metadata_df,
            candidate_n=int(candidate_n),
            top_k=int(top_k),
            clip_weight=WEIGHT_CONFIGS[weight_config]["clip_weight"],
            lang=lang,
            template_key=template_key,
            show_translation=show_translation,
        )
    except Exception as e:
        return f"❌ Lỗi: {e}", [], pd.DataFrame(), ""

    gallery = _gallery_items(topk_df)
    table   = _topk_table(topk_df)
    timing_str = (
        f"{_search_timing(timing)}\n"
        f"Cấu hình: {weight_config} | Template: {template_key} | N={max(int(candidate_n), int(top_k))} | K={top_k}"
    )
    status = f"✅ Tìm thấy Top-{len(topk_df)} ảnh cho: '{query}'"
    return status, gallery, table, timing_str


# ---------------------------------------------------------------------------
# Tab 1b: Dual Language Search (EN + VI cùng lúc)
# ---------------------------------------------------------------------------
def dual_language_search(query_en: str, query_vi: str, top_k: int,
                          weight_config: str, template_key: str, candidate_n: int):
    """So sánh hai truy vấn, tự dịch khi người dùng chỉ nhập một ô."""
    query_en, query_vi = (query_en or "").strip(), (query_vi or "").strip()
    translated_lang = ""
    if query_vi and not query_en:
        query_en = translate_query(query_vi, "vi")
        translated_lang = "en"
    elif query_en and not query_vi:
        query_vi = translate_query(query_en, "en")
        translated_lang = "vi"

    results = []
    for lang, q in [("en", query_en), ("vi", query_vi)]:
        if not q:
            message = "Tạm thời không dịch được truy vấn." if translated_lang == lang else "Vui lòng nhập truy vấn."
            results.append((f"[{lang.upper()}] ⚠️ {message}", [], pd.DataFrame(), ""))
            continue
        try:
            topk_df, _, timing = search_and_rerank(
                query_text=q,
                query_en=query_en,
                faiss_index=_faiss_index,
                metadata_df=_metadata_df,
                candidate_n=int(candidate_n),
                top_k=int(top_k),
                clip_weight=WEIGHT_CONFIGS[weight_config]["clip_weight"] if query_en else 1.0,
                lang=lang,
                template_key=template_key,
            )
            gallery = _gallery_items(topk_df)
            table   = _topk_table(topk_df)
            source = "Bản dịch" if translated_lang == lang else "Truy vấn"
            status = f"✅ [{lang.upper()}] Top-{len(topk_df)} | {source}: {q}"
            results.append((status, gallery, table, _search_timing(timing)))
        except Exception as e:
            results.append((f"❌ [{lang.upper()}] {e}", [], pd.DataFrame(), ""))

    return (*results[0], *results[1])


# ---------------------------------------------------------------------------
# Tab 2: Image-to-Image Search
# ---------------------------------------------------------------------------
def image_search(query_image, top_k: int, candidate_n: int):
    if query_image is None:
        return "⚠️ Vui lòng tải ảnh lên.", [], pd.DataFrame(), ""

    try:
        topk_df, timing = search_by_image(
            image_model=_image_model,
            query_image=query_image,
            faiss_index=_faiss_index,
            metadata_df=_metadata_df,
            top_k=int(top_k),
            candidate_n=int(candidate_n),
        )
    except Exception as e:
        return f"❌ Lỗi: {e}", [], pd.DataFrame(), ""

    gallery = _gallery_items(topk_df)
    table   = _topk_table(topk_df)
    timing_str = f"⏱️ Total={timing['total_s']:.3f}s | Mode: Image-to-Image"
    return f"✅ Tìm thấy Top-{len(topk_df)} ảnh tương tự", gallery, table, timing_str


# ---------------------------------------------------------------------------
# Tab 3: Hybrid Search — hỗ trợ cả tiếng Anh và tiếng Việt
# ---------------------------------------------------------------------------
def hybrid_search(
    query_text: str,
    query_en_blip: str,
    lang: str,
    query_image,
    alpha: float,
    top_k: int,
    weight_config: str,
    template_key: str,
    candidate_n: int,
    show_translation: bool = False,
):
    """Kết hợp ảnh và truy vấn EN/VI với bản tiếng Anh tùy chọn cho BLIP."""
    query_text = (query_text or "").strip()
    alpha = float(alpha)
    if alpha > 0 and not query_text:
        return "⚠️ Vui lòng nhập câu truy vấn văn bản.", [], pd.DataFrame(), ""
    if alpha < 1 and query_image is None:
        return "⚠️ Vui lòng tải ảnh lên.", [], pd.DataFrame(), ""

    try:
        topk_df, _, timing = search_hybrid(
            image_model=_image_model,
            query_text=query_text,
            query_image=query_image,
            faiss_index=_faiss_index,
            metadata_df=_metadata_df,
            query_en=query_en_blip if lang == "vi" else "",
            alpha=alpha,
            candidate_n=int(candidate_n),
            top_k=int(top_k),
            clip_weight=WEIGHT_CONFIGS[weight_config]["clip_weight"],
            lang=lang,
            template_key=template_key,
            show_translation=show_translation,
        )
    except Exception as e:
        return f"❌ Lỗi: {e}", [], pd.DataFrame(), ""

    gallery = _gallery_items(topk_df)
    table   = _topk_table(topk_df)

    timing_str = (
        f"{_search_timing(timing)}\n"
        f"Alpha={alpha:.2f} | {weight_config} | {lang.upper()}"
    )
    return f"✅ Hybrid Top-{len(topk_df)}", gallery, table, timing_str


# ---------------------------------------------------------------------------
# Xây dựng giao diện Gradio
# ---------------------------------------------------------------------------
def build_app() -> gr.Blocks:
    with gr.Blocks(
        title="🔍 COCO Image Search — Project 1",
    ) as demo:
        gr.Markdown(
            "# 🔍 Tìm kiếm ảnh COCO bằng ngôn ngữ tự nhiên\n"
            "**Project 1** — CLIP + FAISS + BLIP-ITM Reranking\n\n"
            "*Hỗ trợ: Text Search (EN/VI) | Image-to-Image | Hybrid Query*"
        )

        # ==================================================================
        # TAB 1: Text Search
        # ==================================================================
        with gr.Tab("🔤 Text Search"):
            with gr.Row():
                # --- Cột điều khiển ---
                with gr.Column(scale=1):
                    gr.Markdown("### ⚙️ Cài đặt tìm kiếm")
                    t1_query = gr.Textbox(
                        label="Câu truy vấn",
                        placeholder="a dog running on grass ...",
                        lines=2,
                    )
                    t1_lang = gr.Radio(
                        choices=LANG_CHOICES,
                        value="en",
                        label="Ngôn ngữ truy vấn",
                    )
                    with gr.Row():
                        t1_k = gr.Slider(1, 20, value=5, step=1, label="Top-K kết quả")
                        t1_n = gr.Slider(5, CANDIDATE_N, value=CANDIDATE_N, step=5, label="Candidate N")
                    t1_weight = gr.Dropdown(
                        choices=WEIGHT_CHOICES, value="BLIP-heavy",
                        label="Cấu hình trọng số CLIP/BLIP"
                    )
                    t1_template = gr.Dropdown(
                        choices=TEMPLATE_CHOICES, value=DEFAULT_TEMPLATE,
                        label="Prompt Template"
                    )
                    t1_translate = gr.Checkbox(label="Hiện bản dịch sang ngôn ngữ còn lại", value=False)
                    t1_btn = gr.Button("🚀 Tìm kiếm", variant="primary")

                # --- Cột kết quả ---
                with gr.Column(scale=2):
                    t1_status  = gr.Textbox(label="Trạng thái", lines=1, interactive=False)
                    t1_gallery = gr.Gallery(label="Top-K Hình ảnh", columns=5, height=300)
                    t1_table   = gr.Dataframe(label="Bảng điểm chi tiết")
                    t1_timing  = gr.Textbox(label="Thời gian, cấu hình và bản dịch", lines=3, interactive=False)

            t1_btn.click(
                fn=text_search,
                inputs=[t1_query, t1_lang, t1_k, t1_weight, t1_template, t1_n, t1_translate],
                outputs=[t1_status, t1_gallery, t1_table, t1_timing],
                concurrency_id="search",
            )

            # Các ví dụ mẫu
            gr.Examples(
                examples=[
                    ["a dog running on grass", "en", 5, "BLIP-heavy", "a_photo_of", 20],
                    ["một con mèo đang ngủ", "vi", 5, "CLIP-heavy", "plain", 20],
                    ["a slice of pizza on a wooden table", "en", 10, "Balanced", "high_quality", 50],
                    ["a giraffe in the savanna", "en", 5, "CLIP-only", "a_photo_of", 20],
                    ["a bicycle parked on a street", "en", 5, "BLIP-heavy", "detailed", 20],
                ],
                inputs=[t1_query, t1_lang, t1_k, t1_weight, t1_template, t1_n],
                label="📌 Truy vấn mẫu",
            )

        # ==================================================================
        # TAB 1b: So sánh EN vs VI
        # ==================================================================
        with gr.Tab("🌐 So sánh EN ↔ VI"):
            gr.Markdown("Nhập một truy vấn tiếng Anh hoặc tiếng Việt để tự dịch và so sánh kết quả. Bạn cũng có thể điền cả hai ô.")
            with gr.Row():
                with gr.Column():
                    cmp_en = gr.Textbox(label="Truy vấn Tiếng Anh", placeholder="a dog playing in the park")
                    cmp_vi = gr.Textbox(label="Truy vấn Tiếng Việt", placeholder="một con chó đang chơi trong công viên")
                    with gr.Row():
                        cmp_k = gr.Slider(1, 10, value=5, step=1, label="Top-K")
                        cmp_n = gr.Slider(5, CANDIDATE_N, value=CANDIDATE_N, step=5, label="N")
                    cmp_weight = gr.Dropdown(choices=WEIGHT_CHOICES, value="Balanced", label="Cấu hình")
                    cmp_tmpl   = gr.Dropdown(choices=TEMPLATE_CHOICES, value=DEFAULT_TEMPLATE, label="Template")
                    cmp_btn    = gr.Button("🔍 So sánh", variant="primary")

            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### 🇬🇧 Kết quả tiếng Anh")
                    cmp_en_status  = gr.Textbox(label="Trạng thái EN", interactive=False)
                    cmp_en_gallery = gr.Gallery(label="Top-K (EN)", columns=5, height=250)
                    cmp_en_table   = gr.Dataframe(label="Bảng (EN)")
                    cmp_en_timing  = gr.Textbox(label="Timing EN", interactive=False)
                with gr.Column():
                    gr.Markdown("#### 🇻🇳 Kết quả tiếng Việt")
                    cmp_vi_status  = gr.Textbox(label="Trạng thái VI", interactive=False)
                    cmp_vi_gallery = gr.Gallery(label="Top-K (VI)", columns=5, height=250)
                    cmp_vi_table   = gr.Dataframe(label="Bảng (VI)")
                    cmp_vi_timing  = gr.Textbox(label="Timing VI", interactive=False)

            cmp_btn.click(
                fn=dual_language_search,
                inputs=[cmp_en, cmp_vi, cmp_k, cmp_weight, cmp_tmpl, cmp_n],
                outputs=[cmp_en_status, cmp_en_gallery, cmp_en_table, cmp_en_timing,
                         cmp_vi_status, cmp_vi_gallery, cmp_vi_table, cmp_vi_timing],
                concurrency_id="search",
            )

        # ==================================================================
        # TAB 2: Image-to-Image (điểm cộng)
        # ==================================================================
        with gr.Tab("🖼️ Image-to-Image (điểm cộng)"):
            gr.Markdown(
                "### Tìm ảnh COCO tương tự với ảnh bạn tải lên\n"
                "*Dùng CLIP image encoder — không cần câu chữ.*"
            )
            with gr.Row():
                with gr.Column(scale=1):
                    t2_img = gr.Image(label="Ảnh truy vấn", type="pil")
                    with gr.Row():
                        t2_k = gr.Slider(1, 20, value=5, step=1, label="Top-K")
                        t2_n = gr.Slider(5, CANDIDATE_N, value=CANDIDATE_N, step=5, label="N")
                    t2_btn = gr.Button("🔍 Tìm ảnh tương tự", variant="primary")

                with gr.Column(scale=2):
                    t2_status  = gr.Textbox(label="Trạng thái", interactive=False)
                    t2_gallery = gr.Gallery(label="Top-K Ảnh tương tự", columns=5, height=300)
                    t2_table   = gr.Dataframe(label="Bảng điểm")
                    t2_timing  = gr.Textbox(label="Timing", interactive=False)

            t2_btn.click(
                fn=image_search,
                inputs=[t2_img, t2_k, t2_n],
                outputs=[t2_status, t2_gallery, t2_table, t2_timing],
                concurrency_id="search",
            )

        # ==================================================================
        # TAB 3: Hybrid Search — hỗ trợ cả EN và VI
        # ==================================================================
        with gr.Tab("🔗 Hybrid Search (điểm cộng)"):
            gr.Markdown(
                "Ở bước lấy ứng viên, `alpha` cao ưu tiên văn bản và `alpha` thấp ưu tiên ảnh. "
                "Với truy vấn tiếng Việt, ứng dụng tự dịch sang tiếng Anh khi BLIP cần xếp hạng lại."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    t3_lang = gr.Radio(
                        choices=LANG_CHOICES,
                        value="en",
                        label="🌐 Ngôn ngữ truy vấn văn bản",
                    )
                    t3_text = gr.Textbox(
                        label="📝 Câu truy vấn chính (EN hoặc VI)",
                        placeholder="a dog playing near water  |  một con chó đang chơi gần hồ nước",
                        lines=2,
                    )
                    t3_text_en = gr.Textbox(
                        label="Bản tiếng Anh cho BLIP (tùy chọn khi truy vấn tiếng Việt)",
                        placeholder="a dog playing near water",
                        lines=1,
                    )
                    t3_translate = gr.Checkbox(label="Hiện bản dịch sang ngôn ngữ còn lại", value=False)
                    t3_img = gr.Image(label="🖼️ Ảnh truy vấn", type="pil")
                    t3_alpha = gr.Slider(0.0, 1.0, value=0.5, step=0.1,
                                         label="Alpha — lấy ứng viên (0=ảnh, 1=văn bản)")
                    with gr.Row():
                        t3_k = gr.Slider(1, 20, value=5, step=1, label="Top-K kết quả")
                        t3_n = gr.Slider(5, CANDIDATE_N, value=CANDIDATE_N, step=5, label="Candidate N")
                    with gr.Row():
                        t3_weight   = gr.Dropdown(choices=WEIGHT_CHOICES, value="Balanced",
                                                   label="Cấu hình CLIP/BLIP rerank")
                        t3_template = gr.Dropdown(choices=TEMPLATE_CHOICES, value=DEFAULT_TEMPLATE,
                                                   label="Prompt Template")
                    t3_btn = gr.Button("🚀 Tìm kiếm Hybrid", variant="primary")

                with gr.Column(scale=2):
                    t3_status  = gr.Textbox(label="Trạng thái & Thông tin", lines=2, interactive=False)
                    t3_gallery = gr.Gallery(label="Top-K Ảnh kết quả", columns=5, height=300)
                    t3_table   = gr.Dataframe(label="Bảng điểm chi tiết")
                    t3_timing  = gr.Textbox(label="Thời gian, cấu hình và bản dịch", lines=3, interactive=False)

            # Ví dụ mẫu Hybrid
            gr.Examples(
                examples=[
                    ["en", "a dog playing near water", "", 0.6, 5, "Balanced", "a_photo_of", 20],
                    ["vi", "một con mèo ngồi trên ghế sofa", "", 0.5, 5, "BLIP-heavy", "plain", 20],
                    ["vi", "chiếc pizza trên bàn gỗ", "a pizza on a wooden table", 0.7, 5, "Balanced", "a_photo_of", 20],
                    ["en", "a bicycle parked in a city", "", 0.4, 5, "CLIP-heavy", "high_quality", 20],
                ],
                inputs=[t3_lang, t3_text, t3_text_en, t3_alpha, t3_k, t3_weight, t3_template, t3_n],
                label="📌 Truy vấn Hybrid mẫu",
            )

            t3_btn.click(
                fn=hybrid_search,
                inputs=[t3_text, t3_text_en, t3_lang, t3_img,
                        t3_alpha, t3_k, t3_weight, t3_template, t3_n, t3_translate],
                outputs=[t3_status, t3_gallery, t3_table, t3_timing],
                concurrency_id="search",
            )

        # ==================================================================
        # Footer
        # ==================================================================
        gr.Markdown(
            "---\n"
            "**Hướng dẫn**: Tải COCO val2017 → Chạy `python data.py` → `python indexing.py` → `python app.py`\n"
            "| Models: `clip-ViT-B-32` (EN), `clip-ViT-B-32-multilingual-v1` (VI), `blip-itm-base-coco`"
        )

    return demo


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Chạy Gradio App — COCO Image Search")
    parser.add_argument("--port",   type=int,  default=7860,  help="Cổng server")
    parser.add_argument("--share",  action="store_true",       help="Tạo public link")
    parser.add_argument("--host",   default="127.0.0.1",       help="Host server")
    args = parser.parse_args()

    app = build_app()
    print(f"\n🌐 Khởi động tại: http://{args.host}:{args.port}")
    print("💡 Nhấn Ctrl+C để dừng.")
    app.launch(
        theme=gr.themes.Soft(),
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=True,
    )
