# -*- coding: utf-8 -*-
"""
config.py — Cấu hình tập trung cho Project 1: Tìm kiếm ảnh COCO bằng ngôn ngữ tự nhiên
"""

from pathlib import Path

# ===========================================================================
# ĐƯỜNG DẪN GỐC
# ===========================================================================
BASE_DIR   = Path(__file__).resolve().parent
DATA_DIR   = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

IMAGES_DIR      = DATA_DIR / "val2017"
ANNOTATIONS_DIR = DATA_DIR / "annotations"

# File metadata
METADATA_FILE = OUTPUT_DIR / "metadata.csv"

# Cache / Index
IMAGE_EMBEDDING_CACHE = OUTPUT_DIR / "embeddings.npz"
FAISS_INDEX_FILE      = OUTPUT_DIR / "faiss.index"
BLIP_ITM_CACHE_FILE   = OUTPUT_DIR / "blip_itm_cache.json"
QUERY_EMBEDDING_CACHE = OUTPUT_DIR / "query_embed_cache.npz"

# Kết quả đánh giá
RESULTS_SUMMARY_CSV = OUTPUT_DIR / "results_summary.csv"
RESULTS_DETAIL_CSV  = OUTPUT_DIR / "results_detail.csv"

# ===========================================================================
# MODEL IDs
# ===========================================================================
CLIP_IMAGE_MODEL_ID       = "sentence-transformers/clip-ViT-B-32"
CLIP_TEXT_EN_MODEL_ID     = "sentence-transformers/clip-ViT-B-32"           # tiếng Anh
CLIP_TEXT_VI_MODEL_ID     = "sentence-transformers/clip-ViT-B-32-multilingual-v1"  # tiếng Việt
BLIP_ITM_MODEL_ID         = "Salesforce/blip-itm-base-coco"
TRANSLATION_MODEL_ID     = "VietAI/envit5-translation"
# Revision của VietAI có trọng số safetensors.
TRANSLATION_MODEL_REVISION = "de77174a75df42e584964d6575a5f8aa0c584d62"

# ===========================================================================
# THAM SỐ PIPELINE
# ===========================================================================
NUM_IMAGES        = 5000       # toàn bộ COCO val2017
IMAGE_BATCH_SIZE  = 32         # batch khi encode ảnh
CANDIDATE_N       = 50         # số ứng viên FAISS lấy ra (Top-N)
TOP_K_DEFAULT     = 5          # số ảnh trả về mặc định
BLIP_BATCH_SIZE   = 4          # batch khi chấm BLIP-ITM (nhỏ để không OOM CPU)

# 10 chủ đề (category COCO)
TOP_CATEGORIES = [
    "dog", "cat", "pizza", "train", "bus",
    "airplane", "giraffe", "bed", "laptop", "bicycle",
]

# ===========================================================================
# CẤU HÌNH TRỌNG SỐ (≥ 3 theo yêu cầu, để 5)
# ===========================================================================
WEIGHT_CONFIGS = {
    "CLIP-only":  {"clip_weight": 1.00, "blip_weight": 0.00},
    "CLIP-heavy": {"clip_weight": 0.70, "blip_weight": 0.30},
    "Balanced":   {"clip_weight": 0.50, "blip_weight": 0.50},
    "BLIP-heavy": {"clip_weight": 0.35, "blip_weight": 0.65},
    "BLIP-only":  {"clip_weight": 0.00, "blip_weight": 1.00},
}

DEFAULT_CLIP_WEIGHT = 0.35   # BLIP-heavy mặc định

# ===========================================================================
# PROMPT TEMPLATES (≥ 3 theo yêu cầu)
# ===========================================================================
CLIP_CATEGORY_PRIOR_WEIGHT = 0.40
PROMPT_TEMPLATES = {
    "category_adjusted": ("{q}", "a photo of {q}"),
    "ensemble":        ("{q}", "a photo of {q}"),
    "plain":           "{q}",
    "a_photo_of":      "a photo of {q}",
    "high_quality":    "a photo of {q}, high quality",
    "detailed":        "a detailed image of {q}",
    "realistic":       "a realistic photo showing {q}",
}

DEFAULT_TEMPLATE = "category_adjusted"

# ===========================================================================
# ĐÁNH GIÁ
# ===========================================================================
EVAL_TOP_K = 5    # Precision@5, Recall@5
CANDIDATE_N_LIST = [10, 20, 50]   # cho thí nghiệm số ứng viên N
