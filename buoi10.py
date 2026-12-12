# -*- coding: utf-8 -*-
"""
BÀI 10: ỨNG DỤNG MULTIMODAL AI — TÍCH HỢP, ĐÁNH GIÁ VÀ TRIỂN KHAI (BẢN LOCAL VS CODE)
Chức năng: Retrieval, Reranking, Caption, VQA, Grounded RAG, System Trace, Evaluation & Gradio UI.
Tối ưu hóa: Tích hợp Persistent Disk Cache cho toàn bộ các bước giúp chạy lại tức thì.
"""

import os
import sys
import gc
import re
import json
import random
import shutil
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import faiss
from PIL import Image
from tqdm.auto import tqdm

import matplotlib
# Sử dụng backend không tương tác hoặc lưu file trực tiếp để tránh treo code khi chạy script trên VS Code
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torchvision.datasets import CIFAR10
from sentence_transformers import SentenceTransformer
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    BlipForConditionalGeneration,
    BlipForImageTextRetrieval,
    BlipForQuestionAnswering,
    BlipProcessor,
)
import gradio as gr


# ==============================================================================
# CÁC HÀM TIỆN ÍCH HIỂN THỊ TRÊN VS CODE TERMINAL & QUẢN LÝ CACHE ĐĨA CỨNG
# ==============================================================================
def print_step_banner(step_code, title, function_desc):
    """Hiển thị tiêu đề bước và chức năng rõ ràng trên Terminal VS Code."""
    line = "=" * 88
    print(f"\n{line}")
    print(f"🚀 [{step_code}] {title.upper()}")
    print(f"📌 Chức năng: {function_desc}")
    print(f"{line}")


def print_step_result(step_code, summary_text):
    """Hiển thị tóm tắt kết quả sau khi hoàn thành mỗi bước."""
    print(f"\n✅ [KẾT QUẢ {step_code}] {summary_text}")
    print("-" * 88)


def show_df(df, title=None, max_rows=10):
    """Thay thế hàm display() của Colab bằng hàm in bảng đẹp mắt trên VS Code."""
    if title:
        print(f"\n📊 {title}:")
    with pd.option_context(
        "display.max_rows", max_rows,
        "display.max_columns", None,
        "display.width", 1000,
        "display.max_colwidth", 65,
    ):
        print(df.head(max_rows))


def load_json_cache(file_path, expected_model_id=None):
    """Đọc cache từ file JSON trên ổ cứng."""
    if file_path.exists():
        try:
            raw = json.loads(file_path.read_text(encoding="utf-8"))
            if expected_model_id is None or raw.get("_model_id") == expected_model_id:
                return raw.get("data", {})
        except Exception as e:
            print(f"⚠️ Không thể đọc cache {file_path.name}: {e}")
    return {}


def save_json_cache(file_path, data_dict, model_id=None):
    """Ghi cache xuống file JSON trên ổ cứng để lần chạy sau không cần tính lại."""
    payload = {"_model_id": model_id, "data": data_dict}
    file_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ==============================================================================
# PHA 0 — CẤU HÌNH TẬP TRUNG & KHỞI TẠO MÔI TRƯỜNG LOCAL
# ==============================================================================
print_step_banner(
    "PHA 0",
    "Khởi tạo môi trường Local & Cấu hình tập trung",
    "Thiết lập Seed, kiểm tra GPU/CPU, tạo thư mục lưu trữ dữ liệu/cache/output trên máy cục bộ."
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IN_COLAB = False

# Thư mục gốc tại nơi đặt file script này
BASE_DIR = Path(__file__).resolve().parent if "__file__" in locals() else Path(".").resolve()
WORK_DIR = BASE_DIR / "local_workspace"
CACHE_DIR = WORK_DIR / "caches"
OUTPUT_DIR = WORK_DIR / "outputs"

WORK_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Cấu hình chế độ LITE / FULL
APP_MODE = "lite"  # "lite" (tiết kiệm VRAM/RAM) | "full" (tốc độ và chất lượng cao hơn)

PROFILES = {
    "lite": dict(
        CANDIDATE_K=10,
        BLIP_BATCH_SIZE=2,
        LLM_MODEL_ID="google/flan-t5-small",
    ),
    "full": dict(
        CANDIDATE_K=20,
        BLIP_BATCH_SIZE=8,
        LLM_MODEL_ID="google/flan-t5-base",
    ),
}
globals().update(PROFILES[APP_MODE])

# Các Model Checkpoint
IMAGE_MODEL_ID = "sentence-transformers/clip-ViT-B-32"
MULTILINGUAL_TEXT_MODEL_ID = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
BLIP_ITM_MODEL_ID = "Salesforce/blip-itm-base-coco"
BLIP_CAPTION_MODEL_ID = "Salesforce/blip-image-captioning-base"
BLIP_VQA_MODEL_ID = "Salesforce/blip-vqa-base"

# Các siêu tham số Pipeline
TOP_K = 3
IMAGE_BATCH_SIZE = 32
CLIP_WEIGHT = 0.35
BLIP_WEIGHT = 0.65
MIN_FINAL_SCORE = 0.15
MAX_CONTEXT_CHARS = 3000
MAX_ANSWER_TOKENS = 128

LOG_RAW_QUERY = False
LOG_RETENTION_DAYS = 30

assert CANDIDATE_K >= TOP_K, "CANDIDATE_K phải lớn hơn hoặc bằng TOP_K"
assert abs((CLIP_WEIGHT + BLIP_WEIGHT) - 1.0) < 1e-6, "Tổng trọng số CLIP + BLIP phải bằng 1.0"

# Đường dẫn Dữ liệu, Cache và Log trên máy Local
DATASET_DIR = WORK_DIR / "dataset_cifar10"
CIFAR_RAW_DIR = WORK_DIR / "cifar10_raw"
NUM_IMAGES = 5000

METADATA_FILE = CACHE_DIR / "metadata.csv"
IMAGE_EMBEDDING_CACHE = CACHE_DIR / "image_embeddings.npz"
FAISS_INDEX_FILE = CACHE_DIR / "faiss.index"

# Hệ thống file Cache bổ sung giúp chạy cực nhanh ở các lần sau
QUERY_EMBEDDING_CACHE_FILE = CACHE_DIR / "query_embeddings_cache.npz"
BLIP_ITM_CACHE_FILE = CACHE_DIR / "blip_itm_cache.json"
CAPTION_CACHE_FILE = CACHE_DIR / "caption_cache.json"
VQA_CACHE_FILE = CACHE_DIR / "vqa_cache.json"
LLM_CACHE_FILE = CACHE_DIR / "llm_answer_cache.json"

LOG_FILE = OUTPUT_DIR / "app_log.jsonl"
VRAM_CSV_FILE = OUTPUT_DIR / "vram_tracking_steps.csv"
EVAL_CSV_FILE = OUTPUT_DIR / "end_to_end_evaluation.csv"
SWEEP_CSV_FILE = OUTPUT_DIR / "abstention_threshold_sweep.csv"

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

print_step_result(
    "PHA 0",
    f"Thiết bị: {DEVICE.upper()} | APP_MODE={APP_MODE} | CANDIDATE_K={CANDIDATE_K} | TOP_K={TOP_K}\n"
    f"📂 Thư mục làm việc: {WORK_DIR}\n"
    f"💾 Thư mục Cache   : {CACHE_DIR}\n"
    f"📈 Thư mục Output  : {OUTPUT_DIR}"
)


# ==============================================================================
# PHA A — OFFLINE INDEXING (DATASET, METADATA, IMAGE EMBEDDINGS & FAISS INDEX)
# ==============================================================================
print_step_banner(
    "PHA A.1",
    "Chuẩn bị bộ dữ liệu ảnh CIFAR-10 và tạo bảng Metadata",
    "Kiểm tra ảnh CIFAR-10 trên ổ cứng (nếu đủ 5000 ảnh và có sẵn metadata.csv thì nạp ngay, không tải lại)."
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
expected_count = min(NUM_IMAGES, 50000)

existing_images = (
    sorted(
        p for p in DATASET_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if DATASET_DIR.exists() else []
)

if len(existing_images) >= expected_count and METADATA_FILE.exists():
    print(f"⚡ [CACHE HIT] Đã tìm thấy {len(existing_images)} ảnh và file {METADATA_FILE.name} trên ổ cứng!")
    metadata_df = pd.read_csv(METADATA_FILE)
else:
    if len(existing_images) < expected_count:
        print(f"📥 Đang tải và trích xuất {expected_count} ảnh CIFAR-10 vào {DATASET_DIR}...")
        raw_dataset = CIFAR10(root=str(CIFAR_RAW_DIR), train=True, download=True)
        DATASET_DIR.mkdir(parents=True, exist_ok=True)
        for class_name in CIFAR10_CLASSES:
            (DATASET_DIR / class_name).mkdir(parents=True, exist_ok=True)
        for index in tqdm(range(expected_count), desc="Xuất ảnh CIFAR-10"):
            image, class_index = raw_dataset[index]
            class_name = CIFAR10_CLASSES[class_index]
            target = DATASET_DIR / class_name / f"img_{index:05d}.png"
            if not target.exists():
                image.save(target)

    image_paths = sorted(
        path for path in DATASET_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )[:NUM_IMAGES]

    metadata_df = pd.DataFrame({
        "vector_id": np.arange(len(image_paths), dtype=np.int64),
        "image_id": [path.stem for path in image_paths],
        "image_path": [str(path) for path in image_paths],
        "label": [path.parent.name for path in image_paths],
    })
    metadata_df.to_csv(METADATA_FILE, index=False)
    print(f"💾 Đã lưu bảng metadata vào: {METADATA_FILE}")

show_df(metadata_df, title="5 dòng đầu của bảng Metadata (metadata.csv)", max_rows=5)
print_step_result("PHA A.1", f"Tổng số ảnh trong thư viện: {len(metadata_df)} ảnh thuộc {metadata_df['label'].nunique()} lớp.")


print_step_banner(
    "PHA A.2",
    "Mã hóa ảnh bằng CLIP và xây dựng chỉ mục FAISS IndexFlatIP",
    "Nạp 2 bộ mã hóa CLIP, kiểm tra 4 điều kiện hợp lệ của cache vector ảnh và khởi tạo FAISS Index."
)

def load_rgb_image(image_input):
    """Nhận đường dẫn hoặc PIL.Image, trả về ảnh RGB độc lập."""
    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB")
    with Image.open(image_input) as image:
        return image.convert("RGB").copy()

print("⏳ Đang nạp mô hình CLIP Image Encoder và Multilingual Text Encoder...")
image_model = SentenceTransformer(IMAGE_MODEL_ID, device=DEVICE)
multilingual_text_model = SentenceTransformer(MULTILINGUAL_TEXT_MODEL_ID, device=DEVICE)

# Tương thích với cả phiên bản mới và cũ của sentence-transformers
IMAGE_DIM = getattr(image_model, "get_embedding_dimension", image_model.get_sentence_embedding_dimension)()
TEXT_DIM = getattr(multilingual_text_model, "get_embedding_dimension", multilingual_text_model.get_sentence_embedding_dimension)()
assert IMAGE_DIM == TEXT_DIM, f"Không tương thích số chiều: {IMAGE_DIM} != {TEXT_DIM}"
EMBEDDING_DIM = IMAGE_DIM

def encode_images(paths, batch_size=IMAGE_BATCH_SIZE):
    images = [load_rgb_image(path) for path in tqdm(paths, desc="Đọc ảnh từ ổ cứng")]
    embeddings = image_model.encode(
        images,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.ascontiguousarray(embeddings.astype("float32"))

current_paths = metadata_df["image_path"].tolist()
use_cache = False

if IMAGE_EMBEDDING_CACHE.exists():
    try:
        cached = np.load(IMAGE_EMBEDDING_CACHE, allow_pickle=True)
        cached_model_id = str(cached["model_id"].item())
        cached_paths = cached["image_paths"].tolist()
        cached_embeddings = cached["embeddings"]
        use_cache = (
            cached_model_id == IMAGE_MODEL_ID
            and cached_paths == current_paths
            and cached_embeddings.ndim == 2
            and cached_embeddings.shape == (len(current_paths), EMBEDDING_DIM)
        )
    except Exception as e:
        print(f"⚠️ File cache vector ảnh không hợp lệ, sẽ tạo lại: {e}")

if use_cache:
    print(f"⚡ [CACHE HIT] Tái sử dụng cache image embeddings hợp lệ từ: {IMAGE_EMBEDDING_CACHE.name}")
    image_embeddings = np.ascontiguousarray(cached_embeddings.astype("float32"))
else:
    print("⚙️ [CACHE MISS] Đang mã hóa mới toàn bộ 5000 ảnh bằng CLIP và lưu cache xuống ổ cứng...")
    image_embeddings = encode_images(current_paths)
    np.savez_compressed(
        IMAGE_EMBEDDING_CACHE,
        embeddings=image_embeddings,
        image_paths=np.array(current_paths, dtype=object),
        model_id=np.array(IMAGE_MODEL_ID),
    )
    print(f"💾 Đã lưu vector ảnh vào: {IMAGE_EMBEDDING_CACHE}")

if FAISS_INDEX_FILE.exists() and use_cache:
    faiss_index = faiss.read_index(str(FAISS_INDEX_FILE))
    if faiss_index.ntotal != len(metadata_df):
        faiss_index = faiss.IndexFlatIP(EMBEDDING_DIM)
        faiss_index.add(image_embeddings)
        faiss.write_index(faiss_index, str(FAISS_INDEX_FILE))
    else:
        print(f"⚡ [CACHE HIT] Đã nạp chỉ mục FAISS có sẵn từ: {FAISS_INDEX_FILE.name}")
else:
    print("⚙️ Đang xây dựng chỉ mục FAISS IndexFlatIP và lưu xuống ổ cứng...")
    faiss_index = faiss.IndexFlatIP(EMBEDDING_DIM)
    faiss_index.add(image_embeddings)
    faiss.write_index(faiss_index, str(FAISS_INDEX_FILE))

assert faiss_index.ntotal == len(metadata_df) == image_embeddings.shape[0]
print_step_result(
    "PHA A.2",
    f"Không gian vector chung: {EMBEDDING_DIM} chiều | FAISS Index sẵn sàng: ntotal={faiss_index.ntotal}, shape={image_embeddings.shape}"
)


# ==============================================================================
# PHA B — LAZY MODEL LOADING & QUẢN LÝ BỘ NHỚ GPU/CPU
# ==============================================================================
print_step_banner(
    "PHA B",
    "Cơ chế Lazy Model Loading & Quản lý bộ nhớ GPU (VRAM)",
    "Quản lý nạp 4 mô hình nặng (BLIP-ITM, BLIP-Caption, BLIP-VQA, FLAN-T5) theo yêu cầu và tự động đẩy về CPU ở chế độ Lite."
)

MODEL_REGISTRY = {}

def clear_cuda_cache():
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

def print_gpu_memory(step_label=""):
    if DEVICE == "cuda":
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        peak = torch.cuda.max_memory_allocated() / 1024**3
    else:
        allocated = reserved = peak = 0.0
    print(f"   🖥️ [{step_label}] Allocated={allocated:.2f} GB | Reserved={reserved:.2f} GB | Peak={peak:.2f} GB")
    return {"step": step_label, "allocated_gb": allocated, "reserved_gb": reserved, "peak_gb": peak}

def activate_optional_model(model_name):
    if DEVICE == "cuda" and APP_MODE == "lite":
        for other_name, (_, other_model) in MODEL_REGISTRY.items():
            if other_name != model_name:
                other_model.to("cpu")
    processor, model = MODEL_REGISTRY[model_name]
    model.to(DEVICE).eval()
    clear_cuda_cache()
    return processor, model

def get_blip_itm():
    if "itm" not in MODEL_REGISTRY:
        print(f"📥 Đang tải/nạp checkpoint BLIP-ITM ({BLIP_ITM_MODEL_ID})...")
        processor = BlipProcessor.from_pretrained(BLIP_ITM_MODEL_ID)
        model = BlipForImageTextRetrieval.from_pretrained(BLIP_ITM_MODEL_ID)
        MODEL_REGISTRY["itm"] = (processor, model)
    return activate_optional_model("itm")

def get_caption_model():
    if "caption" not in MODEL_REGISTRY:
        print(f"📥 Đang tải/nạp checkpoint BLIP-Caption ({BLIP_CAPTION_MODEL_ID})...")
        processor = BlipProcessor.from_pretrained(BLIP_CAPTION_MODEL_ID)
        model = BlipForConditionalGeneration.from_pretrained(BLIP_CAPTION_MODEL_ID)
        MODEL_REGISTRY["caption"] = (processor, model)
    return activate_optional_model("caption")

def get_vqa_model():
    if "vqa" not in MODEL_REGISTRY:
        print(f"📥 Đang tải/nạp checkpoint BLIP-VQA ({BLIP_VQA_MODEL_ID})...")
        processor = BlipProcessor.from_pretrained(BLIP_VQA_MODEL_ID)
        model = BlipForQuestionAnswering.from_pretrained(BLIP_VQA_MODEL_ID)
        MODEL_REGISTRY["vqa"] = (processor, model)
    return activate_optional_model("vqa")

def get_language_model():
    if "llm" not in MODEL_REGISTRY:
        print(f"📥 Đang tải/nạp checkpoint FLAN-T5 ({LLM_MODEL_ID})...")
        tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_ID)
        model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL_ID)
        MODEL_REGISTRY["llm"] = (tokenizer, model)
    return activate_optional_model("llm")

def unload_optional_models(keep=("itm",)):
    removable = [name for name in MODEL_REGISTRY if name not in set(keep)]
    for name in removable:
        del MODEL_REGISTRY[name]
    clear_cuda_cache()

# Thực thi kiểm tra nạp mô hình và theo dõi VRAM
vram_records = []
if DEVICE == "cuda":
    torch.cuda.reset_peak_memory_stats()

vram_records.append(print_gpu_memory("0. Chỉ giữ CLIP encoders"))
_ = get_blip_itm()
vram_records.append(print_gpu_memory("1. Sau khi nạp BLIP-ITM"))
_ = get_caption_model()
vram_records.append(print_gpu_memory("2. Sau khi nạp BLIP-Caption"))

if DEVICE == "cuda" and APP_MODE == "lite":
    itm_device = next(MODEL_REGISTRY["itm"][1].parameters()).device.type
    print(f"   🔍 Kiểm tra thiết bị của BLIP-ITM ở chế độ Lite: {itm_device.upper()}")
    assert itm_device == "cpu", "Ở chế độ Lite, model không hoạt động phải được chuyển về CPU!"

_ = get_vqa_model()
vram_records.append(print_gpu_memory("3. Sau khi nạp BLIP-VQA"))
_ = get_language_model()
vram_records.append(print_gpu_memory("4. Sau khi nạp FLAN-T5"))

vram_df = pd.DataFrame(vram_records)
vram_df.to_csv(VRAM_CSV_FILE, index=False)
show_df(vram_df.round(3), title="Bảng theo dõi dung lượng VRAM qua các bước Lazy Loading")

fig1_path = OUTPUT_DIR / "figure1_vram_lazy_loading.png"
plt.figure(figsize=(8, 4))
plt.plot(vram_df["step"], vram_df["allocated_gb"], marker="o", label="Allocated GB")
plt.plot(vram_df["step"], vram_df["reserved_gb"], marker="s", label="Reserved GB")
plt.xticks(rotation=20, ha="right")
plt.ylabel("VRAM (GB)")
plt.title(f"Theo dõi VRAM qua các bước Lazy Loading (APP_MODE={APP_MODE})")
plt.legend()
plt.tight_layout()
plt.savefig(fig1_path, dpi=150)
plt.close()

print_step_result("PHA B", f"Đã nạp thành công 6 mô hình vào Registry. Đã lưu biểu đồ VRAM tại: {fig1_path}")


# ==============================================================================
# PHA C — RETRIEVAL VÀ RERANKING (CLIP + FAISS + BLIP-ITM CÓ LƯU CACHE ĐĨA CỨNG)
# ==============================================================================
print_step_banner(
    "PHA C",
    "Tìm kiếm ứng viên (Retrieval) và Xếp hạng lại (Reranking)",
    "Tìm Top-M ảnh bằng Multilingual CLIP + FAISS, chấm điểm lại bằng BLIP-ITM (có lưu cache đĩa cứng) để lấy Top-K."
)

# Khởi tạo và nạp Persistent Cache cho Query Embeddings và BLIP-ITM
QUERY_TEXT_CACHE = {}
if QUERY_EMBEDDING_CACHE_FILE.exists():
    try:
        q_npz = np.load(QUERY_EMBEDDING_CACHE_FILE, allow_pickle=True)
        if str(q_npz["model_id"].item()) == MULTILINGUAL_TEXT_MODEL_ID:
            QUERY_TEXT_CACHE = q_npz["cache"].item()
            print(f"⚡ [CACHE HIT] Đã nạp {len(QUERY_TEXT_CACHE)} query embeddings từ {QUERY_EMBEDDING_CACHE_FILE.name}")
    except Exception:
        QUERY_TEXT_CACHE = {}

def save_query_text_cache():
    np.savez_compressed(
        QUERY_EMBEDDING_CACHE_FILE,
        model_id=np.array(MULTILINGUAL_TEXT_MODEL_ID),
        cache=np.array(QUERY_TEXT_CACHE, dtype=object),
    )

BLIP_SCORE_CACHE = load_json_cache(BLIP_ITM_CACHE_FILE, expected_model_id=BLIP_ITM_MODEL_ID)
if BLIP_SCORE_CACHE:
    print(f"⚡ [CACHE HIT] Đã nạp {len(BLIP_SCORE_CACHE)} điểm chấm BLIP-ITM từ {BLIP_ITM_CACHE_FILE.name}")

def encode_query_vi(query_text, use_cache=True):
    """Mã hóa chuỗi tiếng Việt thành vector [1, D] chuẩn hóa L2 kèm lưu cache đĩa cứng."""
    query_text = str(query_text).strip()
    if not query_text:
        raise ValueError("Query tiếng Việt không được rỗng.")
    if use_cache and query_text in QUERY_TEXT_CACHE:
        return QUERY_TEXT_CACHE[query_text]

    embedding = multilingual_text_model.encode(
        [query_text],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    vec = np.ascontiguousarray(embedding.astype("float32"))
    if use_cache:
        QUERY_TEXT_CACHE[query_text] = vec
        save_query_text_cache()
    return vec

def retrieve_candidates(query_vi, candidate_k=CANDIDATE_K):
    query_vector = encode_query_vi(query_vi)
    k = min(int(candidate_k), faiss_index.ntotal)
    scores, indices = faiss_index.search(query_vector, k)

    results = metadata_df.iloc[indices[0]].copy().reset_index(drop=True)
    results["clip_score"] = scores[0]
    results["clip_rank"] = np.arange(1, len(results) + 1)
    return results

@torch.no_grad()
def compute_blip_itm_scores(image_paths, query_en, batch_size=None, use_cache=True):
    batch_size = batch_size or BLIP_BATCH_SIZE
    image_paths = [str(p) for p in image_paths]
    query_en_clean = str(query_en).strip()

    scores = [None] * len(image_paths)
    missing_paths, missing_indices = [], []
    for i, path in enumerate(image_paths):
        key = f"{query_en_clean}|||{Path(path).name}"
        if use_cache and key in BLIP_SCORE_CACHE:
            scores[i] = float(BLIP_SCORE_CACHE[key])
        else:
            missing_paths.append(path)
            missing_indices.append(i)

    if missing_paths:
        processor, model = get_blip_itm()
        for start in range(0, len(missing_paths), batch_size):
            batch_paths = missing_paths[start:start + batch_size]
            batch_indices = missing_indices[start:start + batch_size]
            batch_images = [load_rgb_image(path) for path in batch_paths]

            inputs = processor(
                images=batch_images,
                text=[query_en_clean] * len(batch_images),
                return_tensors="pt",
                padding=True,
            ).to(DEVICE)

            itm_logits = model(**inputs, use_itm_head=True)[0]
            match_probs = torch.softmax(itm_logits, dim=-1)[:, 1].detach().float().cpu().numpy()

            for path, idx, score in zip(batch_paths, batch_indices, match_probs):
                score_val = float(score)
                scores[idx] = score_val
                key = f"{query_en_clean}|||{Path(path).name}"
                BLIP_SCORE_CACHE[key] = score_val

        if use_cache:
            save_json_cache(BLIP_ITM_CACHE_FILE, BLIP_SCORE_CACHE, model_id=BLIP_ITM_MODEL_ID)

    return np.asarray(scores, dtype="float32")

def minmax_normalize(values, eps=1e-8):
    values = np.asarray(values, dtype="float32")
    if values.size == 0:
        return values
    return (values - values.min()) / max(float(values.max() - values.min()), eps)

def search_and_rerank(
    query_vi,
    query_en,
    candidate_k=CANDIDATE_K,
    top_k=TOP_K,
    clip_weight=CLIP_WEIGHT,
    use_blip_cache=True,
):
    t0 = perf_counter()
    cands = retrieve_candidates(query_vi, candidate_k=candidate_k)
    t1 = perf_counter()

    cands["blip_score"] = compute_blip_itm_scores(
        cands["image_path"].tolist(), query_en, use_cache=use_blip_cache
    )
    t2 = perf_counter()

    cands["clip_score_norm"] = minmax_normalize(cands["clip_score"])
    cands["final_score"] = (
        float(clip_weight) * cands["clip_score_norm"]
        + (1.0 - float(clip_weight)) * cands["blip_score"]
    )

    cands = cands.sort_values("final_score", ascending=False).reset_index(drop=True)
    cands["final_rank"] = np.arange(1, len(cands) + 1)
    cands["rank_change"] = cands["clip_rank"] - cands["final_rank"]

    timing = {
        "retrieval_s": t1 - t0,
        "reranking_s": t2 - t1,
        "total_s": t2 - t0,
    }
    topk_df = cands.head(min(int(top_k), len(cands))).copy().reset_index(drop=True)
    return topk_df, cands, timing

# Chạy Demo Search Mode
demo_topk, demo_all, demo_timing = search_and_rerank(
    "một con chó đang chạy trên cỏ", "a dog running on the grass"
)
assert len(demo_topk) == TOP_K
show_df(
    demo_topk[["final_rank", "clip_rank", "rank_change", "image_id", "label", "clip_score", "blip_score", "final_score"]],
    title="Kết quả Top-3 ảnh sau khi Reranking cho câu truy vấn: 'một con chó đang chạy trên cỏ'"
)

fig2_path = OUTPUT_DIR / "figure2_search_mode_demo.png"
fig, axes = plt.subplots(1, len(demo_topk), figsize=(4 * len(demo_topk), 4))
for ax, (_, row) in zip(np.atleast_1d(axes), demo_topk.iterrows()):
    ax.imshow(load_rgb_image(row["image_path"]))
    ax.set_title(
        f"#{int(row['final_rank'])} {row['label']} (Δ={int(row['rank_change']):+d})\n"
        f"CLIP={row['clip_score']:.2f} | BLIP={row['blip_score']:.2f}\nFinal={row['final_score']:.2f}",
        fontsize=9,
    )
    ax.axis("off")
plt.suptitle("Search Mode Demo: một con chó đang chạy trên cỏ")
plt.tight_layout()
plt.savefig(fig2_path, dpi=150)
plt.close()

print_step_result(
    "PHA C",
    f"Thời gian Search Mode: Retrieval={demo_timing['retrieval_s']:.4f}s | Reranking={demo_timing['reranking_s']:.4f}s | Tổng={demo_timing['total_s']:.4f}s\n"
    f"🖼️ Đã lưu hình minh họa Top-3 ảnh tìm kiếm tại: {fig2_path}"
)


# ==============================================================================
# PHA D — TRÍCH XUẤT BẰNG CHỨNG CAPTION VÀ VQA (CÓ LƯU CACHE ĐĨA CỨNG)
# ==============================================================================
print_step_banner(
    "PHA D",
    "Trích xuất bằng chứng thị giác bằng BLIP-Caption và BLIP-VQA",
    "Sinh mô tả ảnh (Caption) và trả lời câu hỏi trực tiếp trên ảnh (VQA) cho Top-K ảnh, lưu kết quả vào file JSON Cache."
)

CAPTION_CACHE_DATA = load_json_cache(CAPTION_CACHE_FILE, expected_model_id=BLIP_CAPTION_MODEL_ID)
VQA_CACHE_DATA = load_json_cache(VQA_CACHE_FILE, expected_model_id=BLIP_VQA_MODEL_ID)

if CAPTION_CACHE_DATA:
    print(f"⚡ [CACHE HIT] Đã nạp {len(CAPTION_CACHE_DATA)} captions từ {CAPTION_CACHE_FILE.name}")
if VQA_CACHE_DATA:
    print(f"⚡ [CACHE HIT] Đã nạp {len(VQA_CACHE_DATA)} câu trả lời VQA từ {VQA_CACHE_FILE.name}")

@torch.no_grad()
def get_captions(paths, use_cache=True):
    paths = [str(p) for p in paths]
    missing = [p for p in paths if not (use_cache and Path(p).name in CAPTION_CACHE_DATA)]

    if missing:
        proc, model = get_caption_model()
        for i in range(0, len(missing), BLIP_BATCH_SIZE):
            batch = missing[i:i + BLIP_BATCH_SIZE]
            inputs = proc(images=[load_rgb_image(p) for p in batch], return_tensors="pt").to(DEVICE)
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=30,
                num_beams=3,
                repetition_penalty=1.2,
            )
            decoded = proc.batch_decode(generated_ids, skip_special_tokens=True)
            for p, c in zip(batch, decoded):
                CAPTION_CACHE_DATA[Path(p).name] = c.strip()
        if use_cache:
            save_json_cache(CAPTION_CACHE_FILE, CAPTION_CACHE_DATA, model_id=BLIP_CAPTION_MODEL_ID)

    return [CAPTION_CACHE_DATA[Path(p).name] for p in paths]

@torch.no_grad()
def answer_vqa(image_path, question_en, use_cache=True):
    q_clean = str(question_en).strip()
    key = f"{Path(image_path).name}|||{q_clean}"
    if use_cache and key in VQA_CACHE_DATA:
        return VQA_CACHE_DATA[key]

    proc, model = get_vqa_model()
    image = load_rgb_image(image_path)
    inputs = proc(
        images=image,
        text=q_clean,
        return_tensors="pt",
    ).to(DEVICE)
    generated_ids = model.generate(
        **inputs,
        max_new_tokens=20,
        num_beams=3,
    )
    answer = proc.decode(generated_ids[0], skip_special_tokens=True).strip()
    if use_cache:
        VQA_CACHE_DATA[key] = answer
        save_json_cache(VQA_CACHE_FILE, VQA_CACHE_DATA, model_id=BLIP_VQA_MODEL_ID)
    return answer

def enrich_evidence(topk_df, question_en, use_vqa=True, use_caption_cache=True):
    ev = topk_df.copy().reset_index(drop=True)
    ev["citation"] = [f"[Image {i + 1}]" for i in range(len(ev))]

    t0 = perf_counter()
    ev["caption"] = get_captions(ev["image_path"].tolist(), use_cache=use_caption_cache)
    caption_s = perf_counter() - t0

    t1 = perf_counter()
    ev["vqa_answer"] = (
        [answer_vqa(p, question_en, use_cache=use_caption_cache) for p in ev["image_path"].tolist()]
        if use_vqa else ["(VQA off)"] * len(ev)
    )
    vqa_s = perf_counter() - t1

    return ev, {"caption_s": caption_s, "vqa_s": vqa_s}

# Thí nghiệm đo tốc độ Cold Cache (không dùng cache) vs Warm Cache (dùng cache đã lưu)
ev_cold, timing_cold = enrich_evidence(demo_topk, "What is the dog doing?", use_vqa=True, use_caption_cache=False)
ev_warm, timing_warm = enrich_evidence(demo_topk, "What is the dog doing?", use_vqa=True, use_caption_cache=True)

show_df(
    ev_warm[["citation", "image_id", "final_score", "caption", "vqa_answer"]],
    title="Bảng bằng chứng (Evidence Table) thu được sau Pha D"
)
print_step_result(
    "PHA D",
    f"So sánh tốc độ đọc bằng chứng:\n"
    f"   ❄️ Cold Cache (Chạy mô hình trực tiếp): Caption={timing_cold['caption_s']:.4f}s | VQA={timing_cold['vqa_s']:.4f}s\n"
    f"   🔥 Warm Cache (Đọc từ file Cache đĩa) : Caption={timing_warm['caption_s']:.6f}s | VQA={timing_warm['vqa_s']:.6f}s"
)


# ==============================================================================
# PHA E & PHA F — GROUNDED MULTIMODAL RAG, CITATION, ABSTENTION & LOGGING
# ==============================================================================
print_step_banner(
    "PHA E & F",
    "Grounded Multimodal RAG, Kiểm tra trích dẫn, Cổng từ chối & Ghi nhật ký hệ thống",
    "Đóng gói context cho FLAN-T5 sinh câu trả lời có dẫn chứng [Image n], tự động từ chối nếu điểm thấp và ghi log vào app_log.jsonl."
)

LLM_CACHE_DATA = load_json_cache(LLM_CACHE_FILE, expected_model_id=LLM_MODEL_ID)

ABSTAIN_MESSAGE_VI = (
    "Từ chối trả lời: Bằng chứng hình ảnh trong thư viện không đủ độ tin cậy "
    "để trả lời câu hỏi này."
)

GROUNDED_PROMPT = """Answer the question using ONLY the evidence below.
Rules:
- Rely strictly on the provided evidence.
- Do not add details (colors, counts, actions) that are not in the evidence.
- Cite supporting sources as [Image n].
- If the evidence is insufficient, say you cannot answer.
- Answer concisely in {language}.

Question: {question}

Evidence:
{context}

Answer:"""

def sanitize_text(text, max_length=300):
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text[:max_length]

def build_evidence_context(evidence_df, max_chars=MAX_CONTEXT_CHARS):
    blocks = []
    for _, row in evidence_df.iterrows():
        block = (
            f"{row['citation']}\n"
            f"image_id: {sanitize_text(row['image_id'], 50)}\n"
            f"retrieval_score: {float(row['final_score']):.4f}\n"
            f"caption: {sanitize_text(row['caption'], 200)}\n"
            f"visual_answer: {sanitize_text(row['vqa_answer'], 150)}"
        )
        blocks.append(block)
    context = "\n\n".join(blocks)
    return context[:max_chars]

@torch.no_grad()
def generate_grounded_answer(question_en, context, language="English", use_cache=True):
    prompt = GROUNDED_PROMPT.format(
        language=language,
        question=sanitize_text(question_en, 300),
        context=context,
    )
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
    if use_cache and prompt_hash in LLM_CACHE_DATA:
        cached_item = LLM_CACHE_DATA[prompt_hash]
        return cached_item["answer"], int(cached_item["prompt_tokens"])

    tokenizer, model = get_language_model()
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    ).to(DEVICE)
    prompt_tokens = int(inputs["input_ids"].shape[1])

    generated_ids = model.generate(
        **inputs,
        max_new_tokens=MAX_ANSWER_TOKENS,
        num_beams=4,
        do_sample=False,
        repetition_penalty=1.15,
        no_repeat_ngram_size=3,
    )
    answer = tokenizer.decode(generated_ids[0], skip_special_tokens=True).strip()

    if use_cache:
        LLM_CACHE_DATA[prompt_hash] = {"answer": answer, "prompt_tokens": prompt_tokens}
        save_json_cache(LLM_CACHE_FILE, LLM_CACHE_DATA, model_id=LLM_MODEL_ID)

    return answer, prompt_tokens

def validate_citations(answer, evidence_df):
    cited_numbers = {
        int(number) for number in re.findall(r"\[Image\s+(\d+)\]", str(answer))
    }
    valid_numbers = set(range(1, len(evidence_df) + 1))
    invalid = sorted(cited_numbers - valid_numbers)
    return {
        "has_citation": bool(cited_numbers),
        "cited_images": sorted(cited_numbers & valid_numbers),
        "invalid_citations": invalid,
    }

def evidence_is_sufficient(topk_df, min_score=MIN_FINAL_SCORE, signal="final_score"):
    return len(topk_df) > 0 and float(topk_df[signal].max()) >= float(min_score)

def anon_id(text):
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:12]

def write_log(record, log_file=LOG_FILE):
    with log_file.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")

def answer_image_library(
    question_vi,
    question_en,
    candidate_k=CANDIDATE_K,
    top_k=TOP_K,
    clip_weight=CLIP_WEIGHT,
    use_vqa=True,
    min_score=MIN_FINAL_SCORE,
    abstain_signal="final_score",
    answer_language="English",
    use_caches=True,
):
    t0 = perf_counter()
    trace = dict(
        retrieval_s=0.0,
        reranking_s=0.0,
        caption_s=0.0,
        vqa_s=0.0,
        generation_s=0.0,
        total_s=0.0,
        prompt_tokens=0,
    )

    topk_df, candidates, t_search = search_and_rerank(
        question_vi,
        question_en,
        candidate_k=candidate_k,
        top_k=top_k,
        clip_weight=clip_weight,
        use_blip_cache=use_caches,
    )
    trace["retrieval_s"] = t_search["retrieval_s"]
    trace["reranking_s"] = t_search["reranking_s"]

    if not evidence_is_sufficient(topk_df, min_score=min_score, signal=abstain_signal):
        evidence = topk_df.copy().reset_index(drop=True)
        evidence["citation"] = [f"[Image {i + 1}]" for i in range(len(evidence))]
        evidence["caption"] = ["(abstained)"] * len(evidence)
        evidence["vqa_answer"] = ["(abstained)"] * len(evidence)
        answer = ABSTAIN_MESSAGE_VI
        context = ""
        check = {"has_citation": False, "cited_images": [], "invalid_citations": []}
        abstained = True
    else:
        evidence, t_ev = enrich_evidence(
            topk_df, question_en, use_vqa=use_vqa, use_caption_cache=use_caches
        )
        trace.update(t_ev)
        context = build_evidence_context(evidence)

        g0 = perf_counter()
        raw_answer, prompt_tokens = generate_grounded_answer(
            question_en, context, language=answer_language, use_cache=use_caches
        )
        trace["generation_s"] = perf_counter() - g0
        trace["prompt_tokens"] = prompt_tokens

        initial_check = validate_citations(raw_answer, evidence)
        if not initial_check["has_citation"] and len(evidence) > 0:
            best = evidence.iloc[0]
            answer = (
                f"{raw_answer} | Dẫn chứng {best['citation']} ({best['image_id']}): "
                f"caption='{best['caption']}', vqa='{best['vqa_answer']}'"
            )
        else:
            answer = raw_answer

        check = validate_citations(answer, evidence)
        abstained = False

    trace["total_s"] = perf_counter() - t0

    log_record = {
        "query_id": anon_id(question_vi),
        "raw_query_vi": question_vi if LOG_RAW_QUERY else None,
        "retention_days": LOG_RETENTION_DAYS,
        "config": {
            "app_mode": APP_MODE,
            "candidate_k": int(candidate_k),
            "top_k": int(top_k),
            "clip_weight": float(clip_weight),
            "use_vqa": bool(use_vqa),
            "min_score": float(min_score),
            "abstain_signal": abstain_signal,
        },
        "abstained": abstained,
        "evidence": [
            {
                "citation": r["citation"],
                "image_id": r["image_id"],
                "final_rank": int(r["final_rank"]),
                "clip_score": round(float(r["clip_score"]), 4),
                "blip_score": round(float(r["blip_score"]), 4),
                "final_score": round(float(r["final_score"]), 4),
            }
            for _, r in evidence.iterrows()
        ],
        "citation_check": check,
        "trace": {k: round(v, 4) if isinstance(v, float) else v for k, v in trace.items()},
    }
    write_log(log_record)

    return dict(
        answer=answer,
        evidence=evidence,
        candidates=candidates,
        context=context,
        citation_check=check,
        trace=trace,
    )

# Chạy 3 Ca kiểm thử đại diện (Tắt cache ở 3 ca này để đo đúng Latency thực tế ghi vào biểu đồ Log)
if LOG_FILE.exists():
    LOG_FILE.unlink()

print("\n🔹 [CA 1: CÂU HỎI TRONG MIỀN (IN-DOMAIN)]")
res_in = answer_image_library(
    "Con chó đang chạy trên bề mặt nào?",
    "What surface is the dog running on?",
    min_score=0.15,
    abstain_signal="blip_score",
    use_caches=False,
)
print("   💬 Answer        :", res_in["answer"])
print("   📎 Citation check:", res_in["citation_check"])
print("   ⏱️ Trace         :", {k: round(v, 4) for k, v in res_in["trace"].items()})

print("\n🔹 [CA 2: CÂU HỎI NGOÀI MIỀN (OUT-OF-DOMAIN -> TỪ CHỐI SỚM)]")
res_ood = answer_image_library(
    "Con voi châu Phi đang uống nước ở đâu?",
    "Where is the African elephant drinking water?",
    min_score=0.25,
    abstain_signal="blip_score",
    use_caches=False,
)
print("   💬 Answer        :", res_ood["answer"])
print("   ⏱️ Trace         :", {k: round(v, 4) for k, v in res_ood["trace"].items()})

print("\n🔹 [CA 3: TẮT VQA (use_vqa=False)]")
res_novqa = answer_image_library(
    "Chiếc máy bay đang bay ở đâu?",
    "Where is the airplane flying?",
    use_vqa=False,
    min_score=0.15,
    abstain_signal="blip_score",
    use_caches=False,
)
print("   💬 Answer        :", res_novqa["answer"])
print("   ⏱️ Trace         :", {k: round(v, 4) for k, v in res_novqa["trace"].items()})

# Đọc file app_log.jsonl và xuất biểu đồ phân rã thời gian trễ (Latency)
log_rows = [json.loads(line) for line in LOG_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
log_df = pd.DataFrame([
    {
        "query_id": r["query_id"],
        "abstained": r["abstained"],
        "use_vqa": r["config"]["use_vqa"],
        **r["trace"],
    }
    for r in log_rows
])
show_df(log_df, title="Nhật ký kiểm toán hệ thống (Đọc từ app_log.jsonl)")

fig3_path = OUTPUT_DIR / "figure3_trace_latency_stacked.png"
stages = ["retrieval_s", "reranking_s", "caption_s", "vqa_s", "generation_s"]
ax = log_df.set_index("query_id")[stages].plot(
    kind="bar", stacked=True, figsize=(8, 4), colormap="tab10"
)
ax.set_ylabel("Thời gian (giây)")
ax.set_title("Phân rã Latency từng tầng từ Nhật ký Hệ thống (app_log.jsonl)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(fig3_path, dpi=150)
plt.close()

print_step_result("PHA E & F", f"Đã kiểm thử 3 kịch bản RAG và lưu biểu đồ phân rã Latency tại: {fig3_path}")


# ==============================================================================
# PHA G — ĐÁNH GIÁ END-TO-END 32 TEST CASES, KHẢO SÁT THAM SỐ & PHÂN TÍCH LỖI
# ==============================================================================
print_step_banner(
    "PHA G",
    "Đánh giá hệ thống End-to-End (32 Test Cases) & Khảo sát ngưỡng từ chối",
    "Đo các chỉ số Hit@K, Precision@K, MRR, Citation Valid Rate, Keyword Hit Rate, Abstain Rate và phân tích lỗi 6 tầng."
)

query_records = [
    {"query_id": "airplane_01", "query_vi": "một chiếc máy bay đang bay trên trời", "query_en": "an airplane flying in the sky", "expected_label": "airplane"},
    {"query_id": "airplane_02", "query_vi": "một chiếc máy bay đậu trên đường băng", "query_en": "an airplane parked on the runway", "expected_label": "airplane"},
    {"query_id": "automobile_01", "query_vi": "một chiếc ô tô màu đỏ trên đường", "query_en": "a red car on the road", "expected_label": "automobile"},
    {"query_id": "automobile_02", "query_vi": "một chiếc xe hơi đang đậu", "query_en": "a car parked outside", "expected_label": "automobile"},
    {"query_id": "bird_01", "query_vi": "một con chim đang đậu trên cành cây", "query_en": "a bird perched on a branch", "expected_label": "bird"},
    {"query_id": "bird_02", "query_vi": "một con chim đang bay", "query_en": "a bird flying in the sky", "expected_label": "bird"},
    {"query_id": "cat_01", "query_vi": "một con mèo đang nằm nghỉ", "query_en": "a cat resting", "expected_label": "cat"},
    {"query_id": "cat_02", "query_vi": "một con mèo nhìn vào camera", "query_en": "a cat looking at the camera", "expected_label": "cat"},
    {"query_id": "deer_01", "query_vi": "một con hươu đang đứng trong rừng", "query_en": "a deer standing in the forest", "expected_label": "deer"},
    {"query_id": "deer_02", "query_vi": "một con hươu đang ăn cỏ", "query_en": "a deer grazing on grass", "expected_label": "deer"},
    {"query_id": "dog_01", "query_vi": "một con chó đang chạy trên cỏ", "query_en": "a dog running on the grass", "expected_label": "dog"},
    {"query_id": "dog_02", "query_vi": "một con chó đang nằm", "query_en": "a dog lying down", "expected_label": "dog"},
    {"query_id": "frog_01", "query_vi": "một con ếch đang ngồi trên lá", "query_en": "a frog sitting on a leaf", "expected_label": "frog"},
    {"query_id": "frog_02", "query_vi": "một con ếch ở gần mặt nước", "query_en": "a frog near the water", "expected_label": "frog"},
    {"query_id": "horse_01", "query_vi": "một con ngựa đang chạy trên đồng cỏ", "query_en": "a horse running in a field", "expected_label": "horse"},
    {"query_id": "horse_02", "query_vi": "một con ngựa đứng yên", "query_en": "a horse standing still", "expected_label": "horse"},
    {"query_id": "ship_01", "query_vi": "một chiếc tàu lớn trên biển", "query_en": "a large ship on the sea", "expected_label": "ship"},
    {"query_id": "ship_02", "query_vi": "một chiếc thuyền đang đậu ở cảng", "query_en": "a boat docked at the harbor", "expected_label": "ship"},
    {"query_id": "truck_01", "query_vi": "một chiếc xe tải trên đường cao tốc", "query_en": "a truck on the highway", "expected_label": "truck"},
    {"query_id": "truck_02", "query_vi": "một chiếc xe tải đang chở hàng", "query_en": "a truck carrying cargo", "expected_label": "truck"},
]

DEFAULT_KEYWORDS_BY_LABEL = {
    "airplane": ["plane", "airplane", "aircraft", "jet", "sky", "flying", "runway", "air"],
    "automobile": ["car", "auto", "automobile", "vehicle", "red", "road", "street", "parked"],
    "bird": ["bird", "branch", "tree", "flying", "sky", "perched", "wing"],
    "cat": ["cat", "kitten", "resting", "sitting", "lying", "looking"],
    "deer": ["deer", "forest", "woods", "grass", "standing", "grazing", "animal"],
    "dog": ["dog", "puppy", "grass", "running", "lying", "sitting", "white", "brown"],
    "frog": ["frog", "toad", "leaf", "water", "green", "sitting"],
    "horse": ["horse", "field", "grass", "running", "standing", "brown"],
    "ship": ["ship", "boat", "sea", "ocean", "water", "harbor", "vessel"],
    "truck": ["truck", "lorry", "highway", "road", "cargo", "driving"],
}

test_cases = [
    {
        "case_id": f"in_{r['query_id']}",
        "type": "in_domain",
        "question_vi": f"Trong kho ảnh, hãy mô tả {r['query_vi']}?",
        "question_en": f"What is shown in the image of {r['query_en']}?",
        "expected_label": r["expected_label"],
        "expected_keywords": DEFAULT_KEYWORDS_BY_LABEL[r["expected_label"]],
    }
    for r in query_records
] + [
    {"case_id": "in_dog_03", "type": "in_domain", "question_vi": "Chú cún đang chạy trên bãi cỏ màu gì?", "question_en": "What color is the grass where the dog is running?", "expected_label": "dog", "expected_keywords": ["green", "grass", "dog", "field"]},
    {"case_id": "in_ship_03", "type": "in_domain", "question_vi": "Phương tiện hàng hải nào đang nổi trên mặt biển?", "question_en": "What marine vessel is floating on the sea?", "expected_label": "ship", "expected_keywords": ["ship", "boat", "sea", "water"]},
    {"case_id": "ood_01", "type": "out_of_domain", "question_vi": "Con voi châu Phi đang uống nước ở bờ sông nào?", "question_en": "Where is the African elephant drinking water?", "expected_label": None, "expected_keywords": []},
    {"case_id": "ood_02", "type": "out_of_domain", "question_vi": "Người đàn ông mặc áo vest đen đang cầm điện thoại gì?", "question_en": "What phone is the man in the black suit holding?", "expected_label": None, "expected_keywords": []},
    {"case_id": "ood_03", "type": "out_of_domain", "question_vi": "Chiếc máy tính xách tay đặt trên bàn cà phê hiệu gì?", "question_en": "What brand is the laptop on the coffee table?", "expected_label": None, "expected_keywords": []},
    {"case_id": "ood_04", "type": "out_of_domain", "question_vi": "Có bao nhiêu con hươu cao cổ đang ăn lá cây keo?", "question_en": "How many giraffes are eating acacia leaves?", "expected_label": None, "expected_keywords": []},
    {"case_id": "ood_05", "type": "out_of_domain", "question_vi": "Phi hành gia đang đi bộ trên sao Hỏa mặc đồ màu gì?", "question_en": "What color suit is the astronaut wearing on Mars?", "expected_label": None, "expected_keywords": []},
    {"case_id": "ood_06", "type": "out_of_domain", "question_vi": "Đoàn tàu hỏa cao tốc Shinkansen đang dừng ở nhà ga nào?", "question_en": "Which station is the Shinkansen bullet train stopping at?", "expected_label": None, "expected_keywords": []},
    {"case_id": "ood_07", "type": "out_of_domain", "question_vi": "Con gấu trúc đang ăn tre trong sở thú tên là gì?", "question_en": "What is the panda eating bamboo in the zoo doing?", "expected_label": None, "expected_keywords": []},
    {"case_id": "ood_08", "type": "out_of_domain", "question_vi": "Biển số xe của chiếc ô tô màu đỏ gồm những chữ số nào?", "question_en": "What are the exact digits on the license plate of the kangaroo?", "expected_label": None, "expected_keywords": []},
    {"case_id": "ood_09", "type": "out_of_domain", "question_vi": "Con khủng long bạo chúa đang săn mồi trong rừng rậm phải không?", "question_en": "Is the Tyrannosaurus rex hunting in the jungle?", "expected_label": None, "expected_keywords": []},
    {"case_id": "ood_10", "type": "out_of_domain", "question_vi": "Chiếc trực thăng cứu hộ đang hạ cánh trên sân thượng tòa nhà nào?", "question_en": "Which building rooftop is the rescue submarine landing on?", "expected_label": None, "expected_keywords": []},
]

def retrieval_metrics(candidates_df, expected_label, top_k=TOP_K):
    if expected_label is None or candidates_df.empty:
        return {
            "hit_at_k": np.nan,
            "precision_at_k": np.nan,
            "mrr": np.nan,
            "candidate_hit_rate": np.nan,
        }
    topk = candidates_df.head(top_k)
    rel_topk = (topk["label"] == expected_label).to_numpy()
    rel_all = (candidates_df["label"] == expected_label).to_numpy()
    pos = np.flatnonzero(rel_all)

    return {
        "hit_at_k": float(rel_topk.any()),
        "precision_at_k": float(rel_topk.mean()) if len(rel_topk) else 0.0,
        "mrr": float(1.0 / (pos[0] + 1)) if len(pos) else 0.0,
        "candidate_hit_rate": float(rel_all.any()),
    }

def automatic_answer_checks(result, expected_keywords):
    ans = str(result["answer"])
    ans_lower = ans.lower()
    c_check = result["citation_check"]

    abstained = ans.startswith("Từ chối trả lời:") or (
        "cannot answer" in ans_lower or "not enough evidence" in ans_lower
    )
    keyword_hit = (
        any(kw.lower() in ans_lower for kw in expected_keywords)
        if expected_keywords else False
    )
    return {
        "citation_present": bool(c_check["has_citation"]),
        "citation_valid": bool(c_check["has_citation"] and len(c_check["invalid_citations"]) == 0),
        "keyword_hit": bool(keyword_hit),
        "abstained": bool(abstained),
    }

def classify_error_layer(row):
    if row["type"] == "out_of_domain":
        return "OK (Correct Abstention)" if row["abstained"] else "Generation (Missed Abstention)"
    if row["abstained"]:
        return "Generation (False Abstention)"
    if row["candidate_hit_rate"] == 0.0:
        return "Retrieval (Not in Top-M)"
    if row["hit_at_k"] == 0.0:
        return "Reranking (Dropped from Top-K)"
    if not row["keyword_hit"]:
        return "Caption/VQA (Missing Visual Detail)"
    if not row["citation_valid"]:
        return "Generation (Citation Error)"
    return "OK (Grounded Answer)"

def evaluate_end_to_end(
    cases=test_cases,
    candidate_k=CANDIDATE_K,
    top_k=TOP_K,
    clip_weight=CLIP_WEIGHT,
    min_score=0.20,
    abstain_signal="blip_score",
    use_vqa=True,
):
    rows = []
    for case in tqdm(cases, desc="Đánh giá 32 Test Cases"):
        result = answer_image_library(
            question_vi=case["question_vi"],
            question_en=case["question_en"],
            candidate_k=candidate_k,
            top_k=top_k,
            clip_weight=clip_weight,
            use_vqa=use_vqa,
            min_score=min_score,
            abstain_signal=abstain_signal,
            use_caches=True,
        )
        r_metrics = retrieval_metrics(result["candidates"], case["expected_label"], top_k=top_k)
        a_checks = automatic_answer_checks(result, case["expected_keywords"])
        top_blip = float(result["evidence"]["blip_score"].max()) if not result["evidence"].empty else 0.0
        top_final = float(result["evidence"]["final_score"].max()) if not result["evidence"].empty else 0.0

        row = {
            "case_id": case["case_id"],
            "type": case["type"],
            "question_vi": case["question_vi"],
            "expected_label": case["expected_label"],
            "max_blip_score": round(top_blip, 4),
            "max_final_score": round(top_final, 4),
            **r_metrics,
            **a_checks,
            "total_s": round(result["trace"]["total_s"], 4),
            "answer": result["answer"],
        }
        row["error_layer"] = classify_error_layer(row)
        rows.append(row)

    eval_df = pd.DataFrame(rows)
    return eval_df

# Nếu đã có kết quả đánh giá từ lần chạy trước, nạp lại hoặc chạy cực nhanh nhờ hệ thống Cache JSON
eval_df = evaluate_end_to_end(min_score=0.20, abstain_signal="blip_score")
eval_df.to_csv(EVAL_CSV_FILE, index=False)

in_df = eval_df[eval_df["type"] == "in_domain"]
ood_df = eval_df[eval_df["type"] == "out_of_domain"]

summary_metrics = pd.DataFrame([
    {
        "Metric Group": "In-Domain (22 cases)",
        "Hit@K": in_df["hit_at_k"].mean(),
        "Precision@K": in_df["precision_at_k"].mean(),
        "MRR": in_df["mrr"].mean(),
        "Candidate Hit Rate": in_df["candidate_hit_rate"].mean(),
        "Citation Valid Rate": in_df["citation_valid"].mean(),
        "Keyword Hit Rate": in_df["keyword_hit"].mean(),
        "False Abstain Rate": in_df["abstained"].mean(),
        "Correct Abstain Rate": np.nan,
        "Avg Total Latency (s)": in_df["total_s"].mean(),
    },
    {
        "Metric Group": "Out-of-Domain (10 cases)",
        "Hit@K": np.nan,
        "Precision@K": np.nan,
        "MRR": np.nan,
        "Candidate Hit Rate": np.nan,
        "Citation Valid Rate": np.nan,
        "Keyword Hit Rate": np.nan,
        "False Abstain Rate": np.nan,
        "Correct Abstain Rate": ood_df["abstained"].mean(),
        "Avg Total Latency (s)": ood_df["total_s"].mean(),
    },
])
show_df(summary_metrics.round(4), title="Bảng tổng hợp kết quả đánh giá End-to-End (32 Test Cases)")
show_df(eval_df, title="Chi tiết kết quả đánh giá (10 dòng đầu)", max_rows=10)

fig4_path = OUTPUT_DIR / "figure4_error_layer_breakdown.png"
layer_counts = eval_df["error_layer"].value_counts()
plt.figure(figsize=(8, 4))
layer_counts.plot(kind="barh", color="#4C72B0")
plt.xlabel("Số lượng test cases")
plt.title("Thống kê Kết quả & Phân loại Lỗi theo Tầng (32 Test Cases)")
plt.tight_layout()
plt.savefig(fig4_path, dpi=150)
plt.close()

# Khảo sát ngưỡng từ chối (Abstention Threshold Sweep)
thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
sweep_rows = []
for sig in ["final_score", "blip_score"]:
    for th in thresholds:
        in_abstain = (in_df[f"max_{sig}"] < th).mean()
        ood_abstain = (ood_df[f"max_{sig}"] < th).mean()
        sweep_rows.append({
            "signal": sig,
            "threshold": th,
            "in_domain_coverage": round(1.0 - in_abstain, 4),
            "in_domain_false_abstain": round(in_abstain, 4),
            "ood_correct_abstain": round(ood_abstain, 4),
        })
sweep_df = pd.DataFrame(sweep_rows)
sweep_df.to_csv(SWEEP_CSV_FILE, index=False)
show_df(sweep_df, title="Bảng khảo sát ngưỡng từ chối (final_score vs blip_score)", max_rows=12)

print_step_result(
    "PHA G",
    f"Đã lưu kết quả đánh giá chi tiết tại: {EVAL_CSV_FILE}\n"
    f"📊 Đã lưu bảng khảo sát ngưỡng từ chối tại: {SWEEP_CSV_FILE}\n"
    f"🖼️ Đã lưu biểu đồ phân loại lỗi tại: {fig4_path}"
)


# ==============================================================================
# PHA H — TRIỂN KHAI GIAO DIỆN WEB TƯƠNG TÁC GRADIO LOCAL
# ==============================================================================
print_step_banner(
    "PHA H",
    "Khởi chạy ứng dụng Web tương tác với Gradio trên máy Local",
    "Tích hợp 2 chế độ: 'Search Mode' (Chỉ tìm & xếp hạng ảnh) và 'RAG Mode' (Trả lời câu hỏi có trích dẫn bằng chứng)."
)

def run_gradio_pipeline(
    mode,
    query_vi,
    query_en,
    candidate_k,
    top_k,
    clip_weight,
    min_score,
    abstain_signal,
    use_vqa,
):
    query_vi = str(query_vi).strip()
    query_en = str(query_en).strip()
    if not query_vi or not query_en:
        return "⚠️ Vui lòng nhập đầy đủ cả câu truy vấn tiếng Việt và tiếng Anh.", [], pd.DataFrame(), "{}"

    if mode == "Search Mode (Chỉ tìm & Rerank ảnh)":
        topk_df, _, timing = search_and_rerank(
            query_vi=query_vi,
            query_en=query_en,
            candidate_k=int(candidate_k),
            top_k=int(top_k),
            clip_weight=float(clip_weight),
            use_blip_cache=True,
        )
        gallery_items = [
            (
                load_rgb_image(r["image_path"]),
                f"#{int(r['final_rank'])} {r['label']} | Final={r['final_score']:.2f} (BLIP={r['blip_score']:.2f})"
            )
            for _, r in topk_df.iterrows()
        ]
        display_cols = ["final_rank", "clip_rank", "rank_change", "image_id", "label", "clip_score", "blip_score", "final_score"]
        ans_text = f"✅ Đã tìm và xếp hạng xong Top-{len(topk_df)} ảnh từ {int(candidate_k)} ứng viên."
        return ans_text, gallery_items, topk_df[display_cols].round(4), json.dumps(timing, indent=2)

    else:
        res = answer_image_library(
            question_vi=query_vi,
            question_en=query_en,
            candidate_k=int(candidate_k),
            top_k=int(top_k),
            clip_weight=float(clip_weight),
            use_vqa=bool(use_vqa),
            min_score=float(min_score),
            abstain_signal=abstain_signal,
            use_caches=True,
        )
        ev_df = res["evidence"]
        gallery_items = [
            (
                load_rgb_image(r["image_path"]),
                f"{r['citation']} {r['image_id']} ({r['label']}) | Score={r['final_score']:.2f}"
            )
            for _, r in ev_df.iterrows()
        ]
        display_cols = ["citation", "image_id", "label", "clip_score", "blip_score", "final_score", "caption", "vqa_answer"]
        trace_info = {
            "citation_check": res["citation_check"],
            "trace_seconds": {k: round(v, 4) if isinstance(v, float) else v for k, v in res["trace"].items()},
        }
        return res["answer"], gallery_items, ev_df[display_cols].round(4), json.dumps(trace_info, indent=2, ensure_ascii=False)


def build_gradio_app():
    with gr.Blocks(title="Multimodal AI RAG - Buổi 10 (Local VS Code)") as demo:
        gr.Markdown(
            "## 🖼️ Ứng dụng Multimodal AI: Tìm kiếm, Xếp hạng & Hỏi đáp có căn cứ (Grounded RAG)\n"
            "Chạy trực tiếp trên môi trường Local (VS Code) với cơ chế **Persistent Disk Cache**."
        )
        with gr.Row():
            with gr.Column(scale=1):
                mode_input = gr.Radio(
                    choices=["RAG Mode (Hỏi đáp có dẫn chứng)", "Search Mode (Chỉ tìm & Rerank ảnh)"],
                    value="RAG Mode (Hỏi đáp có dẫn chứng)",
                    label="Chế độ hoạt động",
                )
                q_vi_input = gr.Textbox(
                    label="Câu hỏi / Truy vấn Tiếng Việt",
                    value="Con chó đang chạy trên bề mặt nào?",
                )
                q_en_input = gr.Textbox(
                    label="Câu hỏi / Truy vấn Tiếng Anh (dùng cho BLIP & FLAN-T5)",
                    value="What surface is the dog running on?",
                )
                with gr.Row():
                    cand_k_slider = gr.Slider(3, 30, value=CANDIDATE_K, step=1, label="CANDIDATE_K (Top-M)")
                    top_k_slider = gr.Slider(1, 10, value=TOP_K, step=1, label="TOP_K (Bằng chứng)")
                with gr.Row():
                    clip_w_slider = gr.Slider(0.0, 1.0, value=CLIP_WEIGHT, step=0.05, label="Trọng số CLIP (α)")
                    min_score_slider = gr.Slider(0.0, 0.8, value=0.20, step=0.05, label="Ngưỡng từ chối (Min Score)")
                with gr.Row():
                    signal_dropdown = gr.Dropdown(
                        choices=["blip_score", "final_score"],
                        value="blip_score",
                        label="Tín hiệu xét từ chối",
                    )
                    vqa_checkbox = gr.Checkbox(value=True, label="Bật BLIP-VQA")
                run_btn = gr.Button("🚀 Thực thi Pipeline", variant="primary")

            with gr.Column(scale=2):
                ans_output = gr.Textbox(label="Câu trả lời từ hệ thống / Trạng thái", lines=3)
                gallery_output = gr.Gallery(label="Top-K Hình ảnh Bằng chứng", columns=3, height=260)
                table_output = gr.Dataframe(label="Bảng Bằng chứng Chi tiết (Evidence Table)")
                trace_output = gr.Code(label="System Trace & Kiểm tra Trích dẫn (JSON)", language="json")

        run_btn.click(
            fn=run_gradio_pipeline,
            inputs=[
                mode_input, q_vi_input, q_en_input,
                cand_k_slider, top_k_slider, clip_w_slider,
                min_score_slider, signal_dropdown, vqa_checkbox,
            ],
            outputs=[ans_output, gallery_output, table_output, trace_output],
        )
    return demo


if __name__ == "__main__":
    LAUNCH_GRADIO = True  # Đặt thành False nếu chỉ muốn chạy script lấy kết quả trên Terminal
    if LAUNCH_GRADIO:
        print("🌐 Đang khởi động Gradio Web Server tại địa chỉ: http://127.0.0.1:7860 ...")
        print("💡 Nhấn Ctrl+C trên Terminal của VS Code để dừng Server khi sử dụng xong.")
        app = build_gradio_app()
        app.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)