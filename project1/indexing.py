# -*- coding: utf-8 -*-
"""
indexing.py — Offline Indexing:
  - Encode ảnh COCO bằng CLIP ViT-B/32 theo batch
  - Chuẩn hóa L2, lưu embeddings.npz
  - Dựng FAISS IndexFlatIP, lưu faiss.index
  - Báo cáo kích thước file (MB) cho báo cáo
"""

import sys
import numpy as np
from functools import cache
from pathlib import Path
from time import perf_counter

from PIL import Image
import faiss
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    CLIP_IMAGE_MODEL_ID, IMAGE_BATCH_SIZE,
    IMAGE_EMBEDDING_CACHE, FAISS_INDEX_FILE, OUTPUT_DIR,
)
from data import prepare_data

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@cache
def get_image_model() -> SentenceTransformer:
    return SentenceTransformer(CLIP_IMAGE_MODEL_ID, local_files_only=True)


# ---------------------------------------------------------------------------
# Tiện ích
# ---------------------------------------------------------------------------
def load_rgb_image(image_input):
    """Nhận đường dẫn hoặc PIL.Image, trả về ảnh RGB."""
    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB")
    with Image.open(image_input) as img:
        return img.convert("RGB")


# ---------------------------------------------------------------------------
# Encode ảnh theo batch
# ---------------------------------------------------------------------------
def encode_images_batch(paths: list[str], model: SentenceTransformer,
                        batch_size: int = IMAGE_BATCH_SIZE) -> np.ndarray:
    """Encode danh sách đường dẫn ảnh, trả về ma trận float32 chuẩn hóa L2."""
    batches = []
    for start in tqdm(range(0, len(paths), batch_size), desc="Encode ảnh CLIP"):
        images = [load_rgb_image(p) for p in paths[start:start + batch_size]]
        batches.append(model.encode(
            images, batch_size=batch_size, show_progress_bar=False,
            convert_to_numpy=True, normalize_embeddings=True,
        ))
    return np.ascontiguousarray(np.concatenate(batches), dtype="float32")


# ---------------------------------------------------------------------------
# Kiểm tra cache embeddings
# ---------------------------------------------------------------------------
def _cache_valid(cache_path: Path, model_id: str, image_paths: list[str],
                 expected_dim: int) -> tuple[bool, np.ndarray | None]:
    """Trả về (valid, embeddings) nếu cache hợp lệ."""
    if not cache_path.exists():
        return False, None
    try:
        with np.load(cache_path, allow_pickle=True) as cached:
            if str(cached["model_id"].item()) == model_id and cached["image_paths"].tolist() == image_paths:
                embeddings = cached["embeddings"]
                if embeddings.shape == (len(image_paths), expected_dim):
                    return True, np.ascontiguousarray(embeddings, dtype="float32")
    except Exception as e:
        print(f"⚠️ Cache lỗi: {e}")
    return False, None


# ---------------------------------------------------------------------------
# Entry-point chính
# ---------------------------------------------------------------------------
def build_index(force: bool = False):
    """
    Xây dựng (hoặc nạp từ cache) CLIP embeddings và FAISS index.

    Returns
    -------
    image_model   : SentenceTransformer  — model encode ảnh
    image_embeddings : np.ndarray shape (N, D)
    faiss_index   : faiss.Index
    metadata_df   : pd.DataFrame
    """
    # 1. Chuẩn bị metadata
    metadata_df = prepare_data()
    image_paths = metadata_df["image_path"].tolist()

    # 2. Nạp model CLIP
    print(f"\n⏳ Nạp model CLIP: {CLIP_IMAGE_MODEL_ID}")
    t0 = perf_counter()
    image_model = get_image_model()
    dim_method = getattr(image_model, "get_embedding_dimension", None)
    if dim_method is None:
        dim_method = image_model.get_sentence_embedding_dimension
    EMBEDDING_DIM = dim_method()
    print(f"   → Embedding dim: {EMBEDDING_DIM} | Load time: {perf_counter() - t0:.1f}s")

    # 3. Embeddings
    if not force:
        ok, embeddings = _cache_valid(
            IMAGE_EMBEDDING_CACHE, CLIP_IMAGE_MODEL_ID, image_paths, EMBEDDING_DIM
        )
    else:
        ok = False

    if ok:
        print(f"⚡ [CACHE HIT] Nạp embeddings từ: {IMAGE_EMBEDDING_CACHE.name}")
        image_embeddings = embeddings
    else:
        print("⚙️  [CACHE MISS] Encode ảnh bằng CLIP ViT-B/32 ...")
        t0 = perf_counter()
        image_embeddings = encode_images_batch(image_paths, image_model, IMAGE_BATCH_SIZE)
        enc_time = perf_counter() - t0
        np.savez_compressed(
            IMAGE_EMBEDDING_CACHE,
            embeddings=image_embeddings,
            image_paths=np.array(image_paths, dtype=object),
            model_id=np.array(CLIP_IMAGE_MODEL_ID),
        )
        print(f"   → Encode xong: {len(image_paths)} ảnh | {enc_time:.1f}s")
        print(f"💾 Đã lưu embeddings → {IMAGE_EMBEDDING_CACHE}")

    # 4. FAISS Index
    if FAISS_INDEX_FILE.exists() and ok and not force:
        faiss_index = faiss.read_index(str(FAISS_INDEX_FILE))
        if faiss_index.ntotal != len(metadata_df) or faiss_index.d != EMBEDDING_DIM:
            # Index cũ không khớp → xây lại
            faiss_index = _build_faiss(image_embeddings, EMBEDDING_DIM)
        else:
            print(f"⚡ [CACHE HIT] Nạp FAISS index: {FAISS_INDEX_FILE.name}  ntotal={faiss_index.ntotal}")
    else:
        faiss_index = _build_faiss(image_embeddings, EMBEDDING_DIM)

    assert faiss_index.ntotal == len(metadata_df) == image_embeddings.shape[0], \
        "Số ảnh trong index, metadata và embeddings không khớp!"

    # 5. Báo cáo kích thước file
    _report_sizes()

    return image_model, image_embeddings, faiss_index, metadata_df


def _build_faiss(embeddings: np.ndarray, dim: int) -> faiss.Index:
    print("⚙️  Xây dựng FAISS IndexFlatIP ...")
    idx = faiss.IndexFlatIP(dim)
    idx.add(embeddings)
    faiss.write_index(idx, str(FAISS_INDEX_FILE))
    print(f"💾 Đã lưu FAISS index → {FAISS_INDEX_FILE}")
    return idx


def _report_sizes():
    files = {
        "embeddings.npz": IMAGE_EMBEDDING_CACHE,
        "faiss.index":    FAISS_INDEX_FILE,
    }
    total_mb = 0.0
    print("\n📦 Kích thước file index:")
    for name, path in files.items():
        if path.exists():
            mb = path.stat().st_size / 1024**2
            total_mb += mb
            print(f"   {name:20s}: {mb:.2f} MB")
    print(f"   {'TỔNG':20s}: {total_mb:.2f} MB")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Offline indexing COCO")
    parser.add_argument("--force", action="store_true", help="Tạo lại index dù cache đã có")
    args = parser.parse_args()

    model, embs, index, meta = build_index(force=args.force)
    print(f"\n✅ Index sẵn sàng: {index.ntotal} vectors, dim={embs.shape[1]}")
