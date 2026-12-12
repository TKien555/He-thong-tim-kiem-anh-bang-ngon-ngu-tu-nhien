# -*- coding: utf-8 -*-
"""
search.py — Online Search Pipeline:
  - Encode câu truy vấn (tiếng Anh qua CLIP, tiếng Việt qua multilingual CLIP)
  - Hiệu chỉnh vector tiếng Anh bằng hướng trung bình của các prompt tên lớp
  - FAISS lấy Top-N ứng viên (CLIP-only mode)
  - BLIP-ITM chấm lại N ứng viên
  - Min-max chuẩn hóa, kết hợp điểm: final = w_clip·clip_norm + w_blip·blip
  - Trả Top-K kèm điểm, timing, caption COCO
  - Hỗ trợ Image-to-image và Hybrid query (điểm cộng)
  - Hỗ trợ 3 prompt template và so sánh Việt/Anh (điểm cộng)
"""

import json
import sys
from functools import cache
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from transformers import BlipForImageTextRetrieval, BlipProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    ANNOTATIONS_DIR, CLIP_CATEGORY_PRIOR_WEIGHT, TOP_CATEGORIES,
    BLIP_BATCH_SIZE, BLIP_ITM_CACHE_FILE, BLIP_ITM_MODEL_ID,
    CANDIDATE_N, CLIP_IMAGE_MODEL_ID, CLIP_TEXT_EN_MODEL_ID, CLIP_TEXT_VI_MODEL_ID,
    DEFAULT_CLIP_WEIGHT, DEFAULT_TEMPLATE, PROMPT_TEMPLATES,
    QUERY_EMBEDDING_CACHE, TOP_K_DEFAULT,
)
from indexing import get_image_model, load_rgb_image
from translation import translate_query

# ---------------------------------------------------------------------------
# Lazy globals — được khởi tạo khi cần
# ---------------------------------------------------------------------------
_en_text_model: SentenceTransformer | None = None
_vi_text_model: SentenceTransformer | None = None
_blip_processor: BlipProcessor | None = None
_blip_model: BlipForImageTextRetrieval | None = None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Cache tiện ích
# ---------------------------------------------------------------------------
def _load_json(path: Path) -> dict:
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            data = raw.get("data", raw) if isinstance(raw, dict) else {}
            return data if isinstance(data, dict) else {}
        except Exception:
            pass
    return {}


def _save_json(path: Path, data: dict):
    path.write_text(json.dumps({"data": data}, ensure_ascii=False, indent=2), encoding="utf-8")


BLIP_SCORE_CACHE: dict = {}
QUERY_VEC_CACHE:  dict = {}


def _init_query_cache():
    global QUERY_VEC_CACHE, BLIP_SCORE_CACHE
    BLIP_SCORE_CACHE = _load_json(BLIP_ITM_CACHE_FILE)
    if QUERY_EMBEDDING_CACHE.exists():
        try:
            with np.load(QUERY_EMBEDDING_CACHE, allow_pickle=True) as q:
                if str(q.get("model_id", np.array("")).item()) in {CLIP_TEXT_EN_MODEL_ID, CLIP_TEXT_VI_MODEL_ID}:
                    QUERY_VEC_CACHE = q["cache"].item()
        except Exception:
            QUERY_VEC_CACHE = {}


_init_query_cache()


def _save_query_cache():
    np.savez_compressed(
        QUERY_EMBEDDING_CACHE,
        model_id=np.array(CLIP_TEXT_EN_MODEL_ID),
        cache=np.array(QUERY_VEC_CACHE, dtype=object),
    )


# ---------------------------------------------------------------------------
# Lazy model loaders
# ---------------------------------------------------------------------------
def get_en_text_model() -> SentenceTransformer:
    global _en_text_model
    if CLIP_TEXT_EN_MODEL_ID == CLIP_IMAGE_MODEL_ID:
        return get_image_model()
    if _en_text_model is None:
        print(f"⏳ Nạp CLIP text encoder (EN): {CLIP_TEXT_EN_MODEL_ID}")
        _en_text_model = SentenceTransformer(
            CLIP_TEXT_EN_MODEL_ID, device=DEVICE, local_files_only=True
        )
    return _en_text_model


def get_vi_text_model() -> SentenceTransformer:
    global _vi_text_model
    if _vi_text_model is None:
        print(f"⏳ Nạp multilingual CLIP text encoder (VI): {CLIP_TEXT_VI_MODEL_ID}")
        _vi_text_model = SentenceTransformer(CLIP_TEXT_VI_MODEL_ID, device=DEVICE)
    return _vi_text_model


def get_blip_itm():
    global _blip_processor, _blip_model
    if _blip_model is None:
        print(f"⏳ Nạp BLIP-ITM: {BLIP_ITM_MODEL_ID}")
        _blip_processor = BlipProcessor.from_pretrained(BLIP_ITM_MODEL_ID)
        _blip_model = BlipForImageTextRetrieval.from_pretrained(BLIP_ITM_MODEL_ID)
        _blip_model = _blip_model.to(DEVICE).eval()
    return _blip_processor, _blip_model


# ---------------------------------------------------------------------------
# Hàm hỗ trợ
# ---------------------------------------------------------------------------
def apply_template(query: str, template_key: str = DEFAULT_TEMPLATE) -> str:
    """Tạo chuỗi prompt đơn hoặc trả về chuỗi đầu tiên của mẫu kết hợp."""
    tmpl = PROMPT_TEMPLATES.get(template_key, "{q}")
    if isinstance(tmpl, tuple):
        tmpl = tmpl[0]
    return tmpl.format(q=query)


def minmax_normalize(values: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    vals = np.asarray(values, dtype="float32")
    if vals.size == 0:
        return vals
    return (vals - vals.min()) / max(float(vals.max() - vals.min()), eps)


@cache
def _clip_category_prior() -> np.ndarray:
    """Ước lượng hướng ngữ nghĩa chung từ tên lớp, không dùng nhãn từng ảnh."""
    categories = TOP_CATEGORIES
    annotations_path = ANNOTATIONS_DIR / "instances_val2017.json"
    if annotations_path.is_file():
        with annotations_path.open(encoding="utf-8") as file:
            categories = [item["name"] for item in json.load(file)["categories"]]
    prompts = [f"a photo of a {category}" for category in categories]
    vectors = get_en_text_model().encode(
        prompts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    )
    return np.asarray(vectors.mean(axis=0, keepdims=True), dtype="float32")


# ---------------------------------------------------------------------------
# Encode query
# ---------------------------------------------------------------------------
def encode_query(
    query_text: str,
    lang: Literal["en", "vi"] = "en",
    template_key: str = DEFAULT_TEMPLATE,
    use_cache: bool = True,
) -> np.ndarray:
    """
    Encode câu truy vấn → vector [1, D] chuẩn hóa L2.
    - lang="en"  → CLIP ViT-B/32 (tiếng Anh)
    - lang="vi"  → multilingual CLIP (tiếng Việt)
    """
    query_text = (query_text or "").strip()
    if not query_text:
        raise ValueError("Query không được rỗng.")
    if template_key in {"ensemble", "category_adjusted"}:
        # Dùng lại cache của từng mẫu để các thí nghiệm chung vector.
        plain = encode_query(query_text, lang, "plain", use_cache)
        photo = encode_query(query_text, lang, "a_photo_of", use_cache)
        combined = plain + photo
        norm = np.linalg.norm(combined)
        combined = combined / norm if norm > 0 else plain
        if template_key == "category_adjusted" and lang == "en" and CLIP_CATEGORY_PRIOR_WEIGHT:
            adjusted = combined - CLIP_CATEGORY_PRIOR_WEIGHT * _clip_category_prior()
            norm = np.linalg.norm(adjusted)
            if norm > 0:
                return adjusted / norm
        return combined
    text = apply_template(query_text, template_key)

    cache_key = f"{lang}|||{template_key}|||{text}"
    if use_cache and cache_key in QUERY_VEC_CACHE:
        return QUERY_VEC_CACHE[cache_key]

    model = get_en_text_model() if lang == "en" else get_vi_text_model()
    vec = model.encode(
        [text], convert_to_numpy=True, normalize_embeddings=True
    )
    result = np.ascontiguousarray(vec.astype("float32"))

    if use_cache:
        QUERY_VEC_CACHE[cache_key] = result
        _save_query_cache()
    return result


# ---------------------------------------------------------------------------
# FAISS retrieval (CLIP-only)
# ---------------------------------------------------------------------------
def retrieve_candidates(
    query_text: str,
    faiss_index,
    metadata_df: pd.DataFrame,
    candidate_n: int = CANDIDATE_N,
    lang: Literal["en", "vi"] = "en",
    template_key: str = DEFAULT_TEMPLATE,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Lấy Top-N ứng viên từ FAISS.
    Trả về DataFrame với clip_score và clip_rank.
    """
    vec = encode_query(query_text, lang=lang, template_key=template_key, use_cache=use_cache)
    return _find_candidates(vec, faiss_index, metadata_df, candidate_n)


def _find_candidates(vec, faiss_index, metadata_df, candidate_n):
    k = min(max(0, int(candidate_n)), faiss_index.ntotal)
    if k:
        scores, indices = faiss_index.search(vec, k)
        valid = (indices[0] >= 0) & (indices[0] < len(metadata_df))
        results = metadata_df.iloc[indices[0, valid]].reset_index(drop=True)
        results["clip_score"] = scores[0, valid]
    else:
        results = metadata_df.iloc[:0].copy()
        results["clip_score"] = np.empty(0, dtype="float32")
    results["clip_rank"]  = np.arange(1, len(results) + 1)
    return results


# ---------------------------------------------------------------------------
# BLIP-ITM reranking
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_blip_scores(
    image_paths: list[str],
    query_en: str,
    batch_size: int = BLIP_BATCH_SIZE,
    use_cache: bool = True,
) -> np.ndarray:
    """
    Chấm P(match) bằng BLIP-ITM. BLIP chỉ hiểu tiếng Anh nên query_en là bản dịch.
    Cache theo khóa "query|||tên_file".
    """
    image_paths = [str(p) for p in image_paths]
    query_clean = str(query_en).strip()

    scores       = [None] * len(image_paths)
    missing_idxs = []
    for i, p in enumerate(image_paths):
        key = f"{query_clean}|||{Path(p).name}"
        if use_cache and key in BLIP_SCORE_CACHE:
            scores[i] = float(BLIP_SCORE_CACHE[key])
        else:
            missing_idxs.append(i)

    if missing_idxs:
        proc, model = get_blip_itm()
        for start in range(0, len(missing_idxs), batch_size):
            batch_idxs  = missing_idxs[start: start + batch_size]
            batch_paths = [image_paths[i] for i in batch_idxs]
            batch_imgs  = [load_rgb_image(p) for p in batch_paths]

            inputs = proc(
                images=batch_imgs,
                text=[query_clean] * len(batch_imgs),
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(DEVICE)

            logits   = model(**inputs, use_itm_head=True)[0]
            probs    = torch.softmax(logits, dim=-1)[:, 1].float().cpu().numpy()

            for idx, prob in zip(batch_idxs, probs):
                key = f"{query_clean}|||{Path(image_paths[idx]).name}"
                scores[idx] = float(prob)
                if use_cache:
                    BLIP_SCORE_CACHE[key] = float(prob)

        if use_cache:
            _save_json(BLIP_ITM_CACHE_FILE, BLIP_SCORE_CACHE)

    return np.asarray(scores, dtype="float32")


def _zscore(x) -> np.ndarray:
    x = np.asarray(x, dtype="float32")
    return (x - x.mean()) / (x.std() + 1e-8) if x.size else x


_BLIP_VEC_CACHE: dict = {}   # image_path -> embedding ảnh BLIP (tái dùng giữa các truy vấn)
_BLIP_PAIR_CACHE: dict = {}  # "query|||file" -> (itm_logit_diff, itc_cos)


@torch.no_grad()
def compute_blip_itm_itc(image_paths: list[str], query_en: str, use_cache: bool = True):
    """Trả về (ITM logit diff, ITC cosine) cho từng ảnh. ITM logit không bão hòa như xác suất."""
    paths = [str(p) for p in image_paths]
    q = str(query_en).strip()
    keys = [f"{q}|||{Path(p).name}" for p in paths]
    miss = [i for i, k in enumerate(keys) if not (use_cache and k in _BLIP_PAIR_CACHE)]
    if miss:
        proc, model = get_blip_itm()
        todo = [paths[i] for i in miss if paths[i] not in _BLIP_VEC_CACHE]
        for s in range(0, len(todo), 8):
            chunk = todo[s:s + 8]
            px = proc(images=[load_rgb_image(p) for p in chunk], return_tensors="pt")["pixel_values"].to(DEVICE)
            for p, e in zip(chunk, model.vision_model(pixel_values=px)[0]):
                _BLIP_VEC_CACHE[p] = e.cpu()
        mp = [paths[i] for i in miss]
        emb = torch.stack([_BLIP_VEC_CACHE[p] for p in mp]).to(DEVICE)
        tok = proc.tokenizer([q] * len(mp), return_tensors="pt", padding=True, truncation=True).to(DEVICE)
        att = torch.ones(emb.shape[:2], dtype=torch.long, device=DEVICE)
        h = model.text_encoder(input_ids=tok.input_ids, attention_mask=tok.attention_mask,
                               encoder_hidden_states=emb, encoder_attention_mask=att)[0][:, 0]
        lg = model.itm_head(h)
        itm = (lg[:, 1] - lg[:, 0]).float().cpu().numpy()
        t = model.text_encoder(input_ids=tok.input_ids[:1], attention_mask=tok.attention_mask[:1])[0][:, 0]
        t = torch.nn.functional.normalize(model.text_proj(t), dim=-1)
        v = torch.nn.functional.normalize(model.vision_proj(emb[:, 0]), dim=-1)
        itc = (v @ t.T)[:, 0].float().cpu().numpy()
        for i, a, b in zip(miss, itm, itc):
            _BLIP_PAIR_CACHE[keys[i]] = (float(a), float(b))
    vals = np.array([_BLIP_PAIR_CACHE[k] for k in keys], dtype="float32")
    return vals[:, 0], vals[:, 1]


# ---------------------------------------------------------------------------
# Full pipeline: Retrieve + Rerank + Score combine
# ---------------------------------------------------------------------------
def search_and_rerank(
    query_text: str,
    query_en: str,          # dùng cho BLIP-ITM (phải là tiếng Anh)
    faiss_index,
    metadata_df: pd.DataFrame,
    candidate_n: int = CANDIDATE_N,
    top_k: int = TOP_K_DEFAULT,
    clip_weight: float = DEFAULT_CLIP_WEIGHT,
    lang: Literal["en", "vi"] = "en",
    template_key: str = DEFAULT_TEMPLATE,
    use_cache: bool = True,
    show_translation: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Returns
    -------
    topk_df    : Top-K DataFrame sau rerank
    all_cands  : Toàn bộ N ứng viên
    timing     : dict chứa retrieval_s, reranking_s, total_s
    """
    t0 = perf_counter()
    cands = retrieve_candidates(
        query_text, faiss_index, metadata_df,
        candidate_n=max(int(candidate_n), int(top_k)), lang=lang,
        template_key=template_key, use_cache=use_cache,
    )
    return _rerank_candidates(
        cands, query_text, query_en, lang, clip_weight, top_k,
        use_cache, show_translation, t0,
    )


def _rerank_candidates(
    cands, query_text, query_en, lang, clip_weight, top_k,
    use_cache, show_translation, retrieval_start,
):
    translation_start = perf_counter()
    query_text = (query_text or "").strip()
    manual_en = (query_en or "").strip()
    wants_blip = clip_weight < 1.0 and not cands.empty
    needs_translation = show_translation or (lang == "vi" and wants_blip)
    translation = ""
    translation_failed = False
    if query_text and needs_translation:
        translation = manual_en if lang == "vi" and manual_en else translate_query(query_text, lang)
        translation_failed = not translation

    if lang == "vi":
        blip_query = manual_en or translation
    else:
        blip_query = manual_en or query_text
    blip_used = wants_blip and bool(blip_query)

    rerank_start = perf_counter()
    if blip_used:
        itm, itc = compute_blip_itm_itc(cands["image_path"].tolist(), blip_query, use_cache=use_cache)
        cands["blip_score"] = 1.0 / (1.0 + np.exp(-itm))   # = softmax P(match)
    else:
        cands["blip_score"] = 0.0
        clip_weight = 1.0

    cands["clip_score_norm"] = minmax_normalize(cands["clip_score"].values)
    if blip_used:
        # Kết hợp z-score của CLIP, BLIP-ITC (cosine) và BLIP-ITM (logit).
        # Trọng số mặc định (clip_weight=0.35) ≈ 0.10 / 0.30 / 0.60, chọn từ thực nghiệm N=50.
        cands["blip_itc"] = itc
        w_clip = 0.3 * clip_weight
        rest = 1.0 - w_clip
        cands["final_score"] = (
            w_clip * _zscore(cands["clip_score"].values)
            + rest / 3.0 * _zscore(itc)
            + rest * 2.0 / 3.0 * _zscore(itm)
        )
    else:
        cands["final_score"] = cands["clip_score_norm"]

    cands = cands.sort_values("final_score", ascending=False, kind="stable").reset_index(drop=True)
    cands["final_rank"]  = np.arange(1, len(cands) + 1)
    cands["rank_change"] = cands["clip_rank"] - cands["final_rank"]

    finished = perf_counter()
    timing = {
        "retrieval_s": round(translation_start - retrieval_start, 4),
        "translation_s": round(rerank_start - translation_start, 4),
        "reranking_s": round(finished - rerank_start, 4),
        "total_s": round(finished - retrieval_start, 4),
        "lang": lang,
        "blip_used": blip_used,
        "translation": translation,
        "translation_failed": translation_failed,
    }
    return cands.head(max(0, int(top_k))).copy(), cands, timing


# ---------------------------------------------------------------------------
# Image-to-image và Hybrid Query (điểm cộng)
# ---------------------------------------------------------------------------
def encode_image_as_query(
    image_model: SentenceTransformer,
    image_input,
    use_cache: bool = False,
) -> np.ndarray:
    """Encode một ảnh để dùng làm query vector (image-to-image)."""
    img = load_rgb_image(image_input)
    vec = image_model.encode(
        [img], convert_to_numpy=True, normalize_embeddings=True
    )
    return np.ascontiguousarray(vec.astype("float32"))


def search_by_image(
    image_model: SentenceTransformer,
    query_image,
    faiss_index,
    metadata_df: pd.DataFrame,
    top_k: int = TOP_K_DEFAULT,
    candidate_n: int = CANDIDATE_N,
) -> tuple[pd.DataFrame, dict]:
    """Image-to-image retrieval (điểm cộng)."""
    t0 = perf_counter()
    vec = encode_image_as_query(image_model, query_image)
    results = _find_candidates(vec, faiss_index, metadata_df, max(int(candidate_n), int(top_k)))
    results["blip_score"]  = 0.0
    results["final_score"] = results["clip_score"]
    results["final_rank"]  = results["clip_rank"]
    results["rank_change"] = 0

    timing = {"retrieval_s": round(perf_counter() - t0, 4), "reranking_s": 0.0}
    timing["total_s"] = timing["retrieval_s"]
    return results.head(max(0, int(top_k))), timing


def search_hybrid(
    image_model: SentenceTransformer,
    query_text: str,
    query_image,
    faiss_index,
    metadata_df: pd.DataFrame,
    query_en: str = "",
    alpha: float = 0.5,       # alpha·text + (1−alpha)·image
    candidate_n: int = CANDIDATE_N,
    top_k: int = TOP_K_DEFAULT,
    clip_weight: float = DEFAULT_CLIP_WEIGHT,
    lang: Literal["en", "vi"] = "en",
    template_key: str = DEFAULT_TEMPLATE,
    use_cache: bool = True,
    show_translation: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Hybrid retrieval: kết hợp text embedding và image embedding.

    Hỗ trợ cả tiếng Anh và tiếng Việt:
    - lang="en" → CLIP ViT-B/32 gốc encode query_text
    - lang="vi" → Multilingual CLIP encode query_text (tiếng Việt)
    - query_en   → ưu tiên bản tiếng Anh nhập tay cho BLIP-ITM.
                   Nếu để trống khi lang="vi", tự dịch khi cần rerank.

    Với FAISS index được build bằng CLIP image encoder (clip-ViT-B-32),
    cả text encoder EN và VI đều tương thích vì cùng không gian embedding 512 chiều.
    """
    t0 = perf_counter()
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("Alpha phải nằm trong khoảng từ 0 đến 1.")

    if alpha == 0.0:
        vec = encode_image_as_query(image_model, query_image)
    elif alpha == 1.0:
        vec = encode_query(query_text, lang=lang, template_key=template_key, use_cache=use_cache)
    else:
        text_vec = encode_query(query_text, lang=lang, template_key=template_key, use_cache=use_cache)
        image_vec = encode_image_as_query(image_model, query_image)
        vec = alpha * text_vec + (1.0 - alpha) * image_vec
        vec = np.ascontiguousarray(vec / (np.linalg.norm(vec, axis=1, keepdims=True) + 1e-8))

    cands = _find_candidates(vec, faiss_index, metadata_df, max(int(candidate_n), int(top_k)))
    return _rerank_candidates(
        cands, query_text, query_en, lang, clip_weight, top_k,
        use_cache, show_translation, t0,
    )
