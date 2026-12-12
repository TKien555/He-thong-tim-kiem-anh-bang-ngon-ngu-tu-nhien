"""Dịch truy vấn tiếng Anh ↔ tiếng Việt bằng EnViT5 trên máy chạy ứng dụng."""

import logging
from functools import cache, lru_cache
from pathlib import Path
from threading import Lock
from typing import Literal

import torch

from config import TRANSLATION_MODEL_ID, TRANSLATION_MODEL_REVISION

logger = logging.getLogger(__name__)
_translation_lock = Lock()


@cache
def _load_translator():
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer
    from transformers import AutoModelForSeq2SeqLM

    snapshot = Path(snapshot_download(
        TRANSLATION_MODEL_ID, revision=TRANSLATION_MODEL_REVISION,
        allow_patterns=["config.json", "tokenizer.json", "model.safetensors"],
    ))
    # Dùng tokenizer đã xuất của checkpoint để tương thích với Transformers 5.
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        snapshot, use_safetensors=True
    ).eval()
    return tokenizer, model


@lru_cache(maxsize=512)
@torch.inference_mode()
def _translate(text: str, source_lang: Literal["en", "vi"]) -> str:
    tokenizer, model = _load_translator()
    inputs = tokenizer.encode(f"{source_lang}: {text}")
    tokens = model.generate(
        input_ids=torch.tensor([inputs.ids]),
        attention_mask=torch.tensor([inputs.attention_mask]),
        max_new_tokens=256,
    )
    target_lang = "vi" if source_lang == "en" else "en"
    special_ids = {model.config.pad_token_id, model.config.eos_token_id}
    translation = tokenizer.decode([token for token in tokens[0].tolist() if token not in special_ids]).strip()
    translation = translation.removeprefix(f"{target_lang}:").strip()
    if not translation:
        raise ValueError("Mô hình trả về bản dịch rỗng.")
    return translation


def translate_query(text: str, source_lang: Literal["en", "vi"]) -> str:
    """Trả về bản dịch hoặc chuỗi rỗng nếu mô hình tạm thời không khả dụng."""
    text = text.strip()
    if not text:
        return ""
    try:
        with _translation_lock:
            return _translate(text, source_lang)
    except Exception:
        logger.exception("Không dịch được truy vấn %s", source_lang)
        return ""
