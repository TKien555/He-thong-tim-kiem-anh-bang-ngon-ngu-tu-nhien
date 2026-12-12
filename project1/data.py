# -*- coding: utf-8 -*-
"""
data.py — Chuẩn bị dữ liệu COCO val2017:
  - Đọc instances_val2017.json → gán nhãn 10 chủ đề theo diện tích mask lớn nhất
  - Đọc captions_val2017.json  → ghép 5 caption mỗi ảnh thành cột
  - Xuất metadata.csv: vector_id, image_id, file_name, label, captions
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

# Thêm thư mục gốc vào path để import config
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    ANNOTATIONS_DIR, IMAGES_DIR, METADATA_FILE,
    OUTPUT_DIR, TOP_CATEGORIES, NUM_IMAGES,
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
def check_coco_data() -> bool:
    """Kiểm tra dữ liệu COCO đã có trên ổ cứng chưa."""
    instances_file = ANNOTATIONS_DIR / "instances_val2017.json"
    captions_file  = ANNOTATIONS_DIR / "captions_val2017.json"
    images_exist   = IMAGES_DIR.exists() and len(list(IMAGES_DIR.glob("*.jpg"))) >= 100

    if not instances_file.exists():
        print(f"❌ Thiếu file: {instances_file}")
    if not captions_file.exists():
        print(f"❌ Thiếu file: {captions_file}")
    if not images_exist:
        print(f"❌ Thiếu ảnh tại: {IMAGES_DIR}")

    ok = instances_file.exists() and captions_file.exists() and images_exist
    return ok


def print_download_instructions():
    print("""
╔══════════════════════════════════════════════════════════════════════════╗
║           HƯỚNG DẪN TẢI DỮ LIỆU COCO 2017 val                          ║
╠══════════════════════════════════════════════════════════════════════════╣
║  Bước 1: Tải ảnh val2017 (~1 GB):                                       ║
║    http://images.cocodataset.org/zips/val2017.zip                       ║
║    → Giải nén vào: project1/data/val2017/                               ║
║                                                                          ║
║  Bước 2: Tải annotations (~241 MB):                                     ║
║    http://images.cocodataset.org/annotations/annotations_trainval2017.zip║
║    → Giải nén vào: project1/data/annotations/                            ║
║                                                                          ║
║  Bước 3: Chạy lại: python data.py                                       ║
╚══════════════════════════════════════════════════════════════════════════╝
""")


def load_coco_metadata(max_images: int = NUM_IMAGES) -> pd.DataFrame:
    """
    Đọc COCO JSON, gán nhãn chủ đề và ghép caption.
    Trả về DataFrame với các cột:
        vector_id, image_id, file_name, label, captions
    """
    instances_path = ANNOTATIONS_DIR / "instances_val2017.json"
    captions_path  = ANNOTATIONS_DIR / "captions_val2017.json"

    print(f"📂 Đọc {instances_path.name} ...")
    with open(instances_path, "r", encoding="utf-8") as f:
        instances = json.load(f)

    print(f"📂 Đọc {captions_path.name} ...")
    with open(captions_path, "r", encoding="utf-8") as f:
        captions_data = json.load(f)

    # ----- Tạo bảng id → tên category -----
    id_to_cat = {c["id"]: c["name"] for c in instances["categories"]}
    target_cats = set(TOP_CATEGORIES)

    # ----- Tính nhãn theo diện tích mask lớn nhất -----
    # Tích lũy diện tích mỗi category trong 10 chủ đề cho mỗi ảnh
    img_cat_area: dict[int, dict[str, float]] = {}

    for ann in tqdm(instances["annotations"], desc="Xử lý annotations"):
        cat_name = id_to_cat.get(ann["category_id"], "")
        if cat_name not in target_cats:
            continue
        img_id = ann["image_id"]
        area   = ann.get("area", 0.0)
        if img_id not in img_cat_area:
            img_cat_area[img_id] = {}
        img_cat_area[img_id][cat_name] = img_cat_area[img_id].get(cat_name, 0.0) + area

    def dominant_label(img_id: int) -> str:
        cats = img_cat_area.get(img_id, {})
        if not cats:
            return "other"
        return max(cats, key=cats.get)

    # ----- Ghép caption -----
    img_captions: dict[int, list[str]] = {}
    for cap in captions_data["annotations"]:
        img_captions.setdefault(cap["image_id"], []).append(cap["caption"])

    # ----- Tạo danh sách ảnh -----
    images_info = instances["images"][:max_images]  # giới hạn nếu cần

    rows = []
    for idx, img in enumerate(tqdm(images_info, desc="Tạo metadata")):
        img_id    = img["id"]
        file_name = img["file_name"]
        label     = dominant_label(img_id)
        caps      = img_captions.get(img_id, [])
        caps_str  = " | ".join(caps[:5]) if caps else ""

        rows.append({
            "vector_id": idx,
            "image_id":  img_id,
            "file_name": file_name,
            "label":     label,
            # Mọi chủ đề có mặt trong ảnh (dùng làm ground truth đa nhãn cho bộ B/C)
            "labels_all": "|".join(sorted(img_cat_area.get(img_id, {}))) or "other",
            "captions":  caps_str,
        })

    df = pd.DataFrame(rows)

    # ----- Thêm cột image_path -----
    df["image_path"] = df["file_name"].apply(lambda fn: str(IMAGES_DIR / fn))

    # Lọc bỏ ảnh không tồn tại trên ổ cứng
    df["_exists"] = df["image_path"].apply(lambda p: Path(p).exists())
    missing = (~df["_exists"]).sum()
    if missing > 0:
        print(f"⚠️  Bỏ qua {missing} ảnh không tìm thấy trên ổ cứng.")
    df = df[df["_exists"]].drop(columns=["_exists"]).reset_index(drop=True)
    df["vector_id"] = df.index  # cập nhật lại vector_id sau khi lọc

    # ----- Thống kê -----
    print("\n📊 Phân bố nhãn:")
    label_counts = df["label"].value_counts()
    for lbl, cnt in label_counts.items():
        flag = "✅" if cnt >= 100 else "⚠️ "
        print(f"  {flag} {lbl:12s}: {cnt} ảnh")

    low = [l for l, c in label_counts.items() if c < 100 and l != "other"]
    if low:
        print(f"\n⚠️  Category ít ảnh (< 100): {low}. Cân nhắc thay bằng category khác.")

    return df


def prepare_data(force: bool = False) -> pd.DataFrame:
    """
    Entry-point chính: kiểm tra cache, nếu chưa có thì tạo mới.
    """
    if METADATA_FILE.exists() and not force:
        print(f"⚡ [CACHE HIT] Nạp metadata từ {METADATA_FILE}")
        df = pd.read_csv(METADATA_FILE)
        print(f"   → {len(df)} ảnh, {df['label'].nunique()} nhãn.")
        return df

    if not check_coco_data():
        print_download_instructions()
        raise FileNotFoundError(
            "Dữ liệu COCO chưa đầy đủ. Hãy tải về và giải nén theo hướng dẫn trên."
        )

    df = load_coco_metadata()
    df.to_csv(METADATA_FILE, index=False)
    print(f"\n💾 Đã lưu metadata ({len(df)} ảnh) → {METADATA_FILE}")
    return df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Chuẩn bị metadata COCO")
    parser.add_argument("--force", action="store_true", help="Tạo lại dù cache đã có")
    args = parser.parse_args()

    df = prepare_data(force=args.force)
    print(f"\n✅ Hoàn thành! Tổng {len(df)} ảnh.")
    print(df[["vector_id", "image_id", "file_name", "label"]].head(10).to_string(index=False))
