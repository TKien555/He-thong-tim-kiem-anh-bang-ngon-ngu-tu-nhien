# -*- coding: utf-8 -*-
"""
tune_rerank.py — Thu thập điểm CLIP / BLIP-ITM / BLIP-ITC cho N=50 ứng viên rồi
khảo sát công thức kết hợp điểm (offline, không gọi lại mô hình).

  python tune_rerank.py collect --per-cat 6      # chấm điểm và lưu outputs/tune_scores.pkl
  python tune_rerank.py fuse                     # thử các công thức kết hợp
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import OUTPUT_DIR
from evaluate import build_query_set_A
from indexing import build_index, load_rgb_image
from search import DEVICE, get_blip_itm, retrieve_candidates

SCORES = OUTPUT_DIR / "tune_scores.pkl"
N = 50


@torch.no_grad()
def blip_pair_scores(proc, model, paths, text, cache):
    """Trả về (itm_logit_diff, itc_cos) cho từng ảnh, tái dùng embedding ảnh đã tính."""
    todo = [p for p in paths if p not in cache]
    for s in range(0, len(todo), 8):
        chunk = todo[s:s + 8]
        px = proc(images=[load_rgb_image(p) for p in chunk], return_tensors="pt")["pixel_values"].to(DEVICE)
        emb = model.vision_model(pixel_values=px)[0]
        for p, e in zip(chunk, emb):
            cache[p] = e.cpu()
    emb = torch.stack([cache[p] for p in paths]).to(DEVICE)
    tok = proc.tokenizer([text] * len(paths), return_tensors="pt", padding=True, truncation=True).to(DEVICE)
    att = torch.ones(emb.shape[:2], dtype=torch.long, device=DEVICE)
    h = model.text_encoder(input_ids=tok.input_ids, attention_mask=tok.attention_mask,
                           encoder_hidden_states=emb, encoder_attention_mask=att)[0][:, 0]
    logits = model.itm_head(h)
    itm = (logits[:, 1] - logits[:, 0]).float().cpu().numpy()
    q = model.text_encoder(input_ids=tok.input_ids[:1], attention_mask=tok.attention_mask[:1])[0][:, 0]
    q = torch.nn.functional.normalize(model.text_proj(q), dim=-1)
    v = torch.nn.functional.normalize(model.vision_proj(emb[:, 0]), dim=-1)
    itc = (v @ q.T)[:, 0].float().cpu().numpy()
    return itm, itc


def collect(per_cat):
    _, _, index, meta = build_index()
    queries = build_query_set_A(meta, n_per_category=per_cat)
    proc, model = get_blip_itm()
    cache, rows = {}, []
    for q in tqdm(queries):
        row = {"q": q["query_en"], "target": q["expected_image_id"]}
        for tk in ("ensemble", "category_adjusted"):
            c = retrieve_candidates(q["query_en"], index, meta, candidate_n=N, template_key=tk)
            row[tk] = c[["image_id", "image_path", "clip_score"]].reset_index(drop=True)
        # Hợp nhất ứng viên hai mẫu (vẫn đúng 50 ảnh = ứng viên của 'category_adjusted')
        c = row["category_adjusted"]
        itm, itc = blip_pair_scores(proc, model, c["image_path"].tolist(), q["query_en"], cache)
        c["itm"], c["itc"] = itm, itc
        rows.append(row)
        pickle.dump(rows, open(SCORES, "wb"))


def z(x):
    return (x - x.mean()) / (x.std() + 1e-8)


def mm(x):
    return (x - x.min()) / max(x.max() - x.min(), 1e-8)


def sig(x):
    return 1 / (1 + np.exp(-x))


def metrics(rows, fn):
    r1 = r5 = mrr = 0
    for r in rows:
        c = r["category_adjusted"]
        order = np.argsort(-fn(c), kind="stable")
        ids = c["image_id"].values[order]
        hit = np.where(ids == r["target"])[0]
        if len(hit):
            rank = hit[0] + 1
            r1 += rank == 1
            r5 += rank <= 5
            mrr += 1 / rank
    n = len(rows)
    return r1 / n, r5 / n, mrr / n


def fuse():
    rows = pickle.load(open(SCORES, "rb"))
    print("queries:", len(rows), " candidate_hit:",
          np.mean([r["target"] in r["category_adjusted"]["image_id"].values for r in rows]))
    cfgs = {
        "CLIP-only": lambda c: c.clip_score.values,
        "OLD: .35 mm(clip)+.65 ITM prob": lambda c: .35 * mm(c.clip_score.values) + .65 * sig(c.itm.values),
        "ITM prob only": lambda c: sig(c.itm.values),
        "ITM logit only": lambda c: c["itm"].values,
        "ITC only": lambda c: c["itc"].values,
    }
    for wc in (0.1, 0.2, 0.3, 0.5):
        for wi in (0.0, 0.3, 0.5):
            cfgs[f"z: clip {wc} itc {wi} itm {1-wc-wi:.1f}"] = (
                lambda c, wc=wc, wi=wi: wc * z(c.clip_score.values) + wi * z(c.itc.values)
                + (1 - wc - wi) * z(c.itm.values))
    out = []
    for k, f in cfgs.items():
        out.append((k, *metrics(rows, f)))
    for k, a, b, m in sorted(out, key=lambda t: -t[3]):
        print(f"{k:42s} R@1={a:.3f} R@5={b:.3f} MRR={m:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["collect", "fuse"])
    ap.add_argument("--per-cat", type=int, default=6)
    a = ap.parse_args()
    collect(a.per_cat) if a.mode == "collect" else fuse()
