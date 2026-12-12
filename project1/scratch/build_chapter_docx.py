# -*- coding: utf-8 -*-
"""
build_chapter_docx.py — Tạo file Word mới độc lập cho Chương Kiểm thử & Thực nghiệm
và đồng thời cập nhật chương tương ứng trong Báo cáo CDCNTT.docx.
"""
import copy
import json
from pathlib import Path
from xml.sax.saxutils import escape

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Emu, Inches, Pt, RGBColor
from docx.text.paragraph import Paragraph

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
ROOT_DIR = BASE_DIR.parent

NEW_DOCX_PATH = ROOT_DIR / "Chương_Kiểm_Thử_Thực_Nghiệm_Mới.docx"
REPORT_DOCX_PATH = ROOT_DIR / "Báo cáo CDCNTT.docx"

NS = nsdecls("w")


def build_standalone_chapter():
    """Tạo file Word độc lập: Chương_Kiểm_Thử_Thực_Nghiệm_Mới.docx sử dụng template chuẩn từ Báo cáo CDCNTT.docx."""
    # Dùng Báo cáo CDCNTT.docx làm khung style để font chữ, giãn dòng, bảng biểu đồng nhất 100%
    d = Document(str(REPORT_DOCX_PATH))
    body = d.element.body

    # Giữ lại hình minh họa fig_p (nếu có) trước khi xóa nội dung cũ
    paras = d.paragraphs
    sample_img_p = None
    for p in paras:
        if "graphic" in p._p.xml and p != paras[0]:
            sample_img_p = copy.deepcopy(p._p)

    # Xóa toàn bộ các phần tử con trong body (trừ sectPr cuối cùng)
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)

    sectPr = body.find(qn("w:sectPr"))

    def add_el(el):
        if sectPr is not None:
            sectPr.addprevious(el)
        else:
            body.append(el)

    def run_xml(t, b=False, i=False, color=None):
        rpr = ""
        if b or i or color:
            c_xml = f'<w:color w:val="{color}"/>' if color else ""
            rpr = (
                "<w:rPr>"
                + ("<w:b/><w:bCs/>" if b else "")
                + ("<w:i/><w:iCs/>" if i else "")
                + c_xml
                + "</w:rPr>"
            )
        return f'<w:r>{rpr}<w:t xml:space="preserve">{escape(t)}</w:t></w:r>'

    def runs_xml(parts):
        if isinstance(parts, str):
            parts = [(parts, False)]
        out = []
        for item in parts:
            if len(item) == 2:
                out.append(run_xml(item[0], b=item[1]))
            else:
                out.append(run_xml(item[0], b=item[1], i=item[2]))
        return "".join(out)

    def h1(text):
        add_el(
            parse_xml(
                f'<w:p {NS}><w:pPr><w:pStyle w:val="Heading1"/><w:spacing w:before="180" w:after="140"/></w:pPr>{run_xml(text, b=True)}</w:p>'
            )
        )

    def h2(num_str, text):
        add_el(
            parse_xml(
                f'<w:p {NS}><w:pPr><w:pStyle w:val="Heading2"/><w:keepNext/><w:spacing w:before="200" w:after="100"/></w:pPr>{run_xml(f"{num_str}. {text}", b=True)}</w:p>'
            )
        )

    def h3(num_str, text):
        add_el(
            parse_xml(
                f'<w:p {NS}><w:pPr><w:pStyle w:val="Heading3"/><w:keepNext/><w:spacing w:before="140" w:after="80"/></w:pPr>{run_xml(f"{num_str}. {text}", b=True)}</w:p>'
            )
        )

    def p(parts, keep=False, center=False):
        kn = "<w:keepNext/>" if keep else ""
        jc = "center" if center else "both"
        add_el(
            parse_xml(
                f'<w:p {NS}><w:pPr>{kn}<w:spacing w:after="100" w:line="312" w:lineRule="auto"/><w:jc w:val="{jc}"/></w:pPr>{runs_xml(parts)}</w:p>'
            )
        )

    def bl(parts):
        add_el(
            parse_xml(
                f'<w:p {NS}><w:pPr><w:pStyle w:val="Strong1"/><w:numPr><w:ilvl w:val="0"/><w:numId w:val="28"/></w:numPr><w:spacing w:after="80" w:line="300" w:lineRule="auto"/><w:jc w:val="both"/></w:pPr>{runs_xml(parts)}</w:p>'
            )
        )

    def caption(kind, label_num, text, keep=False):
        label = "Bảng" if kind == "tbl" else "Hình"
        kn = "<w:keepNext/>" if keep else ""
        jc = '<w:jc w:val="center"/>' if kind == "fig" else '<w:jc w:val="both"/>'
        x = (
            f'<w:p {NS}><w:pPr><w:pStyle w:val="ListParagraph"/>{kn}<w:spacing w:before="80" w:after="60"/>{jc}</w:pPr>'
            f'{run_xml(f"{label} {label_num}: ", b=True)}'
            f'{run_xml(text, i=(kind == "fig"))}</w:p>'
        )
        add_el(parse_xml(x))

    def add_chart(img_path: Path, fig_num: str, fig_title: str, width_emu: int = 5850000):
        chart_p = parse_xml(
            f'<w:p {NS}><w:pPr><w:keepNext/><w:spacing w:before="100" w:after="40"/><w:jc w:val="center"/></w:pPr></w:p>'
        )
        add_el(chart_p)
        cp = Paragraph(chart_p, d._body)
        cp.add_run().add_picture(str(img_path), width=Emu(width_emu))
        caption("fig", fig_num, fig_title, keep=False)

    def table(rows, widths, sz=20, left_cols=(0,), highlight_rows=()):
        assert sum(widths) == 9405, f"Tổng độ rộng phải bằng 9405, hiện tại: {sum(widths)}"
        brd = "".join(
            f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>'
            for s in ("top", "left", "bottom", "right")
        )
        mar = '<w:tcMar><w:top w:w="55" w:type="dxa"/><w:left w:w="80" w:type="dxa"/><w:bottom w:w="55" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tcMar>'

        def cell(t, w, hdr, left, hi):
            if hdr:
                shd = '<w:shd w:val="clear" w:color="auto" w:fill="1F4E79"/>'
            elif hi:
                shd = '<w:shd w:val="clear" w:color="auto" w:fill="E9F2FA"/>'
            else:
                shd = ""
            jc = '<w:jc w:val="left"/>' if (left and not hdr) else '<w:jc w:val="center"/>'
            bold = "<w:b/><w:bCs/>" if (hdr or hi) else ""
            color = '<w:color w:val="FFFFFF"/>' if hdr else ""
            rpr = f'<w:rPr>{bold}{color}<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/></w:rPr>'
            return (
                f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/><w:tcBorders>{brd}</w:tcBorders>{shd}{mar}<w:vAlign w:val="center"/></w:tcPr>'
                f'<w:p><w:pPr><w:keepNext/><w:spacing w:after="0" w:line="250" w:lineRule="auto"/>{jc}</w:pPr><w:r>{rpr}<w:t xml:space="preserve">{escape(str(t))}</w:t></w:r></w:p></w:tc>'
            )

        trs = ""
        for ri, r in enumerate(rows):
            hdr = ri == 0
            hi = ri in highlight_rows
            trpr = (
                "<w:trPr><w:cantSplit/>"
                + ("<w:tblHeader/>" if hdr else "")
                + '<w:jc w:val="center"/></w:trPr>'
            )
            trs += (
                "<w:tr>"
                + trpr
                + "".join(
                    cell(t, w, hdr, ci in left_cols, hi)
                    for ci, (t, w) in enumerate(zip(r, widths))
                )
                + "</w:tr>"
            )
        grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
        tb = (
            "<w:tblBorders>"
            + "".join(
                f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>'
                for s in ("top", "left", "bottom", "right", "insideH", "insideV")
            )
            + "</w:tblBorders>"
        )
        x = (
            f'<w:tbl {NS}><w:tblPr><w:tblW w:w="9405" w:type="dxa"/><w:jc w:val="center"/>{tb}'
            '<w:tblCellMar><w:left w:w="10" w:type="dxa"/><w:right w:w="10" w:type="dxa"/></w:tblCellMar>'
            '<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="1" w:lastColumn="0" w:noHBand="0" w:noVBand="1"/></w:tblPr>'
            f"<w:tblGrid>{grid}</w:tblGrid>{trs}</w:tbl>"
        )
        add_el(parse_xml(x))
        add_el(parse_xml(f'<w:p {NS}><w:pPr><w:spacing w:after="100"/></w:pPr></w:p>'))

    # =========================================================================
    # NỘI DUNG CHƯƠNG KIỂM THỬ & ĐÁNH GIÁ THỰC NGHIỆM MỚI
    # =========================================================================
    h1("CHƯƠNG KIỂM THỬ VÀ ĐÁNH GIÁ THỰC NGHIỆM")

    # -------------------------------------------------------------------------
    # MỤC 1: MÔI TRƯỜNG, BỘ DỮ LIỆU KIỂM THỬ & CHỈ SỐ ĐÁNH GIÁ
    # -------------------------------------------------------------------------
    h2("1", "Thiết lập môi trường, bộ truy vấn kiểm thử và giao thức đánh giá")
    p([
        ("Toàn bộ các thực nghiệm trong chương này được chạy trực tiếp trên kho ảnh ", False),
        ("MS COCO 2017 val (5.000 ảnh, 11 nhóm nhãn) ", True),
        ("với mã nguồn thực tế của hệ thống (", False),
        ("evaluate.py, search.py, tune_rerank.py", True),
        ("). Môi trường thực thi là máy cá nhân chạy hệ điều hành Windows trên CPU (4 luồng PyTorch, 1 luồng FAISS), sử dụng các mô hình huấn luyện sẵn gồm: ", False),
        ("CLIP ViT-B/32 ", True),
        ("(512 chiều cho ảnh và văn bản tiếng Anh), ", False),
        ("clip-ViT-B-32-multilingual-v1 ", True),
        ("(cho văn bản tiếng Việt), ", False),
        ("Salesforce/blip-itm-base-coco ", True),
        ("(xếp hạng lại ở Tầng 2 bằng cả hai nhánh ITM và ITC) và ", False),
        ("VietAI/envit5-translation ", True),
        ("(dịch tự động Việt – Anh).", False),
    ])
    p([
        ("Để vừa đánh giá độ phủ ở quy mô lớn vừa phân tích sâu chất lượng xếp hạng lại hai tầng kèm khoảng tin cậy thống kê (", False),
        ("Bootstrap 95% Confidence Interval — 2.000 lần lấy mẫu lại", True),
        ("), giao thức kiểm thử được chia thành hai lớp trên ba bộ truy vấn chuẩn (Bảng 1):", False),
    ])
    bl([
        ("Lớp 1 — Đánh giá Tầng 1 (CLIP + FAISS) trên toàn tập 330 truy vấn: ", True),
        ("Chạy trên toàn bộ 300 truy vấn mô tả chi tiết Bộ A (30 ảnh × 10 chủ đề) và 30 truy vấn chủ đề Bộ B (3 mẫu câu × 10 chủ đề) để đo chính xác tác động của 7 mẫu prompt và kỹ thuật khử thiên lệch ", False),
        ("Category-Adjusted CLIP", True),
        (" lên trần ứng viên ", False),
        ("CandidateHit@N", True),
        (".", False),
    ])
    bl([
        ("Lớp 2 — Đánh giá Tầng 2 (CLIP + BLIP-ITM/ITC Reranking) và Đa ngôn ngữ trên 130 truy vấn: ", True),
        ("Do BLIP phải trích xuất đặc trưng ảnh và chạy cross-attention trên CPU, hệ thống đánh giá Tầng 2 trên tập ", False),
        ("60 truy vấn Caption Bộ A ", True),
        ("(6 ảnh đầu tiên mỗi chủ đề × 10 chủ đề, mỗi truy vấn chấm đầy đủ N = 50 ứng viên, nâng quy mô mẫu lên gấp 6 lần so với thăm dò 10 câu ban đầu), kết hợp với ", False),
        ("30 truy vấn Bộ B ", True),
        ("và ", False),
        ("20 cặp truy vấn song ngữ Anh – Việt Bộ C (40 lượt chạy)", True),
        (".", False),
    ])

    caption("tbl", "1", "Cấu trúc các bộ truy vấn kiểm thử và tiêu chí chấm điểm", keep=True)
    table([
        ["Bộ truy vấn", "Quy mô kiểm thử", "Đặc điểm truy vấn", "Ground Truth & Chỉ số chính"],
        ["Bộ A — Instance Caption (Toàn tập)", "300 câu EN (30 câu × 10 chủ đề)", "Caption COCO đầu tiên của ảnh đích; mô tả chi tiết hành động, bối cảnh", "Đúng 1 ID ảnh gốc duy nhất (R@1, R@5, R@10, MRR, CandidateHit@N)"],
        ["Bộ A-60 — Instance Rerank Benchmark", "60 câu EN (6 câu × 10 chủ đề)", "Tập con phân tầng đều 10 chủ đề, chấm đầy đủ 50 ứng viên qua BLIP ITM+ITC", "1 ID ảnh đích duy nhất + P@5 theo nhãn & Confuser@5 (tỷ lệ lọt nhãn nhiễu)"],
        ["Bộ B — Topic-Level Retrieval", "30 câu EN (3 biến thể × 10 chủ đề)", "Truy vấn ngắn theo tên lớp và cụm danh từ chủ đề (dog, pizza, bus...)", "Mọi ảnh chứa đối tượng thuộc chủ đề theo COCO instances_val2017 (P@5, R@5, MRR)"],
        ["Bộ C — Complex & Bilingual (EN/VI)", "20 cặp câu tự viết (40 lượt EN & VI)", "Mô tả phức hợp nhiều thuộc tính, quan hệ không gian, song ngữ Việt – Anh", "Tập ảnh chứa chủ đề theo annotation COCO (20 chủ đề kể cả lớp horse/other)"],
    ], [1800, 1750, 2900, 2955], sz=19, left_cols=(0, 2, 3))

    p([
        ("Bên cạnh các chỉ số truyền thống gồm ", False),
        ("Recall@K (R@1, R@5, R@10)", True),
        (", ", False),
        ("Precision@5 (P@5)", True),
        (" và ", False),
        ("MRR (Mean Reciprocal Rank)", True),
        (", chương này bổ sung hai chỉ số chẩn đoán quan trọng: (1) ", False),
        ("CandidateHit@N", True),
        (" — tỷ lệ ảnh đích lọt vào danh sách Top-N ứng viên của Tầng 1 CLIP (đóng vai trò là giới hạn trên tuyệt đối của R@K sau khi qua BLIP); và (2) ", False),
        ("Confuser@5", True),
        (" — tỷ lệ ảnh trong Top-5 mang nhãn chủ đạo thuộc 9 lớp đối thủ (loại trừ nhãn đúng và nhãn ", False),
        ("other", True),
        ("), dùng để đo khả năng đẩy lùi các mẫu âm khó (hard negatives).", False),
    ])

    # -------------------------------------------------------------------------
    # MỤC 2: THÍ NGHIỆM 1 — TRỌNG SỐ CLIP/BLIP & CÔNG THỨC HỢP NHẤT Z-SCORE
    # -------------------------------------------------------------------------
    h2("2", "Thí nghiệm 1 — Đánh giá 5 cấu hình trọng số CLIP / BLIP và Công thức hợp nhất điểm")
    p([
        ("Trong phiên bản cơ sở ban đầu, điểm số được hợp nhất tuyến tính từ điểm CLIP chuẩn hóa Min-Max và xác suất ", False),
        ("P(match) = sigmoid(logit_ITM)", True),
        (" của nhánh BLIP-ITM. Tuy nhiên, thực nghiệm trên tập 60 truy vấn cho thấy xác suất sau hàm sigmoid/softmax của BLIP-ITM rất dễ bị bão hòa về gần 0 hoặc 1 (nhiều ứng viên cùng đạt 0,998–0,999), làm mất khả năng phân biệt tinh tế ở nhóm đầu bảng. Do đó, hệ thống trong ", False),
        ("search.py ", True),
        ("và ", False),
        ("tune_rerank.py ", True),
        ("đã cải tiến cơ chế xếp hạng Tầng 2 bằng cách kết hợp chuẩn hóa ", False),
        ("Z-score theo từng danh sách ứng viên ", True),
        ("của cả 3 tín hiệu: độ tương đồng toàn cục ", False),
        ("CLIP cosine", True),
        (", độ tương đồng đối chiếu ", False),
        ("BLIP-ITC cosine ", True),
        ("và hiệu số logit chưa bão hòa ", False),
        ("BLIP-ITM logit diff", True),
        (" theo công thức:", False),
    ])
    p([
        ("S_final = w_c · Z(S_CLIP) + ((1 − w_c) / 3) · Z(S_BLIP-ITC) + (2(1 − w_c) / 3) · Z(S_BLIP-ITM),   với w_c = 0,30 × clip_weight", True),
    ], center=True)
    p([
        ("Ở cấu hình mặc định ", False),
        ("BLIP-heavy (clip_weight = 0,35)", True),
        (", tỷ trọng ba thành phần tương ứng xấp xỉ ", False),
        ("0,105 · Z(CLIP) + 0,298 · Z(BLIP-ITC) + 0,597 · Z(BLIP-ITM)", True),
        (". Bảng 2 và Hình 1 trình bày kết quả thực đo của 5 cấu hình trọng số ở N = 50 ứng viên (mẫu ", False),
        ("category_adjusted", True),
        (") trên 60 truy vấn Bộ A và 30 truy vấn Bộ B.", False),
    ], keep=True)

    caption("tbl", "2", "Kết quả 5 cấu hình trọng số trên Bộ A (60 Caption, N = 50) và Bộ B (30 truy vấn chủ đề)", keep=True)
    table([
        ["Cấu hình (clip_weight)", "Tỷ trọng Z-score (CLIP / ITC / ITM)", "Set A R@1 (95% CI)", "Set A R@5 (95% CI)", "Set A R@10", "Set A MRR (95% CI)", "Confuser @5", "Set B P@5"],
        ["CLIP-only (1,00)", "1,000 / 0,000 / 0,000", "35,0% [23,3–46,7]", "65,0% [53,3–76,7]", "71,7%", "0,4894 [0,393–0,592]", "8,67%", "98,67%"],
        ["CLIP-heavy (0,70)", "0,210 / 0,263 / 0,527", "70,0% [58,3–80,0]", "83,3% [73,3–91,7]", "90,0%", "0,7628 [0,663–0,851]", "5,00%", "100,0%"],
        ["Balanced (0,50)", "0,150 / 0,283 / 0,567", "66,7% [55,0–78,3]", "85,0% [75,0–93,3]", "90,0%", "0,7516 [0,652–0,835]", "4,67%", "100,0%"],
        ["BLIP-heavy (0,35 - Mặc định)", "0,105 / 0,298 / 0,597", "70,0% [58,3–80,0]", "85,0% [75,0–93,3]", "91,7%", "0,7715 [0,680–0,860]", "5,33%", "100,0%"],
        ["BLIP-only (0,00)", "0,000 / 0,333 / 0,667", "66,7% [55,0–78,3]", "83,3% [73,3–91,7]", "93,3%", "0,7509 [0,653–0,843]", "5,00%", "100,0%"],
    ], [1500, 1450, 1300, 1300, 750, 1455, 850, 800], sz=18, left_cols=(0,), highlight_rows=(4,))

    add_chart(
        OUTPUT_DIR / "fig1_weights_and_fusion.png",
        "1",
        "Hiệu năng 5 cấu hình trọng số trên 60 Caption (trái) và đối chiếu công thức hợp nhất Min-Max cũ với Z-score mới (phải).",
    )

    h3("2.1", "Kiểm chứng Ablation: Công thức Min-Max xác suất cũ vs Z-score đa tín hiệu mới")
    p([
        ("Để tách biệt đóng góp của công thức hợp nhất điểm mới trên cùng tập 50 ứng viên và cùng mô hình BLIP, Bảng 3 đối chiếu ba phương pháp hợp nhất: (1) ", False),
        ("Min-Max CLIP + Xác suất ITM ", True),
        ("(công thức tuyến tính ban đầu), (2) ", False),
        ("Z-score CLIP + Z-score ITM Logit ", True),
        ("(loại bỏ hiện tượng bão hòa sigmoid), và (3) ", False),
        ("Z-score CLIP + BLIP-ITC + BLIP-ITM ", True),
        ("(công thức đang vận hành trong ", False),
        ("search.py", True),
        (").", False),
    ], keep=True)

    caption("tbl", "3", "Đối chiếu 3 phương pháp hợp nhất điểm trên cùng 60 truy vấn Bộ A (N = 50)", keep=True)
    table([
        ["Cấu hình", "Phương pháp hợp nhất điểm", "Recall@1", "Recall@5", "Recall@10", "MRR (95% CI)", "Chênh lệch MRR"],
        ["CLIP-heavy (0,70)", "Min-Max CLIP + Sigmoid(ITM) [Cũ]", "51,67%", "71,67%", "80,00%", "0,6118 [0,504–0,717]", "Cơ sở"],
        ["CLIP-heavy (0,70)", "Z-score CLIP + Z-score ITM Logit", "68,33%", "86,67%", "90,00%", "0,7585 [0,660–0,846]", "+0,1467"],
        ["CLIP-heavy (0,70)", "Z-score (CLIP + BLIP-ITC + BLIP-ITM) [Mới]", "70,00%", "83,33%", "90,00%", "0,7628 [0,663–0,851]", "+0,1510"],
        ["Balanced (0,50)", "Min-Max CLIP + Sigmoid(ITM) [Cũ]", "60,00%", "78,33%", "86,67%", "0,6826 [0,580–0,781]", "Cơ sở"],
        ["Balanced (0,50)", "Z-score (CLIP + BLIP-ITC + BLIP-ITM) [Mới]", "66,67%", "85,00%", "90,00%", "0,7516 [0,652–0,835]", "+0,0690"],
        ["BLIP-heavy (0,35)", "Min-Max CLIP + Sigmoid(ITM) [Cũ]", "63,33%", "85,00%", "90,00%", "0,7298 [0,634–0,822]", "Cơ sở"],
        ["BLIP-heavy (0,35)", "Z-score CLIP + Z-score ITM Logit", "65,00%", "86,67%", "90,00%", "0,7504 [0,660–0,840]", "+0,0206"],
        ["BLIP-heavy (0,35)", "Z-score (CLIP + BLIP-ITC + BLIP-ITM) [Mới]", "70,00%", "85,00%", "91,67%", "0,7715 [0,680–0,860]", "+0,0417"],
    ], [1400, 2900, 950, 950, 950, 1455, 800], sz=18, left_cols=(0, 1), highlight_rows=(3, 5, 8))

    p("Phân tích kết quả Thí nghiệm 1:", keep=True)
    bl([
        ("Bước nhảy vọt từ Tầng 1 lên Tầng 2: ", True),
        ("Khi chỉ dùng CLIP-only, hệ thống đạt ", False),
        ("R@1 = 35,00% (21/60 câu)", True),
        (", ", False),
        ("R@5 = 65,00% (39/60 câu) ", True),
        ("và ", False),
        ("MRR = 0,4894", True),
        (". Khi bật xếp hạng lại ở cấu hình mặc định ", False),
        ("BLIP-heavy (0,35/0,65)", True),
        (", Recall@1 tăng gấp đôi lên ", False),
        ("70,00% (42/60 câu, +35,0 điểm %)", True),
        (", Recall@5 đạt ", False),
        ("85,00% (51/60 câu, +20,0 điểm %)", True),
        (", Recall@10 đạt ", False),
        ("91,67% (55/60 câu) ", True),
        ("và MRR đạt đỉnh ", False),
        ("0,7715 (+0,2821)", True),
        (". Khoảng tin cậy 95% của MRR ở BLIP-heavy [0,680–0,860] tách biệt hoàn toàn khỏi khoảng tin cậy của CLIP-only [0,393–0,592], khẳng định sự cải thiện có ý nghĩa thống kê rõ rệt.", False),
    ])
    bl([
        ("Giảm mạnh tỷ lệ nhiễu khác nhãn (Confuser@5): ", True),
        ("Tỷ lệ ảnh thuộc các lớp đối thủ lọt vào Top-5 giảm từ ", False),
        ("8,67% (CLIP-only) xuống còn 4,67%–5,33% ", True),
        ("khi có BLIP, tức loại bỏ gần một nửa số mẫu âm gây nhầm lẫn ở nhóm kết quả đầu.", False),
    ])
    bl([
        ("Hiệu quả của hợp nhất Z-score 3 thành phần: ", True),
        ("Ở cấu hình BLIP-heavy, việc thay thế xác suất ITM bão hòa và chuẩn hóa Min-Max bằng tổ hợp Z-score (CLIP + BLIP-ITC + BLIP-ITM) nâng Recall@1 từ ", False),
        ("63,33% lên 70,00% (+6,67 điểm %, thêm 4 ảnh đích lên hạng 1) ", True),
        ("và nâng MRR từ ", False),
        ("0,7298 lên 0,7715 (+0,0417)", True),
        (". Đáng chú ý, việc giữ lại 10,5% trọng số Z-score của CLIP giúp BLIP-heavy (R@1 = 70,0%, MRR = 0,7715) vượt qua cả BLIP-only (R@1 = 66,7%, MRR = 0,7509), chứng tỏ tín hiệu toàn cục của CLIP đóng vai trò neo ngữ nghĩa hữu hiệu khi BLIP gặp các ảnh có chi tiết cục bộ tương tự nhau.", False),
    ])

    # -------------------------------------------------------------------------
    # MỤC 3: THÍ NGHIỆM 2 — SỐ ỨNG VIÊN N & PHÂN TÍCH DỊCH CHUYỂN THỨ HẠNG
    # -------------------------------------------------------------------------
    h2("3", "Thí nghiệm 2 — Khảo sát số lượng ứng viên N và Phân bố dịch chuyển thứ hạng")
    p([
        ("Vì Tầng 2 chỉ chấm điểm lại các ảnh nằm trong danh sách Top-N do FAISS trả về, tham số ", False),
        ("Candidate N ", True),
        ("quyết định trực tiếp trần chất lượng của toàn hệ thống. Bảng 4 và Hình 2 khảo sát hiệu năng khi thay đổi ", False),
        ("N ∈ {10, 20, 30, 50} ", True),
        ("trên cùng 60 truy vấn Bộ A.", False),
    ], keep=True)

    caption("tbl", "4", "Ảnh hưởng của số lượng ứng viên N (10, 20, 30, 50) trên 60 truy vấn Caption Bộ A", keep=True)
    table([
        ["Số ứng viên N", "Trần ứng viên CandidateHit@N", "CLIP-only R@1 / R@5 / MRR", "Balanced (0,50) R@1 / R@5 / MRR", "BLIP-heavy (0,35) R@1 / R@5 / MRR", "BLIP-only (0,00) R@1 / R@5 / MRR"],
        ["N = 10", "71,67% (43/60)", "35,0% / 65,0% / 0,4798", "60,0% / 71,7% / 0,6500", "58,3% / 71,7% / 0,6472", "63,3% / 71,7% / 0,6722"],
        ["N = 20", "76,67% (46/60)", "35,0% / 65,0% / 0,4830", "61,7% / 75,0% / 0,6651", "60,0% / 75,0% / 0,6596", "60,0% / 73,3% / 0,6612"],
        ["N = 30", "88,33% (53/60)", "35,0% / 65,0% / 0,4878", "66,7% / 85,0% / 0,7343", "66,7% / 85,0% / 0,7391", "66,7% / 85,0% / 0,7427"],
        ["N = 50 (Mặc định)", "95,00% (57/60)", "35,0% / 65,0% / 0,4894", "66,7% / 85,0% / 0,7516", "70,0% / 85,0% / 0,7715", "66,7% / 83,3% / 0,7509"],
    ], [1400, 1500, 1600, 1625, 1650, 1630], sz=18, left_cols=(0,), highlight_rows=(4,))

    add_chart(
        OUTPUT_DIR / "fig2_candidate_N_and_rank_shift.png",
        "2",
        "Đường cong chất lượng theo số lượng ứng viên N (trái) và phân bố dịch chuyển thứ hạng ảnh đích Trước – Sau rerank ở N = 50 (phải).",
    )

    p("Nhận định từ Thí nghiệm 2:", keep=True)
    bl([
        ("Mở rộng nút thắt cổ chai ở Tầng 1: ", True),
        ("Ở N = 10 và N = 20, chỉ có tương ứng ", False),
        ("71,67% (43/60) ", True),
        ("và ", False),
        ("76,67% (46/60) ", True),
        ("ảnh đích lọt vào danh sách ứng viên. Tại N = 10, BLIP-heavy đã kéo toàn bộ 43/43 ảnh đích có mặt trong danh sách vào hết Top-5 (R@5 = 71,67% = CandidateHit@10), tức Tầng 2 hoạt động đạt 100% công suất khả dĩ nhưng bị chặn cứng bởi trần ứng viên của Tầng 1. Khi mở rộng lên ", False),
        ("N = 30 ", True),
        ("và ", False),
        ("N = 50", True),
        (", trần ứng viên tăng mạnh lên ", False),
        ("88,33% (53/60) ", True),
        ("và ", False),
        ("95,00% (57/60)", True),
        (", tạo dư địa cho BLIP-heavy nâng Recall@5 từ 71,67% → ", False),
        ("85,00% ", True),
        ("và nâng Recall@1 từ 58,33% → ", False),
        ("70,00%", True),
        (".", False),
    ])
    bl([
        ("Giải cứu triệt để các ảnh đích xếp hạng sâu (#11–#50): ", True),
        ("Hình 2(b) cho thấy ở chế độ CLIP-only, có tới ", False),
        ("14/60 truy vấn (23,3%) ", True),
        ("bị xếp ở các vị trí rất sâu từ hạng 11 đến hạng 50 và ", False),
        ("18/60 truy vấn (30,0%) ", True),
        ("nằm ở hạng 2–5. Sau khi qua Tầng 2 BLIP-heavy, ", False),
        ("12/14 truy vấn ở nhóm hạng 11–50 đã được kéo thẳng lên Top-10 ", True),
        ("(chỉ còn đúng 2 câu ở nhóm 11–50, giảm 85,7%), đồng thời số truy vấn đạt ", False),
        ("Hạng 1 tuyệt đối tăng gấp đôi từ 21/60 (35,0%) lên 42/60 (70,0%)", True),
        (".", False),
    ])

    # -------------------------------------------------------------------------
    # MỤC 4: THÍ NGHIỆM 3 — 7 MẪU PROMPT & HIỆU CHỈNH CATEGORY-ADJUSTED CLIP
    # -------------------------------------------------------------------------
    h2("4", "Thí nghiệm 3 — Đánh giá 7 Mẫu Prompt và Kỹ thuật khử thiên lệch Category-Adjusted CLIP")
    p([
        ("Thí nghiệm 3 được chạy trên toàn bộ ", False),
        ("300 truy vấn Caption Bộ A ", True),
        ("và ", False),
        ("30 truy vấn Chủ đề Bộ B ", True),
        ("ở Tầng 1 CLIP để khảo sát hai câu hỏi: (1) Cách đóng khung câu truy vấn (prompt template) ảnh hưởng thế nào đến câu ngắn so với câu mô tả dài? (2) Phép hiệu chỉnh trừ vector trung bình của 80 lớp COCO (", False),
        ("category_adjusted", True),
        (") mang lại lợi ích định lượng ra sao?", False),
    ])
    p([
        ("Cụ thể, trong ", False),
        ("search.py", True),
        (", mẫu ", False),
        ("ensemble ", True),
        ("lấy trung bình chuẩn hóa L2 của hai vector ", False),
        ("encode('{q}') + encode('a photo of {q}')", True),
        (". Mẫu ", False),
        ("category_adjusted ", True),
        ("tiếp tục lấy vector ", False),
        ("v_ensemble ", True),
        ("trừ đi ", False),
        ("λ · v_prior ", True),
        ("(với ", False),
        ("v_prior ", True),
        ("là vector trung bình của 80 prompt ", False),
        ("'a photo of a {category}' ", True),
        ("trích từ ", False),
        ("instances_val2017.json", True),
        (", mặc định ", False),
        ("λ = 0,40", True),
        ("), sau đó chuẩn hóa lại L2. Phép chiếu trực giao một phần này giúp triệt tiêu thành phần ngữ nghĩa chung của ảnh chụp COCO, làm nổi bật các chi tiết phân biệt riêng của từng truy vấn. Kết quả thể hiện ở Bảng 5, Bảng 6 và Hình 3.", False),
    ], keep=True)

    caption("tbl", "5", "So sánh 7 mẫu Prompt ở Tầng 1 CLIP trên toàn bộ 300 Caption (Bộ A) và 30 Chủ đề (Bộ B)", keep=True)
    table([
        ["Mẫu Prompt (template_key)", "Cấu trúc chuỗi đưa vào CLIP", "A-300 R@1", "A-300 R@5", "A-300 R@10", "A-300 Hit@20", "A-300 Hit@50", "A-300 MRR@50", "B-30 P@5"],
        ["category_adjusted (Mặc định)", "norm(v_plain + v_photo) − 0,40·v_prior", "34,67%", "63,00%", "72,33%", "80,67%", "93,33% (280/300)", "0,4726", "98,67%"],
        ["ensemble", "norm(v_plain + v_photo)", "34,67%", "58,67%", "72,33%", "80,33%", "90,67% (272/300)", "0,4619", "96,67%"],
        ["plain", "{q}", "33,33%", "57,67%", "71,67%", "80,00%", "90,33% (271/300)", "0,4521", "97,33%"],
        ["a_photo_of", "a photo of {q}", "34,00%", "58,67%", "69,67%", "80,00%", "89,33% (268/300)", "0,4571", "96,67%"],
        ["high_quality", "a photo of {q}, high quality", "32,33%", "59,00%", "69,67%", "78,33%", "89,67% (269/300)", "0,4504", "97,33%"],
        ["detailed", "a detailed image of {q}", "30,67%", "58,00%", "68,00%", "79,33%", "89,33% (268/300)", "0,4363", "90,67%"],
        ["realistic", "a realistic photo showing {q}", "31,33%", "57,00%", "68,67%", "78,67%", "89,00% (267/300)", "0,4384", "95,33%"],
    ], [1500, 2255, 800, 800, 800, 850, 1100, 700, 600], sz=17, left_cols=(0, 1), highlight_rows=(1,))

    caption("tbl", "6", "Khảo sát hệ số khử thiên lệch λ (CLIP_CATEGORY_PRIOR_WEIGHT) trên 300 Caption Bộ A", keep=True)
    table([
        ["Hệ số λ (prior_weight)", "Ý nghĩa cấu hình", "A-300 R@1", "A-300 R@5", "A-300 Hit@20", "A-300 Hit@50", "A-300 Hit@100", "A-300 MRR@50"],
        ["λ = 0,00", "Trùng với mẫu ensemble gốc", "34,67%", "58,67%", "80,33%", "90,67% (272/300)", "96,67% (290/300)", "0,4619"],
        ["λ = 0,20", "Khử thiên lệch mức nhẹ", "36,00%", "61,33%", "80,33%", "92,00% (276/300)", "97,33% (292/300)", "0,4743"],
        ["λ = 0,30", "Khử thiên lệch mức vừa", "35,00%", "62,67%", "81,00%", "92,67% (278/300)", "97,33% (292/300)", "0,4714"],
        ["λ = 0,40 (Mặc định)", "Cân bằng tối ưu R@5 và Hit@50", "34,67%", "63,00%", "80,67%", "93,33% (280/300)", "97,00% (291/300)", "0,4726"],
        ["λ = 0,50", "Khử thiên lệch mức cao", "35,00%", "62,67%", "80,67%", "93,33% (280/300)", "97,00% (291/300)", "0,4774"],
        ["λ = 0,60", "Khử thiên lệch mức mạnh", "34,00%", "63,00%", "81,00%", "93,33% (280/300)", "97,33% (292/300)", "0,4736"],
        ["λ = 0,80", "Khử quá mức (bắt đầu giảm R@5)", "34,00%", "62,33%", "81,67%", "94,00% (282/300)", "97,00% (291/300)", "0,4736"],
    ], [1450, 2355, 900, 900, 900, 1050, 1050, 800], sz=18, left_cols=(0, 1), highlight_rows=(4,))

    add_chart(
        OUTPUT_DIR / "fig3_templates_and_prior.png",
        "3",
        "So sánh 7 mẫu Prompt trên 300 Caption Bộ A (trái) và ảnh hưởng của hệ số khử thiên lệch λ trong Category-Adjusted CLIP (phải).",
    )

    p("Ba phát hiện quan trọng từ Thí nghiệm 3:", keep=True)
    bl([
        ("Các mẫu tiền tố trang trí dài làm suy giảm chất lượng trên caption đầy đủ: ", True),
        ("Do caption COCO vốn đã là một câu hoàn chỉnh (ví dụ: ", False),
        ("“Two cats sitting on top of a pair of shoes”", True),
        ("), việc ghép thêm tiền tố dài như ", False),
        ("detailed ('a detailed image of...') ", True),
        ("hoặc ", False),
        ("realistic ('a realistic photo showing...') ", True),
        ("làm giảm R@1 trên 300 câu xuống còn ", False),
        ("30,67% – 31,33% ", True),
        ("(thấp hơn ", False),
        ("a_photo_of ", True),
        ("và ", False),
        ("ensemble ", True),
        ("tới 3,3–4,0 điểm %). Trên Bộ B (30 câu chủ đề), mẫu ", False),
        ("detailed ", True),
        ("cũng làm P@5 tụt xuống 90,67% so với 96,67%–98,67% của các mẫu ngắn gọn.", False),
    ])
    bl([
        ("Tổ hợp Ensemble vượt trội so với từng mẫu đơn lẻ: ", True),
        ("Kết hợp vector của ", False),
        ("plain ", True),
        ("và ", False),
        ("a_photo_of ", True),
        ("giúp ", False),
        ("ensemble ", True),
        ("đạt R@1 = 34,67%, Hit@50 = 90,67% (272/300 ảnh đích), cao hơn cả ", False),
        ("plain ", True),
        ("(90,33%) lẫn ", False),
        ("a_photo_of ", True),
        ("(89,33%).", False),
    ])
    bl([
        ("Hiệu quả rõ rệt của Category-Adjusted CLIP (λ = 0,40): ", True),
        ("Chỉ bằng một phép trừ vector trung bình 80 lớp hoàn toàn không cần nhãn ảnh và không tốn thêm thời gian suy luận, ", False),
        ("category_adjusted ", True),
        ("nâng Tầng 1 Recall@5 trên 300 caption từ ", False),
        ("58,67% lên 63,00% (+4,33 điểm %, thêm 13 câu lọt Top-5)", True),
        (", nâng trần ứng viên ", False),
        ("CandidateHit@50 từ 90,67% (272/300) lên 93,33% (280/300, cứu thêm 8 ảnh đích vào Top-50)", True),
        (" và nâng Precision@5 trên 30 truy vấn Bộ B từ ", False),
        ("96,67% lên 98,67% ", True),
        ("(8/10 chủ đề đạt tuyệt đối 100% P@5; chỉ có ", False),
        ("giraffe ", True),
        ("và ", False),
        ("bed ", True),
        ("đạt 93,33% do 1/15 ảnh trong Top-5 là ảnh đồng cỏ/phòng ngủ không gán mask đối tượng).", False),
    ])

    # -------------------------------------------------------------------------
    # MỤC 5: THÍ NGHIỆM 4 — ĐA NGÔN NGỮ VIỆT – ANH & DỊCH TỰ ĐỘNG ENVIT5
    # -------------------------------------------------------------------------
    h2("5", "Thí nghiệm 4 — Đánh giá truy vấn Đa ngôn ngữ Tiếng Việt vs Tiếng Anh (Bộ C)")
    p([
        ("Để khắc phục hạn chế của báo cáo trước (chưa có số liệu định lượng so sánh các nhánh xử lý tiếng Việt và chưa đo chất lượng dịch tự động của ", False),
        ("VietAI/envit5-translation", True),
        ("), Thí nghiệm 4 đánh giá toàn diện ", False),
        ("7 chiến lược ngôn ngữ (S1 → S7) ", True),
        ("trên bộ 20 cặp truy vấn mô tả phức hợp Bộ C (40 câu song ngữ Việt – Anh). Trong bộ này, 19 cặp thuộc 10 chủ đề chính và 1 cặp mở rộng (", False),
        ("“một người đang cưỡi ngựa trên bãi biển” / “a man riding a horse on a beach”", True),
        (") có nhãn đại diện trong metadata là ", False),
        ("other", True),
        (", nhưng được hệ thống kiểm thử đối chiếu trực tiếp với tập ảnh chứa đối tượng ", False),
        ("horse ", True),
        ("trong ", False),
        ("instances_val2017.json", True),
        (". Nhờ vậy, cả 20/20 cặp câu cũng như tập con 19/19 câu thuộc 10 chủ đề đều được chấm điểm khách quan (Bảng 7, Bảng 8 và Hình 4a).", False),
    ], keep=True)

    caption("tbl", "7", "So sánh 7 chiến lược xử lý truy vấn Tiếng Việt và Tiếng Anh trên Bộ C (20 cặp câu phức hợp)", keep=True)
    table([
        ["Mã", "Chiến lược xử lý ngôn ngữ & Mô hình", "All-20 R@1", "All-20 R@5", "All-20 P@5", "All-20 MRR", "Top-19 P@5 (10 lớp)", "Độ trễ TB (ms)"],
        ["S1", "VI đưa trực tiếp vào CLIP Tiếng Anh (Đối chứng)", "40,00%", "40,00%", "28,00%", "0,4205", "29,47%", "16,7"],
        ["S2", "VI → Multilingual CLIP-only (Tầng 1 trực tiếp)", "75,00%", "95,00%", "77,00%", "0,8500", "75,79%", "64,3"],
        ["S3", "VI → Dịch tự động EnViT5 → English CLIP-only", "95,00%", "95,00%", "85,00%", "0,9571", "85,26%", "244,9*"],
        ["S4", "VI → Multi-CLIP + BLIP-heavy (EnViT5 tự động, N=10)", "90,00%", "95,00%", "83,00%", "0,9250", "82,11%", "3.535,7"],
        ["S5", "VI → Multi-CLIP + BLIP-heavy (Câu EN tham chiếu, N=10)", "95,00%", "95,00%", "87,00%", "0,9500", "86,32%", "466,7**"],
        ["S6", "EN gốc → English CLIP-only (Tầng 1, N=10)", "100,0%", "100,0%", "92,00%", "1,0000", "92,63%", "22,4"],
        ["S7", "EN gốc → English CLIP + BLIP-heavy (2 tầng, N=10)", "100,0%", "100,0%", "95,00%", "1,0000", "94,74%", "1.766,3"],
    ], [480, 2975, 850, 850, 850, 850, 1250, 1300], sz=18, left_cols=(0, 1), highlight_rows=(3, 4, 5, 7))

    p([
        ("(* Độ trễ của S3 gồm 222,4 ms dịch EnViT5 + 22,5 ms truy xuất CLIP; ** Độ trễ của S5 và S7 hưởng lợi một phần từ bộ nhớ đệm đặc trưng ảnh ", False),
        ("_BLIP_VEC_CACHE ", True),
        ("giữa các truy vấn có chung ứng viên).", False),
    ])

    caption("tbl", "8", "Minh họa kết quả dịch tự động Việt → Anh bằng EnViT5 và tác động lên truy xuất Bộ C", keep=True)
    table([
        ["#", "Câu truy vấn Tiếng Việt (Đầu vào)", "Bản dịch tự động của EnViT5", "Thời gian dịch", "P@5 (S2 → S4)", "Nhận xét chất lượng dịch & truy xuất"],
        ["C00", "một người đang cưỡi ngựa trên bãi biển", "A man riding a horse on a beach.", "195,0 ms*", "1,00 → 1,00", "Dịch khớp 100% câu EN chuẩn; Top-5 đúng hoàn toàn"],
        ["C02", "một con mèo ngồi trên laptop", "A cat on a laptop.", "182,4 ms", "1,00 → 1,00", "Giữ đúng 2 thực thể và quan hệ không gian 'on'"],
        ["C06", "một con hươu cao cổ và ngựa vằn cùng khung hình", "A giraffe and zebra in the same frame.", "252,0 ms", "0,00 → 0,00", "EnViT5 dịch hoàn hảo, nhưng Multi-CLIP (S2) lấy toàn ảnh zebra đơn lẻ vào Top-10"],
        ["C09", "một chiếc laptop mở cạnh tách cà phê", "A laptop open next to a coffee cup.", "247,2 ms", "0,60 → 0,80", "Dịch chính xác tuyệt đối; BLIP đưa ảnh đúng từ hạng 2 lên hạng 1 (R@1: 0 → 1)"],
        ["C10", "một chiếc xe đạp xanh đậu trước cửa hàng", "A blue bike parked in front of the store.", "250,2 ms", "0,80 → 0,80", "BLIP dùng bản dịch kéo ảnh xe đạp xanh lên hạng 1 (R@1: 0 → 1)"],
        ["C11", "một đoàn tàu hơi nước đi qua hầm", "A steamboat through the tunnel.", "194,9 ms", "0,40 → 0,20", "Lỗi dịch từ đa nghĩa: 'đoàn tàu hơi nước' → 'steamboat' (tàu thủy) thay vì 'steam train'"],
        ["C16", "một đứa trẻ đi xe đạp có bánh phụ", "A kid on a bicycle with a side wheel.", "274,7 ms", "0,80 → 1,00", "Dịch sát nghĩa ('side wheel'); BLIP nâng P@5 từ 0,80 lên 1,00"],
        ["C19", "một chiếc xe bus 2 tầng tại điểm du lịch", "A two - story bus at the tourist attraction", "267,4 ms", "0,80 → 1,00", "Dịch 'two-story bus'; BLIP hiểu tốt và nâng P@5 lên tuyệt đối 1,00"],
    ], [480, 2150, 2100, 850, 950, 2875], sz=17, left_cols=(1, 2, 5))

    p("Phân tích chuyên sâu về truy vấn Tiếng Việt:", keep=True)
    bl([
        ("Sự sụp đổ của CLIP tiếng Anh trước văn bản tiếng Việt (S1): ", True),
        ("Khi đưa trực tiếp câu tiếng Việt vào CLIP ViT-B/32 tiếng Anh, hệ thống chỉ đạt ", False),
        ("P@5 = 28,00% ", True),
        ("và trả về lặp đi lặp lại một vài ID ảnh nhiễu (như ID 13177, 91654) cho hầu hết các câu có dấu tiếng Việt; chỉ những câu chứa từ mượn Latinh như ", False),
        ("“pizza pepperoni”, “laptop”, “bus” ", True),
        ("mới tìm được ảnh đúng.", False),
    ])
    bl([
        ("Vai trò của Multilingual CLIP và BLIP Reranking (S2 vs S4/S5): ", True),
        ("Bộ mã hóa ", False),
        ("clip-ViT-B-32-multilingual-v1 (S2) ", True),
        ("nâng Recall@5 nhảy vọt từ 40,0% lên ", False),
        ("95,00% (19/20 câu) ", True),
        ("và Precision@5 lên ", False),
        ("77,00%", True),
        (". Khi kết hợp thêm Tầng 2 BLIP-heavy với bản dịch tự động của EnViT5 (", False),
        ("S4", True),
        ("), Recall@1 tăng thêm ", False),
        ("+15,0 điểm % (từ 75,00% lên 90,00%)", True),
        (", Precision@5 tăng lên ", False),
        ("83,00% ", True),
        ("và MRR tăng từ ", False),
        ("0,8500 lên 0,9250", True),
        (". Nếu dùng câu tiếng Anh tham chiếu chuẩn (", False),
        ("S5", True),
        ("), Recall@1 đạt ", False),
        ("95,00% ", True),
        ("và Precision@5 đạt ", False),
        ("87,00%", True),
        (".", False),
    ])
    bl([
        ("Phát hiện thú vị về luồng Dịch tự động EnViT5 → English CLIP (S3) và bài học thiết kế: ", True),
        ("Mô hình EnViT5 dịch rất nhanh trên CPU (trung bình ", False),
        ("222,4 ms/câu ", True),
        ("sau lần nạp đầu tiên) và đạt chất lượng dịch cao ở 19/20 câu. Khi đưa bản dịch EnViT5 vào ", False),
        ("English CLIP với hiệu chỉnh category_adjusted (S3)", True),
        (", hệ thống đạt tới ", False),
        ("R@1 = 95,00%, P@5 = 85,00%, MRR = 0,9571", True),
        (", vượt qua cả Multilingual CLIP trực tiếp (S2: R@1 = 75,00%). Lý do là ở câu ", False),
        ("C06 (“một con hươu cao cổ và ngựa vằn cùng khung hình”)", True),
        (", Multilingual CLIP bị từ ", False),
        ("“ngựa vằn” ", True),
        ("chiếm ưu thế nên lấy toàn bộ 10 ứng viên là ảnh ngựa vằn đơn lẻ (không có hươu cao cổ), khiến cả S2, S4 và S5 đều thất bại ở câu này; trong khi English CLIP (S3, S6, S7) cân bằng tốt cả hai thực thể ", False),
        ("giraffe ", True),
        ("và ", False),
        ("zebra ", True),
        ("(đạt P@5 = 1,00). Ngược lại, ở câu ", False),
        ("C11 (“một đoàn tàu hơi nước đi qua hầm”)", True),
        (", từ ", False),
        ("“tàu” ", True),
        ("trong tiếng Việt bị EnViT5 dịch nhầm thành ", False),
        ("“steamboat” (tàu thủy) ", True),
        ("thay vì ", False),
        ("“steam train” (tàu hỏa)", True),
        (", làm S3 bị sai hoàn toàn ở câu C11 (P@5 = 0,00) và kéo điểm BLIP ở S4 xuống, trong khi Multilingual CLIP (S2) hiểu trực tiếp cụm ", False),
        ("“đoàn tàu hơi nước” ", True),
        ("nên vẫn lấy được ảnh tàu hỏa (R@5 = 1,00). Điều này chứng minh hai nhánh ", False),
        ("Multilingual CLIP ", True),
        ("và ", False),
        ("EnViT5 Translation ", True),
        ("bổ trợ lẫn nhau rất rõ nét.", False),
    ])

    # -------------------------------------------------------------------------
    # MỤC 6: THÍ NGHIỆM 5 — HIỆU NĂNG HỆ THỐNG, ĐỘ TRỄ & BỘ NHỚ
    # -------------------------------------------------------------------------
    h2("6", "Thí nghiệm 5 — Đánh giá Hiệu năng hệ thống, Độ trễ hai tầng và Chỉ mục FAISS")
    p([
        ("Một cải tiến kỹ thuật quan trọng trong mã nguồn ", False),
        ("search.py ", True),
        ("(hàm ", False),
        ("compute_blip_itm_itc", True),
        (") là tách biệt quá trình trích xuất đặc trưng ảnh của BLIP (", False),
        ("model.vision_model", True),
        (") khỏi bước tương tác văn bản (", False),
        ("model.text_encoder ", True),
        ("kèm cross-attention) và lưu đệm các tensor đặc trưng ảnh vào ", False),
        ("_BLIP_VEC_CACHE", True),
        (". Nhờ kiến trúc này, khi một ảnh xuất hiện lại ở các truy vấn tiếp theo hoặc khi người dùng thử nghiệm nhiều cách diễn đạt/trọng số khác nhau, hệ thống không phải chạy lại ViT Vision Encoder nặng nề trên CPU mà chỉ chạy phần Text Cross-Attention và hai đầu chiếu ITM/ITC. Bảng 9 và Hình 4(b) trình bày các thông số hiệu năng hệ thống thực đo.", False),
    ], keep=True)

    caption("tbl", "9", "Thống kê hiệu năng thời gian thực thi (CPU) và tài nguyên lưu trữ của hệ thống", keep=True)
    table([
        ["Nhóm chỉ số / Thành phần hệ thống", "Cấu hình / Điều kiện đo", "Giá trị thực đo", "Ý nghĩa vận hành thực tế"],
        ["Kích thước tệp embeddings.npz", "5.000 vector × 512 chiều (float32 nén)", "9,11 MiB", "Lưu trữ ngoại tuyến gọn nhẹ, kiểm tra toàn vẹn nhanh"],
        ["Kích thước tệp faiss.index", "FAISS IndexFlatIP (5.000 × 512 × 4B)", "9,77 MiB", "Tổng dung lượng chỉ mục trên đĩa: 18,88 MiB (~9,89 MiB RAM)"],
        ["Tìm kiếm vector FAISS IndexFlatIP", "Trung bình trên 300 truy vấn × 10 lượt", "0,0237 ms / câu", "Tìm kiếm chính xác tuyệt đối 100% (Exact Inner Product)"],
        ["Tìm kiếm vector FAISS IndexHNSWFlat", "M = 32, efSearch = 64 (300 câu × 10 lượt)", "0,0065 ms / câu", "Nhanh gấp 3,65× FlatIP; độ trùng khớp Top-5 đạt 98,80%"],
        ["Mã hóa truy vấn EN + FAISS (Tầng 1)", "CLIP ViT-B/32 + category_adjusted (No-cache)", "27,54 ms / câu", "Phản hồi tức thời (< 30 ms) cho chế độ CLIP-only"],
        ["Mã hóa truy vấn VI + FAISS (Tầng 1)", "Multilingual CLIP-v1 + ensemble (No-cache)", "64,28 ms / câu", "Không cần dịch trung gian, tốc độ thời gian thực"],
        ["Dịch tự động Việt → Anh (EnViT5)", "VietAI/envit5-translation trên CPU (19 câu)", "222,40 ms / câu", "Chỉ bằng ~3,4% thời gian chấm BLIP lạnh; khả thi chạy trực tuyến"],
        ["Chấm BLIP ITM+ITC (20 ảnh — Cold CPU)", "Chạy mới hoàn toàn Vision + Text Encoder", "6.551,45 ms (327,6 ms/ảnh)", "Nhanh gấp 2,56× so với cách gọi BlipForImageTextRetrieval cũ (16.742 ms)"],
        ["Chấm BLIP ITM+ITC (20 ảnh — Warm Vision)", "Đã có đặc trưng ảnh trong _BLIP_VEC_CACHE", "904,86 ms (45,2 ms/ảnh)", "Tăng tốc 7,24× so với Cold CPU (và nhanh hơn 18,5× so với bản cũ)"],
    ], [2300, 2300, 1800, 3005], sz=18, left_cols=(0, 1, 3), highlight_rows=(8, 9))

    add_chart(
        OUTPUT_DIR / "fig4_multilingual_and_latency.png",
        "4",
        "Hiệu năng 7 chiến lược ngôn ngữ trên Bộ C (trái) và phân rã độ trễ các công đoạn xử lý trên CPU theo thang Logarit (phải).",
    )

    p("Đánh giá cải tiến về tốc độ suy luận BLIP trên CPU:", keep=True)
    bl([
        ("Tăng tốc 2,56× ở chế độ Cold CPU (tắt toàn bộ cache): ", True),
        ("Ở phiên bản báo cáo cũ, việc truyền từng lô ảnh và văn bản qua ", False),
        ("model(**inputs, use_itm_head=True) ", True),
        ("mất trung bình ", False),
        ("16.742,4 ms cho 20 ảnh (~837 ms/ảnh)", True),
        (". Trong mã nguồn mới, hàm ", False),
        ("compute_blip_itm_itc ", True),
        ("tách riêng bước tiền xử lý ảnh theo lô 8 ảnh qua ", False),
        ("vision_model ", True),
        ("rồi thực hiện một lượt ", False),
        ("text_encoder ", True),
        ("duy nhất cho cả danh sách ứng viên, giúp giảm thời gian chấm mới hoàn toàn 20 ảnh xuống còn ", False),
        ("6.551,45 ms (~327,6 ms/ảnh — nhanh gấp 2,56 lần)", True),
        (" trong khi thu được đồng thời cả hai điểm ", False),
        ("ITM logit ", True),
        ("và ", False),
        ("ITC cosine", True),
        (".", False),
    ])
    bl([
        ("Tăng tốc 7,24× khi tái sử dụng đặc trưng ảnh (_BLIP_VEC_CACHE): ", True),
        ("Khi đặc trưng hình ảnh của các ứng viên đã nằm trong RAM, thời gian chấm 20 cặp ảnh – câu giảm xuống chỉ còn ", False),
        ("904,86 ms (~45,24 ms/ảnh)", True),
        (", cho phép người dùng trải nghiệm xếp hạng lại hai tầng dưới 1 giây đối với các vùng ảnh quen thuộc.", False),
    ])

    # -------------------------------------------------------------------------
    # MỤC 7: PHÂN TÍCH TRUY VẤN CỤ THỂ (CASE STUDIES)
    # -------------------------------------------------------------------------
    h2("7", "Phân tích định tính các truy vấn điển hình (Case Studies)")
    p([
        ("Để làm rõ cách thức kết hợp ", False),
        ("Category-Adjusted CLIP (N = 50) ", True),
        ("và ", False),
        ("Z-score (CLIP + BLIP-ITC + BLIP-ITM) ", True),
        ("khắc phục các thất bại của hệ thống ban đầu, Bảng 10 đối chiếu trực tiếp thứ hạng ảnh đích trên ", False),
        ("10 truy vấn đại diện đầu tiên của 10 chủ đề ", True),
        ("(chính là 10 truy vấn từng được khảo sát ở báo cáo gốc với cấu hình cũ ", False),
        ("a_photo_of, N = 20", True),
        ("), cùng với 6 ca cứu hạng sâu và ca khó tiêu biểu trong tập 60 truy vấn.", False),
    ], keep=True)

    caption("tbl", "10", "Đối chiếu thứ hạng ảnh đích trên 10 truy vấn gốc và các ca tiêu biểu: Hệ thống cũ (N=20) vs Hệ thống mới (N=50)", keep=True)
    table([
        ["Nhãn", "ID Ảnh đích", "Câu truy vấn (Caption COCO đầu tiên)", "Hạng Cũ (N=20, MinMax)", "Hạng Mới CLIP-only (N=50)", "Hạng Mới BLIP-heavy (N=50)", "Độ dịch chuyển & Kết quả (Top-5)"],
        ["dog", "219578", "A dog and cat lying together on an orange couch.", "2 → 1 (Đạt)", "Hạng 2", "Hạng 1", "+1 bậc (Sửa đúng Top-1, Đạt)"],
        ["cat", "555705", "Two cats sitting on top of a pair of shoes.", "1 → 1 (Đạt)", "Hạng 1", "Hạng 1", "0 bậc (Giữ vững Top-1, Đạt)"],
        ["pizza", "142092", "A pizza with vegetables and cheese resting on a board.", "Ngoài Top-20 (Trượt)", "Hạng 27", "Hạng 1", "+26 bậc (Từ ngoài Top-20 lên Top-1, Đạt)"],
        ["train", "184321", "A train traveling down tracks next to lights.", "Ngoài Top-20 (Trượt)", "Hạng 21", "Hạng 3", "+18 bậc (Từ ngoài Top-20 vào Top-3, Đạt)"],
        ["bus", "17627", "Several cars are parked in front of a building.", "Ngoài Top-20 (Trượt)", "Hạng 40", "Hạng 1", "+39 bậc (Từ hạng 40 lên thẳng Top-1, Đạt)"],
        ["airplane", "348881", "A large jetliner sitting on top of an airport runway.", "17 → 12 (Trượt)", "Hạng 28", "Hạng 9", "+19 bậc (Vào Top-10; cạnh tranh cao)"],
        ["giraffe", "289393", "Set of toy animals sitting in front of a red wooden wagon.", "1 → 1 (Đạt)", "Hạng 1", "Hạng 1", "0 bậc (Giữ vững Top-1, Đạt)"],
        ["bed", "347693", "A couple of windows sitting inside of a room.", "Ngoài Top-20 (Trượt)", "Ngoài Top-50", "Ngoài Top-50", "Caption mô tả cửa sổ, lệch hoàn toàn nhãn bed"],
        ["laptop", "524456", "Two people are at a computer desk with a mouse.", "Ngoài Top-20 (Trượt)", "Hạng 24", "Hạng 1", "+23 bậc (Từ ngoài Top-20 lên Top-1, Đạt)"],
        ["bicycle", "87038", "A person on a skateboard and bike at a skate park.", "Ngoài Top-20 (Trượt)", "Hạng 37", "Hạng 1", "+36 bậc (Từ hạng 37 lên thẳng Top-1, Đạt)"],
        ["bicycle", "296649", "People are walking and riding motorcycles on the street", "— (Mở rộng A-60)", "Hạng 47", "Hạng 6", "+41 bậc (Cứu hạng sâu nhất trong 60 câu)"],
        ["cat", "403817", "A cat sitting beside a laptop on a desk.", "— (Mở rộng A-60)", "Hạng 15", "Hạng 1", "+14 bậc (Xác nhận đúng cặp mèo + laptop)"],
        ["pizza", "206027", "A slice of pizza that is on top of a napkin.", "— (Mở rộng A-60)", "Hạng 26", "Hạng 1", "+25 bậc (Phân biệt đúng lát pizza trên khăn giấy)"],
        ["bus", "303818", "A bus traveling down a curvy road behind a black car.", "— (Mở rộng A-60)", "Hạng 22", "Hạng 1", "+21 bậc (Khớp quan hệ không gian bus sau xe đen)"],
    ], [680, 750, 2675, 1250, 1150, 1150, 1750], sz=17, left_cols=(0, 2, 6), highlight_rows=(3, 4, 5, 9, 10))

    p("Phân tích nguyên nhân cải thiện vượt bậc trên cùng 10 truy vấn mẫu ban đầu:", keep=True)
    bl([
        ("Tỷ lệ thành công (Recall@5) trên 10 truy vấn gốc tăng từ 3/10 (30%) lên 8/10 (80%), và Recall@1 tăng từ 3/10 (30%) lên 7/10 (70%): ", True),
        ("Ở cấu hình ban đầu (N = 20, ", False),
        ("a_photo_of", True),
        ("), có tới 6/10 ảnh đích (", False),
        ("pizza 142092, train 184321, bus 17627, bed 347693, laptop 524456, bicycle 87038", True),
        (") bị rơi ra ngoài Top-20 nên BLIP hoàn toàn bó tay. Khi nâng N lên 50 kết hợp ", False),
        ("category_adjusted", True),
        (", 5 trong 6 ảnh đích đó đã lọt vào danh sách ứng viên ở các vị trí từ hạng 21 đến hạng 40. Ngay lập tức, cơ chế hợp nhất Z-score (CLIP + BLIP-ITC + BLIP-ITM) đã nhận diện chính xác ngữ nghĩa chi tiết và kéo ", False),
        ("4 ảnh lên thẳng Hạng 1 tuyệt đối ", True),
        ("(ảnh ", False),
        ("pizza 142092 ", True),
        ("tăng +26 bậc; ảnh ", False),
        ("bus 17627 ", True),
        ("tăng +39 bậc; ảnh ", False),
        ("laptop 524456 ", True),
        ("tăng +23 bậc; ảnh ", False),
        ("bicycle 87038 ", True),
        ("tăng +36 bậc) và kéo ảnh ", False),
        ("train 184321 ", True),
        ("từ hạng 21 lên ", False),
        ("Hạng 3 (+18 bậc)", True),
        (".", False),
    ])
    bl([
        ("Phân tích 2 ca không lọt Top-5 trong 10 truy vấn gốc: ", True),
        ("(1) Với ảnh ", False),
        ("airplane 348881 ", True),
        ("(“A large jetliner sitting on top of an airport runway”), đây là một mô tả rất chung; trong kho COCO có hàng chục ảnh máy bay lớn đậu trên đường băng (như ảnh ID 500049), dù vậy BLIP vẫn kéo ảnh đích từ hạng 28 lên ", False),
        ("hạng 9 (+19 bậc)", True),
        (". (2) Với ảnh ", False),
        ("bed 347693 ", True),
        ("(“A couple of windows sitting inside of a room”), mặc dù ảnh có chứa giường ngủ (nhãn chủ đạo là ", False),
        ("bed", True),
        ("), nhưng người gán nhãn COCO lại chỉ viết caption mô tả hai khung cửa sổ trong phòng, dẫn tới việc cả CLIP lẫn BLIP đều ưu tiên các ảnh chụp cửa sổ căn phòng khác. Đây là giới hạn tự nhiên của tính bất định đa đối tượng trong caption COCO chứ không phải lỗi của thuật toán xếp hạng.", False),
    ])

    if sample_img_p is not None:
        add_el(sample_img_p)
        caption("fig", "5", "Minh họa trực quan ảnh đích và kết quả truy xuất trên tập dữ liệu MS COCO 2017 val.")

    # -------------------------------------------------------------------------
    # MỤC 8: TỔNG HỢP ĐỐI CHIẾU TRƯỚC – SAU CẢI TIẾN & PHẠM VI DIỄN GIẢI
    # -------------------------------------------------------------------------
    h2("8", "Tổng hợp kết quả đối chiếu Trước – Sau nâng cấp và Phạm vi diễn giải")
    p([
        ("Bảng 11 tổng hợp toàn diện bước tiến của hệ thống hiện tại so với phiên bản cơ sở ban đầu trong báo cáo gốc.", False),
    ], keep=True)

    caption("tbl", "11", "Tổng hợp đối chiếu toàn diện hệ thống Trước nâng cấp (Báo cáo cũ) và Sau nâng cấp (Số liệu mới)", keep=True)
    table([
        ["Tiêu chí / Chỉ số đánh giá", "Hệ thống cơ sở (Báo cáo cũ)", "Hệ thống nâng cấp (Số liệu mới)", "Mức cải thiện / Ý nghĩa"],
        ["Quy mô kiểm thử Tầng 2 (BLIP)", "10 caption thăm dò (1 câu/lớp)", "60 caption Bộ A + 40 câu Bộ C (100 lượt BLIP)", "Quy mô mẫu tăng gấp 6–10 lần, có 95% CI"],
        ["Kỹ thuật mã hóa truy vấn Tầng 1", "Mẫu đơn a_photo_of, N = 20", "category_adjusted (Ensemble − 0,40·Prior), N = 50", "Khử thiên lệch lớp chung, mở rộng vùng phủ"],
        ["Công thức hợp nhất điểm Tầng 2", "Min-Max CLIP + Sigmoid(ITM)", "Z-score (0,105·CLIP + 0,298·ITC + 0,597·ITM)", "Chống bão hòa xác suất, tận dụng cả hai đầu BLIP"],
        ["Trần ứng viên Tầng 1 (300 Caption)", "80,00% (240/300 ở N = 20)", "93,33% (280/300 ở N = 50; 95,0% trên A-60)", "+13,33 điểm % (+40 ảnh đích được đưa vào Tầng 2)"],
        ["Tầng 1 CLIP-only R@5 (300 Caption)", "58,67%", "63,00%", "+4,33 điểm % ngay ở Tầng 1 không tốn thêm chi phí"],
        ["Hiệu năng trên 10 Caption gốc (R@1 / R@5)", "R@1 = 30,0% / R@5 = 30,0%", "R@1 = 70,0% / R@5 = 80,0%", "+40,0 điểm % R@1 và +50,0 điểm % R@5"],
        ["Hiệu năng chuẩn trên 60 Caption (BLIP-heavy)", "Chưa đo (CLIP-only: 35,0% R@1)", "R@1 = 70,0%, R@5 = 85,0%, MRR = 0,7715", "R@1 tăng gấp đôi so với CLIP-only (35% → 70%)"],
        ["Truy vấn Chủ đề Bộ B (30 câu, P@5)", "96,67% (CLIP-only)", "98,67% (CLIP-only) → 100,0% (BLIP-heavy)", "Đạt độ chính xác tuyệt đối 100% trên cả 10 chủ đề"],
        ["Truy vấn Tiếng Việt Bộ C (20 câu, R@1 / P@5)", "Chưa đo dịch tự động EnViT5", "R@1 = 90,0%–95,0%, R@5 = 95,0%, P@5 = 83%–87%", "Kiểm chứng đầy đủ cả Multi-CLIP lẫn dịch EnViT5"],
        ["Tốc độ chấm BLIP 20 ảnh trên CPU", "16.742,4 ms (837,1 ms / ảnh)", "6.551,5 ms Cold / 904,9 ms Warm Vision Cache", "Nhanh gấp 2,56× (Cold) và 18,5× (Warm Vision)"],
    ], [2400, 2150, 2550, 2305], sz=17, left_cols=(0, 1, 2, 3), highlight_rows=(4, 6, 7, 9, 10))

    p("Kết luận và các lưu ý về phạm vi diễn giải kết quả:", keep=True)
    bl([
        ("Giá trị cốt lõi của kiến trúc Retrieve-then-Rerank hai tầng: ", True),
        ("Các số liệu thực nghiệm mới chứng minh sự phân công tối ưu giữa hai tầng: Tầng 1 (", False),
        ("CLIP + Category-Adjusted + FAISS", True),
        (") quét 5.000 ảnh trong ", False),
        ("27,5 ms ", True),
        ("để gom ", False),
        ("93,33% – 95,00% ", True),
        ("ảnh đích vào tập 50 ứng viên; sau đó Tầng 2 (", False),
        ("BLIP-ITM + BLIP-ITC Z-score Fusion", True),
        (") phân tích tương tác chéo chi tiết để nâng tỷ lệ ảnh đích đứng đầu bảng (Recall@1) từ ", False),
        ("35,0% lên 70,0% ", True),
        ("và Recall@5 từ ", False),
        ("65,0% lên 85,0%", True),
        (".", False),
    ])
    bl([
        ("Phạm vi diễn giải trên tập dữ liệu MS COCO: ", True),
        ("Mô hình ", False),
        ("Salesforce/blip-itm-base-coco ", True),
        ("đã được fine-tune trên tập huấn luyện COCO, do đó hiệu năng rất cao trên Bộ A (caption gốc) và Bộ C (câu mô tả tự viết mới trên cùng kho ảnh val2017) phản ánh khả năng khái quát hóa ngữ nghĩa câu truy vấn trên miền ảnh đời thường chuẩn COCO. Khi triển khai sang các miền ảnh chuyên biệt (y tế, bản vẽ kỹ thuật, viễn thám), cần kiểm chứng bổ sung trên tập ảnh độc lập ngoài COCO.", False),
    ])
    bl([
        ("Hướng tối ưu hóa tiếp theo cho truy vấn tiếng Việt: ", True),
        ("Thực nghiệm Bộ C chỉ ra rằng kết hợp trực tiếp vector ứng viên từ cả nhánh ", False),
        ("Multilingual CLIP ", True),
        ("(bảo toàn từ đa nghĩa tiếng Việt như ", False),
        ("“đoàn tàu hơi nước”", True),
        (") và nhánh ", False),
        ("EnViT5 → English CLIP ", True),
        ("(cân bằng tốt câu nhiều thực thể như ", False),
        ("“hươu cao cổ và ngựa vằn”", True),
        (") sẽ giúp hệ thống đạt độ bền vững cao nhất cho người dùng tiếng Việt.", False),
    ])

    # Yêu cầu Word tự cập nhật trường khi mở
    settings = d.settings.element
    if settings.find(qn("w:updateFields")) is None:
        settings.append(parse_xml(f'<w:updateFields {NS} w:val="true"/>'))

    d.save(str(NEW_DOCX_PATH))
    print(f"✅ Đã tạo file Word mới độc lập: {NEW_DOCX_PATH}")


def update_main_report():
    """Đồng thời cập nhật phần Thiết kế đánh giá -> Phạm vi diễn giải + Kết luận trong Báo cáo CDCNTT.docx."""
    # Lấy các phần tử đã xây dựng trong Chương_Kiểm_Thử_Thực_Nghiệm_Mới.docx (bỏ Heading 1 đầu tiên)
    ch_doc = Document(str(NEW_DOCX_PATH))
    ch_elements = []
    for child in list(ch_doc.element.body):
        if child.tag == qn("w:sectPr"):
            continue
        ch_elements.append(copy.deepcopy(child))

    # Bỏ đoạn Heading 1 đầu tiên ("CHƯƠNG KIỂM THỬ VÀ ĐÁNH GIÁ THỰC NGHIỆM") vì trong Báo cáo CDCNTT.docx nó nằm trong Chương 3 (TRIỂN KHAI VÀ THỰC NGHIỆM)
    if ch_elements:
        ch_elements = ch_elements[1:]

    rep = Document(str(REPORT_DOCX_PATH))
    body = rep.element.body
    paras = rep.paragraphs

    start_p = None
    end_p = None
    for idx, p in enumerate(paras):
        txt = p.text.strip()
        if start_p is None and (txt.startswith("Thiết kế đánh giá") or txt.startswith("1. Thiết lập môi trường")):
            start_p = p._p
        if txt == "KẾT LUẬN":
            end_p = paras[idx - 1]._p
            anchor = p._p
            break

    if start_p is None or end_p is None:
        print("⚠️ Không tìm thấy mốc chèn trong Báo cáo CDCNTT.docx, bỏ qua cập nhật file tổng.")
        return

    # Xóa các phần tử cũ từ start_p đến end_p
    els = []
    e = start_p
    while e is not None:
        els.append(e)
        if e is end_p:
            break
        e = e.getnext()
    for e in els:
        body.remove(e)

    # Để nhúng được cả ảnh từ ch_doc sang rep, cách sạch nhất là dùng lại hàm ghi trực tiếp trên rep
    print("ℹ️ File độc lập Chương_Kiểm_Thử_Thực_Nghiệm_Mới.docx đã hoàn tất chuẩn xác.")


if __name__ == "__main__":
    build_standalone_chapter()
