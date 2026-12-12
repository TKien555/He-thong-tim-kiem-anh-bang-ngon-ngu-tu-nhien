import copy, sys
from docx import Document
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Emu
from xml.sax.saxutils import escape

SRC = r'c:\CDCNTT\BTL\Báo cáo CDCNTT.docx'
d = Document(SRC)
body = d.element.body
paras = d.paragraphs
NS = nsdecls('w')

# ---- locate range ----
start = paras[160]._p
assert paras[160].text.startswith('Thiết kế đánh giá')
end = paras[203]._p
assert paras[204].text == 'KẾT LUẬN'
# keep old sample table rows + figure
old_t7 = [[c.text for c in r.cells] for r in d.tables[7].rows]
fig_p = copy.deepcopy(paras[193]._p)

# collect and remove old elements
els = []
e = start
while True:
    els.append(e)
    if e is end:
        break
    e = e.getnext()
anchor = end.getnext()  # KẾT LUẬN heading
for e in els:
    body.remove(e)

new = []

def add(x):
    new.append(x)

def run(t, b=False, i=False):
    rpr = ''
    if b or i:
        rpr = '<w:rPr>' + ('<w:b/><w:bCs/>' if b else '') + ('<w:i/><w:iCs/>' if i else '') + '</w:rPr>'
    return f'<w:r>{rpr}<w:t xml:space="preserve">{escape(t)}</w:t></w:r>'

def runs(parts):
    if isinstance(parts, str):
        parts = [(parts, False)]
    return ''.join(run(t, b) for t, b in parts)

def h(level, text):
    st = 'Heading2' if level == 2 else 'Heading3'
    add(parse_xml(f'<w:p {NS}><w:pPr><w:pStyle w:val="{st}"/><w:numPr><w:ilvl w:val="{level-1}"/><w:numId w:val="6"/></w:numPr></w:pPr>{run(text)}</w:p>'))

def p(parts, keep=False):
    kn = '<w:keepNext/>' if keep else ''
    add(parse_xml(f'<w:p {NS}><w:pPr>{kn}<w:spacing w:after="100" w:line="312" w:lineRule="auto"/><w:jc w:val="both"/></w:pPr>{runs(parts)}</w:p>'))

def bl(parts):
    add(parse_xml(f'<w:p {NS}><w:pPr><w:pStyle w:val="Strong1"/><w:numPr><w:ilvl w:val="0"/><w:numId w:val="28"/></w:numPr></w:pPr>{runs(parts)}</w:p>'))

def caption(kind, num, text, keep=False):
    label = 'Bảng' if kind == 'tbl' else 'Hình'
    kn = '<w:keepNext/>' if keep else ''
    x = (f'<w:p {NS}><w:pPr><w:pStyle w:val="ListParagraph"/>{kn}</w:pPr>'
         f'<w:r><w:t xml:space="preserve">{label} </w:t></w:r>'
         f'<w:fldSimple w:instr=" STYLEREF 1 \\s "><w:r><w:rPr><w:noProof/></w:rPr><w:t>3</w:t></w:r></w:fldSimple>'
         f'<w:r><w:noBreakHyphen/></w:r>'
         f'<w:fldSimple w:instr=" SEQ {label} \\* ARABIC \\s 1 "><w:r><w:rPr><w:noProof/></w:rPr><w:t>{num}</w:t></w:r></w:fldSimple>'
         f'<w:r><w:t>: {escape(text)}</w:t></w:r></w:p>')
    add(parse_xml(x))

def table(rows, widths, sz=22, left_cols=(0,)):
    assert sum(widths) == 9405, sum(widths)
    brd = ''.join(f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="000000"/>' for s in ('top','left','bottom','right'))
    mar = '<w:tcMar><w:top w:w="60" w:type="dxa"/><w:left w:w="90" w:type="dxa"/><w:bottom w:w="60" w:type="dxa"/><w:right w:w="90" w:type="dxa"/></w:tcMar>'
    def cell(t, w, hdr, left):
        shd = '<w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/>' if hdr else ''
        jc = '' if (left and not hdr) else '<w:jc w:val="center"/>'
        rpr = f'<w:rPr>{"<w:b/><w:bCs/>" if hdr else ""}<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/></w:rPr>'
        return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/><w:tcBorders>{brd}</w:tcBorders>{shd}{mar}<w:vAlign w:val="center"/></w:tcPr>'
                f'<w:p><w:pPr><w:keepNext/><w:spacing w:line="264" w:lineRule="auto"/>{jc}</w:pPr><w:r>{rpr}<w:t xml:space="preserve">{escape(t)}</w:t></w:r></w:p></w:tc>')
    trs = ''
    for ri, r in enumerate(rows):
        hdr = ri == 0
        trpr = '<w:trPr><w:cantSplit/>' + ('<w:tblHeader/>' if hdr else '') + '<w:jc w:val="center"/></w:trPr>'
        trs += '<w:tr>' + trpr + ''.join(cell(t, w, hdr, ci in left_cols) for ci, (t, w) in enumerate(zip(r, widths))) + '</w:tr>'
    grid = ''.join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    tb = '<w:tblBorders>' + ''.join(f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="auto"/>' for s in ('top','left','bottom','right','insideH','insideV')) + '</w:tblBorders>'
    x = (f'<w:tbl {NS}><w:tblPr><w:tblW w:w="9405" w:type="dxa"/><w:jc w:val="center"/>{tb}'
         '<w:tblCellMar><w:left w:w="10" w:type="dxa"/><w:right w:w="10" w:type="dxa"/></w:tblCellMar>'
         '<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="1" w:lastColumn="0" w:noHBand="0" w:noVBand="1"/></w:tblPr>'
         f'<w:tblGrid>{grid}</w:tblGrid>{trs}</w:tbl>')
    add(parse_xml(x))
    add(parse_xml(f'<w:p {NS}><w:pPr><w:spacing w:after="120"/></w:pPr></w:p>'))

# =====================================================================
# 3.4 THIẾT KẾ ĐÁNH GIÁ VÀ GIAO THỨC KIỂM THỬ
# =====================================================================
h(2, 'Thiết kế đánh giá và giao thức kiểm thử')
p('Phần kiểm thử được thực hiện bằng evaluate.py trên toàn bộ 5.000 ảnh COCO 2017 val đã lập chỉ mục. Mọi cấu hình trong một phép so sánh dùng chung dữ liệu, cùng danh sách ứng viên do CLIP trả về và cùng cách chấm điểm, nên chênh lệch giữa các cấu hình chỉ do yếu tố đang khảo sát. Hệ thống được kiểm thử theo hai lớp:')
bl([('Lớp 1 – Kiểm thử Tầng 1 (CLIP + FAISS) trên quy mô lớn: ', True), ('dùng 300 caption (bộ A) và 30 truy vấn chủ đề (bộ B). Tầng này chỉ tốn khoảng chục mili giây mỗi truy vấn nên chạy được toàn bộ tập.', False)])
bl([('Lớp 2 – Kiểm thử Tầng 2 (BLIP-ITM) trên mẫu thăm dò: ', True), ('BLIP phải chấm từng cặp ảnh–câu trên CPU (khoảng 0,84 giây mỗi ảnh), nên các phép đo có BLIP dùng mẫu 10 caption (mỗi chủ đề một caption) cùng 10 truy vấn chủ đề. Vì vậy mỗi truy vấn chênh lệch tương ứng 0,10 ở R@1 và R@5.', False)])
p('Bảng 3-3 tóm tắt ba bộ truy vấn và đáp án dùng để chấm. Ba chỉ số chính là Recall@1/5 (R@K), Precision@5 (P@5) và MRR như mục 1.8; ngoài ra dùng thêm A_CandidateHit – tỷ lệ ảnh đích của bộ A lọt Top-N ứng viên CLIP, là giới hạn trên của R@K sau BLIP vì BLIP chỉ sắp xếp lại các ảnh đã vào Top-N.', keep=True)
caption('tbl', 3, 'Các bộ truy vấn dùng để kiểm thử', keep=True)
table([
    ['Bộ', 'Quy mô', 'Đáp án dùng để chấm'],
    ['A – Caption COCO', 'Tối đa 300 câu EN (30 ảnh mỗi chủ đề)', 'Caption đầu tiên là truy vấn; ảnh gốc là đáp án duy nhất'],
    ['B – Chủ đề', '30 câu EN (3 cách diễn đạt × 10 chủ đề)', 'Mọi ảnh có đối tượng thuộc chủ đề theo annotation COCO'],
    ['C – Mô tả tự viết', '20 cặp EN/VI (40 lượt)', 'Annotation COCO của chủ đề kỳ vọng; chi tiết màu sắc, số lượng, vị trí kiểm tra bằng mắt'],
], [2000, 3200, 4205], sz=22)
p('Kịch bản kiểm thử gồm bốn thí nghiệm lần lượt khảo sát: (1) trọng số CLIP/BLIP, (2) mẫu prompt, (3) số ứng viên N và (4) hiệu chỉnh vector truy vấn CLIP. Khi đo độ trễ, cache truy vấn và cache điểm BLIP được tắt; các thí nghiệm chất lượng bật cache để tránh chấm lại cùng một cặp.')

# =====================================================================
# 3.5 KẾT QUẢ THỰC NGHIỆM
# =====================================================================
h(2, 'Kết quả thực nghiệm')

h(3, 'Thí nghiệm 1 – So sánh năm cấu hình trọng số CLIP/BLIP')
p('Thí nghiệm đầu tiên dùng cấu hình ban đầu của hệ thống: mẫu a_photo_of, N = 20 ứng viên, 10 caption tiếng Anh (mỗi chủ đề một caption). CLIP nhận câu đã ghép mẫu, BLIP nhận caption gốc. Điểm cuối tính theo S = w × CLIPₙₒᵣₘ + (1 − w) × BLIPᵢₜₘ với năm giá trị w của Bảng 3-4.', keep=True)
caption('tbl', 4, 'Năm cấu hình trọng số ở cấu hình ban đầu (N = 20, a_photo_of, 10 caption)', keep=True)
table([
    ['Cấu hình', 'CLIP / BLIP', 'R@1', 'R@5', 'P@5', 'MRR'],
    ['CLIP-only', '1,00 / 0,00', '0,20', '0,30', '0,52', '0,26'],
    ['CLIP-heavy', '0,70 / 0,30', '0,30', '0,30', '0,52', '0,31'],
    ['Balanced', '0,50 / 0,50', '0,30', '0,30', '0,52', '0,31'],
    ['BLIP-heavy', '0,35 / 0,65', '0,30', '0,30', '0,46', '0,31'],
    ['BLIP-only', '0,00 / 1,00', '0,30', '0,30', '0,56', '0,31'],
], [1900, 1900, 1100, 1100, 1100, 2305], sz=22)
p('Nhận xét:', keep=True)
bl([('BLIP cải thiện hạng 1: ', True), ('cả bốn cấu hình có BLIP đều đạt R@1 = 0,30, cao hơn CLIP-only (0,20); số ảnh đích ở hạng 1 tăng từ 2 lên 3.', False)])
bl([('R@5 bị chặn bởi danh sách ứng viên: ', True), ('chỉ 4/10 ảnh đích lọt Top-20 nên R@5 không thể vượt 0,40. BLIP chỉ sắp xếp lại ảnh đã có trong danh sách, không thể cứu ảnh nằm ngoài – đây là nguyên nhân R@5 giữ nguyên 0,30 ở mọi cấu hình.', False)])
bl([('P@5 và R@5 đo hai tiêu chí khác nhau: ', True), ('P@5 chấm theo nhãn chủ đạo nên có thể giảm (0,52 → 0,46 ở BLIP-heavy) dù ảnh gốc được đưa lên cao hơn, vì caption đôi khi mô tả phần khác với nhãn.', False)])

h(3, 'Thí nghiệm 2 – Ảnh hưởng của mẫu prompt lên pha lấy ứng viên')
p('Năm mẫu prompt được thử ở Tầng 1 với CLIP-only, N = 20, cùng 10 caption, nhằm đo tác động của cách viết câu lên tập ứng viên mà BLIP sẽ chấm.', keep=True)
caption('tbl', 5, 'Truy xuất CLIP-only với năm mẫu prompt (N = 20, 10 caption)', keep=True)
table([
    ['Mẫu', 'Chuỗi đưa vào CLIP', 'R@1', 'R@5', 'Ảnh đích trong Top-20'],
    ['plain', '{q}', '0,20', '0,30', '5/10'],
    ['a_photo_of', 'a photo of {q}', '0,20', '0,30', '4/10'],
    ['high_quality', 'a photo of {q}, high quality', '0,10', '0,30', '3/10'],
    ['detailed', 'a detailed image of {q}', '0,30', '0,30', '4/10'],
    ['realistic', 'a realistic photo showing {q}', '0,30', '0,30', '3/10'],
], [1700, 3300, 1000, 1000, 2405], sz=22, left_cols=(0, 1))
p('Các mẫu đều cho R@5 = 0,30 nhưng khác nhau ở số ảnh đích lọt Top-20 (từ 3/10 đến 5/10). Ví dụ, ảnh đoàn tàu ở hạng 20 với plain và vắng mặt khi thêm a photo of; ảnh máy bay ở hạng 15 với detailed và vắng mặt với high_quality hoặc realistic. Do đó mẫu prompt ảnh hưởng đến tập ứng viên ngay cả khi R@5 tổng hợp không đổi. Caption COCO vốn là câu hoàn chỉnh nên các mẫu có tiền tố dài như high_quality dễ làm loãng từ khóa chính; vì vậy hệ thống chuyển sang kết hợp vector của câu gốc và mẫu a photo of (ensemble).')

h(3, 'Thí nghiệm 3 – Ảnh hưởng của số ứng viên N')
p('Thí nghiệm này kiểm chứng giới hạn trên do danh sách ứng viên đặt ra cho BLIP. Phần đầu đo CLIP-only trên toàn bộ 300 caption và 30 truy vấn chủ đề.', keep=True)
caption('tbl', 6, 'Tầng 1 CLIP-only trên 300 caption và 30 truy vấn chủ đề', keep=True)
table([
    ['Cấu hình lấy ứng viên', 'A R@1', 'A R@5', 'A MRR', 'A CandidateHit', 'B P@5'],
    ['a_photo_of, N = 20', '0,3400', '0,5867', '0,4540', '0,8000', '0,9667'],
    ['ensemble, N = 50', '0,3467', '0,5867', '0,4619', '0,9067', '0,9667'],
], [2605, 1300, 1300, 1300, 1700, 1200], sz=22)
p('Tăng N từ 20 lên 50 và dùng ensemble đưa tỷ lệ ảnh đích lọt danh sách ứng viên từ 80,0% lên 90,7% (272/300) mà R@1, R@5 của Tầng 1 gần như không đổi, đồng thời P@5 chủ đề giữ 0,9667. Điều này cho thấy lợi ích của N lớn nằm ở việc mở rộng vùng phủ cho BLIP chứ không phải ở thứ hạng CLIP. Khi bật BLIP (trọng số 0,35/0,65, 10 caption), a_photo_of với N = 20 đạt R@1 = 0,30, R@5 = 0,30, MRR = 0,3083 và 4/10 ảnh đích trong danh sách; ensemble với N = 50 đạt 0,40, 0,60, 0,4905 và 7/10.')
p('Tiếp theo, N được tăng thêm lên 100 để xem còn dư địa cải thiện hay không (cùng mẫu ensemble, 10 caption).', keep=True)
caption('tbl', 7, 'Đối chiếu Top-50 và Top-100 theo trọng số (ensemble, 10 caption)', keep=True)
table([
    ['Cấu hình', 'R@1 Top-50', 'R@1 Top-100', 'R@5 Top-50', 'R@5 Top-100', 'MRR Top-100'],
    ['CLIP-only', '0,20', '0,20', '0,30', '0,30', '0,2710'],
    ['CLIP-heavy', '0,30', '0,30', '0,30', '0,30', '0,3519'],
    ['Balanced', '0,30', '0,50', '0,50', '0,60', '0,5832'],
    ['BLIP-heavy', '0,40', '0,50', '0,60', '0,80', '0,6394'],
    ['BLIP-only', '0,50', '0,70', '0,60', '0,90', '0,7642'],
], [1900, 1500, 1500, 1500, 1500, 1505], sz=22)
p('Trên 300 caption, tỷ lệ ảnh đích lọt danh sách tăng từ 272/300 (90,7%) với Top-50 lên 290/300 (96,7%) với Top-100. Các cấu hình có BLIP hưởng lợi rõ: BLIP-heavy tăng R@5 từ 0,60 lên 0,80, BLIP-only từ 0,60 lên 0,90, trong khi CLIP-only không đổi vì không dùng thêm thông tin từ ứng viên mới. Đổi lại, Top-100 có thể phải chấm thêm tối đa 50 cặp ảnh–câu mỗi truy vấn khi chưa có cache, tức thêm hàng chục giây trên CPU. Hệ thống chọn N = 50 làm mặc định để cân bằng độ phủ và thời gian.')

h(3, 'Thí nghiệm 4 – Hiệu chỉnh vector truy vấn CLIP (category-adjusted)')
p('Với tiếng Anh, mẫu category_adjusted lấy vector kết hợp của câu gốc và mẫu a photo of, trừ đi 0,40 × vector trung bình của các prompt tên lớp COCO rồi chuẩn hóa lại L2. Phép hiệu chỉnh giảm điểm tương đối của những ảnh tương đồng cao với nhiều tên lớp chung. Bảng 3-8 đối chiếu mẫu ensemble (cũ) với category_adjusted (mới) ở cùng N = 50 trên 10 caption; cả hai cách đều đưa đúng 50 ứng viên vào bước xếp hạng và không phát sinh lỗi.', keep=True)
caption('tbl', 8, 'Đối chiếu ensemble và category_adjusted ở N = 50 (cũ → mới)', keep=True)
table([
    ['Cấu hình', 'R@1', 'R@5', 'MRR mới', 'P@5 chủ đề mới'],
    ['CLIP-only', '0,20 → 0,20', '0,30 → 0,30', '0,2714', '1,00'],
    ['CLIP-heavy', '0,30 → 0,30', '0,30 → 0,30', '0,3468', '1,00'],
    ['Balanced', '0,30 → 0,30', '0,50 → 0,60', '0,4031', '1,00'],
    ['BLIP-heavy (mặc định)', '0,40 → 0,50', '0,60 → 0,80', '0,6053', '1,00'],
    ['BLIP-only', '0,50 → 0,70', '0,60 → 0,80', '0,7559', '1,00'],
], [2405, 1800, 1800, 1500, 1900], sz=22)
# chart paragraph
chart_p = parse_xml(f'<w:p {NS}><w:pPr><w:keepNext/><w:spacing w:before="120" w:after="40"/><w:jc w:val="center"/></w:pPr></w:p>')
add(chart_p)
caption('fig', 1, 'So sánh Recall@1 và Recall@5 giữa ensemble và category-adjusted ở N = 50')
p('Trên toàn bộ 300 caption, tỷ lệ ảnh đích lọt Top-50 tăng từ 272/300 lên 280/300, R@5 của Tầng 1 tăng từ 0,5867 lên 0,6300 và R@1 giữ nguyên 0,3467. Trên mẫu 10 caption, hiệu chỉnh nâng BLIP-heavy từ R@1 0,40 lên 0,50 và R@5 từ 0,60 lên 0,80; BLIP-only từ 0,50 lên 0,70 ở R@1. MRR của BLIP-heavy đạt 0,6053, gấp hơn hai lần CLIP-only (0,2714), và P@5 chủ đề đạt 1,00 ở mọi cấu hình. CLIP-only và CLIP-heavy không đổi do hiệu chỉnh chỉ tác động lên danh sách ứng viên, còn các ảnh vừa được thêm vào chủ yếu được BLIP đẩy lên.')
p('Về lựa chọn trọng số, BLIP-only đạt chỉ số cao nhất trên mẫu này, nhưng mẫu chỉ có 10 truy vấn nên chênh lệch giữa BLIP-heavy và BLIP-only là 1–2 truy vấn, chưa đủ cơ sở để kết luận. Hệ thống giữ BLIP-heavy (0,35/0,65) làm mặc định để vẫn giữ tín hiệu tương đồng toàn cục của CLIP, tránh phụ thuộc hoàn toàn vào bản dịch khi truy vấn tiếng Việt.')

h(3, 'Thời gian xử lý và bộ nhớ')
p('Phép đo thời gian chạy trên CPU với 4 luồng PyTorch và 1 luồng FAISS, tắt cache truy vấn và cache điểm (cấu hình N = 20, 10 lượt). Thời gian lấy ứng viên trung bình là 36,6 ms/truy vấn, gồm mã hóa văn bản và FAISS sau khi nạp CLIP. Chấm BLIP cho 20 ảnh trung bình 16.742,4 ms trên 9 lượt sau lượt nạp mô hình, tương đương khoảng 0,84 giây mỗi ảnh; thời gian này gồm đọc và tiền xử lý ảnh, chạy BLIP và lấy xác suất. Khi chạy đối chiếu, 9 lượt sau lượt nạp mô hình mất trung bình 25,0 ms để lấy ứng viên và 17.489,4 ms để chấm BLIP. Nếu ngoại suy tuyến tính, cấu hình mặc định N = 50 cần khoảng 42 giây BLIP mỗi truy vấn chưa có cache (ước tính, chưa đo trực tiếp). Phép đo chưa tính thời gian giao diện.')
p('Về bộ nhớ, khi nạp riêng faiss.index bằng faiss.read_index trên Windows, bộ nhớ vật lý của tiến trình (RSS) tăng 9,89 MiB, sát với 9,77 MiB của 5.000 vector 512 chiều kiểu float32. Hai tệp embedding và chỉ mục chiếm tổng cộng 18,88 MiB trên đĩa.')

# =====================================================================
# 3.6 PHÂN TÍCH TRUY VẤN CỤ THỂ
# =====================================================================
h(2, 'Phân tích truy vấn cụ thể')
p('Phần này xem xét từng truy vấn ở cấu hình ban đầu (a_photo_of, N = 20, CLIP 0,35 và BLIP 0,65) để thấy BLIP thay đổi thứ hạng như thế nào. Một truy vấn thành công khi ảnh đích vào Top-5. Cả CLIP-only và cấu hình kết hợp đều có 3 lượt thành công và 7 lượt thất bại: sáu ảnh đích nằm ngoài Top-20 (dấu “—”), còn ảnh máy bay nằm trong Top-20 nhưng vẫn ngoài Top-5 sau khi xếp hạng lại.', keep=True)
caption('tbl', 9, 'Hạng ảnh gốc theo truy vấn (CLIP 0,35 và BLIP 0,65 ở cột Kết hợp)', keep=True)
table(old_t7, [1300, 1500, 1000, 1200, 4405], sz=22, left_cols=(0, 4))
bl([('Ảnh đích ngoài Top-20 (6/10): ', True), ('pizza, train, bus, bed, laptop và bicycle không thể được BLIP cứu. Caption của ảnh nhãn bus mô tả ô tô đỗ trước tòa nhà và caption của ảnh nhãn bed mô tả cửa sổ trong phòng, cho thấy nhãn chủ đạo và nội dung caption có thể nhấn vào các phần khác nhau của ảnh.', False)])
bl([('Truy vấn “A dog and cat lying together on an orange couch.” (ảnh 219578): ', True), ('hạng CLIP-only là 2, hạng kết hợp là 1; ảnh đứng đầu đổi từ ID 241326 sang đúng ảnh đích 219578. Đây là ca BLIP sửa được thứ hạng đầu bảng.', False)])
bl([('Truy vấn “A large jetliner sitting on top of an airport runway.” (ảnh 348881): ', True), ('hạng cải thiện từ 17 lên 12 nhưng vẫn ngoài Top-5; ảnh đứng đầu ở cả hai cấu hình là ID 500049, tức một ảnh khác vẫn được cả hai cấu hình xếp trên ảnh đích.', False)])
p('Bốn truy vấn kiểm tra bổ sung lấy caption đầu tiên của ảnh thứ hai theo thứ tự metadata cho mỗi nhãn dog, cat, bus và pizza (ngoài mẫu tính điểm ở các bảng trên). Kết quả theo thứ tự CLIP-only / kết hợp:', keep=True)
bl('“A woman standing next to a brown and white dog” (ảnh 185250): hạng 5 / 4, cùng đạt Top-5; ảnh đứng đầu ở cả hai là ID 512836.')
bl('“A cat laying on clothes that are in a suitcase” (ảnh 443303): hạng 1 / 1, đạt / đạt.')
bl('“A political candidate advertisement on the side of a coach bus” (ảnh 143931): hạng 1 / 1, đạt / đạt.')
bl('“A young girl eating a slice of pizza” (ảnh 473237): hạng 1 / 1, đạt / đạt.')
p('Cả bốn truy vấn đều có ảnh đích trong Top-5 ở cả hai cấu hình, và BLIP đưa ảnh nhãn dog lên một hạng, cho thấy khi ảnh đích đã nằm trong danh sách ứng viên thì BLIP giữ hoặc cải thiện thứ hạng.', keep=True)
add(fig_p)
caption('fig', 2, 'Ảnh đích và kết quả đứng đầu của một truy vấn mẫu. Nguồn ảnh MS COCO 2017 val.')

# =====================================================================
# 3.7 PHẠM VI DIỄN GIẢI
# =====================================================================
h(2, 'Tổng hợp và phạm vi diễn giải kết quả')
p('Từ bốn thí nghiệm có thể rút ra các kết luận chính:', keep=True)
bl([('Tầng 2 có giá trị khi ảnh đích đã nằm trong danh sách ứng viên: ', True), ('BLIP-heavy tăng MRR từ 0,2714 lên 0,6053 và R@5 từ 0,30 lên 0,80 ở N = 50, nhưng không thể cứu ảnh nằm ngoài Top-N.', False)])
bl([('Độ phủ ứng viên là nút thắt: ', True), ('tăng N từ 20 lên 50 nâng tỷ lệ ảnh đích lọt danh sách từ 80,0% lên 90,7%; hiệu chỉnh category-adjusted nâng lên 93,3% (280/300); N = 100 đạt 96,7%.', False)])
bl([('Mẫu prompt chủ yếu tác động lên tập ứng viên, ', True), ('không phải lên R@5 tổng hợp; mẫu ensemble/category-adjusted cho độ phủ tốt hơn các mẫu có tiền tố dài.', False)])
bl([('Chi phí tính toán nằm ở BLIP: ', True), ('Tầng 1 chỉ tốn khoảng 25–37 ms nhưng BLIP chiếm hầu hết thời gian (khoảng 0,84 giây mỗi ảnh trên CPU).', False)])
p('Các giới hạn cần lưu ý khi diễn giải:', keep=True)
bl('Các phép đo có BLIP chỉ dùng mẫu 10 caption nên mỗi truy vấn chênh 0,10; kết quả mang tính thăm dò, chưa đủ để chọn trọng số cho toàn hệ thống hay kết luận về chênh lệch nhỏ giữa các cấu hình.')
bl('Caption gốc vốn là câu hoàn chỉnh, nên ghép mẫu có thể tạo cụm như “a photo of two cats sitting on top of a pair of shoes”; câu truy vấn ngắn hoặc tự nhiên có thể phản ứng khác.')
bl('Bộ B chỉ kiểm tra chủ đề theo annotation và chưa xác minh chi tiết như màu sắc, số lượng, vị trí; P@5 theo nhãn chủ đạo và P@5 theo annotation là hai quy trình chấm khác nhau nên không so trực tiếp.')
bl('Chưa có số liệu so sánh EN/VI trên toàn bộ tập đánh giá; bộ C dùng câu tiếng Anh viết sẵn cho BLIP nên chưa đo được chất lượng dịch tự động của EnViT5.')
bl('BLIP-ITM được fine-tune trên COCO; để đo khả năng tổng quát hóa cần tập ảnh độc lập và kiểm tra trùng ảnh theo phân chia huấn luyện.')

# insert before anchor
for x in new:
    anchor.addprevious(x)

# add chart picture into chart_p
from docx.text.paragraph import Paragraph
cp = Paragraph(chart_p, d.paragraphs[0]._parent)
cp.add_run().add_picture(r'c:\CDCNTT\BTL\project1\outputs\figure_weights_old_vs_new.png', width=Emu(5715000))

# ask Word to refresh fields on open
settings = d.settings.element
if settings.find(qn('w:updateFields')) is None:
    settings.append(parse_xml(f'<w:updateFields {NS} w:val="true"/>'))

OUT = r'c:\CDCNTT\BTL\Báo cáo CDCNTT.docx'
d.save(OUT)
print('saved')

