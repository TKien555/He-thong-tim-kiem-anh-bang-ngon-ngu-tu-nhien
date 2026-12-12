# Project 1 — Tìm kiếm ảnh COCO bằng ngôn ngữ tự nhiên

Người dùng nhập một mô tả tiếng Anh hoặc tiếng Việt, chẳng hạn *một con chó đang chạy trên cỏ*, rồi nhận danh sách ảnh COCO phù hợp. Hệ thống dùng **CLIP và FAISS** để lấy ứng viên từ 5.000 ảnh, sau đó có thể dùng **BLIP-ITM** để chấm lại từng cặp ảnh và câu truy vấn. Giao diện Gradio còn hỗ trợ tìm bằng ảnh, tìm kết hợp ảnh với văn bản và so sánh kết quả EN/VI.

## 1. Kiến trúc tổng thể

~~~mermaid
flowchart TD
    A["COCO val2017 và annotations"] --> B["data.py · tạo metadata"]
    A --> C["indexing.py · CLIP mã hóa ảnh"]
    C --> D["FAISS IndexFlatIP · 5.000 vector"]
    Q["Câu truy vấn EN/VI hoặc ảnh"] --> E["search.py · tạo vector truy vấn"]
    E --> F["Tìm Top-N theo độ tương đồng"]
    D --> F
    B --> F
    Q --> T["Câu tiếng Anh gốc, nhập tay hoặc dịch bằng EnViT5"]
    F --> G["BLIP-ITM chấm lại ứng viên khi được bật"]
    T --> G
    G --> H["Kết hợp điểm và trả Top-K"]
    F -->|"CLIP-only hoặc tìm bằng ảnh"| H
    H --> I["app.py · gallery, điểm, hạng và thời gian"]
    H --> J["evaluate.py · đo chất lượng và độ trễ"]
~~~

| Giai đoạn | Việc thực hiện | Chỉ số cần theo dõi |
|---|---|---|
| Chuẩn bị trước | Ghép ảnh, caption và nhãn. Mã hóa ảnh và dựng chỉ mục một lần để dùng lại. | Số ảnh, phân bố nhãn, chiều vector, dung lượng tệp |
| Xử lý truy vấn | Mã hóa đầu vào, chọn Top-N, xếp hạng và trả Top-K. | N, K, tỷ lệ ảnh đích lọt Top-N, thời gian từng công đoạn |
| Đánh giá | So kết quả với ảnh đích hoặc nhãn kỳ vọng. | Recall@1/5, Precision@5, MRR, độ trễ |

## 2. Dữ liệu và lập chỉ mục

### Bảng thông số dùng khi báo cáo

| Bước | Thông số trong mã nguồn | Ý nghĩa thực tế |
|---|---|---|
| Chuẩn bị dữ liệu | `NUM_IMAGES = 5000`, tối đa 5 caption/ảnh, 10 chủ đề + `other` | Đơn vị lập chỉ mục là một ảnh. Caption dùng làm metadata và tạo truy vấn đánh giá. |
| Mã hóa ảnh | `IMAGE_BATCH_SIZE = 32`, vector `float32` 512 chiều, chuẩn hóa L2 | Mỗi lô xử lý 32 ảnh để tạo tối đa 32 vector. Tăng batch thường cần thêm bộ nhớ. |
| Mã hóa câu | `DEFAULT_TEMPLATE = category_adjusted`, `CLIP_CATEGORY_PRIOR_WEIGHT = 0.40` | Câu gốc và mẫu `a photo of {q}` đóng góp ngang nhau. Hệ số 0,40 chỉ áp dụng cho bước hiệu chỉnh tiếng Anh. |
| Lấy ứng viên | `CANDIDATE_N = 50`, cosine qua FAISS `IndexFlatIP` | FAISS so với toàn kho và giữ 50 ảnh có điểm cao nhất mặc định. Nếu K lớn hơn N thì mã nâng số ứng viên lên ít nhất K, trong giới hạn số ảnh. |
| Dịch câu khi cần | EnViT5, tối đa 512 token đầu vào và 256 token sinh mới | Dịch câu VI sang EN để BLIP chấm khi chưa có bản EN nhập tay. Giới hạn token là cắt ngắn đầu vào của mô hình dịch. |
| Xếp lại ứng viên | Lô tối đa 8 ảnh mới khi mã hóa ảnh BLIP, `DEFAULT_CLIP_WEIGHT = 0.35` | ITM và ITC được tính cho các cặp chưa có cache. Giá trị 0,35 là đầu vào cho công thức phối hợp điểm ở bước 4. |
| Truy vấn ảnh + văn bản | `alpha = 0.5` mặc định, từ 0 đến 1 | Điều chỉnh tỷ trọng văn bản trong vector hỗn hợp ở bước lấy ứng viên. |
| Trả kết quả và đánh giá | `TOP_K_DEFAULT = 5`, `EVAL_TOP_K = 5` | Giao diện hiển thị 5 ảnh mặc định. Đánh giá theo dõi R@1, R@5, P@5, MRR, CandidateHit và độ trễ. |

### Fixed chunking và cách chia lô trong đồ án

Fixed chunking chia văn bản dài thành các đoạn có kích thước cố định. Ví dụ, `chunk_size = 100 token` và `overlap = 20 token` cho bước trượt `100 − 20 = 80 token`. Ba đoạn đầu lần lượt chứa token **1–100**, **81–180** và **161–260**, nếu văn bản đủ dài. Phần lặp giữ ngữ cảnh quanh ranh giới đoạn. Overlap lớn hơn làm tăng số đoạn cần lưu và tìm kiếm.

Hai giá trị trên là ví dụ minh họa. Trong đồ án COCO, mỗi ảnh tạo một vector và mỗi mẫu prompt mã hóa câu truy vấn nguyên khối, theo giới hạn đầu vào của mô hình. Vì vậy `chunk_size` và `overlap` không áp dụng cho chỉ mục ảnh. `IMAGE_BATCH_SIZE = 32` điều khiển số ảnh xử lý cùng lượt, chẳng hạn lô đầu gồm ảnh 1–32 và lô kế tiếp gồm ảnh 33–64.

**Bước 1 — Chuẩn bị dữ liệu** ([data.py](data.py)). Chương trình ghép `instances_val2017.json` và `captions_val2017.json` theo `image_id`. Mỗi ảnh giữ tối đa 5 caption. Trong 10 chủ đề, nhãn được chọn theo tổng diện tích annotation lớn nhất của từng chủ đề trên ảnh. Ảnh không có annotation thuộc 10 chủ đề nhận nhãn `other`. File `outputs/metadata.csv` nối vị trí vector với ID, tên tệp, đường dẫn, nhãn và caption của ảnh.

| Nhãn | Số ảnh | Nhãn | Số ảnh |
|---|---:|---|---:|
| dog | 152 | cat | 148 |
| pizza | 151 | train | 154 |
| bus | 180 | airplane | 96 |
| giraffe | 101 | bed | 136 |
| laptop | 148 | bicycle | 120 |
| other | 3.614 | **Tổng** | **5.000** |

Nhóm `other` chiếm **72,28%** kho ảnh. Một ảnh có thể chứa nhiều đối tượng nhưng chỉ có một nhãn đại diện, nên đánh giá theo nhãn có thể bỏ sót ảnh phù hợp với truy vấn.

**Bước 2 — Mã hóa ảnh và lập chỉ mục** ([indexing.py](indexing.py)). CLIP ViT-B/32 đưa ảnh và văn bản vào cùng không gian vector, nơi ảnh và mô tả phù hợp có thể nằm gần nhau. Chương trình đọc ảnh RGB theo lô 32, tạo vector `float32` **512 chiều** và chuẩn hóa L2 để độ dài vector xấp xỉ 1. FAISS `IndexFlatIP` tính tích vô hướng với tất cả vector trong kho. Với vector đã chuẩn hóa, tích vô hướng bằng độ tương đồng cosine. Thứ tự vector trong chỉ mục tương ứng với thứ tự dòng metadata.

| Tệp | Nội dung đã kiểm tra | Dung lượng trên đĩa |
|---|---|---:|
| `outputs/embeddings.npz` | Ma trận 5.000 × 512, đường dẫn ảnh và ID mô hình | 9,11 MiB |
| `outputs/faiss.index` | Chỉ mục `IndexFlatIP` chứa 5.000 vector 512 chiều | 9,77 MiB |
| **Tổng hai tệp** | Chỉ số `index_MB` trong script dùng phép chia theo MiB | **18,88 MiB** |

## 3. Từ truy vấn đến kết quả

**Bước 3 — Mã hóa truy vấn và lấy Top-N** ([search.py](search.py)). Tiếng Anh dùng encoder CLIP ViT-B/32, còn tiếng Việt dùng `clip-ViT-B-32-multilingual-v1`. Mẫu mặc định `category_adjusted` bắt đầu từ vector kết hợp câu gốc và mẫu `a photo of {q}`. Với tiếng Anh, hệ thống trừ `0,40 × vector trung bình` của các prompt tên lớp COCO rồi chuẩn hóa lại L2. Phép hiệu chỉnh giảm điểm tương đối của những ảnh có độ tương đồng cao với nhiều tên lớp chung. Vector trung bình chỉ dựa trên tên lớp, không cần nhãn của từng ảnh. Với tiếng Việt, hệ thống dùng vector kết hợp. FAISS dùng lại chỉ mục ảnh hiện có và lấy **50 ứng viên** theo mặc định để trả **5 kết quả**. Điểm cosine và thứ hạng ở bước này được lưu trong `clip_score` và `clip_rank`.

**Bước 4 — Xếp hạng lại bằng BLIP** ([search.py](search.py), [translation.py](translation.py)). Mô hình `Salesforce/blip-itm-base-coco` cho hai tín hiệu trên mỗi cặp ảnh và câu tiếng Anh. **ITM** (Image–Text Matching) dùng chênh lệch logit giữa lớp khớp và lớp không khớp sau khi cho bộ mã hóa văn bản xem đặc trưng ảnh. **ITC** (Image–Text Contrastive) đo cosine giữa hai vector ảnh và văn bản do BLIP tạo. Cột `blip_score` hiển thị xác suất khớp từ logit ITM. Với truy vấn VI, hệ thống lấy ứng viên theo câu tiếng Việt, rồi chấm BLIP theo câu tiếng Anh nhập tay hoặc do EnViT5 dịch. Khi thiếu câu tiếng Anh, hệ thống giữ thứ tự CLIP.

~~~text
z(x) = (x - trung_bình) / (độ_lệch_chuẩn + 1e-8)
a = 0.30 × clip_weight
final_score = a × z(CLIP) + (1 - a)/3 × z(ITC) + 2 × (1 - a)/3 × z(ITM)
rank_change = clip_rank - final_rank
~~~

Chương trình tính z-score theo từng tín hiệu trên **danh sách ứng viên của truy vấn**. Mặc định `clip_weight = 0,35` cho trọng số thực tế **10,5% CLIP, 29,83% ITC và 59,67% ITM**. Ví dụ, một ảnh có z-score CLIP = 0, ITC = 1 và ITM = 2 sẽ được điểm cuối xấp xỉ **1,49**. Điểm này dùng để sắp thứ tự và có thể nằm ngoài khoảng 0–1. Chế độ CLIP-only sắp theo điểm CLIP chuẩn hóa min–max. `rank_change = +3` nghĩa là ảnh lên ba hạng, ví dụ từ hạng 5 lên hạng 2. BLIP chỉ chấm ảnh đã vào Top-N, nên CandidateHit là giới hạn trên của Recall@K trên bộ có một ảnh đích cho mỗi câu.

**Bước 5 — Hiển thị kết quả** ([app.py](app.py)). Gradio hiển thị ảnh, nhãn, caption, điểm, hạng và thời gian. Bốn tab phục vụ các tình huống sau.

| Tab | Cách hoạt động |
|---|---|
| Text Search | Truy vấn EN hoặc VI, chọn template, trọng số, N và K. |
| So sánh EN ↔ VI | Chạy hai truy vấn cạnh nhau. Nếu thiếu một câu, EnViT5 thử dịch từ câu còn lại. |
| Image-to-Image | Mã hóa ảnh tải lên bằng CLIP và xếp theo cosine. |
| Hybrid Search | Chuẩn hóa vector `alpha × vector_text + (1 − alpha) × vector_image` trước khi tìm ứng viên. `alpha = 0` lấy ứng viên theo ảnh, `alpha = 1` theo văn bản. BLIP có thể chạy nếu có câu văn bản và cấu hình bật xếp hạng lại. |

`alpha` điều tiết ảnh và văn bản ở bước lấy ứng viên. `clip_weight` điều tiết tỷ trọng CLIP trong công thức xếp hạng cuối. Giá trị 1 kích hoạt CLIP-only. Giá trị 0 vẫn lấy ứng viên bằng CLIP rồi xếp lại bằng ITC và ITM.

## 4. Bộ truy vấn và cách đọc chỉ số

[evaluate.py](evaluate.py) tạo bộ truy vấn từ metadata và các danh sách câu trong mã. [queries.csv](queries.csv) lưu truy vấn mẫu để tham khảo.

| Bộ | Quy mô | Đáp án dùng để chấm |
|---|---:|---|
| A — Caption COCO | Tối đa 300 câu EN, tối đa 30 ảnh mỗi chủ đề | Caption đầu tiên là truy vấn, ID ảnh gốc là đáp án duy nhất. |
| B — Chủ đề | 30 câu EN, 3 cách diễn đạt × 10 chủ đề | Ảnh có ít nhất một đối tượng thuộc chủ đề theo annotation COCO, kể cả khi đối tượng thuộc nhãn phụ. |
| C — Mô tả tự viết | 20 cặp EN/VI, tổng 40 lượt | Annotation COCO của chủ đề kỳ vọng. Bỏ qua câu thiếu chủ đề có thể chấm. Các chi tiết như màu sắc, số lượng và vị trí cần xem ảnh để kiểm tra. Phiên bản VI dùng câu EN soạn sẵn để BLIP chấm. |

| Chỉ số | Ý nghĩa trong dự án |
|---|---|
| **Recall@1 / Recall@5** (R@1 / R@5) | Tỷ lệ câu có ít nhất một ảnh đúng ở hạng 1 / trong Top-5. Với nhiều ảnh đúng như bộ B, phép tính này là Hit@K. |
| **Precision@5** (P@5) | Trung bình số ảnh thuộc tập đáp án của truy vấn trong Top-5 chia cho 5. |
| **A_CandidateHit** | Tỷ lệ ảnh đích của bộ A lọt Top-N ứng viên CLIP. Đây là giới hạn trên của R@1 và R@5 sau BLIP. |
| **MRR** | Trung bình của `1 / hạng ảnh đúng đầu tiên` trong toàn bộ danh sách ứng viên sau xếp hạng. Nếu có đáp án nhưng không tìm thấy trong danh sách, đóng góp bằng 0. |
| **Retrieval latency** | Thời gian chuẩn bị vector truy vấn và lấy ứng viên bằng FAISS. |
| **Rerank latency** | Thời gian chấm BLIP khi được bật, chuẩn hóa, kết hợp điểm và sắp hạng. |
| **Total latency** | Thời gian toàn pipeline tìm kiếm, gồm cả dịch khi phát sinh. Các cột `*_s` dùng giây; nhân 1.000 để báo cáo ms. |

Ví dụ, ảnh đích của một truy vấn bộ A ở hạng 3 thì **R@1 = 0**, **R@5 = 1**, nghịch đảo hạng bằng **1/3**. Nếu một truy vấn bộ B có 3 ảnh đúng chủ đề trong Top-5 thì **P@5 = 3/5 = 0,6**.

Script khảo sát trọng số tại N = 50, sau đó thử **N = 10, 20, 50** và các mẫu prompt với trọng số BLIP-heavy cố định. Thí nghiệm N và prompt lấy 6 caption mỗi chủ đề trong bộ A và toàn bộ B. Bảng tổng hợp báo cáo P@5 của bộ C theo từng ngôn ngữ. Truy vấn gặp lỗi được ghi ở cột `error` và đếm trong `n_errors`. BLIP có fine-tune trên COCO, vì vậy bộ C giúp khảo sát cách diễn đạt mới trên cùng kho ảnh. Để đo khả năng tổng quát hóa sang ảnh chưa từng gặp, cần tập ảnh độc lập.

## 5. Kết quả đánh giá

### Thí nghiệm dùng công thức z-score với CLIP, ITC và ITM

Kết quả lưu trong [results_summary.csv](outputs/results_summary.csv) và [new_eval_metrics.json](outputs/new_eval_metrics.json) dùng 60 caption tiếng Anh của bộ A, `category_adjusted` và N = 50. Cả hai cấu hình dưới đây đưa 57/60 ảnh đích vào danh sách ứng viên.

| Cấu hình | R@1 | R@5 | MRR | CandidateHit |
|---|---:|---:|---:|---:|
| CLIP-only | 0,35 | 0,65 | 0,4894 | 0,95 |
| BLIP-heavy | 0,70 | 0,85 | 0,7715 | 0,95 |

Trên mẫu này, BLIP-heavy đưa số ảnh đích đứng đầu từ **21 lên 42 trên 60 truy vấn**. Số ảnh đích trong Top-5 tăng từ **39 lên 51**. Các bảng bên dưới lưu số liệu từ những phép đo trước với cấu hình và quy mô mẫu riêng.

### Hiệu chỉnh CLIP ở cùng N = 50

Đối chiếu `ensemble` với `category_adjusted` trên cùng 10 caption. Cả hai cách đưa đúng 50 ứng viên vào bước xếp hạng. P@5 chủ đề đo trên 10 truy vấn bộ B. Hai lượt chạy không ghi nhận lỗi.

| Cấu hình | R@1 cũ → mới | R@5 cũ → mới | MRR mới | P@5 chủ đề mới |
|---|---:|---:|---:|---:|
| CLIP-only | 0,20 → 0,20 | 0,30 → 0,30 | 0,2714 | 1,00 |
| CLIP-heavy | 0,30 → 0,30 | 0,30 → 0,30 | 0,3468 | 1,00 |
| Balanced | 0,30 → 0,30 | 0,50 → 0,60 | 0,4031 | 1,00 |
| BLIP-heavy (mặc định) | 0,40 → 0,50 | 0,60 → 0,80 | 0,6053 | 1,00 |
| BLIP-only | 0,50 → 0,70 | 0,60 → 0,80 | 0,7559 | 1,00 |

Trên 300 caption, tỷ lệ ảnh đích lọt Top-50 tăng từ **272/300 lên 280/300**. R@5 trước BLIP tăng từ **0,5867 lên 0,6300** và R@1 giữ ở **0,3467**. Các kết quả sau BLIP trong bảng là số đo trên mẫu 10 caption.

### Thí nghiệm trước đây với Top-100

Phép đo dùng cùng 10 caption và cùng mẫu `ensemble` ở cả hai mức N. Các cấu hình chỉ khác nhau ở trọng số xếp hạng sau khi lấy ứng viên bằng CLIP.

| Cấu hình | R@1 Top-50 | R@1 Top-100 | R@5 Top-50 | R@5 Top-100 | MRR Top-100 |
|---|---:|---:|---:|---:|---:|
| CLIP-only | 0,20 | 0,20 | 0,30 | 0,30 | 0,2710 |
| CLIP-heavy | 0,30 | 0,30 | 0,30 | 0,30 | 0,3519 |
| Balanced | 0,30 | 0,50 | 0,50 | 0,60 | 0,5832 |
| BLIP-heavy (mặc định) | 0,40 | 0,50 | 0,60 | 0,80 | 0,6394 |
| BLIP-only | 0,50 | 0,70 | 0,60 | 0,90 | 0,7642 |

Trên toàn bộ 300 caption, tỷ lệ ảnh đích lọt danh sách CLIP tăng từ **272/300 (90,7%)** với Top-50 lên **290/300 (96,7%)** với Top-100. Các kết quả sau BLIP trong bảng dùng mẫu 10 caption. Top-100 có thể cần chấm thêm tối đa 50 cặp ảnh–văn bản mỗi truy vấn khi chưa có cache.

### Đối chiếu Top-20 và Top-50

Phép đo CLIP-only trên 300 caption và 30 truy vấn chủ đề cho kết quả sau. Hai cấu hình dùng chung dữ liệu và cách chấm theo mục 4.

| Cấu hình lấy ứng viên | A R@1 | A R@5 | A MRR trong Top-N | A CandidateHit | B P@5 |
|---|---:|---:|---:|---:|---:|
| `a_photo_of`, N = 20 | 0,3400 | 0,5867 | 0,4540 | 0,8000 | 0,9667 |
| `ensemble`, N = 50 | 0,3467 | 0,5867 | 0,4619 | 0,9067 | 0,9667 |

So sánh có BLIP trên 10 caption và 10 truy vấn chủ đề, mỗi bộ một câu mỗi chủ đề. Cả hai cấu hình dùng trọng số CLIP/BLIP 0,35/0,65 và chạy hết 20 truy vấn.

| Cấu hình | A R@1 | A R@5 | A MRR trong Top-N | A CandidateHit | B P@5 |
|---|---:|---:|---:|---:|---:|
| `a_photo_of`, N = 20 | 0,30 | 0,30 | 0,3083 | 0,40 | 1,00 |
| `ensemble`, N = 50 | 0,40 | 0,60 | 0,4905 | 0,70 | 1,00 |

P@5 trong phép so sánh này chấm truy vấn chủ đề bộ B bằng annotation COCO. Bảng thăm dò dưới đây chấm caption theo nhãn đại diện, nên hai giá trị P@5 dùng hai quy trình chấm khác nhau.

### Thăm dò trong báo cáo gốc

Nguồn số liệu là mục **Kết quả thực nghiệm** trong [Báo cáo CDCNTT.docx](../B%C3%A1o%20c%C3%A1o%20CDCNTT.docx). Phép đo dùng **10 caption tiếng Anh**, mỗi chủ đề một ảnh, cùng Top-20 và template `a_photo_of`. R@1, R@5 và MRR chấm theo ID ảnh gốc. P@5 chấm theo nhãn. Đây là kết quả trên mẫu thăm dò 10 câu. Tại thời điểm soạn README, thư mục `outputs/` chưa có CSV của lần đánh giá đầy đủ.

| Cấu hình | CLIP / BLIP | R@1 | R@5 | P@5 | MRR |
|---|---:|---:|---:|---:|---:|
| CLIP-only | 1,00 / 0,00 | 0,20 | 0,30 | 0,52 | 0,26 |
| CLIP-heavy | 0,70 / 0,30 | 0,30 | 0,30 | 0,52 | 0,31 |
| Balanced | 0,50 / 0,50 | 0,30 | 0,30 | 0,52 | 0,31 |
| BLIP-heavy | 0,35 / 0,65 | 0,30 | 0,30 | 0,46 | 0,31 |
| BLIP-only | 0,00 / 1,00 | 0,30 | 0,30 | 0,56 | 0,31 |

Trong mẫu này, **4/10 ảnh đích vào Top-20**. Các cấu hình bật BLIP đưa số ảnh đích ở hạng 1 từ **2 lên 3**, còn số ảnh đích trong Top-5 giữ ở **3**. BLIP-only trong bảng vẫn dùng CLIP để lấy Top-20, rồi dùng riêng điểm BLIP để sắp hạng. Phép đo báo cáo **36,6 ms/truy vấn** cho bước lấy ứng viên sau khi nạp CLIP, và **16,74 giây/truy vấn** để BLIP chấm 20 ảnh sau lượt nạp đầu. Phép đo dùng CPU, tắt cache truy vấn và cache điểm, với 10 lượt retrieval và 9 lượt chấm BLIP được lấy trung bình.

| Template | Chuỗi đưa vào CLIP | R@1 | R@5 | Ảnh đích vào Top-20 |
|---|---|---:|---:|---:|
| `plain` | `{q}` | 0,20 | 0,30 | 5/10 |
| `a_photo_of` | `a photo of {q}` | 0,20 | 0,30 | 4/10 |
| `high_quality` | `a photo of {q}, high quality` | 0,10 | 0,30 | 3/10 |
| `detailed` | `a detailed image of {q}` | 0,30 | 0,30 | 4/10 |
| `realistic` | `a realistic photo showing {q}` | 0,30 | 0,30 | 3/10 |

Bảng template dùng CLIP-only trên cùng 10 câu. Ví dụ, ảnh đoàn tàu ở hạng 20 với `plain` và nằm ngoài Top-20 với `a_photo_of`. Đây là cách giải thích vì sao mẫu prompt có thể đổi danh sách ảnh BLIP được chấm dù R@5 tổng hợp giữ nguyên.

## 6. Chạy demo và tái lập đánh giá

Nếu cài trên máy mới, giải nén [ảnh val2017](https://images.cocodataset.org/zips/val2017.zip) và [annotations](https://images.cocodataset.org/annotations/annotations_trainval2017.zip) vào `project1/data/`, để có `data/val2017/` và `data/annotations/`.

~~~powershell
cd project1
python -m pip install sentence-transformers transformers faiss-cpu "gradio>=6,<7" pandas matplotlib tqdm Pillow
python data.py
python indexing.py
python app.py
~~~

Mở `http://127.0.0.1:7860`. Nếu muốn trình bày tác động của xếp hạng lại, giữ nguyên câu truy vấn, N, K và template, rồi chuyển từ **CLIP-only** sang **BLIP-heavy**. Đọc `clip_rank`, `final_rank`, `rank_change` và thời gian để chỉ ra ảnh nào đổi vị trí. Mô hình được tải vào cache khi cần lần đầu, bao gồm EnViT5 khi có yêu cầu dịch.

Chạy `python evaluate.py` trong `project1` để tạo kết quả đầy đủ.

Chạy `python evaluate.py --compare --baseline top50` để so sánh `ensemble` và `category_adjusted` ở cùng N = 50. Dùng thêm `--per-topic 1 --topic-variants 1` để đo trên 10 caption và 10 truy vấn chủ đề. Chọn `--baseline initial` để đối chiếu cấu hình gốc dùng N = 20 và mẫu `a_photo_of`.

| Tệp trong `outputs/` | Cách dùng |
|---|---|
| `results_summary.csv` | Bản đang lưu có chất lượng bộ A/B theo cấu hình, N và mẫu prompt. Script `evaluate.py` có thể ghi đè tệp với bộ cột và thí nghiệm riêng, gồm thời gian trung bình và dung lượng chỉ mục. |
| `results_detail.csv` | Tra từng truy vấn theo cấu hình và ngôn ngữ, xem Top-5 ID, nhãn và lỗi. |
| `error_analysis.csv` | Xem 5 dòng có Recall@5 cao và 5 dòng có Recall@5 thấp được chọn từ A/B. |
| `hard_negative_analysis.csv` | Đếm ảnh trong Top-5 của bộ A có nhãn khác kỳ vọng, bỏ `other`. Muốn xác định ảnh sai bị đẩy xuống bao nhiêu, đối chiếu hạng CLIP và hạng cuối của chính ảnh đó. |
| `figure_*.png` | Bốn biểu đồ về trọng số, N, template và heatmap. |

Script đánh giá bật cache vector truy vấn và cache điểm BLIP. Luồng ITM + ITC giữ điểm cặp và đặc trưng ảnh BLIP trong bộ nhớ của tiến trình. Khi trình bày độ trễ, ghi kèm số truy vấn, thiết bị và trạng thái cache vì truy vấn lặp có thể dùng lại điểm đã tính.
