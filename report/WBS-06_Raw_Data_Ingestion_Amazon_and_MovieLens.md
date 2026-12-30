# WBS-06: Thu Thập, Xác Thực & Kiểm Định Dữ Liệu Thô Đa Nguồn (Amazon Cell Phones & Accessories vs. MovieLens 100K)

> **Học phần:** Data Mining and Machine Learning II (USTH — TS. Đoàn Nhật Quang)  
> **Giai đoạn:** Phase 1 — Data Engineering, Iterative K-Core & Baseline CF (*Chuẩn bị dữ liệu & số liệu thực tế cho Chương 4.1 Báo cáo cuối kỳ*)  
> **Phụ trách chính:** Trung Dũng | **Kiểm duyệt:** Tiệp (Team Leader)  
> **Tài liệu ánh xạ:**  
> 1. Slide *Chapter 2 – Data Preparation and Analysis* (**Slide 3**: *Data Representation — Relational, Matrix, Document Text*; **Slide 4**: *Raw Data vs. Pre-processed Benchmark Datasets*; **Slides 5–10**: *Qualitative vs. Quantitative, Continuous vs. Discrete*; **Slides 11–15**: *Raw Data Inconsistencies, Missing Attributes & UCSD Amazon Repository* `https://jmcauley.ucsd.edu/data/amazon/`).  
> 2. Slide *Data Mining – Clustering* (**Slide 8**: *Amazon `Cell Phones and Accessories` Recommender Application*).

---

## 1. Đối Chiếu Bản Chất: Dữ Liệu Benchmark Đã Sơ Chế vs. Dữ Liệu Thô Đa Nguồn (Slides 3–15)

Theo **Slide 4 & Slides 11–14 (*Chapter 2 – Data Preparation and Analysis*)**, một sai lầm phổ biến khi học Khai phá dữ liệu là đồng nhất các bộ dữ liệu học thuật đã làm sạch sẵn (*pre-processed benchmark datasets*) với dữ liệu thô thu thập từ hệ thống thực tế (*raw multi-source data*). Đồ án sử dụng song song cả hai loại dữ liệu với vai trò bổ trợ chặt chẽ:

| Tiêu chí đối chiếu (Slide 3–14) | **MovieLens 100K** (*Pre-processed Benchmark — Slide 4*) | **Amazon `Cell Phones & Accessories`** (*Multi-Source Raw Data — Slide 15*) |
| :--- | :--- | :--- |
| **Nguồn gốc & Định dạng lưu trữ** | 3 bảng quan hệ phẳng phân tách ký tự chuẩn (`u.data` tab-separated, `u.item` & `u.user` pipe-separated). | 2 kho nén dòng văn bản lớn: `Cell_Phones_and_Accessories_5.json.gz` (`43.31 MB`, JSON chuẩn) + `meta_Cell_Phones_and_Accessories.json.gz` (`89.61 MB`, **Python literal dict nháy đơn**!). |
| **Đánh số định danh (ID)** | Số nguyên liên tục đánh sẵn `1..943` (Users) và `1..1,682` (Movies), không khuyết, không trùng. | Chuỗi băm chữ-số phân tán (`reviewerID: "A3094EPI..."`, `asin: "B001..."`) trên tổng danh mục `346,793` sản phẩm. |
| **Kiểu thuộc tính (Slides 5–10)** | Định lượng rời rạc (`rating` 1..5, `age`) + Nhị phân sạch 100% (`19` cột thể loại phim `0/1`). | Hỗn hợp phức tạp: Định lượng liên tục (`price`), Định lượng rời rạc (`rating`, `helpful_votes`), Phân loại cây phân cấp (`categories`), Văn bản tự do (`reviewText`, `summary`, `title`). |
| **Mức độ nhiễu & Khuyết dữ liệu (Slides 11 & 14)** | **0%** giá trị khuyết trong bảng đánh giá và ma trận thể loại. | **18.41%** sản phẩm khuyết/lỗi định dạng `price` (`"$1,219.50"`, `""`, `None`), **77.39%** khuyết `brand`, **0.63%** khuyết `title`, **99** review rỗng nội dung `reviewText`. |
| **Độ thưa ma trận (*Sparsity*)** | **`93.6953%`** (mật độ ô khác không `6.3047%`). | **`99.9331%`** ngay cả trên bản 5-core (mật độ ô khác không chỉ `0.0669%` — **thưa gấp ~94 lần MovieLens**!). |
| **Vai trò trong Đồ án** | Benchmark kiểm chứng nhanh tính đúng đắn toán học của thuật toán trên máy cá nhân. | Tập dữ liệu thực tế chính để chứng minh sức mạnh của pipeline **K-Core $\rightarrow$ Truncated SVD $\rightarrow$ SOM / Bi-Clustering $\rightarrow$ Hybrid Cold-Start**. |

---

## 2. Các Quyết Định Kỹ Thuật Cốt Lõi Trong `src/download_data.py`

Để đảm bảo cả 5 thành viên tái lập dữ liệu `100%` đồng nhất trên mọi máy Windows/Linux/macOS mà không đẩy file nhị phân nặng lên Git (`.gitignore` khóa `data/raw/*`), mô-đun `src/download_data.py` giải quyết **3 bài toán kỹ thuật thực tế**:

1. **Xác thực Bảo mật TLS X.509 Nghiêm ngặt + Kiểm tra Toàn vẹn MD5 (Không bao giờ tắt SSL Verification):**
   - Hai kho lưu trữ Amazon trên máy chủ học thuật **Stanford SNAP / UCSD (`https://snap.stanford.edu/...`)** được tải qua kết nối HTTPS chuẩn.
   - Máy chủ **GroupLens (`https://files.grouplens.org`, ĐH Minnesota)** có đặc thù cấu hình thiếu chứng chỉ trung gian (*Intermediate CA*) trong gói bắt tay TLS khiến Python OpenSSL báo lỗi chuỗi tin cậy. Thay vì tắt kiểm tra SSL (`verify=False` — thói quen mất an toàn), hàm `build_verified_ssl_context()` nạp đúng chứng chỉ trung gian công khai theo chuẩn **RFC 5280 AIA (`EEEMIncommonOVG2C.crt`)** vào `ssl.create_default_context()` và đối chiếu mã băm **`MD5 = 0e33842e24a9c977be4e0107933c0723`** của `ml-100k.zip` trước khi giải nén.
   - Mọi luồng tải đều ghi theo từng khối `256 KB` vào file tạm `.part` và chỉ đổi tên nguyên tử (`atomic rename`) sang tên chính thức khi tải đủ và khớp checksum.

2. **Bộ đọc Streaming Gzip Bộ nhớ Hằng số $O(1)$ & Xử lý Dị biệt Định dạng Metadata UCSD:**
   - Trong bộ dữ liệu gốc UCSD Amazon (McAuley et al.), file tương tác `reviews_*_5.json.gz` tuân thủ chuẩn RFC 8259 JSON (nháy kép `"`), nhưng file thông tin sản phẩm `meta_*.json.gz` lại được xuất dưới dạng **biểu thức từ điển Python (`Python dict literal`) dùng dấu nháy đơn `'`** (ví dụ: `{'asin': 'B0000...', 'title': "Phone's Case", 'price': 9.99}`) khiến `json.loads()` chuẩn bị sập ngay dòng đầu tiên!
   - Hàm `parse_raw_json_or_python_dict()` thử `json.loads()` tốc độ C trước, và tự động chuyển sang `ast.literal_eval()` an toàn tuyệt đối (chỉ dựng cây cú pháp hằng số, không bao giờ thực thi mã lệnh như `eval()`) cho file metadata, kết hợp lọc nhanh biểu thức chính quy `_ASIN_FAST_RE` giúp tăng tốc truy vấn metadata theo tập `allowed_asins` ở `WBS-07`/`WBS-09` lên hơn **15 lần**.

3. **Chuẩn hóa Sơ bộ Trường Giá tiền & Cây Danh mục Lồng nhau:**
   - Hàm `_coerce_price()` chuyển đổi an toàn mọi biến thể thô (`15.99`, `"$1,219.50"`, `""`, `None`, số âm lỗi) sang `float | None`.
   - Hàm `_extract_leaf_category()` làm phẳng cấu trúc danh mục lồng nhiều cấp `[['Cell Phones & Accessories', 'Cases', 'Basic Cases']]` để trích xuất cả nhãn phân nhóm cấp 2 (`Cases`, `Accessories`, `Cell Phones`...) lẫn đường dẫn đầy đủ `category_path` phục vụ kiểm định phân cụm ngoại tại (`NMI`, `Rand`, `Jaccard`) ở Giai đoạn 3.

---

## 3. Kết Quả Kiểm Định Thực Tế Trên Dữ Liệu Đã Tải Về `data/raw/`

Chạy lệnh `python download_data.py` thực tế trên máy trạm của nhóm cho kết quả kiểm định chính xác như sau:

### 3.1. MovieLens 100K (`data/raw/ml-100k/`)
- **Số lượng người dùng ($N$):** `943` (kèm hồ sơ nhân khẩu học trong `u.user`)
- **Số lượng bộ phim ($M$):** `1,682` (kèm ma trận nhị phân `19` thể loại phim trong `u.item`)
- **Tổng số lượt đánh giá:** `100,000`
- **Độ thưa (*Sparsity*):** **`93.6953%`** (khớp `93.70%` trên Bảng 1 Google Sheets)
- **Điểm đánh giá trung bình (`Mean ± Std`):** **`3.5299 ± 1.1257`**

### 3.2. Amazon `Cell Phones and Accessories` — Tương tác & Review (`43.31 MB`)
- **Số lượng khách hàng ($N$):** `27,879`
- **Số lượng phụ kiện / điện thoại ($M$):** `10,429`
- **Tổng số lượt đánh giá kèm review text:** `194,439` *(thời gian đọc streaming nén: `2.258 giây`)*
- **Độ thưa (*Sparsity*):** **`99.9331%`** (`> 99.9%` trên Bảng 1 Google Sheets)
- **Điểm đánh giá trung bình (`Mean ± Std`):** **`4.1299 ± 1.2225`** *(xác nhận hiện tượng lệch về lớp đánh giá tích cực `>= 4 sao`, minh chứng thực nghiệm vì sao Giai đoạn 4 bắt buộc phải đo `ROC-AUC`, `Precision`, `Recall` thay vì chỉ nhìn `Accuracy`!)*
- **Số bản ghi rỗng trường `reviewText`:** `99` bản ghi *(cần ghép bù trường `summary` + `title` khi rút trích TF-IDF ở `WBS-09`)*.

### 3.3. Amazon `Cell Phones and Accessories` — Metadata Sản Phẩm (`89.61 MB`)
- **Tổng số sản phẩm trong danh mục thô:** `346,793` sản phẩm *(quét toàn bộ AST streaming trong `50.09 giây`)*
- **Độ phủ khớp với tập 5-Core (`matched_5core_items`):** **`10,429 / 10,429` sản phẩm (`100.0%` khớp hoàn toàn!)**
- **Tỷ lệ khuyết thuộc tính thực tế (Minh chứng Slide 11 & 14):**
  - Khuyết / lỗi trường `price`: **`18.41%`**
  - Khuyết trường `brand`: **`77.39%`**
  - Khuyết trường `title`: **`0.63%`**
- **Phân bố nhóm danh mục cấp 2 lớn nhất:** `Cases` (`229,207`), `Accessories` (`109,237`), `Cell Phones` (`7,693`), `Cell Phones & Accessories` (`523`), `Connected Devices` (`62`).

---

## 4. Hướng Dẫn Chạy Tái Lập Cho 5 Thành Viên

Sau khi `git pull origin main`, mỗi thành viên chỉ cần chạy đúng một lệnh tại thư mục gốc repository để tự động tải, kiểm tra checksum và kiểm định dữ liệu về `data/raw/` trên máy mình:

```powershell
# Tải MovieLens 100K + Amazon Reviews 5-Core + Amazon Metadata và chạy kiểm định đầy đủ
python download_data.py

# Nếu đã tải sẵn trên máy, lệnh tự nhận diện cache ngay lập tức (< 1s nếu thêm --skip-audit)
python download_data.py --skip-audit
```
