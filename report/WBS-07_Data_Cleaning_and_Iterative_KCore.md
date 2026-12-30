# WBS-07: Làm Sạch Dữ Liệu (Data Cleaning), Khử Trùng Lặp & Thuật Toán Lọc Lặp K-Core Đồ Thị Hai Phía Trên Amazon Cell Phones & Accessories

> **Học phần:** Data Mining and Machine Learning II (USTH — TS. Đoàn Nhật Quang)  
> **Giai đoạn:** Phase 1 — Data Engineering, Iterative K-Core & Baseline CF (*Hoàn thiện số liệu thực nghiệm Bảng 1 cho Chương 4.1 Báo cáo cuối kỳ*)  
> **Phụ trách chính:** Trung Dũng | **Kiểm duyệt:** Tiệp (Team Leader)  
> **Tài liệu ánh xạ:**  
> 1. Slide *Chapter 2 – Data Preparation and Analysis* (**Slides 11–14**: *Data Cleaning — Duplicate, Incomplete, Inconsistent, Missing Data*; **Slide 15**: *Outlier Filtering & K-Core Algorithm on UCSD Amazon Customer Database* `https://jmcauley.ucsd.edu/data/amazon/`).  
> 2. X. Su & T. M. Khoshgoftaar (2009) & R. Chen et al. (IEEE Access, 2018): *Bipartite Density Pruning vs. Cold-Start Trade-off*.

---

## 1. Cơ Sở Lý Thuyết: Làm Sạch Dữ Liệu & Thuật Toán Lọc Lặp K-Core (Slides 11–15)

### 1.1. Quy Trình Làm Sạch & Khử Trùng Lặp (*Data Cleaning & Deduplication* — Slides 12, 14, 15)
Trước khi xây dựng ma trận đánh giá thưa $R \in \mathbb{R}^{N \times M}$, luồng tương tác thô phải trải qua 3 chốt kiểm định bắt buộc trong `clean_and_deduplicate_interactions()`:
1. **Kiểm tra tính đầy đủ của khóa thực thể (*Entity Completeness*):** Loại bỏ mọi bản ghi thiếu hoặc rỗng định danh `user_id` (`reviewerID`) hoặc `item_id` (`asin`).
2. **Kiểm tra miền giá trị hợp lệ (*Domain & Outlier Validation* — tương tự ví dụ lọc tọa độ cảm biến lỗi Hà Nội $\to$ Hải Phòng ở Slide 15):** Loại bỏ mọi điểm số không phải số thực hữu hạn hoặc nằm ngoài thang đo chuẩn $[1.0, 5.0]$.
3. **Khử trùng lặp cặp `(user_id, item_id)` theo thời gian mới nhất (*Latest-Timestamp Deduplication*):** Nếu khách hàng $u$ cập nhật hoặc gửi nhiều đánh giá cho cùng sản phẩm $i$, chỉ giữ lại đánh giá có mốc `timestamp` lớn nhất để đảm bảo mỗi ô $R_{ui}$ trong ma trận thưa CSR là duy nhất.

### 1.2. Tại Sao Lọc K-Core Phải Là Vòng Lặp Điểm Bất Động (*Iterative Fixed-Point Pruning*)?
Biểu diễn tập tương tác dưới dạng **Đồ thị hai phía (*Bipartite Graph*)** $G = (U, I, E)$, trong đó $U$ là tập khách hàng, $I$ là tập sản phẩm và mỗi cạnh $(u, i) \in E$ biểu diễn lượt đánh giá $r_{ui}$. Bậc của khách hàng $u$ là $d_U(u)$ và bậc của sản phẩm $i$ là $d_I(i)$.

Một sai lầm kinh điển khi lập trình K-Core là chỉ **lọc một lượt duy nhất (*single-pass filtering*)**:
- Giả sử ta cần lọc ngưỡng `(K_u, K_i)`. Ở vòng 1, sản phẩm $i_0$ bị xóa vì có quá ít người mua ($d_I(i_0) < K_i$).
- Tuy nhiên, việc xóa cạnh $(u_0, i_0)$ lại làm bậc của khách hàng $u_0$ tụt từ $K_u$ xuống $K_u - 1 < K_u$!
- Khi khách hàng $u_0$ bị xóa ở vòng 2, các sản phẩm khác mà $u_0$ từng mua lại tiếp tục giảm bậc và có thể tụt xuống dưới $K_i$ ở vòng 3 (*hiệu ứng dây chuyền — cascading pruning*)!

Do đó, thuật toán `iterative_kcore_filter()` lặp lại phép co đơn điệu trên tập cạnh hữu hạn $E^{(0)} \supseteq E^{(1)} \supseteq \dots \supseteq E^{(t)}$:
$$E^{(t)} = \left\{ (u, i) \in E^{(t-1)} \ \Big|\ d_U^{(t-1)}(u) \ge K_u \ \land \ d_I^{(t-1)}(i) \ge K_i \right\}$$
cho tới khi hội tụ tại điểm bất động $|E^{(t)}| = |E^{(t-1)}|$ (luôn đảm bảo dừng hữu hạn sau tối đa $|U| + |I|$ vòng lặp).

---

## 2. Phát Hiện Thực Nghiệm Quan Trọng: Hiện Tượng Sụp Đổ Lõi Đồ Thị (*Bipartite Percolation Collapse*) & Thiết Kế Lõi Hai Phía `(K_u, K_i)`

Khi chạy thực nghiệm đối chiếu **K-Core Đối xứng `(K, K)`** ($K_u = K_i = K$) trực tiếp trên tập `194,439` tương tác của Amazon `Cell Phones and Accessories`, nhóm phát hiện một hiện tượng lý thuyết đồ thị rất đáng chú ý:

| Cấu hình Lọc Đồ thị Hai Phía | Ngưỡng $(K_u, K_i)$ | Số Vòng Lặp Hội Tụ | Số Users ($N$) | Số Items ($M$) | Số Ratings ($|E|$) | Độ thưa Sparsity (%) | Nhận xét & Hiện tượng Đồ thị |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Đối xứng 5-Core** | `(5, 5)` | `1` | `27,879` | `10,429` | `194,439` | `99.9331%` | Tập 5-core gốc chuẩn UCSD. |
| **Đối xứng 10-Core** | `(10, 10)` | `19` | `91` | `116` | `1,854` | `82.4365%` | Co rút quá mạnh (mất `99.0%` tương tác). |
| **Đối xứng 15-Core** | `(15, 15)` | `7` | **`0`** | **`0`** | **`0`** | `100.00%` | **Sụp đổ lõi đồ thị (*Percolation Collapse*) về tập rỗng!** |
| **Hai phía 5-Core (Xuất file)** | **`(5, 5)`** | **`1`** | **`27,879`** | **`10,429`** | **`194,439`** | **`99.9331%`** | Khảo sát độ thưa cực đại `>99.9%` & giới hạn bộ nhớ. |
| **Hai phía 10-Core (Tập chuẩn)** | **`(5, 10)`** | **`23`** | **`13,227`** | **`3,147`** | **`91,513`** | **`99.7802%`** | **Tập chuẩn toàn dự án:** quy mô vàng cho SVD, SOM, AHC & RF. |
| **Hai phía 15-Core (Tập đặc)** | **`(5, 15)`** | **`97`** | **`3,414`** | **`754`** | **`25,006`** | **`99.0286%`** | **Tập đặc:** mật độ cao gấp `14.5x` bản 5-core, hội tụ sau `97` vòng lặp! |

### Giải thích cơ chế vật lý & lợi ích kép của thiết kế Bipartite `(K_u = 5, K_i = K)`:
1. **Bất đối xứng hành vi mua sắm phụ kiện điện thoại:** Một chiếc ốp lưng hay củ sạc bán chạy dễ dàng nhận được `15–500` lượt đánh giá, nhưng một người tiêu dùng bình thường hiếm khi mua tới `15` phụ kiện điện thoại khác nhau mà *tất cả* 15 món đó đều nằm trong nhóm được mua bởi những người cũng mua `>= 15` món. Áp đặt đối xứng `(15, 15)` kích hoạt hiệu ứng domino xóa sạch toàn bộ đồ thị sau `7` vòng lặp.
2. **Bảo toàn phân phối đuôi dài thực tế cho bài toán Cold-Start (`WBS-10` & `Phase 4`):** Khi neo ngưỡng khách hàng hợp lệ ở $K_u = 5$ và nâng ngưỡng độ tin cậy sản phẩm $K_i \in \{5, 10, 15\}$, sau khi chia `80% Train / 20% Test` ở `WBS-10`, những khách hàng có `5` lượt đánh giá rơi `2–3` lượt vào tập Test sẽ còn lại **$\le 3$ lượt đánh giá trong tập Train** — tạo ra một tập kiểm thử **Cold-Start tự nhiên, chân thực** đúng giao thức `config.yaml`!
3. **Hiệu ứng "Làm sạch kép" lên Metadata:** Tỷ lệ sản phẩm có đầy đủ giá bán hợp lệ (`valid_price_pct`) tăng tự nhiên từ **`81.59%`** (trên kho metadata thô `346,793` món) lên **`98.31%`** (`5-Core`), **`98.79%`** (`10-Core`, gồm `30` phân nhóm phụ kiện cấp 3 rõ nét) và **`99.34%`** (`15-Core`, `21` phân nhóm phụ kiện) — chứng tỏ thuật toán K-Core tự động sàng lọc bỏ các mặt hàng rác/bỏ hoang thiếu thông tin!

---

## 3. Bảng 1 Chính Thức (Đã Xuất Ra `results/metrics/table1_kcore_stats.csv` & Đồng Bộ Google Sheets)

| Phiên bản Bộ dữ liệu | Cấu hình $(K_u, K_i)$ | Vòng lặp K-Core | Số Users ($N$) | Số Items ($M$) | Số lượt Ratings | Độ thưa Sparsity (%) | Rating TB (`Mean ± Std`) | Đặc trưng phụ đính kèm ($d$) | Thời gian xử lý (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **MovieLens 100K (Benchmark phụ)** | `(20, 1)` | `1` | `943` | `1,682` | `100,000` | `93.70%` (`93.6953%`) | `3.53 ± 1.13` | `19` (Binary Genres) | `0.15s` |
| **Amazon Cell Phones (5-Core)** | `(5, 5)` | `1` | `27,879` | `10,429` | `194,439` | `99.93%` (`99.9331%`) | `4.13 ± 1.22` | `36` Subcats + Price + TF-IDF | `2.91s` |
| **Amazon Cell Phones (10-Core — Tập chuẩn)** | `(5, 10)` | `23` | `13,227` | `3,147` | `91,513` | `99.78%` (`99.7802%`) | `4.17 ± 1.18` | `30` Subcats + Price + TF-IDF | `3.31s` |
| **Amazon Cell Phones (15-Core — Tập đặc)** | `(5, 15)` | `97` | `3,414` | `754` | `25,006` | `99.03%` (`99.0286%`) | `4.27 ± 1.05` | `21` Subcats + Price + TF-IDF | `2.63s` |

---

## 4. Hợp Đồng Dữ Liệu Đầu Ra (`.npz` Zero-Dependency Contract Cho Cả 5 Thành Viên)

Ba gói dữ liệu nén `data/processed/amazon_{5,10,15}core.npz` (nằm trong `.gitignore`, tự sinh trong `~15 giây` qua lệnh `python -m src.data_kcore`) cung cấp giao diện đồng nhất thông qua `load_kcore_npz(path)`:
- `user_idx` (`int32`, `0..N-1`), `item_idx` (`int32`, `0..M-1`), `rating` (`float32`), `timestamp` (`int64`).
- `unique_user_ids` (`[N]`), `unique_item_ids` (`[M]`).
- `item_categories` (`[M]` — nhãn phụ kiện cấp 3 như `Basic Cases`, `Chargers`, `Screen Protectors`, `Batteries`, `Headsets`... dùng cho kiểm định phân cụm ngoại tại `NMI / Rand / Jaccard`).
- `item_prices` (`float32 [M]`), `item_brands` (`[M]`), `item_titles` (`[M]`), và `item_text_corpus` (`[M]` — gộp tiêu đề, thương hiệu, danh mục và trích đoạn review khách hàng để rút trích nhanh TF-IDF ở `WBS-09`).
