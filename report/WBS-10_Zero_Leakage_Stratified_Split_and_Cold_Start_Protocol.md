# WBS-10: Thiết Lập Giao Thức Chia Tách Stratified 80/20 Không Rò Rỉ Dữ Liệu (Zero-Leakage) & Tập Kiểm Thử Chuyên Biệt Cold-Start ($\le 3$ Tương Tác)

> **Học phần:** Data Mining and Machine Learning II (USTH — TS. Đoàn Nhật Quang)  
> **Giai đoạn:** Phase 1 — Data Engineering, Iterative K-Core & Baseline CF (*Khóa cứng dữ liệu huấn luyện & kiểm thử cho cả 5 thành viên từ `WBS-11` đến `WBS-30`; nội dung Mục 4.1.3 Báo cáo cuối kỳ*)  
> **Phụ trách chính:** Tiệp (Team Leader) | **Phối hợp & Kiểm duyệt:** Trung Dũng  
> **Tài liệu ánh xạ:**  
> 1. Slide *Data Mining – Classification I* (**Slide 10**: *Notions — Disjoint Training Set $\mathcal{X}$ vs. Unseen Test Object $\mathbf{x}_0 \notin \mathcal{X}$*; **Slides 11–14**: *Overfitting Prevention & Complementary Subset Partitioning*).  
> 2. *Labwork Classification II* (**Section 1 — Decision Tree**: *"Divide the original dataset into two disjoint subsets: a training set (80%) and a testing set (20%). Use stratified sampling whenever appropriate."*).

---

## 1. Ba Nguyên Tắc Chống Rò Rỉ Dữ Liệu (*Zero Data Leakage*) Trong Hệ Thống Gợi Ý

Trong bài toán phân loại bảng thông thường (**Classification I, Slide 10**), mỗi hàng dữ liệu $\mathbf{x}_i$ độc lập với nhau, nên chỉ cần tách ngẫu nhiên hàng vào Train và Test. Tuy nhiên, trong **Hệ thống Gợi ý Lọc cộng tác (*Collaborative Filtering*)**, mỗi tương tác $(u, i, r_{ui})$ là một cạnh trên đồ thị hai phía kết nối cùng tập người dùng $U$ và tập sản phẩm $I$. Nếu thiết kế cẩu thả sẽ rất dễ mắc **3 lỗi rò rỉ dữ liệu nghiêm trọng (*Data Leakage*)** làm kết quả thực nghiệm tốt giả tạo:

1. **Rò rỉ ô tương tác vào ma trận thưa $R_{\text{train}}$ (*Matrix Entry Leakage*):**  
   Nếu vô tình xây dựng ma trận thưa `CSR` hoặc tính trung bình người dùng $\bar{r}_u$, trung bình sản phẩm $\bar{r}_i$, phân rã `Truncated SVD`, hay phân cụm `K-Means++ / SOM / Bi-Clustering` trên *toàn bộ* tập dữ liệu trước khi tách Test, mô hình sẽ "nhìn trộm" chính giá trị $r_{ui}$ cần dự đoán!  
   $\rightarrow$ **Chốt chặn trong `src/data_loader.py`:** Hàm `load_frozen_splits()` chỉ xây dựng ma trận thưa `R_train_csr` (`13,227 × 3,147`, `nnz = 73,210`) **duy nhất từ tập `train_ratings.npz`**. Bộ kiểm thử tự động `test_wbs10_data_splits.py` kiểm tra trực tiếp toàn bộ `18,303` tọa độ `(test_u, test_i)` trong `R_train_csr` bắt buộc phải bằng **`0.0` tuyệt đối**.

2. **Rò rỉ bậc tương tác khi định nghĩa tập Cold-Start (*Future-Degree Leakage*):**  
   Một khách hàng có tổng cộng `6` lượt đánh giá trong toàn bộ lịch sử, nhưng tại thời điểm huấn luyện hệ thống chỉ mới quan sát được `2` lượt trong tập Train (còn `4` lượt nằm ở tương lai trong tập Test). Nếu đếm bậc trên toàn tập (`6 > 3`), ta sẽ xếp nhầm khách hàng này vào nhóm *Warm*; thực tế đối với mọi mô hình học từ tập Train, khách hàng này chỉ có đúng **`2 <= 3` tương tác huấn luyện**!  
   $\rightarrow$ **Chốt chặn trong `split_interactions_stratified()`:** Hai vector bậc `user_train_counts` và `item_train_counts` được đếm **độc lập 100% trên tập Train**:
   $$\text{ColdStartTest} = \left\{ (u, i, r_{ui}) \in E_{\text{test}} \ \Big|\ d_{\text{train}}(u) \le 3 \ \lor \ d_{\text{train}}(i) \le 3 \right\}$$

3. **Lệch phân phối nhãn giữa Train và Test (*Class Drift*) hoặc Tự chia lại dữ liệu ở từng mô-đun:**  
   Đúng yêu cầu *Labwork Classification II Mục 1* (*"80% training, 20% testing, use stratified sampling"*), phép chia được **phân tầng theo nhãn nhị phân** $y_{ui} = \mathbb{I}(r_{ui} \ge 4.0) \in \{0, 1\}$ với `random_state = 42`, sau đó lưu cứng ra 3 file `.npz`. Tuyệt đối không thành viên nào tự gọi `train_test_split` riêng trong code mô hình của mình.

---

## 2. Thống Kê Chi Tiết Bộ File Split Khóa Cứng Trên Tập Chuẩn Amazon `10-Core`

Chạy lệnh `python -m src.data_loader` hoàn tất trong **`0.053 giây`**, xuất 3 gói dữ liệu cố định vào `data/processed/` và biểu đồ kiểm định giao thức `results/figures/wbs10_train_test_coldstart_protocol.png`:

| Tập Dữ Liệu Khóa Cứng | File Lưu Trữ (`.npz`) | Số Lượt Tương Tác | Tỷ Lệ (%) | Tỷ Lệ Lớp Dương (`Rating >= 4.0`) | Điểm TB (`Mean`) | Độ Thưa Ma Trận |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Tập gốc Amazon 10-Core** | `amazon_10core.npz` | `91,513` | `100.00%` | `77.8720%` | `4.1720` | `99.7802%` |
| **1. Tập Huấn luyện (Train)** | `train_ratings.npz` | **`73,210`** | **`80.00%`** | **`77.8719%`** | **`4.1721`** | **`99.8241%`** |
| **2. Tập Kiểm thử Chuẩn (Standard Test)** | `test_ratings.npz` | **`18,303`** | **`20.00%`** | **`77.8725%`** | **`4.1718`** | *(Tập đánh giá chính)* |
| **3. Tập Con Kiểm thử Cold-Start ($\le 3$ Train)** | `cold_start_test.npz` | **`4,634`** | **`25.32%` của Test** | **`76.1114%`** | **`4.1049`** | *(1,905 Users ít lịch sử)* |
| *(Phần bù: Tập Con Warm Test $\ge 4$ Train)* | *(Lọc `~is_cold_start`)* | *`13,669`* | *`74.68%` của Test* | *`78.4695%`* | *`4.1945`* | *(Đủ lịch sử cộng tác)* |

### Cấu trúc Phân tầng Độ khó Bên Trong `4,634` Tương Tác Cold-Start (`Khung B — wbs10_train_test_coldstart_protocol.png`):
Nhờ thiết kế lõi hai phía `(K_u = 5, K_i = 10)` từ `WBS-07`, tập kiểm thử Cold-Start bao phủ trọn vẹn dải khởi động lạnh thực tế trên sàn thương mại điện tử:
- **`0` tương tác trong Train (*Strict New Users*):** **`15` tương tác** (thuộc `3` khách hàng hoàn toàn mới chưa từng xuất hiện trong `R_train_csr` — mọi mô hình CF thuần túy mất `100%` thông tin cá nhân!).
- **`1` tương tác trong Train:** **`137` tương tác** (không thể tính phương sai cá nhân cho Pearson Correlation!).
- **`2` tương tác trong Train:** **`1,076` tương tác** (xác suất có sản phẩm đánh giá chung $I_{uv}$ cực thấp).
- **`3` tương tác trong Train:** **`3,406` tương tác** (vùng biên chuyển tiếp giữa Cold-Start và Warm).

---

## 3. Giao Diện Nạp Dữ Liệu Thống Nhất Cho Cả 5 Thành Viên (`WBS-11` $\rightarrow$ `WBS-30`)

Từ bước `WBS-11` trở đi, mọi thành viên chỉ cần gọi **đúng 1 hàm duy nhất** để nhận trọn bộ dữ liệu huấn luyện và kiểm thử đồng nhất `100%`:

```python
from src.data_loader import load_frozen_splits

splits = load_frozen_splits()
R_train = splits["R_train_csr"]          # scipy.sparse.csr_matrix (13227, 3147), nnz = 73,210
train_d = splits["train"]                # user_idx, item_idx, rating, binary_label
test_d  = splits["test"]                 # 18,303 mẫu chuẩn + cờ boolean test_d["is_cold_start"]
cold_d  = splits["cold_start_test"]      # 4,634 mẫu Cold-Start chuyên biệt (<= 3 train ratings)
```
