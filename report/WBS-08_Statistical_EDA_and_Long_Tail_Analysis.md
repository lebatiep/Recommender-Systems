# WBS-08: Phân Tích Thống Kê Khám Phá (Statistical EDA), Ma Trận Hiệp Phương Sai – Tương Quan & Cấu Trúc Đuôi Dài (Long-Tail)

> **Học phần:** Data Mining and Machine Learning II (USTH — TS. Đoàn Nhật Quang)  
> **Giai đoạn:** Phase 1 — Data Engineering, Iterative K-Core & Baseline CF (*Chuẩn bị phân tích thống kê & bộ biểu đồ cho Chương 4.1 & 4.2 Báo cáo cuối kỳ*)  
> **Phụ trách chính:** Trung Dũng | **Kiểm duyệt & Đối chiếu sang PCA/SVD:** Minh Hoàng  
> **Tài liệu ánh xạ:**  
> - Slide *Data Mining – Statistics and Dimensionality Reduction* (38 trang — **Slides 3–7**: *Dataset Matrix $X \in \mathbb{R}^{n \times d}$ & Dataset Quality/Relevance Questions*; **Slide 8**: *Mean & Population Variance*; **Slides 9–11**: *Population vs. Sample Covariance `n - 1` & Sign Properties*; **Slides 12–15**: *Covariance Matrix $C$ & Redundancy*; **Slide 16**: *Pearson Correlation Matrix*).

---

## 1. Hệ Thống Câu Hỏi Chẩn Đoán Dữ Liệu (Dataset Questions — Slides 5–7)

Trước khi đưa dữ liệu vào các mô hình học máy, **Slides 5–7** đặt ra 3 câu hỏi nền tảng mà bước Statistical EDA phải trả lời bằng số liệu định lượng:
1. **Dữ liệu có nhiễu hoặc khuyết không (*Data Quality — Slide 5*)?** $\rightarrow$ Sau bước lọc hai phía `10-Core` ở `WBS-07` (`13,227` users × `3,147` items = `91,513` ratings), `100%` tương tác có điểm đánh giá hợp lệ trong $[1.0, 5.0]$, và chỉ còn `38 / 3,147` sản phẩm (`1.21%`) khuyết giá bán `price` (được điền trung vị `$9.95` thay vì trung bình `$21.90` do phân phối giá lệch phải cực mạnh).
2. **Thuộc tính có mang thông tin hay bị dư thừa tuyến tính (*Data Relevance & Redundancy — Slide 6*)?** $\rightarrow$ Slide 6 cảnh báo hai trường hợp vô ích: thuộc tính gần như không đổi ($\text{var} \approx 0$) và thuộc tính **tương quan quá cao với thuộc tính khác (*highly correlated $\implies$ redundancy*)**. Ta kiểm chứng trực tiếp bằng Ma trận Hiệp phương sai $C$ và Ma trận Tương quan Pearson ở Mục 3.
3. **Tỷ lệ dữ liệu có nhãn và mức độ cân bằng lớp (*Labeled vs. Unlabeled & Class Balance — Slide 5*)?** $\rightarrow$ Trong ma trận $13,227 \times 3,147$, chỉ có **`0.2198%`** ô có nhãn quan sát (`99.7802%` ô khuyết chưa biết), và trong các ô có nhãn, tới **`77.87%`** là đánh giá tích cực (`Rating >= 4.0`).

---

## 2. Công Thức Toán Học Chuẩn Theo Ký Hiệu Bài Giảng (Slides 8–16)

Cho ma trận dữ liệu $X \in \mathbb{R}^{n \times d}$ gồm $n$ mẫu $\mathbf{x}_1, \dots, \mathbf{x}_n \in \mathbb{R}^d$ trên $d$ thuộc tính $\mathbf{f}_1, \dots, \mathbf{f}_d$ (**Slides 3–4**):

1. **Kỳ vọng mẫu (*Mean* — Slide 8):**
   $$\bar{\mathbf{x}} = \frac{1}{n} \sum_{i=1}^{n} \mathbf{x}_i$$
2. **Phương sai Tổng thể vs. Phương sai Mẫu hiệu chỉnh Bessel (*Population vs. Sample Variance* — Slides 8 & 10):**
   $$\text{var}_{\text{pop}}(X) = \sigma_{\text{pop}}^2 = \frac{\sum_{i=1}^{n}(\bar{x} - x_i)^2}{n}, \qquad \text{var}_{\text{sample}}(\mathbf{x}) = \sigma^2 = \frac{\sum_{i=1}^{n}(\bar{x} - x_i)^2}{n - 1}$$
   *(Khi $n$ rất lớn như `91,513` lượt đánh giá, hai đại lượng hội tụ sát nhau `1.39095` vs. `1.39097`; nhưng trên các mẫu con nhỏ của từng sản phẩm có $n_i = 10$ lượt đánh giá, mẫu số $n_i - 1$ giúp ước lượng phương sai không chệch!).*
3. **Hiệp phương sai & Ma trận Hiệp phương sai $C \in \mathbb{R}^{d \times d}$ (*Slides 9–12*):**
   $$\text{cov}(\mathbf{x}, \mathbf{y}) = \frac{\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}{n - 1}, \qquad C = \frac{1}{n - 1} X_{\text{adj}}^T X_{\text{adj}} = \begin{pmatrix} \text{cov}(\mathbf{f}_1, \mathbf{f}_1) & \cdots & \text{cov}(\mathbf{f}_1, \mathbf{f}_d) \\ \vdots & \ddots & \vdots \\ \text{cov}(\mathbf{f}_d, \mathbf{f}_1) & \cdots & \text{cov}(\mathbf{f}_d, \mathbf{f}_d) \end{pmatrix}$$
   - Đường chéo chính chứa phương sai từng chiều: $C_{jj} = \text{cov}(\mathbf{f}_j, \mathbf{f}_j) = \text{var}(\mathbf{f}_j)$ (**Slide 11**).
   - Ma trận vuông, đối xứng ($C = C^T$) và nửa xác định dương. Theo **Slide 12**: *"Để cực tiểu hóa tương quan (dư thừa thông tin) và cực đại hóa phương sai, ta mong muốn chuyển dữ liệu sang hệ trục có ma trận hiệp phương sai chéo hóa"* — đây chính là động lực toán học trực tiếp dẫn sang **PCA / Truncated SVD (Phase 2)**!
4. **Hệ số Tương quan Tuyến tính Pearson (*Correlation* — Slide 16):**  
   Vì giá trị tuyệt đối của $\text{cov}(\mathbf{x}, \mathbf{y})$ phụ thuộc mạnh vào đơn vị đo của từng thuộc tính, ta chuẩn hóa theo tích độ lệch chuẩn để đưa về miền không thứ nguyên $[-1, +1]$:
   $$\text{cor}(\mathbf{x}, \mathbf{y}) = \frac{\text{cov}(\mathbf{x}, \mathbf{y})}{\sigma_x \sigma_y} \in [-1, +1]$$
   *(Lưu ý quan trọng từ hình minh họa cuối **Slide 16**: $\text{cor}(\mathbf{x}, \mathbf{y}) = 0$ chỉ có nghĩa là **không tương quan tuyến tính**; hai biến phụ thuộc phi tuyến bậc hai như parabol $y = x^2$ hoặc đường tròn vẫn có $\text{cor}(\mathbf{x}, \mathbf{y}) = 0$!).*

---

## 3. Phân Tích Kết Quả Thống Kê Thực Nghiệm & Ý Nghĩa Thiết Kế Mô Hình

### 3.1. Phân Phối Điểm Đánh Giá & Độ Lệch Lớp (`wbs08_rating_distribution_comparison.png`)

| Bộ dữ liệu | Số lượt Ratings ($n$) | Kỳ vọng ($\bar{r}$) | Phương sai Mẫu ($\sigma^2$) | Độ lệch chuẩn ($\sigma$) | Trung vị (`Median`) | Độ lệch (`Skewness`) | Tỷ lệ Lớp Dương (`Rating >= 4.0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MovieLens 100K** | `100,000` | `3.5299` | `1.2671` | `1.1257` | `4.0` | `-0.510` | **`55.38%`** (Khá cân bằng) |
| **Amazon 5-Core** | `194,439` | `4.1299` | `1.4945` | `1.2225` | `5.0` | `-1.333` | **`76.52%`** (Lệch lớp mạnh) |
| **Amazon 10-Core (Chuẩn)** | `91,513` | `4.1720` | `1.3910` | `1.1794` | `5.0` | `-1.399` | **`77.87%`** (Lệch lớp mạnh) |
| **Amazon 15-Core** | `25,006` | `4.2721` | `1.1030` | `1.0502` | `5.0` | `-1.546` | **`81.91%`** (Lệch lớp rất mạnh) |

- **Hệ quả thiết kế mô hình 1 (Mean-Centering):** Khác với MovieLens có đỉnh ở `4 sao` và phân bố hình chuông nhẹ quanh `3.53`, dữ liệu thương mại điện tử Amazon có dạng **chữ J ngược** (`Median = 5.0`, `Q25 = 4.0`, `Skewness = -1.40` — khách hàng hài lòng thường chấm thẳng 5 sao, khách thất vọng chấm 1 sao). Do đó, cả **Pearson User-KNN (`WBS-02`)** lẫn **Truncated SVD (`WBS-03`)** bắt buộc phải **trừ trung bình người dùng ($\bar{r}_u$)** trước khi tính tương đồng hoặc phân rã!
- **Hệ quả thiết kế mô hình 2 (ROC-AUC ở Phase 4):** Với `77.87%` nhãn dương trên tập chuẩn `10-Core`, một bộ phân loại đoán toàn bộ bằng `1` đã đạt `Accuracy = 77.87%`. Biểu đồ này chứng minh trực quan tại sao Phase 4 phải lấy **ROC-AUC** làm thước đo quyết định.

### 3.2. Phân Phối Đuôi Dài (*Long-Tail Power-Law*) & Định Luật Pareto (`wbs08_long_tail_powerlaw.png`)
Trên tập chuẩn **Amazon 10-Core (`13,227` Users × `3,147` Items)**:
- **Phía Sản phẩm (`Items`):** Bậc trung bình là `29.08` lượt đánh giá/sản phẩm nhưng trung vị chỉ là `18.0` (sản phẩm hot nhất đạt **`531` lượt đánh giá**; hệ số bất bình đẳng `Gini = 0.4410`). Đường cong Pareto chỉ ra rằng **chỉ `20%` sản phẩm đầu bảng đã chiếm tới `52.54%` tổng số lượt đánh giá toàn sàn** (Top `10%` chiếm `37.44%`), bỏ lại `80%` sản phẩm nằm ở vùng đuôi dài thưa thớt!
- **Phía Khách hàng (`Users`):** Trung vị mỗi khách hàng chỉ đánh giá đúng **`6.0` sản phẩm** (`Mean = 6.92`, cao nhất `105`), Top `20%` khách hàng tích cực đóng góp `34.74%` tổng tương tác.
- **Phân phối Giá bán (`Price USD` trên `3,109` sản phẩm có giá):** Lệch phải cực đoan (`Skewness = +6.63`) với **`Mean = $21.90` gấp hơn 2.2 lần `Median = $9.95`** (do phần lớn ốp lưng/dán màn hình có giá `$4–$15`, trong khi nhóm điện thoại mở khóa kéo giá lên tới `$664.95`). Phát hiện này giải thích vì sao ở `WBS-09` ta phải lấy biến đổi logarit $\log_{10}(1 + \text{price})$ và điền khuyết bằng **trung vị (`Median`)** thay vì trung bình (`Mean`)!

### 3.3. Ma Trận Hiệp Phương Sai $C$ vs. Tương Quan Pearson Trên 6 Thuộc Tính Sản Phẩm (`wbs08_covariance_correlation_heatmap.png`)
Xét 6 thuộc tính định lượng trên `3,147` sản phẩm của Amazon `10-Core`: `f1 = log10_reviews`, `f2 = mean_rating`, `f3 = rating_std`, `f4 = positive_rate`, `f5 = log10_price`, `f6 = text_words`.

1. **Bằng chứng thực nghiệm bắt buộc phải Chuẩn hóa Thang đo (*Feature Scaling / Z-Score* ở `WBS-09`):**  
   Nhìn vào đường chéo chính của Ma trận Hiệp phương sai $C$ (`diag(C)`):
   - $\text{var}(\text{text\_words}) = \mathbf{127.1125}$, lớn gấp **`5,203` lần** phương sai của $\text{var}(\text{positive\_rate}) = \mathbf{0.0244}$ và gấp **`1,449` lần** $\text{var}(\text{log10\_reviews}) = \mathbf{0.0877}$!
   - Hệ quả là hiệp phương sai thô $\text{cov}(\text{log10\_price}, \text{text\_words}) = -1.5924$ trông lớn gấp `23` lần $\text{cov}(\text{mean\_rating}, \text{positive\_rate}) = +0.0690$ chỉ vì chênh lệch đơn vị đo! Nếu đưa trực tiếp vào PCA, K-Means hay KNN/SVM mà không chuẩn hóa ở `WBS-09`, cột `text_words` sẽ nuốt trọn `>99%` khoảng cách Euclidean.
2. **Phát hiện Dư thừa Tuyến tính & Tương quan Nghịch (*Slides 6, 11, 12, 16*):**  
   Sau khi chuẩn hóa sang Ma trận Tương quan Pearson $\text{cor}(\mathbf{f}_j, \mathbf{f}_k)$:
   - **`cor(mean_rating, positive_rate) = +0.9470`:** Tương quan dương gần tuyệt đối $\rightarrow$ hai biến mang thông tin dư thừa tuyến tính (**Slide 6 & 12**), minh chứng vai trò của **PCA/SVD** và **L1 Lasso Feature Selection** trong việc khử đa cộng tuyến!
   - **`cor(mean_rating, rating_std) = -0.7677`** và **`cor(rating_std, positive_rate) = -0.7182`:** Tương quan nghịch rất mạnh (**Slide 11: `cov(x, y) < 0`**) — các phụ kiện chất lượng tốt có sự đồng thuận cao sát trần `5 sao` ($\sigma_i \to 0$), trong khi sản phẩm kém chất lượng gây tranh cãi gay gắt giữa nhóm 1 sao và 5 sao ($\sigma_i$ lớn).
   - **`cor(log10_reviews, mean_rating) = +0.0672` $\approx 0$:** Sản phẩm bán chạy (nhiều review) **không hề đồng nghĩa** với điểm đánh giá cao — bác bỏ hoàn toàn phương pháp gợi ý ngây thơ chỉ dựa theo độ phổ biến (*Popularity Baseline*) và khẳng định sự cần thiết của mô hình lọc cộng tác cá nhân hóa!
