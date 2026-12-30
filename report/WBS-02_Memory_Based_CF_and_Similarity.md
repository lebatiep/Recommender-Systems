# WBS-02: Cơ Sở Lý Thuyết Memory-Based Collaborative Filtering & Các Độ Đo Tương Đồng

> **Học phần:** Data Mining and Machine Learning II (USTH — TS. Đoàn Nhật Quang)  
> **Giai đoạn:** Phase 0 — Khởi động & Khảo sát Lý thuyết (Chuẩn bị nội dung cho *Mục 1.2* & *Mục 3.1* Báo cáo cuối kỳ)  
> **Phụ trách chính:** Trung Dũng | **Kiểm duyệt:** Tiệp (Team Leader)  
> **Tài liệu ánh xạ:**  
> 1. X. Su & T. M. Khoshgoftaar (2009), *"A Survey of Collaborative Filtering Techniques"*, Section 2 (*Memory-Based CF*).  
> 2. Slide *Chapter 2 – Data Preparation and Analysis* (**Slide 20**: *Data Similarity & Distance Measures*).  
> 3. Slide *Data Mining – Statistics and Dimensionality Reduction* (**Slides 8–16**: *Mean, Variance, Covariance & Pearson Correlation*).  
> 4. Slide *Data Mining – Classification I* (**Slides 17–19**: *k-Nearest Neighbors Pros & Cons*).

---

## 1. Phát Biểu Bài Toán Lọc Cộng Tác (Collaborative Filtering Formulation)

Trong hệ thống thương mại điện tử như **Amazon (`Cell Phones and Accessories`)**, ta có:
- Tập $N$ người dùng: $\mathcal{U} = \{u_1, u_2, \dots, u_N\}$.
- Tập $M$ sản phẩm: $\mathcal{I} = \{i_1, i_2, \dots, i_M\}$.
- Ma trận tương tác đánh giá $R \in \mathbb{R}^{N \times M}$, trong đó phần tử $r_{u,i} \in [1, 5]$ là điểm đánh giá người dùng $u$ dành cho sản phẩm $i$, và $r_{u,i} = \varnothing$ (khuyết) nếu $u$ chưa từng đánh giá $i$.

Ký hiệu:
- $I_u = \{i \in \mathcal{I} \mid r_{u,i} \neq \varnothing\}$: tập các sản phẩm mà người dùng $u$ đã đánh giá.
- $U_i = \{u \in \mathcal{U} \mid r_{u,i} \neq \varnothing\}$: tập các người dùng đã đánh giá sản phẩm $i$.
- $I_{u,v} = I_u \cap I_v$: tập các sản phẩm **đồng đánh giá** (*co-rated items*) bởi cả hai người dùng $u$ và $v$.
- $U_{i,j} = U_i \cap U_j$: tập các người dùng **cùng đánh giá** cả hai sản phẩm $i$ và $j$.

**Mục tiêu của Memory-Based CF (còn gọi là Neighborhood-Based / Heuristic-Based CF):**  
Sử dụng trực tiếp toàn bộ lịch sử đánh giá lưu trong bộ nhớ để tìm tập **$k$ láng giềng gần nhất** (tương đồng nhất) với người dùng mục tiêu $u$ (hoặc với sản phẩm mục tiêu $i$), từ đó nội suy ra điểm dự đoán $\hat{r}_{u,i}$ cho các ô còn khuyết mà **không cần pha huấn luyện tham số mô hình** (*no parametric training phase* — Slide 19, *Classification I*).

---

## 2. Hệ Thống Độ Đo Khoảng Cách & Tương Đồng (Liên Hệ Trực Tiếp Slide Bài Giảng)

Theo **Slide 20 (*Chapter 2 – Data Preparation and Analysis*)**, giữa hai đối tượng dữ liệu dạng vector $\mathbf{x}_1, \mathbf{x}_2 \in \mathbb{R}^d$, ta phân biệt hai khái niệm ngược chiều nhau:
- **Độ bất tương đồng / Khoảng cách (*Dissimilarity / Distance* $D(\mathbf{x}_1, \mathbf{x}_2)$):** Giá trị **càng nhỏ** thì hai đối tượng càng giống nhau (ví dụ: *Euclidean* $\sqrt{\sum_{k=1}^d (x_{1,k} - x_{2,k})^2}$, *Manhattan* $\sum_{k=1}^d |x_{1,k} - x_{2,k}|$, *Chebyshev* $\max_k |x_{1,k} - x_{2,k}|$).
- **Độ tương đồng (*Similarity* $s(\mathbf{x}_1, \mathbf{x}_2)$):** Giá trị **càng lớn** thì hai đối tượng càng giống nhau.

### Vì sao trong Recommender Systems không dùng trực tiếp Khoảng cách Euclidean trên ma trận thưa?
1. **Lệch số lượng tương tác:** Hai người dùng cùng đánh giá 2 sản phẩm có tổng bình phương hiệu nhỏ hơn hai người dùng cùng đánh giá 50 sản phẩm, làm khoảng cách Euclidean thiên vị các cặp ít điểm chung.
2. **Nhạy cảm với độ lớn thang điểm (*Scale Sensitivity*):** Một người dùng "khó tính" chấm $[1, 2, 3]$ và một người "dễ tính" chấm $[3, 4, 5]$ có khoảng cách Euclidean lớn dù xu hướng sở thích trùng khớp hoàn toàn.

Do đó, bài báo khảo sát **Su & Khoshgoftaar (2009)** chỉ ra 3 thước đo tương đồng chuẩn mực nhất cho Memory-based CF là: **Cosine Similarity**, **Pearson Correlation**, và **Adjusted Cosine Similarity**.

---

## 3. Phân Tích Chuyên Sâu 3 Độ Đo Tương Đồng Trong Memory-Based CF

### 3.1. Vector Cosine Similarity (Slide 20, *Data Preparation*)
Đo cô-sin của góc hợp bởi hai vector đánh giá trong không gian tích vô hướng (chỉ tính trên tập đồng đánh giá hoặc xem ô chưa đánh giá là $0$ trong tích vô hướng thưa):

$$s_{\text{cos}}(u, v) = \frac{\sum_{i \in I_{u,v}} r_{u,i} \, r_{v,i}}{\sqrt{\sum_{i \in I_{u,v}} r_{u,i}^2} \cdot \sqrt{\sum_{i \in I_{u,v}} r_{v,i}^2}}$$

*(Lưu ý thực nghiệm: Trong một số biến thể cài đặt ma trận thưa toàn cục, mẫu số lấy chuẩn L2 trên toàn bộ $I_u$ và $I_v$ để phạt các cặp chỉ trùng ngẫu nhiên 1 món hàng).*

- **Miền giá trị:** Với điểm đánh giá dương $r_{u,i} \in [1, 5]$, $s_{\text{cos}}(u, v) \in (0, 1]$.
- **Nhược điểm chí mạng (*Rating Scale Inflation*):** Vì không trừ giá trị trung bình, Cosine chỉ đo hướng trong góc phần tư dương và **không nhận ra sự khác biệt về thói quen chấm điểm dễ tính / khó tính** của từng cá nhân.

### 3.2. Hệ Số Tương Quan Pearson — Pearson Correlation Coefficient (Slides 8–16, *Statistics*)
Từ định nghĩa kỳ vọng (Mean $\bar{x}$), phương sai (Variance $\sigma_x^2$) và hiệp phương sai (Covariance $\text{cov}(x, y)$) ở **Slide 8–16 (*Statistics & Dimensionality Reduction*)**, hệ số tương quan Pearson chính là hiệp phương sai đã chuẩn hóa theo độ lệch chuẩn của hai người dùng trên tập sản phẩm đồng đánh giá $I_{u,v}$:

$$s_{\text{pearson}}(u, v) = \frac{\sum_{i \in I_{u,v}} (r_{u,i} - \bar{r}_u)(r_{v,i} - \bar{r}_v)}{\sqrt{\sum_{i \in I_{u,v}} (r_{u,i} - \bar{r}_u)^2} \cdot \sqrt{\sum_{i \in I_{u,v}} (r_{v,i} - \bar{r}_v)^2}}$$

Trong đó $\bar{r}_u$ và $\bar{r}_v$ là điểm trung bình của người dùng $u$ và $v$ (tính trên tập đồng đánh giá $I_{u,v}$ theo chuẩn Su & Khoshgoftaar, 2009).

- **Miền giá trị:** $s_{\text{pearson}}(u, v) \in [-1, +1]$:
  - $s > 0$: Tương quan thuận (cùng khen / cùng chê giống nhau — Slide 11 *Statistics*).
  - $s = 0$: Độc lập tuyến tính (không liên quan).
  - $s < 0$: Tương quan nghịch (*anti-correlated* — người này khen thì người kia chê).
- **Ưu điểm cốt lõi:** Bằng phép dịch tâm (*mean-centering* $r_{u,i} - \bar{r}_u$), Pearson **triệt tiêu hoàn toàn độ lệch thang điểm cá nhân** (bất biến với phép biến đổi tuyến tính dương $r'_{u,i} = a \cdot r_{u,i} + b$ với $a > 0$).

### 3.3. Adjusted Cosine Similarity — Chìa Khóa Của Item-Based CF (Sarwar et al., 2001; Su & Khoshgoftaar, 2009)
Khi chuyển sang tính độ tương đồng giữa **hai sản phẩm $i$ và $j$**, nếu ta dùng Cosine thông thường giữa hai cột sản phẩm thì vẫn bị nhiễu bởi người chấm dễ/khó. Nếu dùng Pearson giữa hai cột sản phẩm (trừ trung bình sản phẩm $\bar{r}_i, \bar{r}_j$) thì lại chỉ khử độ phổ biến của món hàng chứ chưa khử thói quen chấm điểm của người mua.

Vì vậy, **Adjusted Cosine Similarity** tính tương đồng giữa hai sản phẩm $i, j$ trên tập người dùng chung $U_{i,j}$ bằng cách **trừ đi điểm trung bình $\bar{r}_u$ của từng người dùng $u$**:

$$s_{\text{adj-cos}}(i, j) = \frac{\sum_{u \in U_{i,j}} (r_{u,i} - \bar{r}_u)(r_{u,j} - \bar{r}_u)}{\sqrt{\sum_{u \in U_{i,j}} (r_{u,i} - \bar{r}_u)^2} \cdot \sqrt{\sum_{u \in U_{i,j}} (r_{u,j} - \bar{r}_u)^2}}$$

Trong đó $\bar{r}_u = \frac{1}{|I_u|} \sum_{k \in I_u} r_{u,k}$ là điểm trung bình toàn cục của người dùng $u$.

---

## 4. Ví Dụ Tính Tay Minh Họa: Khi Cosine Chọn Nhầm Người "Ngược Gu"!

Xét 3 khách hàng đánh giá 4 phụ kiện điện thoại trên Amazon (thang 1–5 sao):

| Người dùng | $i_1$ (Ốp lưng) | $i_2$ (Cường lực) | $i_3$ (Sạc 65W) | $i_4$ (Tai nghe TWS) | Trung bình trên $\{i_1, i_2, i_3\}$ | Nhận xét hành vi thật |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **An ($u_1$ — Mục tiêu)** | `3` | `4` | `3` | **`?` (Cần dự đoán)** | $\bar{r}_{u_1} = 10/3 \approx 3.33$ | Thích $i_2$ hơn $i_1, i_3$ |
| **Bình ($u_2$ — Cá tính/Khắt khe)** | `1` | `5` | `1` | `1` | $\bar{r}_{u_2} = 7/3 \approx 2.33$ | **Cùng gu 100% với An** (chỉ thích $i_2$, chê $i_1, i_3, i_4$) |
| **Chi ($u_3$ — Dễ tính/Hào phóng)** | `5` | `4` | `5` | `5` | $\bar{r}_{u_3} = 14/3 \approx 4.67$ | **Ngược gu 100% với An** (thích $i_1, i_3, i_4$, chê $i_2$) |

### Bước 1: Nếu dùng Cosine Similarity trên tập đồng đánh giá $\{i_1, i_2, i_3\}$
- Với **Bình ($u_2$)**:
  $$s_{\text{cos}}(u_1, u_2) = \frac{3(1) + 4(5) + 3(1)}{\sqrt{3^2 + 4^2 + 3^2} \cdot \sqrt{1^2 + 5^2 + 1^2}} = \frac{26}{\sqrt{34} \cdot \sqrt{27}} = \frac{26}{\sqrt{918}} \approx \mathbf{0.8581}$$
- Với **Chi ($u_3$)**:
  $$s_{\text{cos}}(u_1, u_3) = \frac{3(5) + 4(4) + 3(5)}{\sqrt{3^2 + 4^2 + 3^2} \cdot \sqrt{5^2 + 4^2 + 5^2}} = \frac{46}{\sqrt{34} \cdot \sqrt{66}} = \frac{46}{\sqrt{2244}} \approx \mathbf{0.9711}$$

$\Rightarrow$ **Sai lầm của Cosine:** Vì Chi chấm toàn điểm cao (4–5), vector của Chi nằm rất sát tia phân giác dương của An nên Cosine kết luận **Chi giống An tới 97.11% (`0.9711 > 0.8581`)**! Nếu chọn láng giềng gần nhất ($k = 1$), hệ thống chọn nhầm Chi và gợi ý $i_4$ với điểm `5.0` sao cho An!

### Bước 2: Khi dùng Pearson Correlation (đã trừ trung bình từng người)
Vector độ lệch quanh trung bình trên $\{i_1, i_2, i_3\}$:
- $\Delta \mathbf{r}_{u_1} = [-\frac{1}{3}, \ +\frac{2}{3}, \ -\frac{1}{3}]$
- $\Delta \mathbf{r}_{u_2} = [-\frac{4}{3}, \ +\frac{8}{3}, \ -\frac{4}{3}] = +4 \cdot \Delta \mathbf{r}_{u_1} \implies s_{\text{pearson}}(u_1, u_2) = \mathbf{+1.0000}$ *(Tương quan thuận tuyệt đối!)*
- $\Delta \mathbf{r}_{u_3} = [+\frac{1}{3}, \ -\frac{2}{3}, \ +\frac{1}{3}] = -1 \cdot \Delta \mathbf{r}_{u_1} \implies s_{\text{pearson}}(u_1, u_3) = \mathbf{-1.0000}$ *(Tương quan nghịch tuyệt đối!)*

$\Rightarrow$ **Pearson nhận diện chính xác tuyệt đối:** loại bỏ Chi (hoặc đảo dấu độ lệch) và chọn Bình làm láng giềng đồng gu thực sự!

---

## 5. Công Thức Dự Đoán Điểm Số: User-Based CF vs. Item-Based CF

### 5.1. User-Based KNN Collaborative Filtering
Tìm tập $N_k(u; i) \subseteq U_i$ gồm tối đa $k$ người dùng đã đánh giá sản phẩm $i$ có độ tương đồng dương lớn nhất với $u$. Điểm dự đoán $\hat{r}_{u,i}$ được tính theo **độ lệch có trọng số quanh trung bình người dùng** (*Mean-Centered Weighted Sum* — Su & Khoshgoftaar, 2009, Eq. 5):

$$\hat{r}_{u,i} = \bar{r}_u + \frac{\sum_{v \in N_k(u; i)} s(u, v) \cdot (r_{v,i} - \bar{r}_v)}{\sum_{v \in N_k(u; i)} |s(u, v)|}$$

*(Nếu dùng Cosine thuần không khử bias thì dùng trung bình có trọng số trực tiếp $\hat{r}_{u,i} = \frac{\sum_{v} s(u,v) r_{v,i}}{\sum_{v} |s(u,v)|}$, nhưng công thức bù trung bình $\bar{r}_u$ ở trên luôn cho `RMSE` thấp hơn rõ rệt trên dữ liệu thực tế).*

### 5.2. Item-Based KNN Collaborative Filtering
Tìm tập $N_k(i; u) \subseteq I_u$ gồm tối đa $k$ sản phẩm mà chính người dùng $u$ đã đánh giá trong quá khứ và giống với sản phẩm $i$ nhất:

$$\hat{r}_{u,i} = \bar{r}_i + \frac{\sum_{j \in N_k(i; u)} s(i, j) \cdot (r_{u,j} - \bar{r}_j)}{\sum_{j \in N_k(i; u)} |s(i, j)|} \quad \text{hoặc} \quad \hat{r}_{u,i} = \frac{\sum_{j \in N_k(i; u)} s(i, j) \cdot r_{u,j}}{\sum_{j \in N_k(i; u)} |s(i, j)|} \ (\text{khi } s(i,j) > 0)$$

### 5.3. Bảng Đối Chiếu Nhanh: Khi Nào Dùng User-Based vs. Item-Based?

| Tiêu chí | User-Based KNN-CF | Item-Based KNN-CF |
| :--- | :--- | :--- |
| **Triết lý gợi ý** | *"Những người có gu giống bạn cũng thích món này"* | *"Món này rất giống những món bạn từng chấm điểm cao"* |
| **Kích thước ma trận tương đồng** | $N \times N$ (Người dùng $\times$ Người dùng) | $M \times M$ (Sản phẩm $\times$ Sản phẩm) |
| **Độ phức tạp tính tương đồng (Worst-case)** | $O(N^2 \cdot M)$ | $O(M^2 \cdot N)$ |
| **Tính ổn định theo thời gian** | Thấp (sở thích người dùng thay đổi nhanh khi mua thêm đồ) | **Cao** (đặc tính sản phẩm ổn định $\rightarrow$ tính trước ma trận $M \times M$ offline được) |
| **Phù hợp với hệ thống** | Số người dùng ít hơn số mặt hàng ($N \ll M$, ví dụ gợi ý tin tức nóng) | **Thương mại điện tử như Amazon** ($N \gg M$: lượng người mua lớn hơn danh mục phụ kiện chuẩn hóa) |

---

## 6. Bốn Điểm Nghẽn Của Memory-Based CF (Cầu Nối Sang Các Giai Đoạn Sau Của Đồ Án)

Đúng như **Slide 19 (*Classification I*)** và hai bài báo khảo sát **Su & Khoshgoftaar (2009)**, **Chen et al. (IEEE Access 2018)** tổng kết, Memory-based CF vấp phải 4 giới hạn lớn trên tập Amazon:

1. **Data Sparsity (Độ thưa dữ liệu > 99.9%):** Hai người dùng bất kỳ trên Amazon hiếm khi mua trùng cùng một mã ốp lưng hay cáp sạc ($|I_{u,v}| = 0$ hoặc $1$), khiến Pearson/Cosine không tính được hoặc nhiễu nặng (*gần 1.0 giả tạo khi chỉ trùng 1–2 món* $\rightarrow$ cần kỹ thuật **Significance Weighting / Shrinkage** $\frac{|I_{u,v}|}{|I_{u,v}| + \beta}$ và cần **Giai đoạn 2: Truncated SVD** để học không gian nhân tố ẩn $p$ chiều!).
2. **Scalability (Khả năng mở rộng kém):** Quét $N$ người dùng lúc dự đoán tốn chi phí lớn $\rightarrow$ dẫn trực tiếp sang **Giai đoạn 3A (1-Way Clustering & SOM của Khải Điệp)** nhằm gom cụm thu hẹp miền tìm kiếm, và **Giai đoạn 3B (2-Way Bi-Clustering của Tiệp)** nhằm bắt các khối tương tác đặc cục bộ.
3. **Cold-Start (Người dùng mới / Sản phẩm mới):** Khi $|I_u| = 0$ hoặc $|U_i| = 0$, mọi tích vô hướng đều bằng $0$, CF thuần hoàn toàn tê liệt $\rightarrow$ dẫn trực tiếp sang **Giai đoạn 4 (Hybrid CF Classification với SVM & Random Forest $K=100$ của Thế Anh)** kết hợp đặc trưng nội dung/TF-IDF.
4. **Noise & Shilling Outliers:** Tài khoản spam/ảo chấm toàn 5 sao hoặc 1 sao làm méo tập láng giềng $\rightarrow$ cần bước lọc **K-Core (WBS-07)** và lọc nhiễu mật độ **DBSCAN (WBS-18)**.

---

## 7. Tủ Câu Hỏi Vấn Đáp Nhanh Cho Nhóm (Oral Defense Cheat-Sheet)

- **Câu 1 (Thầy hỏi): *Tại sao trong Slide 20 thầy dạy cả Euclidean và Cosine, mà sang hệ gợi ý nhóm em lại ưu tiên Pearson và Adjusted Cosine?***  
  $\rightarrow$ **Trả lời:** Vì dữ liệu rating vừa thưa vừa chịu thiên lệch thói quen cá nhân (*user rating bias*). Euclidean nhạy với số lượng món đồng đánh giá và độ lớn tuyệt đối; Cosine khử được độ dài vector nhưng vẫn bị đánh lừa khi tất cả điểm đều dương $[1, 5]$; còn Pearson (cho User-CF) và Adjusted Cosine (cho Item-CF) trừ đi trung bình người dùng $\bar{r}_u$ nên đo đúng sự đồng điệu về *xu hướng khen/chê*.
- **Câu 2 (Thầy hỏi): *Nếu hai người dùng chỉ trùng nhau đúng 1 món hàng và cùng chấm 5 sao thì Pearson bằng bao nhiêu? Xử lý thế nào?***  
  $\rightarrow$ **Trả lời:** Với $|I_{u,v}| = 1$, độ lệch $(r_{u,i} - \bar{r}_u) = 0$ làm mẫu số bằng $0$ (không xác định); với $|I_{u,v}| = 2$, Pearson luôn nhảy vọt lên $\pm 1.0$ rất dễ nhiễu. Trong code `src/memory_cf.py`, bọn em đặt ngưỡng `min_common >= 2` kết hợp hệ số giảm chấn **Shrinkage** $s'(u,v) = \frac{n_{\text{common}}}{n_{\text{common}} + \beta} \cdot s(u,v)$ để không bị láng giềng trùng ngẫu nhiên chi phối.
- **Câu 3 (Thầy hỏi): *Trong Item-based CF, tại sao Adjusted Cosine lại trừ trung bình của User ($\bar{r}_u$) chứ không trừ trung bình của Item ($\bar{r}_i$)?***  
  $\rightarrow$ **Trả lời:** Vì hai thành phần bên trong tích vô hướng $(r_{u,i} - \bar{r}_u)(r_{u,j} - \bar{r}_u)$ đến từ **cùng một người dùng $u$** đánh giá hai món $i$ và $j$. Trừ $\bar{r}_u$ giúp trả lời câu hỏi: *"Người dùng $u$ đánh giá món $i$ và món $j$ cùng cao hơn hay cùng thấp hơn mức chấm thông thường của chính họ?"* — nhờ đó loại bỏ triệt để việc người dùng khó tính hay dễ tính.
