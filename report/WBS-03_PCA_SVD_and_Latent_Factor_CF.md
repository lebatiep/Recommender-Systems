# WBS-03: Cơ Sở Toán Học Giảm Chiều Dữ Liệu (PCA & SVD) & Mô Hình Gợi Ý Nhân Tố Ẩn (Latent Factor CF)

> **Học phần:** Data Mining and Machine Learning II (USTH — TS. Đoàn Nhật Quang)  
> **Giai đoạn:** Phase 0 — Khởi động & Khảo sát Lý thuyết (Chuẩn bị nội dung cho *Mục 3.2* Báo cáo cuối kỳ)  
> **Phụ trách chính:** Minh Hoàng | **Kiểm duyệt:** Tiệp (Team Leader)  
> **Tài liệu ánh xạ:**  
> 1. Slide *Data Mining – Statistics and Dimensionality Reduction* (**Slides 17–38**: *Eigenvalues/Eigenvectors, Curse of Dimensionality, PCA 5-Step, PCA Limitations $d = 10^4$, SVD*).  
> 2. X. Su & T. M. Khoshgoftaar (2009), *"A Survey of Collaborative Filtering Techniques"*, Section 3 (*Model-Based CF & Dimensionality Reduction*).  
> 3. R. Chen et al. (2018), *IEEE Access `#8506344`* (*Matrix Factorization on Sparse Interaction Matrices*).

---

## 1. Động Lực Toán Học: Lời Nguyền Số Chiều (*Curse of Dimensionality*) Trên Dữ Liệu Thưa

Theo **Slide 21–23 (*Statistics & Dimensionality Reduction*)**, khi biểu diễn mỗi người dùng Amazon bằng một vector hàng $\mathbf{x}_i \in \mathbb{R}^d$ trên không gian $d$ sản phẩm ($d \sim 10^3 - 10^4$):
1. **Curse of Dimensionality & Overfitting:** Số lượng tham số cần ước lượng tăng theo số chiều $d$, trong khi lượng mẫu quan sát thực tế rất nhỏ và thưa (>99.9% ô trống). Như đồ thị ở **Slide 21**, hiệu năng mô hình đạt đỉnh ở một số chiều nhỏ $p \ll d$ rồi lao dốc mạnh khi số chiều quá lớn.
2. **Dư thừa thông tin (*Redundancy / Correlation*) & Đồng nghĩa (*Synonymy*):** Trên Amazon, hàng trăm mã ốp lưng hay cáp sạc khác nhau có hành vi mua tương quan chặt chẽ với nhau ($\text{cov}(f_j, f_k) \neq 0$, **Slide 12**). Memory-based KNN (`WBS-02`) xét từng cột sản phẩm độc lập nên nếu An mua *Ốp iPhone mã A* và Dũng mua *Ốp iPhone mã B*, tập đồng đánh giá $I_{\text{An}, \text{Dũng}} = \varnothing \implies$ độ tương đồng bằng `0`!

**Mục tiêu của Giảm chiều Tuyến tính (*Linear Dimensionality Reduction* — Slide 22):**  
Tìm một hệ gồm $p$ vector trực chuẩn (*orthonormal vectors*, $p \ll d$) để chiếu dữ liệu từ không gian gốc $\mathbb{R}^d$ sang không gian nhân tố ẩn $\mathbb{R}^p$ sao cho:
- Giữ lại phần lớn thông tin (phương sai) của dữ liệu và khử nhiễu;
- Đưa ma trận hiệp phương sai trong không gian mới về dạng **ma trận đường chéo** (*diagonal covariance matrix* — các chiều ẩn độc lập tuyến tính, không còn dư thừa thông tin, **Slide 12**);
- Giảm mạnh chi phí bộ nhớ và thời gian tính toán cho cả hệ gợi ý lẫn bước phân cụm phía sau.

---

## 2. Nền Tảng Trị Riêng & Vector Riêng (Slides 17–20)

Cho ma trận vuông $C \in \mathbb{R}^{d \times d}$. Một vector khác không $\mathbf{v} \in \mathbb{R}^d$ được gọi là **vector riêng (*eigenvector*)** ứng với **trị riêng (*eigenvalue*)** vô hướng $\lambda \in \mathbb{R}$ nếu phép biến đổi tuyến tính $C$ chỉ co giãn độ dài của $\mathbf{v}$ mà không làm đổi phương của nó (**Slide 17–18**):

$$C \mathbf{v} = \lambda \mathbf{v} \quad \Longleftrightarrow \quad (C - \lambda I)\mathbf{v} = \mathbf{0}$$

Theo **Slide 12 & Slide 20**, vì ma trận hiệp phương sai $C$ là **ma trận thực đối xứng** ($C = C^T$, kích thước $d \times d$):
- $C$ luôn có đủ $d$ trị riêng thực không âm $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_d \ge 0$.
- Các vector riêng tương ứng đôi một **trực giao** ($\mathbf{v}_i^T \mathbf{v}_j = 0, \ \forall i \neq j$). Sau khi chuẩn hóa độ dài về $1$, ta thu được hệ cơ sở **trực chuẩn (*orthonormal*)**:

$$\mathbf{e}_i = \mathbf{v}'_i = \frac{\mathbf{v}_i}{\|\mathbf{v}_i\|_2}, \qquad \|\mathbf{e}_i\|_2 = 1$$

---

## 3. Thuật Toán PCA 5 Bước & Quy Tắc Chọn Số Chiều (Đúng Ký Hiệu Slide 27, 29 & 33)

Cho ma trận dữ liệu $X \in \mathbb{R}^{n \times d}$ ($n$ đối tượng mẫu $\times$ $d$ thuộc tính). Mục tiêu của **Principal Components Analysis (PCA — Slide 24)** là tìm các trục chiếu sao cho **phương sai của dữ liệu sau khi chiếu đạt cực đại**.

### Quy trình 5 bước chuẩn theo Slide 27:

1. **Bước 1 — Dịch dữ liệu về trọng tâm (*Adjust data to the center of gravity*):**
   $$X_{adj} = X - \text{mean}(X) = X - \bar{X}$$
   *(Trừ trung bình cộng của từng cột thuộc tính để mỗi cột của $X_{adj}$ có kỳ vọng bằng $0$).*

2. **Bước 2 — Tính ma trận hiệp phương sai $C$ của $X_{adj}$:**
   $$C = \frac{1}{n - 1} X_{adj}^T X_{adj} \in \mathbb{R}^{d \times d}$$

3. **Bước 3 — Tìm các trị riêng & vector riêng trực chuẩn của $C$:**
   Giải $C \mathbf{e}_k = \lambda_k \mathbf{e}_k$, sắp xếp theo thứ tự giảm dần $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_d \ge 0$. Trị riêng $\lambda_k$ chính là **phương sai của dữ liệu dọc theo trục thành phần chính thứ $k$**!

4. **Bước 4 — Chọn $p$ thành phần chính đầu tiên ($p < d$):**
   Ghép $p$ vector riêng ứng với $p$ trị riêng lớn nhất làm các cột của ma trận chiếu $V \in \mathbb{R}^{d \times p}$ (**Slide 27**):
   $$V = \begin{pmatrix} \mathbf{e}_1 & \mathbf{e}_2 & \dots & \mathbf{e}_p \end{pmatrix} \in \mathbb{R}^{d \times p} \qquad (\text{thỏa mãn } V^T V = I_p)$$
   - **Quy tắc chọn $p$ (Slide 29):** Chọn số lượng thành phần nhỏ nhất $p$ sao cho tỷ lệ phương sai giải thích tích lũy (*Cumulative Explained Variance Ratio*) bao phủ **80% – 90%** tổng phương sai:
     $$\text{Explained Variance}(p) = \frac{\sum_{k=1}^{p} \lambda_k}{\sum_{j=1}^{d} \lambda_j} \in [0.80, \ 0.90]$$

5. **Bước 5 — Chiếu dữ liệu sang không gian mới $p$ chiều & Tái tạo nén (Slide 27 & Slide 33):**
   - Ma trận tọa độ mới theo ký hiệu **Slide 27**:
     $$Y = V^T X_{adj}^T \in \mathbb{R}^{p \times n} \quad \Longleftrightarrow \quad Y^T = X_{adj} V \in \mathbb{R}^{n \times p}$$
     *(Mỗi hàng của $Y^T$ là biểu diễn mới gọn nhẹ trong $\mathbb{R}^p$ của một mẫu dữ liệu).*
   - Khôi phục / nén dữ liệu xấp xỉ về không gian gốc (**Slide 33**):
     $$X_{comp} = (V Y)^T + \bar{X} = X_{adj} V V^T + \bar{X}$$
     *(Chú ý tinh tế khi vấn đáp: Khi giữ toàn bộ $p = d$ chiều thì $V$ là ma trận vuông trực giao nên $V V^T = I_d$ và $X_{comp} = X$ chính xác 100%; còn khi giảm chiều $p < d$ thì $V^T V = I_p$ nhưng $V V^T \in \mathbb{R}^{d \times d}$ là ma trận phép chiếu trực giao hạng $p$, giúp lọc bỏ nhiễu ở $d - p$ chiều có phương sai nhỏ nhất!).*

---

### Lời Giải Chi Tiết Bài Tập Ma Trận Thực Hành Ở Slide 28 (Đã Kiểm Chứng Code)

Ở **Slide 28**, thầy Đoàn Nhật Quang đưa bài tập tìm thành phần chính cho ma trận $n = 4$ mẫu, $d = 3$ chiều:

$$X = \begin{pmatrix} 7 & 4 & 3 \\ 4 & 1 & 8 \\ 6 & 3 & 5 \\ 8 & 6 & 1 \end{pmatrix}$$

- **Bước 1 (Vector trung bình & dịch tâm):** $\bar{X} = (6.25, \ 3.50, \ 4.25)$, suy ra:
  $$X_{adj} = \begin{pmatrix} 0.75 & 0.50 & -1.25 \\ -2.25 & -2.50 & 3.75 \\ -0.25 & -0.50 & 0.75 \\ 1.75 & 2.50 & -3.25 \end{pmatrix}$$
- **Bước 2 (Ma trận hiệp phương sai mẫu $C = \frac{1}{3} X_{adj}^T X_{adj}$):**
  $$C = \begin{pmatrix} 2.9167 & 3.5000 & -5.0833 \\ 3.5000 & 4.3333 & -6.1667 \\ -5.0833 & -6.1667 & 8.9167 \end{pmatrix}$$
  *(Nhận xét thống kê: Cột 1 và cột 2 tương quan thuận rất mạnh $+3.50$, và cả hai tương quan nghịch rất mạnh với cột 3 là $-5.08$ và $-6.17$ $\implies$ dữ liệu gần như nằm thẳng hàng trên 1 đường thẳng 1D!).*
- **Bước 3 & 4 (Trị riêng & Tỷ lệ phương sai):**
  - $\lambda_1 = \mathbf{16.0942}$ (**chiếm `99.55%` tổng phương sai!**), vector riêng chính $\mathbf{e}_1 = (-0.4241, \ -0.5163, \ 0.7440)^T$.
  - $\lambda_2 = 0.0634$ (`0.39%`), $\lambda_3 = 0.0091$ (`0.06%`).
- **Kết luận theo quy tắc 80–90% ở Slide 29:** Chỉ cần duy nhất **$p = 1$ thành phần chính** đã giữ tới **99.55%** thông tin của ma trận 3 chiều ban đầu!

---

## 4. Điểm Nghẽn Của PCA Khi Số Chiều Lớn ($d = 10^4$) & Giải Pháp SVD (Slides 34–38)

### 4.1. Tại sao PCA chuẩn thất bại trên ma trận tương tác Amazon? (Slide 34)
Trên tập Amazon `Cell Phones and Accessories`, số lượng sản phẩm $d$ có thể lên tới $10^4$ – $10^5$:
1. **Bùng nổ bộ nhớ ma trận hiệp phương sai $C \in \mathbb{R}^{d \times d}$ (Slide 34):** Với $d = 10^4$, riêng ma trận đặc $C$ chứa $10^8$ số thực `float64` (~800 MB); nếu $d = 10^5$, $C$ cần $10^{10}$ phần tử (**~80 GB RAM!**), kèm độ phức tạp phân rã trị riêng $O(d^3)$.
2. **Phá vỡ cấu trúc thưa (*Sparsity Destruction*):** Phép trừ trung bình cột $X_{adj} = X - \bar{X}$ biến toàn bộ hơn 99% số ô bằng `0` (chưa đánh giá) thành số khác không $-\bar{x}_j$, làm một ma trận thưa chỉ tốn vài chục MB phình thành ma trận đặc hàng chục GB!

### 4.2. Phân rã Giá trị Kỳ dị — Singular Value Decomposition (SVD — Slides 35–36)
Theo **Slide 35**, mọi ma trận thực $X \in \mathbb{R}^{n \times d}$ đều phân rã được thành tích của 3 ma trận:

$$X = U \Sigma V^T$$

Trong đó:
- $U \in \mathbb{R}^{n \times n}$: ma trận trực giao chứa các **vector kỳ dị trái (*left-singular vectors*)** ($U^T U = I_n$).
- $\Sigma \in \mathbb{R}^{n \times d}$: ma trận đường chéo chữ nhật chứa các **giá trị kỳ dị (*singular values*)** thực không âm $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r \ge 0$.
- $V \in \mathbb{R}^{d \times d}$: ma trận trực giao chứa các **vector kỳ dị phải (*right-singular vectors*)** ($V^T V = I_d$).

### 4.3. Mối Liên Hệ Đại Số Giữa PCA và SVD (Câu hỏi Vấn đáp Kinh điển!)
Nếu thay $X_{adj} = U \Sigma V^T$ vào công thức ma trận hiệp phương sai $C$ của PCA:

$$C = \frac{1}{n - 1} X_{adj}^T X_{adj} = \frac{1}{n - 1} (V \Sigma^T U^T)(U \Sigma V^T) = V \left(\frac{\Sigma^T \Sigma}{n - 1}\right) V^T$$

Ta rút ra 3 đẳng thức vàng:
1. Các vector kỳ dị phải $V$ của $X_{adj}$ **chính là các vector riêng (trục thành phần chính)** của ma trận hiệp phương sai $C$!
2. Trị riêng của $C$ liên hệ trực tiếp với bình phương giá trị kỳ dị:
   $$\lambda_k = \frac{\sigma_k^2}{n - 1}$$
3. Tọa độ chiếu dữ liệu sang không gian $p$ chiều chính là:
   $$Y^T = X_{adj} V_p = U_p \Sigma_p \in \mathbb{R}^{n \times p}$$

Nhờ đó, thuật toán lặp không gian con **Truncated SVD (Lanczos / ARPACK — `scipy.sparse.linalg.svds`)** tính thẳng $p$ bộ ba lớn nhất $(U_p, \Sigma_p, V_p^T)$ trực tiếp qua phép nhân ma trận thưa – vector $O(\text{nnz} \cdot p \cdot t)$ **mà không bao giờ phải tạo ma trận $C_{d \times d}$**!

---

## 5. Ứng Dụng Truncated SVD Vào Model-Based Collaborative Filtering

Theo bài báo khảo sát **Su & Khoshgoftaar (2009, Section 3)** và **Sarwar et al. (2000)**, quy trình áp dụng **Truncated SVD** làm mô hình gợi ý trên ma trận đánh giá thưa $R \in \mathbb{R}^{N \times M}$ gồm 4 bước tinh gọn:

### Bước 1: Mean-Centering Giữ Nguyên Cấu Trúc Thưa
Tính điểm trung bình $\bar{r}_u$ trên các món mà người dùng $u$ thực sự đã đánh giá. Xây dựng ma trận phần dư thưa $\tilde{R} \in \mathbb{R}^{N \times M}$:

$$\tilde{R}_{u,i} = \begin{cases} r_{u,i} - \bar{r}_u & \text{nếu } r_{u,i} \text{ đã biết (observed)} \\ 0 & \text{nếu } r_{u,i} \text{ bị khuyết (missing)} \end{cases}$$

- **Ý nghĩa kép cực kỳ thông minh:**
  1. *Về mặt thống kê:* Đặt phần dư khuyết bằng `0` tương đương với giả định mặc định chưa thiên lệch rằng điểm chưa biết xấp xỉ mức chấm trung bình $\bar{r}_u$ của người đó (chứ **không phải** gán bằng `0 sao`!).
  2. *Về mặt tính toán:* $\tilde{R}$ giữ nguyên số phần tử khác không `nnz` y hệt ma trận thưa ban đầu, lưu trọn vẹn trong cấu trúc `scipy.sparse.csr_matrix`!

### Bước 2: Phân Rã Hạng Thấp (Rank-$p$ Truncated SVD)
Xấp xỉ $\tilde{R}$ bởi $p$ nhân tố ẩn quan trọng nhất ($p \ll \min(N, M)$, ví dụ $p \in \{16, 32, 64, 128, 256\}$):

$$\tilde{R} \approx U_p \Sigma_p V_p^T$$

Theo **Định lý Eckart–Young–Mirsky**, $U_p \Sigma_p V_p^T$ là ma trận hạng $p$ có sai số bình phương (chuẩn Frobenius $\|\tilde{R} - \hat{R}\|_F^2$) nhỏ nhất có thể. Mỗi trục ẩn $k \in \{1, \dots, p\}$ đại diện cho một **chủ đề sở thích ngầm (*latent factor*)** trên Amazon (ví dụ: *nhóm phụ kiện bảo vệ giá rẻ*, *nhóm thiết bị sạc công suất cao*, *nhóm âm thanh không dây cao cấp*...).

### Bước 3: Trích Xuất Không Gian Nhúng (Latent Embeddings — Bàn Giao Sang Phase 3 & 4)
Đưa trọng số $\Sigma_p^{1/2}$ phân bổ cân đối vào hai phía để thu được tọa độ nhúng trong cùng không gian ẩn $\mathbb{R}^p$:
- **User Embeddings:** $P = U_p \Sigma_p^{1/2} \in \mathbb{R}^{N \times p}$ (mỗi người dùng $u$ là một vector $\mathbf{p}_u \in \mathbb{R}^p$).
- **Item Embeddings:** $Q = V_p \Sigma_p^{1/2} \in \mathbb{R}^{M \times p}$ (mỗi sản phẩm $i$ là một vector $\mathbf{q}_i \in \mathbb{R}^p$).

*(Chính hai ma trận đặc gọn nhẹ $P, Q$ này sẽ được Minh Hoàng xuất ra file `user_item_embeddings.npz` để **Khải Điệp** chạy K-Means++, DBSCAN, Bản đồ SOM 2D ở Phase 3 mà không còn bị Curse of Dimensionality!).*

### Bước 4: Công Thức Dự Đoán Điểm Siêu Tốc $O(p)$
Điểm dự đoán cho cặp $(u, i)$ bất kỳ chỉ tốn **1 tích vô hướng độ dài $p$** (nhanh gấp hàng nghìn lần so với quét $N$ láng giềng của KNN):

$$\hat{r}_{u,i} = \bar{r}_u + \mathbf{p}_u \cdot \mathbf{q}_i^T = \bar{r}_u + U_p[u, :] \, \Sigma_p \, V_p[i, :]^T$$

---

## 6. Bảng Đối Chiếu Toàn Diện: Memory-Based KNN vs. PCA Chuẩn vs. Truncated SVD-CF

| Tiêu chí | Memory-Based KNN (`WBS-02`) | Standard PCA (Slide 27) | Truncated SVD-CF (Slide 35 + Sparse) |
| :--- | :--- | :--- | :--- |
| **Cách thức hoạt động** | Tìm $k$ láng giềng trực tiếp trên ma trận gốc | Lập ma trận hiệp phương sai $C_{d \times d}$ rồi tìm vector riêng | Phân rã trực tiếp ma trận phần dư thưa $\tilde{R} \approx U_p \Sigma_p V_p^T$ |
| **Bộ nhớ RAM cần thiết** | $O(\text{nnz} + N^2)$ hoặc $O(M^2)$ | **$O(n \cdot d + d^2)$ (Tràn RAM khi $d \ge 10^4$)** | **$O(\text{nnz} + (N + M) \cdot p)$ (Siêu nhẹ)** |
| **Độ phức tạp Huấn luyện** | Không train (hoặc $O(N^2 M)$ tính sẵn sim) | $O(n d^2 + d^3)$ | $O(\text{nnz} \cdot p \cdot t)$ ($t$: số vòng lặp Lanczos) |
| **Thời gian Dự đoán 1 cặp $(u,i)$** | Chậm — phải quét tập ứng viên | Không thiết kế trực tiếp cho ma trận khuyết | **Tức thì — $O(p)$ phép nhân cộng** |
| **Xử lý khi 2 user không mua trùng món nào ($I_{u,v} = \varnothing$)** | **Thất bại (`Similarity = 0`)** | Không áp dụng trực tiếp | **Xử lý tốt** nhờ bắc cầu qua không gian chủ đề ẩn $\mathbb{R}^p$ |
| **Phạm vi dùng trong Đồ án** | Baseline đối chiếu (`WBS-11`) | Giảm chiều bảng đặc trưng phụ ($d \approx 300$) & Trực quan hóa 2D/3D (`WBS-12, 15`) | **Mô hình Model-based CF chủ lực & Bộ tạo Embeddings cho Clustering/Hybrid (`WBS-13..16`)** |

---

## 7. Tủ Câu Hỏi Vấn Đáp Nhanh Cho Nhóm (Oral Defense Cheat-Sheet)

- **Câu 1 (Thầy hỏi): *Trong Slide 34 thầy nêu hạn chế của PCA khi $d = 10^4$. Em hãy tính cụ thể xem nếu tập Amazon có $d = 50.000$ sản phẩm thì PCA chuẩn gặp vấn đề gì?***  
  $\rightarrow$ **Trả lời:** Với $d = 50.000$, ma trận hiệp phương sai $C$ có kích thước $50.000 \times 50.000 = 2.5 \times 10^9$ phần tử. Lưu bằng `float64` (8 bytes) tốn đúng **20 GB RAM** chỉ cho riêng ma trận $C$, chưa kể bước trừ trung bình cột làm mất hoàn toàn tính thưa của dữ liệu và phân rã trị riêng tốn $O(d^3) \approx 1.25 \times 10^{14}$ phép tính. Ngược lại, Truncated SVD với $p = 64$ chỉ lưu $(N + M) \times 64$ số thực (vài chục MB) và nhân trực tiếp trên các ô khác không `nnz`.
- **Câu 2 (Thầy hỏi): *Trị riêng $\lambda_k$ của PCA và giá trị kỳ dị $\sigma_k$ của SVD liên hệ với nhau bằng công thức nào?***  
  $\rightarrow$ **Trả lời:** Trên ma trận đã dịch tâm $X_{adj}$, ta có $\lambda_k = \frac{\sigma_k^2}{n - 1}$, và các vector kỳ dị phải $V$ của SVD trùng khít với các vector riêng (trục thành phần chính) của ma trận hiệp phương sai $C$. Vì vậy, tỷ lệ phương sai giải thích của thành phần thứ $k$ tính qua SVD chính là $\frac{\sigma_k^2}{\sum_j \sigma_j^2} = \frac{\sigma_k^2}{\|X_{adj}\|_F^2}$.
- **Câu 3 (Thầy hỏi): *Ở Slide 33 có ghi $V V^T = I$. Điều đó đúng khi nào và khi $p < d$ thì sao?***  
  $\rightarrow$ **Trả lời:** Khi giữ đủ toàn bộ các thành phần ($p = d$), $V \in \mathbb{R}^{d \times d}$ là ma trận trực giao vuông nên cả $V^T V = I_d$ và $V V^T = I_d$ đều đúng, dữ liệu khôi phục lại nguyên vẹn 100%. Còn khi ta giảm chiều ($p < d$), $V \in \mathbb{R}^{d \times p}$ là ma trận chữ nhật nên $V^T V = I_p$, còn $V V^T \in \mathbb{R}^{d \times d}$ là ma trận chiếu trực giao hạng $p$ giúp giữ lại thành phần tín hiệu chính và loại bỏ phần nhiễu vuông góc.
