# WBS-05: Cơ Sở Lý Thuyết Hệ Gợi Ý Lai (Hybrid CF), Chọn Lọc Đặc Trưng & Phân Loại Ensemble Giải Quyết Bài Toán Sparsity & Cold-Start

> **Học phần:** Data Mining and Machine Learning II (USTH — TS. Đoàn Nhật Quang)  
> **Giai đoạn:** Phase 0 — Khởi động & Khảo sát Lý thuyết (Mảnh ghép hoàn thiện *Chương 1 — Tổng quan kiến trúc* và *Mục 3.5 — Hybrid Cold-Start Classification* trong Báo cáo cuối kỳ)  
> **Phụ trách chính:** Thế Anh | **Kiểm duyệt:** Tiệp (Team Leader)  
> **Tài liệu ánh xạ:**  
> 1. R. Chen, Q. Hua, Y.-S. Chang, B. Wang, L. Zhang, & X. Kong (2018), *"A Survey of Collaborative Filtering-Based Recommender Systems: From Traditional Methods to Hybrid Methods Based on Social Networks"*, **IEEE Access**, Vol. 6, pp. 64301–64320 (`arnumber=8506344`).  
> 2. Slide *Chapter 2 – Feature Extraction and Selection* (31 trang — **Slides 13–31**: *Filters [Variance], Wrappers [$O(d^2)$], Embedded [L1 Lasso & Random Forest Importance]*).  
> 3. Slide *Data Mining – Classification I* (55 trang) & *Labwork Classification I* (**Slides 9–16**: *Problematics, Overfitting, 5-Fold CV, Bagging*; **Slides 17–19**: *k-NN*; **Slides 30–52**: *SVM Margin, Soft-Margin Slack $\xi_i$, Dual & Kernel Trick*; **Slides 53–55**: *Confusion Matrix, ROC & AUC*).  
> 4. Slide *Data Mining – Classification II* (24 trang đánh số) & *Labwork Classification II* (**Slides 2–6**: *Ensemble Binomial Law*; **Slides 9–22**: *Decision Tree, Entropy & Information Gain*; **Slides 7–8, 12–13, 23–24**: *Random Forest $K = 100$, $\Theta(Kdn\log n)$*).

---

## 1. Vì Sao Lọc Cộng Tác Thuần Túy (Pure CF) Tê Liệt Trước Sparsity & Cold-Start?

Qua 3 mô-đun đầu tiên của đồ án (`WBS-02` Memory-KNN, `WBS-03` Truncated SVD, `WBS-04` Clustering & SOM-CF), ta thấy mọi thuật toán **Lọc cộng tác thuần túy (*Pure Collaborative Filtering*)** đều chỉ khai thác duy nhất ma trận tương tác lịch sử $R \in \mathbb{R}^{N \times M}$. Theo bài khảo sát tổng quan **Chen et al. (IEEE Access, 2018, `#8506344`)**, cách tiếp cận đơn nguồn này vấp phải **2 tử huyệt cấu trúc** trên các sàn thương mại điện tử quy mô lớn như Amazon:

1. **Độ thưa cực đoan (*Extreme Data Sparsity* — $>99.9\%$ ô trống):**  
   Khi một sàn có hàng trăm nghìn phụ kiện điện thoại nhưng mỗi khách hàng chỉ mua vài món, xác suất hai người dùng cùng đánh giá chung một tập sản phẩm (*co-rated set* $I_{uv} = I_u \cap I_v$) sụt giảm mạnh. Hệ quả là ma trận tương đồng Cosine/Pearson chứa đầy số `0` hoặc ước lượng nhiễu trên $1\text{–}2$ sản phẩm trùng ngẫu nhiên.
2. **Bài toán Khởi động lạnh (*The Cold-Start Problem* — $\le 3$ tương tác):**  
   - **New Item Cold-Start:** Một chiếc ốp lưng iPhone hoặc củ sạc GaN vừa lên kệ chưa có (hoặc mới có $1\text{–}3$) lượt đánh giá $\rightarrow$ cột tương ứng trong $R$ gần như rỗng $\rightarrow$ Item-KNN không tìm được láng giềng, còn vector tiềm ẩn SVD $\mathbf{q}_i \approx \mathbf{0}$.
   - **New User Cold-Start:** Khách hàng mới đăng ký tài khoản hoặc khách vãng lai chỉ mới chấm điểm $\le 3$ món hàng $\rightarrow$ vector $\mathbf{p}_u \approx \mathbf{0}$, rơi vào biên nhiễu của cụm K-Means/SOM $\rightarrow$ mọi mô hình CF thuần túy chỉ có thể trả về trung bình toàn cục $\mu$ (tương đương đoán mò `ROC-AUC` $\approx 0.50$).

**Giải pháp chuyển dịch sang Hệ Gợi Ý Lai (*Hybrid CF Architecture* — Chen et al., 2018):**  
Chen et al. chỉ ra rằng chìa khóa phá vỡ bức tường Cold-Start là **Tích hợp Đa nguồn Dữ liệu (*Multi-Source Data Integration*)**: kết hợp **tín hiệu cộng tác tiềm ẩn** (từ ma trận đánh giá $R$) với **đặc trưng nội dung & ngữ cảnh bên lề (*Side / Content / Contextual Features*)** vốn **luôn sẵn có ngay từ giây đầu tiên sản phẩm lên kệ** (giá bán, danh mục phụ kiện, thương hiệu, vector văn bản TF-IDF mô tả/review, và thống kê độ phổ biến).

---

## 2. Sơ Đồ Kiến Trúc Tổng Thể Hybrid CF 4 Giai Đoạn Của Nhóm

Sơ đồ dưới đây kết nối mạch lạc toàn bộ công việc của **5 thành viên** từ Giai đoạn 1 đến Giai đoạn 4 (dùng trực tiếp cho **Chương 1** và **Mục 3.5** Báo cáo cuối kỳ):

```mermaid
flowchart TD
    subgraph S1["Stage 1: Data Prep, K-Core & Baseline (Trung Dũng)"]
        RAW["Amazon Cell Phones & Accessories<br/>Reviews + Metadata JSON.gz"] --> KCORE["Iterative K-Core Filtering<br/>(5-core / 10-core / 15-core)"]
        KCORE --> SPLIT["Frozen 80/20 Train-Test Split<br/>+ Cold-Start Subset (<= 3 ratings)"]
        RAW --> SIDE["Scaled Content & Side Features<br/>(Price, Category, Brand, TF-IDF, Popularity)"]
        SPLIT --> MEM["Memory-Based User/Item-KNN<br/>(Cosine & Pearson Baselines)"]
    end

    subgraph S2["Stage 2: Dimensionality Reduction (Minh Hoàng)"]
        SPLIT --> SVD["Truncated SVD (80-90% Variance)<br/>Latent Vectors p_u, q_i & Dot Score"]
    end

    subgraph S3["Stage 3: 1-Way & 2-Way Clustering (Khải Điệp & Leader Tiệp)"]
        SVD --> CLUST["1-Way Clustering on SVD Space<br/>K-Means++, DBSCAN Noise Mask, 2D SOM BMU"]
        SPLIT --> BICLUST["2-Way Spectral Bi-Clustering<br/>& Co-Clustering Block Affinity (u, i)"]
    end

    subgraph S4["Stage 4: Feature Selection & Hybrid Cold-Start Classification (Thế Anh)"]
        SVD --> FUSE["Hybrid Feature Vector x_(u,i) in R^d<br/>[CF Latent + Cluster/SOM + BiCluster + Content Side Features]"]
        CLUST --> FUSE
        BICLUST --> FUSE
        SIDE --> FUSE
        FUSE --> FS["Feature Selection (p_sel < d)<br/>1. Filter: Variance Threshold<br/>2. Embedded: Lasso (L1) & RF Importance"]
        FS --> CLF["5-Fold Stratified CV Classifiers<br/>Label y = 1 (Rating >= 4.0) vs. 0 (< 4.0)<br/>• k-NN Classifier<br/>• SVM (Linear, Poly, Gaussian RBF)<br/>• Decision Tree vs. Random Forest (K = 100)"]
        CLF --> EVAL["Evaluation on Standard Test & Cold-Start<br/>Confusion Matrix, Precision, Recall, ROC-AUC & Runtime"]
    end
```

**Cơ chế tự thích nghi thông minh (*Graceful Fallback Mechanism*) của Vector Lai $\mathbf{x}_{u,i}$:**
- Khi $(u, i)$ là cặp **Warm** (nhiều lịch sử tương tác): Các chiều đặc trưng cộng tác ($\mathbf{p}_u^T \mathbf{q}_i$, điểm dự đoán cụm SOM/K-Means, độ lệch khối đồng phân cụm Bi-Cluster) mang tín hiệu phân tách cực mạnh.
- Khi $(u, i)$ rơi vào vùng **Cold-Start ($\le 3$ tương tác)**: Khi tín hiệu CF suy yếu về hằng số nền, bộ phân loại phi tuyến (SVM-RBF / Random Forest) tự động chuyển trọng tâm quyết định sang nhánh **đặc trưng nội dung** (mức giá tương thích, danh mục phụ kiện, độ tương đồng TF-IDF, cờ `is_cold_start`), giữ cho `ROC-AUC` vẫn cao vượt trội thay vì sụp đổ về `0.50`!

---

## 3. Chọn Lọc Đặc Trưng Cho Vector Lai (Feature Selection — Chapter 2, Slides 1–31)

Sau khi nối đa nguồn dữ liệu ở `WBS-26`, vector lai $\mathbf{x}_{u,i} \in \mathbb{R}^d$ có hàng trăm chiều (nhúng SVD + one-hot cụm/danh mục + 300 từ khóa TF-IDF), chứa nhiều chiều dư thừa hoặc nhiễu. Khác với **Feature Extraction** ở `WBS-03` (PCA/SVD chiếu và trộn thành trục tọa độ mới mất tính giải thích gốc), **Feature Selection (Slide 4 & 13)** chọn ra tập con tối ưu $p_{\text{sel}} < d$ từ chính các đặc trưng ban đầu để giảm chi phí lưu trữ, chống Overfitting và giải thích rõ *"yếu tố nào khiến khách hàng thích sản phẩm?"* (**Slide 5**).

Bảng đối chiếu 3 chiến lược chọn lọc đặc trưng theo **Slides 14–31**:

| Họ phương pháp | Đại diện trong Slide | Cơ chế toán học | Độ phức tạp & Đánh giá (Slide 31) |
| :--- | :--- | :--- | :--- |
| **1. Filter** (*Slides 15–20*) | **Variance Threshold** (*Slide 16*) | Tính phương sai từng cột $\text{Var}(X_j) = \frac{1}{n}\sum_{i=1}^n (x_{ij} - \bar{x}_j)^2$; loại bỏ các cột có $\text{Var}(X_j) \le \tau \approx 0$ (biến gần như hằng số, không mang thông tin phân lớp). | Cực nhanh $O(n \cdot d)$, độc lập với bộ phân loại, nhưng bỏ qua tương tác giữa các đặc trưng và nhãn $y$. |
| **2. Wrapper** (*Slides 21–24*) | **Forward / Backward Search** | Coi bộ phân loại là "hộp đen", lặp thử thêm/bớt từng biến và chấm điểm trên tập validation. | Chính xác cho 1 kịch bản cụ thể nhưng **độ phức tạp bậc cao $O(d^2)$ lần huấn luyện**, không khả thi khi $d$ hàng trăm chiều trên tập Amazon lớn. |
| **3. Embedded** (*Slides 25–30*) | **L1-Regularization (Lasso)** & **Random Forest Importance** | Trích xuất độ quan trọng ngay trong lúc huấn luyện mô hình: kết hợp tốc độ của Filter và xét được tương tác đặc trưng của Wrapper! | Chi phí hợp lý, hiệu năng cao — **được nhóm chọn làm trụ cột chính bên cạnh bước lọc sơ bộ Variance Filter**. |

- **Công thức L1-Regularization / Lasso (*Slides 26–27*):** Cộng thêm tổng trị tuyệt đối trọng số vào hàm mất mát:
  $$\mathcal{J}_{\text{Lasso}}(\mathbf{w}, b) = \frac{1}{2n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 + \lambda \sum_{j=1}^{m} |w_j|$$
  Do hình học góc nhọn của chuẩn $\ell_1$, tham số phạt $\lambda > 0$ ép trọng số $w_j$ của các đặc trưng vô ích về **đúng bằng `0`** (*exact sparsity*), tự động loại bỏ biến nhiễu.
- **Độ quan trọng đặc trưng từ Random Forest (*Slides 28–29*):** Mỗi cây quyết định trong rừng đo tổng mức tăng độ tinh khiết tại các nút lá (*increment in leaves purity* qua **Information Gain** hoặc **Gini Index**) mỗi khi đặc trưng $j$ được dùng để chia nhánh, sau đó lấy trung bình trên toàn bộ $K$ cây.

---

## 4. Cơ Sở Toán Học Các Bộ Phân Loại Hybrid & Kiểm Soát Overfitting (Classification I & II)

Đặt bài toán gợi ý lai dưới dạng **Phân loại nhị phân có giám sát (*Supervised Binary Classification* — Classification I, Slides 10 & 20)**:
- Tập huấn luyện gồm $n$ cặp tương tác $(\mathbf{x}_i, y_i)$ với $\mathbf{x}_i \in \mathbb{R}^{p_{\text{sel}}}$.
- Nhãn mục tiêu theo ngưỡng chuẩn `config.yaml`: $y_i = +1$ (hoặc `1` — *Khách hàng hài lòng / Khuyên dùng*) nếu $\text{Rating} \ge 4.0$, và $y_i = -1$ (hoặc `0` — *Không phù hợp*) nếu $\text{Rating} < 4.0$.

### 4.1. Kiểm soát Overfitting bằng 5-Fold Cross-Validation & Bagging (Classification I, Slides 9–16)
- **Hiện tượng Overfitting (Slide 11):** Khi mô hình có quá nhiều tham số so với số lượng mẫu, nó "học vẹt" cả nhiễu ngẫu nhiên trong tập train (đường lỗi train giảm sâu nhưng đường lỗi test vòng ngược tăng vọt).
- **K-Fold Cross-Validation ($k = 5$ — Slides 13–14):** Khác với *Leave-$p$-out* đòi hỏi $C_n^p$ lần huấn luyện bất khả thi (ví dụ Slide 15: $n = 100, p = 30 \implies C_{100}^{30} \approx 3 \times 10^{25}$!), **5-Fold Stratified CV** chia dữ liệu thành 5 phần cân bằng tỷ lệ lớp: luân phiên dùng `4` phần để học và `1` phần để kiểm định, giúp chọn siêu tham số ($k$ của KNN; $C, \gamma$ của SVM; chiều sâu cây) khách quan và giảm phương sai ước lượng.

### 4.2. k-Nearest Neighbors Classifier (Classification I, Slides 17–19 & Lab I)
- **Cơ chế:** Phương pháp phi tham số (*non-parametric*), không tốn bước huấn luyện. Với mẫu kiểm thử mới $\mathbf{x}_0$, tìm $k$ điểm huấn luyện gần nhất trong không gian đặc trưng lai (đã chuẩn hóa Z-score theo *Lab I Câu 1.4*) và gán nhãn theo **đa số phiếu bầu (*majority vote*)**.
- **Ưu / Nhược điểm (Slide 19):** Đơn giản, dễ hiểu nhưng thời gian dự đoán chậm $O(n \cdot d)$ cho mỗi truy vấn và độ chính xác thường thấp hơn SVM và Random Forest khi có nhiều đặc trưng nhiễu.

### 4.3. Support Vector Machines — Cực Đại Hóa Lề & Kernel Trick (Classification I, Slides 30–52 & Lab I)
Trong vô số siêu phẳng phân tách tuyến tính $\Delta(\mathbf{w}, b) = \{\mathbf{x} \in \mathbb{R}^d \mid \mathbf{w}\mathbf{x}^T + b = 0\}$ (**Slide 30**), **SVM** (Vapnik, 1995 — nguyên lý *Structural Risk Minimization*, **Slides 32–33**) tìm siêu phẳng nằm **cách xa dữ liệu của cả hai lớp nhất**.

1. **Lề hình học (*Geometrical Margin* — Slides 34–39):**  
   Khoảng cách vuông góc từ điểm $\mathbf{x}_i$ tới siêu phẳng là $\text{dist}(\mathbf{x}_i, \Delta) = \frac{|\mathbf{w}\mathbf{x}_i^T + b|}{\|\mathbf{w}\|_2}$. Chuẩn hóa biên hỗ trợ $\mathbf{w}\mathbf{x}^T + b = \pm 1$, độ rộng lề giữa hai lớp là $m = \frac{2}{\|\mathbf{w}\|_2}$. Cực đại hóa lề tương đương cực tiểu hóa $\frac{1}{2}\|\mathbf{w}\|_2^2$.
2. **Biến bù $\xi_i$ cho dữ liệu không tách tuyến tính hoàn hảo (*Soft-Margin Primal* — Slide 46):**  
   Hành vi mua sắm của người dùng luôn có nhiễu chồng lấn; SVM đưa vào biến bù sai số (*slack variables*) $\xi_i \ge 0$ và hệ số phạt $C > 0$:
   $$\min_{\mathbf{w}, b, \boldsymbol{\xi}} \ \frac{1}{2}\|\mathbf{w}\|_2^2 + C \sum_{i=1}^{n} \xi_i \qquad \text{s.t.} \quad y_i(\mathbf{w}\mathbf{x}_i^T + b) \ge 1 - \xi_i, \ \ \xi_i \ge 0 \ \ (\forall i = 1..n)$$
   *(Ý nghĩa của $C$: $C$ lớn phạt nặng lỗi phân loại $\rightarrow$ lề hẹp, dễ overfit; $C$ nhỏ cho phép một số điểm vi phạm lề để giữ siêu phẳng mượt, tổng quát hóa tốt hơn).*
3. **Bài toán Đối ngẫu (*Dual Problem*) & Thủ thuật Nhân (*Kernel Trick* — Slides 43–52):**  
   Lập hàm Lagrange và triệt tiêu đạo hàm theo $\mathbf{w}, b$, kết hợp ánh xạ phi tuyến $\phi: \mathbb{R}^d \to \mathcal{H}$ lên không gian chiều cao nơi dữ liệu trở nên tách tuyến tính (**Slide 49**), ta thu được bài toán đối ngẫu chỉ phụ thuộc vào tích vô hướng $K(\mathbf{x}_i, \mathbf{x}_j) = \phi(\mathbf{x}_i)\phi(\mathbf{x}_j)^T$ (**Slides 47 & 50**):
   $$\max_{\boldsymbol{\alpha}} \ \sum_{i=1}^{n} \alpha_i - \frac{1}{2}\sum_{i=1}^{n}\sum_{j=1}^{n} \alpha_i \alpha_j y_i y_j K(\mathbf{x}_i, \mathbf{x}_j) \qquad \text{s.t.} \quad 0 \le \alpha_i \le C, \quad \sum_{i=1}^{n} \alpha_i y_i = 0$$
   - Chỉ một tập nhỏ các điểm nằm sát hoặc vi phạm biên lề mới có $\alpha_i > 0$ — chúng được gọi là **Support Vectors (SV — Slide 44)**.
   - Hàm quyết định cho mẫu mới $\mathbf{z}$: $D(\mathbf{z}) = \text{sign}\left(\sum_{j \in \text{SV}} \alpha_j y_j K(\mathbf{x}_j, \mathbf{z}) + b\right)$.
   - **3 hàm Kernel chuẩn đối chiếu trong Đồ án (*Slide 51 & Lab I Câu 2.3*):**
     - **Linear Kernel:** $K(\mathbf{x}, \mathbf{y}) = \mathbf{x}\mathbf{y}^T$
     - **Polynomial Kernel (bậc $d$):** $K(\mathbf{x}, \mathbf{y}) = (\mathbf{x}\mathbf{y}^T + 1)^d$ *(Slide 52 minh họa ánh xạ tường minh $\mathbb{R}^2 \to \mathbb{R}^3$: $\phi(x_1, x_2) = (x_1^2, x_2^2, \sqrt{2}x_1 x_2)$)*
     - **Gaussian RBF Kernel:** $K(\mathbf{x}, \mathbf{y}) = \exp\left(-\frac{\|\mathbf{x} - \mathbf{y}\|_2^2}{2\sigma^2}\right) = \exp\left(-\gamma \|\mathbf{x} - \mathbf{y}\|_2^2\right)$

### 4.4. Decision Tree vs. Random Forest Ensemble ($K = 100$ Cây — Classification II, Slides 2–24 & Lab II)

#### (a) Tại sao mô hình Tập hợp (*Ensemble*) lại đánh bại mô hình đơn lẻ? (Chứng minh Nhị thức Slide 4)
Giả sử ta xây dựng $K = 25$ bộ phân loại cơ sở độc lập (*experts*), mỗi bộ có xác suất đoán sai $e = 0.35$ (tức chỉ đúng $65\%$) rồi lấy biểu quyết đa số (*majority vote*). Bộ tập hợp chỉ đoán sai khi có ít nhất $13/25$ chuyên gia cùng sai đồng thời (**Slide 4**):
$$e_{\text{ensemble}} = \sum_{i=13}^{25} \binom{25}{i} e^i (1 - e)^{25 - i} = \sum_{i=13}^{25} \binom{25}{i} (0.35)^i (0.65)^{25 - i} \approx 0.0604 \ (6.0\%)$$
Tỷ lệ lỗi sụt giảm ngoạn mục gần **6 lần** (từ `35%` xuống `6%`) nhờ định luật số lớn (**Slide 6**)!

#### (b) Đơn cây Quyết định (*Decision Tree*) — Entropy & Information Gain (Slides 9–22)
Tại mỗi nút trong, cây tìm thuộc tính $r$ và ngưỡng chia tách tập hiện tại ($n$ mẫu thuộc $C$ lớp, độ hỗn tạp ban đầu $E_0$) thành các nút con ($n_i$ mẫu, độ hỗn tạp $E_i$) sao cho **Độ lợi thông tin (*Information Gain* $I_r$ — Slide 16)** đạt cực đại:
$$I_r = E_0 - \sum_{i=1}^{k} \frac{n_i}{n} E_i, \qquad \text{với Entropy: } E = \sum_{c=1}^{C} -\frac{n_c}{n} \log_2 \frac{n_c}{n}$$
- *Kiểm chứng ví dụ số của thầy Quang (Slides 17–19):* Tập gốc `30` mẫu (`16` xanh, `14` hồng) rất hỗn tạp có $E_0 = -\frac{16}{30}\log_2\frac{16}{30} - \frac{14}{30}\log_2\frac{14}{30} \approx 0.997$ (Slide lấy tròn $0.99$). Phép chia tách thành nhánh 1 (`[4+, 13-]`, $E_1 \approx 0.787$) và nhánh 2 (`[12+, 1-]`, $E_2 \approx 0.391$) đem lại độ lợi thông tin $I_r = E_0 - \frac{17}{30}(0.787) - \frac{13}{30}(0.391) \approx 0.38$. Tương tự ở **Slides 20–22** trên tập `[29+, 35-]`, thuộc tính $A_1$ cho $I(A_1) \approx 0.27 > I(A_2) \approx 0.12$ nên $A_1$ được chọn làm nút gốc.
- **Điểm yếu của đơn cây DT:** Nếu phát triển cây tới khi mọi nút lá thuần khiết `100%` ($E = 0$), cây sẽ tạo ra quá nhiều nhánh nhỏ khớp chặt vào nhiễu huấn luyện $\rightarrow$ **phương sai cao, dễ bị Overfitting**.

#### (c) Random Forest ($K = 100$ Cây — Slides 7–8, 12–13, 23–24 & Lab II)
Để các cây trong rừng vừa mạnh (*high strength*) vừa **ít tương quan với nhau (*low correlation between trees* — Slide 8)**, thuật toán Random Forest trên **Slide 12** cài đặt **2 tầng ngẫu nhiên**:
1. **Bước 1 — Bootstrap Sampling (Slide 13):** Từ tập gốc $\mathcal{X}$ cỡ $n$, rút ngẫu nhiên **có hoàn lại (*with replacement*)** $n$ phần tử để tạo ra $K = 100$ tập huấn luyện $\mathcal{X}_1, \dots, \mathcal{X}_K$ (đúng yêu cầu $K = 100$ của *Lab Classification II Mục 2*).
2. **Bước 2 — Random Feature Subspace Split (Slide 12):** Trên mỗi tập $\mathcal{X}_k$, xây dựng một cây quyết định không cắt tỉa (*un-pruned tree*), nhưng **tại mỗi nút chia bên trong, chỉ rút ngẫu nhiên $m < d$ đặc trưng** (thường chọn $m = \lfloor\sqrt{d}\rfloor$) và tìm phép chia tối ưu *chỉ trong $m$ đặc trưng đó*. (Nếu không có bước $m < d$ này, một vài đặc trưng quá mạnh như `svd_dot` sẽ luôn chiếm vị trí nút gốc ở mọi cây, làm 100 cây giống hệt nhau!).
3. **Bước 3 — Tổng hợp Dự đoán (Slide 12 & 23):** Cho mẫu kiểm thử đi từ gốc xuống lá trên cả $K = 100$ cây, lấy trung bình xác suất lớp dương và quyết định bằng **Majority Vote**.
- **Ưu điểm & Độ phức tạp (Slide 24):** Chống Overfitting cực tốt nhờ giảm phương sai qua Bagging, không cần cắt tỉa cây, bền vững trước nhiễu/outlier (đặc biệt ở vùng **Cold-Start**!), dễ song song hóa trên nhiều nhân CPU với độ phức tạp lý thuyết **$\Theta(K \cdot d \cdot n \log n)$**.

---

## 5. Đo Lường Công Bằng Khi Dữ Liệu Lệch Lớp: Confusion Matrix, ROC & AUC (Classification I, Slides 53–55)

Trên dữ liệu đánh giá Amazon, tỷ lệ đánh giá tích cực (`Rating >= 4.0`) thường chiếm tới `75%–80%` (*Imbalance of data* — **Slide 9**). Nếu một mô hình ngây thơ đoán tất cả mọi sản phẩm đều là `1 (Thích)`, nó vẫn đạt `Accuracy = 80%` dù hoàn toàn vô dụng! Vì vậy, giao thức thực nghiệm của nhóm (`src/protocol.py`) bắt buộc báo cáo đầy đủ **Slides 53–55**:
- **Confusion Matrix (`TP, FP, FN, TN` — Slide 53):**
  - $\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}$ (*Trong các sản phẩm hệ thống khuyên mua, bao nhiêu % khách thực sự thích?*)
  - $\text{Recall (TPR)} = \frac{\text{TP}}{\text{TP} + \text{FN}}$ (*Trong toàn bộ sản phẩm khách thực sự thích, hệ thống tìm ra được bao nhiêu %?*)
  - $\text{Accuracy} = \frac{\text{TP} + \text{TN}}{P + N}$ và $\text{Error Rate} = 1 - \text{Accuracy}$ (*Lab II*).
- **Đường cong ROC & Diện tích AUC (*Area Under ROC Curve* — Slides 54–55):**  
  Biểu diễn `TPR` theo `FPR` ($\frac{\text{FP}}{\text{FP} + \text{TN}}$) khi quét qua mọi ngưỡng xác suất cắt $\tau \in [0, 1]$. **ROC-AUC** đánh giá khả năng xếp hạng đúng sản phẩm tốt cao hơn sản phẩm tồi bất kể độ lệch lớp (`AUC = 0.5`: đoán ngẫu nhiên dọc đường chéo; `AUC -> 1.0`: phân tách hoàn hảo).

---

## 6. Tủ Câu Hỏi Vấn Đáp Nhanh Cho Nhóm (Oral Defense Cheat-Sheet)

- **Câu 1 (Thầy hỏi): *Tại sao trong Random Forest, ngoài việc lấy mẫu Bootstrap có hoàn lại ở từng cây, tại mỗi nút chia ta lại phải giới hạn chọn ngẫu nhiên $m < d$ đặc trưng?***  
  $\rightarrow$ **Trả lời:** Theo **Slide 8 & 12 (*Classification II*)**, sai số tổng quát hóa của rừng phụ thuộc vào hai yếu tố: độ mạnh của từng cây và **hệ số tương quan giữa các cây**. Nếu xét toàn bộ $d$ đặc trưng ở mọi nút (như Bagging thuần túy), một vài đặc trưng trội nhất sẽ luôn được chọn ở nút gốc của hầu hết các cây, làm các cây tương quan mạnh với nhau và hạn chế khả năng triệt tiêu phương sai khi bỏ phiếu. Giới hạn ngẫu nhiên $m < d$ đặc trưng ở mỗi nút buộc các cây khai thác đa dạng cả đặc trưng CF lẫn đặc trưng nội dung (giá, danh mục, TF-IDF), giúp khử tương quan (*decorrelate*) và cứu hiệu năng ở vùng Cold-Start.
- **Câu 2 (Thầy hỏi): *Kernel Trick trong SVM giải quyết bài toán gì và vai trò của tham số $C$ cùng biến bù $\xi_i$ là gì?***  
  $\rightarrow$ **Trả lời:** Khi ranh giới giữa sản phẩm *"Thích"* và *"Không thích"* phi tuyến tính trong không gian gốc $\mathbb{R}^d$, ta muốn ánh xạ dữ liệu qua $\phi(\mathbf{x})$ lên không gian chiều rất cao để tách phẳng, nhưng tính trực tiếp $\phi(\mathbf{x})$ quá tốn kém (**Slide 49**). Nhờ bài toán đối ngẫu SVM chỉ chứa tích vô hướng $\phi(\mathbf{x}_i)\phi(\mathbf{x}_j)^T$, hàm nhân $K(\mathbf{x}_i, \mathbf{x}_j)$ tính thẳng giá trị tích vô hướng đó ngay trong không gian gốc (**Slide 50–51**). Trong khi đó, $\xi_i \ge 0$ cho phép các điểm nhiễu nằm lấn vào vùng lề, còn $C$ cân bằng giữa việc mở rộng lề $\frac{2}{\|\mathbf{w}\|}$ và phạt tổng lỗi vi phạm $C\sum \xi_i$ (**Slide 46**).
- **Câu 3 (Thầy hỏi): *Sự khác biệt bản chất giữa giảm chiều bằng SVD ở Giai đoạn 2 và chọn lọc đặc trưng bằng Lasso / RF ở Giai đoạn 4 là gì?***  
  $\rightarrow$ **Trả lời:** Theo **Slide 4 (*Feature Extraction & Selection*)**, SVD là **Feature Extraction** — nó trộn tuyến tính toàn bộ hàng nghìn sản phẩm thành $p$ nhân tố ẩn trừu tượng mới để nén ma trận thưa. Ngược lại, Lasso (phạt chuẩn $\ell_1$: $\lambda\sum |w_j|$) và RF Importance ở Giai đoạn 4 là **Embedded Feature Selection** — chúng giữ nguyên ý nghĩa vật lý của từng cột trong vector lai và chọn lọc đúng tập con $p_{\text{sel}} < d$ biến đóng góp thật sự cho nhãn phân loại, vừa tăng độ chính xác vừa giải thích được nguyên nhân gợi ý.
