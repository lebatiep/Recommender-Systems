# WBS-09: Biểu Diễn Dữ Liệu Hỗn Hợp (TF-IDF Văn Bản + Metadata Sản Phẩm) & Chuẩn Hóa Thang Đo Feature Scaling / Standard Score

> **Học phần:** Data Mining and Machine Learning II (USTH — TS. Đoàn Nhật Quang)  
> **Giai đoạn:** Phase 1 — Data Engineering, Iterative K-Core & Baseline CF (*Bàn giao gói `data/processed/side_features_scaled.npz` cho Minh Hoàng [Phase 2], Khải Điệp [Phase 3] và Thế Anh [Phase 4]*)  
> **Phụ trách chính:** Trung Dũng | **Kiểm duyệt & Tiếp nhận:** Thế Anh  
> **Tài liệu ánh xạ:**  
> - Slide *Chapter 2 – Data Preparation and Analysis* (**Slides 3 & 10**: *Document Data $\to$ Term-Frequency Vector*; **Slides 5–9**: *Qualitative vs. Quantitative, Continuous vs. Discrete*; **Slides 16–18**: *Data Transformation into Vector Space $X \in \mathbb{R}^{M \times d}$*; **Slide 19**: *Data Normalization — Feature Scaling [Min-Max] vs. Standard Score [Z-Score]*; **Slide 20**: *Distance Measures & Scale Sensitivity*).  
> - *Labwork Classification I* (**Section 1.4**: *Apply feature normalization or standardization — Does feature scaling improve classification performance?*).

---

## 1. Biến Đổi Dữ Liệu Hỗn Hợp Đa Phương Thức Về Không Gian Vector $\mathbb{R}^{3147 \times 350}$ (Slides 5–18)

Trên tập chuẩn **Amazon `10-Core` (`M = 3,147` phụ kiện điện thoại)**, mỗi sản phẩm mang thông tin hỗn hợp gồm cả dữ liệu định tính (*Qualitative*), định lượng (*Quantitative*) lẫn văn bản tự do (*Unstructured Document Text*). Để không xảy ra **rò rỉ nhãn kiểm thử (*Zero Target Leakage*)** khi đánh giá các sản phẩm mới ở vùng **Cold-Start (`0` lượt đánh giá)**, mô-đun `src/side_features.py` chỉ trích xuất **các thuộc tính nội tại sẵn có của sản phẩm** và ánh xạ về không gian thực $X_{\text{raw}} \in \mathbb{R}^{3147 \times 350}$ qua 3 khối:

### 1.1. Khối Định Lượng Liên Tục & Rời Rạc (`4` chiều — Slides 5, 8, 9)
1. `price_usd` (*Continuous*): Giá bán USD; `38 / 3,147` sản phẩm khuyết giá (`1.21%`) được điền bằng **trung vị `$9.95`** (thay vì trung bình `$21.90` bị kéo lệch bởi nhóm điện thoại `$664.95`).
2. `log1p_price_usd` (*Log-Transformed Continuous*): $\ln(1 + \text{price})$, nén phân phối giá lệch phải (`Skewness = +6.63` ở `WBS-08`) về phân phối cân đối gần chuẩn.
3. `title_word_count` (*Discrete Count*): Số lượng từ trong tiêu đề sản phẩm.
4. `has_brand_flag` (*Binary `0/1`* — Slide 5): Cờ chỉ báo sản phẩm có thông tin thương hiệu chính danh hay không.

### 1.2. Khối Định Tính / Phân Loại Qua Mã Hóa One-Hot (`30 + 16 = 46` chiều — Slides 5 & 8)
Vì các biến phân loại danh nghĩa (*Nominal Categorical*) như danh mục phụ kiện (`Basic Cases`, `Chargers`, `Screen Protectors`, `Batteries`, `Headsets`...) không có quan hệ thứ tự lớn nhỏ tự nhiên, nếu gán trực tiếp một cột số nguyên `0, 1, ..., 29` vào khoảng cách Euclidean (**Slide 20**) sẽ tạo ra thứ tự giả tạo (`Headsets - Chargers = 3`!). Do đó:
- **Xuất mảng nhãn nguyên `category_labels` (`int32`, `[3147]`, `0..29`) + `category_names` (`[30]`)** dùng riêng làm nhãn chuẩn (*ground-truth classes*) cho kiểm định phân cụm ngoại tại (`NMI`, `Rand`, `Jaccard`) của **Khải Điệp & Tiệp** ở Phase 3.
- **Mã hóa One-Hot trực giao (`30` cột danh mục `cat_*` + `15` thương hiệu phổ biến nhất + `1` cột `brand_other_or_unknown` = `46` cột `0/1`)** đưa vào vector đặc trưng $X_{\text{raw}}$ cho **Minh Hoàng & Thế Anh**.

### 1.3. Khối Văn Bản TF-IDF Có Làm Trơn & Chuẩn Hóa $\ell_2$ (`300` chiều — Slides 3, 10, 16)
Bộ `TFIDFVectorizerScratch(max_features=300, min_df=3, max_df_ratio=0.85)` tách từ chữ thường, loại bỏ hư từ tiếng Anh (*stopwords*) và tính trọng số **TF-IDF** cho từng sản phẩm $d \in \{1..M\}$ và từ khóa $t \in \{1..300\}$:
$$\text{tf}(t, d) = \frac{\text{count}(t, d)}{\sum_{t'} \text{count}(t', d)}, \qquad \text{idf}(t) = \ln\left(\frac{1 + M}{1 + \text{df}(t)}\right) + 1, \qquad x_{d, t} = \frac{\text{tf}(t, d) \cdot \text{idf}(t)}{\|\text{tf}(d) \odot \text{idf}\|_2}$$
- Từ khóa xuất hiện đại trà như `"phone"` có $\text{idf} = 1.3065$ thấp, trong khi các thuật ngữ phân loại phụ kiện sắc nét như `"bluetooth"` ($\text{idf} = 3.3051$), `"protector"` ($\text{idf} = 2.7428$), `"usb"` ($\text{idf} = 2.6411$), `"battery"` ($\text{idf} = 2.6280$), `"charger"` ($\text{idf} = 2.4767$) tự động được đẩy trọng số lên cao!

---

## 2. Đối Chiếu Toán Học Hai Phép Chuẩn Hóa Trên Slide 19 & Hệ Quả Tới Khoảng Cách Slide 20

Theo đúng ký hiệu trên **Slide 19 (*Chapter 2 – Data Normalization*)**, với mỗi cột thuộc tính $\mathbf{f}_r \in \mathbb{R}^M$:

### 2.1. Feature Scaling (Min-Max Normalization $\to [0, 1]$ — Slide 19 Công thức 1)
$$\mathbf{f}_r' = \frac{\mathbf{f}_r - f_{\min}}{f_{\max} - f_{\min}}$$
trong đó $f_{\max}$ và $f_{\min}$ lần lượt là giá trị lớn nhất và nhỏ nhất của thuộc tính $\mathbf{f}_r$.
- **Đặc tính:** Đưa toàn bộ $350$ chiều về đúng miền bị chặn $[0.0, 1.0]$; bảo toàn nguyên vẹn giá trị `0` của các cột thưa One-Hot và TF-IDF.
- **Điểm yếu trước ngoại lai (*Outlier Compression* — minh chứng ở Panel B hình `wbs09_feature_scaling_comparison.png`):** Trên cột giá gốc `price_usd`, chỉ vì một vài mẫu điện thoại mở khóa có $f_{\max} = \$664.95$ trong khi $f_{\min} = \$0.01$, mẫu số $f_{\max} - f_{\min} = 664.94$ ép **75% phụ kiện thông thường (`<= $21.50`) co cụm lại trong dải cực hẹp $[0.000, 0.032]$**! Ngược lại, khi áp dụng Min-Max lên biến đã lấy logarit `log1p_price_usd`, phân bố trải đều khắp đoạn $[0, 1]$.

### 2.2. Standard Score (Z-Score Standardization $\to \mu = 0, \sigma = 1$ — Slide 19 Công thức 2)
$$\mathbf{f}' = \frac{\mathbf{f} - \mu}{\sigma}$$
trong đó $\mu$ là kỳ vọng và $\sigma$ là độ lệch chuẩn của thuộc tính $\mathbf{f}$.
- **Đặc tính:** Dịch tâm mọi thuộc tính về gốc tọa độ $\mu' = 0.0$ và cân bằng phương sai mọi thuộc tính hoạt động về đúng $\sigma'^2 = 1.0$ (`zscore_max_abs_mean = 0.0`, `zscore_nonconst_std = 1.0` trên file xuất thực tế!).

### 2.3. Khi Nào Dùng `X_minmax` vs. Khi Nào Dùng `X_zscore`? (Bảng Chỉ Dẫn Cho Hoàng, Điệp & Thế Anh)

| Thuật toán ở các Giai đoạn sau | Bản khuyên dùng | Lý do cơ học (Liên hệ Slide 19, Slide 20 & Lab Classification I) |
| :--- | :---: | :--- |
| **PCA trên Side-Features (`Minh Hoàng`)** | **`X_zscore`** | PCA cực đại hóa phương sai $\mathbf{e}^T C \mathbf{e}$; nếu không đưa về $\sigma = 1$, trục PC1 sẽ chỉ chạy theo cột `price_usd` ($\sigma_{\text{raw}} \approx 45.5$). |
| **k-NN & SVM RBF/Poly (`Thế Anh` — Lab I Câu 1.4)** | **`X_zscore`** | Khoảng cách Euclidean $D(\mathbf{x}_1, \mathbf{x}_2) = \sqrt{\sum (x_{1,j} - x_{2,j})^2}$ (**Slide 20**) và nhân Gaussian $\exp(-\gamma\|\mathbf{x}-\mathbf{y}\|^2)$ bị chi phối bởi biến có $\sigma$ lớn; `Z-Score` bền vững trước outlier giá `$665` hơn `Min-Max`. |
| **L1 Lasso Feature Selection (`Thế Anh`)** | **`X_zscore`** | Lượng phạt $\lambda \sum |w_j|$ phạt công bằng mọi trọng số chỉ khi các cột đầu vào có cùng độ lệch chuẩn $\sigma = 1$. |
| **K-Means++ / SOM có ghép Side-Features (`Khải Điệp`)** | **`X_minmax`** hoặc **`X_zscore`** | `X_minmax` giữ miền dương $[0, 1]$ dễ kết hợp với trọng số khoảng cách bị chặn; `X_zscore` cân bằng năng lượng từng chiều. |
| **Decision Tree & Random Forest (`Thế Anh`)** | **Bất biến thang đo** | Phép chia ngưỡng $x_{ij} \le \tau$ theo Information Gain / Gini chỉ phụ thuộc thứ tự hạng (*rank order*), nên bất biến với mọi phép biến đổi đơn điệu dương (`Raw`, `Min-Max`, `Z-Score` cho cùng kết quả!). |

---

## 3. Thông Số Thực Tế Gói Bàn Giao `data/processed/side_features_scaled.npz`

Pipeline `python -m src.side_features` chạy hoàn tất trong **`0.746 giây`**, xuất gói dữ liệu sạch `100%` không chứa `NaN`/`Inf`:
- **Kích thước ma trận (`X_raw`, `X_minmax`, `X_zscore`):** `(3147, 350)` (`float32`), khớp `1:1` theo chỉ số `item_idx = 0..3146` của tập chuẩn `amazon_10core.npz`.
- **Cấu trúc `350` đặc trưng (`feature_names`):** `4` biến định lượng (`price_usd`, `log1p_price_usd`, `title_word_count`, `has_brand_flag`) + `30` biến One-Hot danh mục phụ kiện cấp 3 + `16` biến One-Hot thương hiệu + `300` biến từ vựng `TF-IDF`.
- **Kiểm tra bất biến toán học trực tiếp trên file xuất:**
  - `X_minmax`: `global_min = 0.000000`, `global_max = 1.000000`.
  - `X_zscore`: `max_abs_column_mean = 0.0000000`, `non_constant_column_std = 1.000000`.
  - **Top-10 từ khóa TF-IDF đặc trưng nhất ngành hàng:** `case` (`0.170`), `iphone` (`0.083`), `phone` (`0.079`), `screen` (`0.068`), `battery` (`0.058`), `charger` (`0.057`), `galaxy` (`0.055`), `samsung` (`0.051`), `love` (`0.048`), `usb` (`0.041`).
