# WBS-04: Cơ Sở Lý Thuyết Phân Cụm Tăng Tốc Gợi Ý (Clustering-Based CF) & Bản Đồ Tự Tổ Chức Topo (Self-Organizing Map — SOM)

> **Học phần:** Data Mining and Machine Learning II (USTH — TS. Đoàn Nhật Quang)  
> **Giai đoạn:** Phase 0 — Khởi động & Khảo sát Lý thuyết (Chuẩn bị nội dung cho *Mục 3.3* Báo cáo cuối kỳ; bổ sung chuẩn hóa công thức toán học cho tài liệu `Clustering-CF_and_SOM.pdf`)  
> **Phụ trách chính:** Khải Điệp | **Kiểm duyệt:** Tiệp (Team Leader)  
> **Tài liệu ánh xạ:**  
> 1. Slide *Data Mining – Clustering* (51 trang — **Slide 8**: *Amazon Cell Phones Recommender*; **Slides 11–22**: *AHC*; **Slides 23–26**: *DBSCAN*; **Slides 27–34**: *K-Means*; **Slides 35–42**: *Self-Organizing Map — SOM*; **Slides 43–50**: *Internal & External Validation*).  
> 2. *Labwork 2 – Clustering* (*Section 1: K-Means Initialization & Section 2: Subspace Clustering on PCA/SVD Space*).  
> 3. X. Su & T. M. Khoshgoftaar (2009), *"A Survey of Collaborative Filtering Techniques"*, Section 3 (*Clustering CF Models*).

---

## 1. Tại Sao Cần Kết Hợp Phân Cụm (*Clustering*) Vào Hệ Gợi Ý?

Từ `WBS-02` và `WBS-03`, ta đã thấy bức tranh tiến hóa rõ rệt:
- **Memory-Based KNN (`WBS-02`):** Dự đoán trực quan theo láng giềng nhưng phải quét toàn bộ $N$ người dùng ($O(N^2 \cdot M)$), cực chậm khi $N$ lớn và nhiễu nặng trên không gian gốc nhiều chiều.
- **Truncated SVD (`WBS-03`):** Đã nén mỗi người dùng $u$ thành một vector nhúng đặc, ít nhiễu $\mathbf{p}_u \in \mathbb{R}^p$ ($p \ll M$, ví dụ $p = 32$ hoặc $64$).

Theo **Slide 8 (*Data Mining – Clustering*)** — nơi thầy Đoàn Nhật Quang lấy chính tập **Amazon `Cell Phones and Accessories`** làm ví dụ minh họa — việc áp dụng **Phân cụm không giám sát (*Unsupervised Clustering*)** trên không gian nhúng SVD $\mathbb{R}^p$ giải quyết cùng lúc **3 bài toán lớn**:
1. **Tăng tốc truy vấn gợi ý gấp $K$ lần (*Scalability*):** Nếu chia trước $N$ người dùng thành $K$ cụm đồng nhất $C_1, \dots, C_K$ (mỗi cụm trung bình $N/K$ người), khi cần gợi ý cho người dùng $u \in C_k$, hệ thống chỉ tìm láng giềng trong $C_k$ $\rightarrow$ giảm số phép so sánh từ $N$ xuống $N/K$ (ví dụ $K = 20 \implies$ giảm **95%** thời gian tìm kiếm!).
2. **Lọc sạch tài khoản nhiễu / bất thường (*Noise & Shilling Filtering*):** Các thuật toán mật độ như **DBSCAN** tự động phát hiện và tách các tài khoản spam/outlier ra khỏi các cụm khách hàng thật.
3. **Trực quan hóa cấu trúc thị trường trên mặt phẳng 2D (*Topology Visualization*):** Mạng nơ-ron **Self-Organizing Map (SOM)** trải phẳng không gian sở thích $\mathbb{R}^p$ lên một bản đồ lưới 2D bảo toàn quan hệ lân cận hình học.

---

## 2. Đối Chiếu 4 Họ Thuật Toán Phân Cụm Trong Chương Trình ML2 (Slides 11–42)

Cho tập $n$ đối tượng trong không gian đặc trưng (hoặc không gian nhúng SVD) $\mathcal{X} = \{\mathbf{x}_1, \dots, \mathbf{x}_n\} \subset \mathbb{R}^p$ (**Slide 10**).

### 2.1. Phân Cụm Phân Cấp — Agglomerative Hierarchical Clustering (AHC — Slides 13–22)
- **Cơ chế (Slide 16):** Khởi đầu mỗi điểm là 1 cụm đơn lẻ ($n$ cụm). Ở mỗi bước, gộp cặp cụm gần nhất $(C_i, C_j)$ theo quy tắc liên kết (*Single-linkage* $\min d(\mathbf{x}, \mathbf{x}')$ hoặc *Complete-linkage* $\max d(\mathbf{x}, \mathbf{x}')$ — **Slide 17**) cho tới khi tạo thành cây phân cấp **Dendrogram**; cắt cây ở mức mong muốn để thu được $K$ cụm.
- **Ưu & Nhược điểm (Slide 22):** Không cần biết trước $K$ và cây Dendrogram rất trực quan, **nhưng độ phức tạp thời gian $O(n^2)$ đến $O(n^3)$ và bộ nhớ $O(n^2)$** để lưu ma trận khoảng cách đôi một $\rightarrow$ không thể chạy trên toàn bộ hàng chục nghìn user của Amazon (trong đồ án, nhóm chạy AHC trên tập mẫu con `n = 1.500` để minh chứng thực nghiệm giới hạn $O(n^2)$ đúng theo Slide 22).

### 2.2. Phân Cụm Theo Mật Độ — DBSCAN (Slides 23–26)
Dựa trên 2 tham số: bán kính lân cận $\epsilon$ và ngưỡng mật độ tối thiểu `minPts`. Với vùng lân cận $N_\epsilon(\mathbf{x}_i) = \{\mathbf{x}_j \in \mathcal{X} \mid \|\mathbf{x}_i - \mathbf{x}_j\|_2 \le \epsilon\}$ (**Slide 24–25**):
- **Core object (Điểm lõi):** $|N_\epsilon(\mathbf{x}_i)| \ge \text{minPts}$ (nằm trong vùng dân cư đông đúc).
- **Border object (Điểm biên):** Không đủ `minPts` để làm điểm lõi, nhưng nằm trong bán kính $\epsilon$ của ít nhất một điểm lõi.
- **Noise / Outlier object (Điểm nhiễu):** Không thuộc lân cận của bất kỳ điểm lõi nào $\rightarrow$ bị gắn nhãn `-1` (**Slide 26**).
- **Vai trò trong Đồ án:** Không ép mọi người dùng phải thuộc về một cụm như K-Means; DBSCAN giúp **tách riêng các tài khoản có hành vi đánh giá dị biệt/nhiễu** trước khi chạy gợi ý.

### 2.3. Phân Cụm Theo Tâm — K-Means & K-Means++ (Slides 27–34 & Labwork 2)
Tìm $K$ vector tâm cụm (*centroids / prototypes*) $\mathcal{W} = \{\mathbf{w}_1, \dots, \mathbf{w}_K\} \subset \mathbb{R}^p$ tối thiểu hóa tổng sai số lượng tử hóa nội cụm (**Slide 27–28**):
1. **Bước Gán cụm (*Assignment*):** $\forall i \in \{1..n\}, \quad k^*(\mathbf{x}_i) = \arg\min_{k=1..K} \|\mathbf{x}_i - \mathbf{w}_k\|_2^2$.
2. **Bước Cập nhật tâm (*Update*):** $\forall k \in \{1..K\}, \quad \mathbf{w}_k = \frac{1}{n_k} \sum_{\mathbf{x}_j \in C_k} \mathbf{x}_j$.
3. Lặp lại cho đến khi các tâm hội tụ.

- **Độ phức tạp & Nút thắt khởi tạo tâm (Slide 33–34 & Labwork 2 Mục 1.2):**  
  K-Means cực nhanh với độ phức tạp tuyến tính **$\Theta(K \cdot n \cdot t)$** ($t$: số vòng lặp). Tuy nhiên, nếu chọn $K$ tâm ban đầu hoàn toàn ngẫu nhiên (*Random Initialization*), nhiều tâm có thể rơi chụm vào cùng một đám mây dữ liệu khiến thuật toán kẹt ở **cực tiểu địa phương (*local minimum*)** kém chất lượng.
- **Giải pháp thực nghiệm trong Đồ án:** Đối chiếu trực tiếp **Random Init (chạy lặp 10 lần)** với thuật toán khởi tạo thông minh **K-Means++** (chọn tâm tiếp theo với xác suất tỷ lệ thuận với bình phương khoảng cách ngắn nhất tới các tâm đã có $P(\mathbf{x}) \propto D(\mathbf{x})^2$, giúp các tâm ban đầu trải đều khắp không gian!).

---

## 3. Chuyên Đề Trọng Tâm: Bản Đồ Tự Tổ Chức Self-Organizing Map (SOM — Slides 35–42)

Được GS. **Teuvo Kohonen** giới thiệu năm 1982 (**Slide 35**), **Self-Organizing Map (SOM)** là mạng nơ-ron không giám sát kết hợp đồng thời hai nhiệm vụ: **Phân cụm (*Vector Quantization*)** và **Giảm chiều bảo toàn cấu trúc hình học (*Topology-Preserving Projection*)** lên lưới 2 chiều.

### 3.1. Kiến trúc Lưới Nơ-ron 2D (Slides 37 & 39)
Mạng gồm $S = H \times W$ nơ-ron được xếp cố định trên một lưới phẳng 2D (ví dụ lưới chữ nhật $10 \times 10 = 100$ nơ-ron). Mỗi nơ-ron thứ $r \in \{1, \dots, S\}$ mang **hai tọa độ song song**:
1. **Tọa độ vị trí cố định trên bản đồ 2D:** $\mathbf{g}_r = (\text{row}_r, \ \text{col}_r) \in \mathbb{Z}^2$.
2. **Vector trọng số (prototype) trong không gian dữ liệu:** $\mathbf{w}_r \in \mathbb{R}^p$ (cùng số chiều với vector đầu vào $\mathbf{x}_i \in \mathbb{R}^p$).

### 3.2. Thuật Toán Huấn Luyện SOM 4 Bước (Đúng Ký Hiệu Slides 38–41)

1. **Bước 1 — Khởi tạo (*Initialization* — Slide 39):** Thiết lập kích thước lưới $H \times W$ và khởi tạo các vector trọng số $\mathbf{w}_r(0) \in \mathbb{R}^p$ (lấy mẫu ngẫu nhiên từ dữ liệu hoặc trải dọc 2 trục PCA đầu tiên).
2. **Bước 2 — Tìm Nơ-ron Thắng Cuộc BMU (*Best Matching Unit* — Slide 40):**  
   Với mẫu đầu vào $\mathbf{x}_i \in \mathbb{R}^p$ tại bước lặp $t$, tìm nơ-ron có trọng số gần $\mathbf{x}_i$ nhất trong không gian $\mathbb{R}^p$:
   $$k^* = \arg\min_{k \in \{1..S\}} \|\mathbf{x}_i - \mathbf{w}_k(t)\|_2^2$$
   Ký hiệu nơ-ron thắng cuộc này là $\mathbf{w}_0 \equiv \mathbf{w}_{k^*}$.
3. **Bước 3 — Cập Nhật Quy Tắc *"Winner-Take-Most"* (Slide 41):**  
   Khác hoàn toàn với K-Means (*"Winner-Take-All"* — chỉ dịch chuyển duy nhất 1 tâm thắng cuộc), SOM kéo **cả nơ-ron thắng cuộc $\mathbf{w}_0$ lẫn các nơ-ron hàng xóm $\mathbf{w}_r$ trên lưới 2D** về phía $\mathbf{x}_i$:
   - Nơ-ron thắng cuộc BMU $\mathbf{w}_0$:
     $$\mathbf{w}_0(t+1) = \mathbf{w}_0(t) + \alpha(t) \, (\mathbf{x}_i - \mathbf{w}_0(t))$$
   - Các nơ-ron lân cận $\mathbf{w}_r$ trên lưới 2D:
     $$\mathbf{w}_r(t+1) = \mathbf{w}_r(t) + \beta_{k^*, r}(t) \, (\mathbf{x}_i - \mathbf{w}_r(t)), \qquad \text{với } \alpha(t) > \beta_{k^*, r}(t)$$
   Trong cài đặt chuẩn sử dụng **hàm lân cận Gaussian (*Neighborhood Kernel Function* — Slide 41)**:
   $$\beta_{k^*, r}(t) = \alpha(t) \cdot h_{k^*, r}(t) = \alpha(t) \cdot \exp\left(-\frac{\|\mathbf{g}_r - \mathbf{g}_{k^*}\|_2^2}{2 \sigma(t)^2}\right)$$
   *(Kiểm tra công thức: Tại chính BMU thì khoảng cách lưới $\|\mathbf{g}_{k^*} - \mathbf{g}_{k^*}\|_2 = 0 \implies h = 1 \implies$ tốc độ học đúng bằng $\alpha(t)$; càng ra xa BMU trên lưới 2D thì $h$ giảm dần về $0 \implies \beta < \alpha$!).*
4. **Bước 4 — Giảm Tốc Độ Học & Bán Kính Lân Cận Để Hội Tụ (*Convergence* — Slide 38):**  
   Theo tiến trình huấn luyện $t = 0 \dots T-1$, cả tốc độ học $\alpha(t) = \alpha_0 (1 - t/T)$ và bán kính lân cận $\sigma(t) = \sigma_0 (\sigma_{\min} / \sigma_0)^{t/T}$ giảm dần để tấm lưới 2D lúc đầu "uốn dẻo" phủ rộng khắp đám mây dữ liệu, sau đó tinh chỉnh sắc nét từng vùng cụm cục bộ (**hình minh họa trải lưới ở Slide 36**).

### 3.3. Cách Đọc Bản Đồ U-Matrix & Ưu Thế Của SOM-CF So Với K-Means-CF
- **Bản đồ khoảng cách U-Matrix (*Unified Distance Matrix*):** Tại mỗi ô nơ-ron $(r, c)$ trên lưới 2D, ta tính khoảng cách Euclidean trung bình từ $\mathbf{w}_{(r,c)}$ tới các nơ-ron kề cạnh nó trên lưới.
  - Vùng màu **sẫm / giá trị nhỏ**: Các nơ-ron sát nhau trong $\mathbb{R}^p$ $\rightarrow$ **lõi của một cụm khách hàng đồng sở thích**.
  - Dải màu **sáng / giá trị lớn**: Vách ngăn khoảng cách xa $\rightarrow$ **ranh giới tự nhiên phân tách các cụm khách hàng khác nhau**.
- **Vì sao SOM-CF khắc phục được *"Lỗi Ranh Giới Cụm" (Boundary Recall Loss)* của K-Means-CF?**
  - Trong **K-Means-CF**, chỉ số cụm `Cluster 1, Cluster 2, ..., Cluster K` là các nhãn rời rạc vô hướng. Nếu người dùng An nằm sát mép ranh giới của `Cluster 2`, một người hàng xóm cực giống An nhưng rơi sang mép bên kia thuộc `Cluster 5` sẽ **bị bỏ sót hoàn toàn**!
  - Trong **SOM-CF**, nhờ quy tắc *Winner-take-most*, hai nơ-ron nằm cạnh nhau trên lưới 2D cũng đại diện cho hai nhóm sở thích sát cạnh nhau trong $\mathbb{R}^p$! Khi An rơi vào ô BMU $(r, c)$ mà trong ô đó có quá ít người từng mua sản phẩm $i$, thuật toán tự động **mở rộng tìm kiếm ra 8 ô nơ-ron xung quanh $(r \pm 1, c \pm 1)$** (*vùng lân cận Moore $3 \times 3$*) — vừa cứu được toàn bộ láng giềng sát biên giới cụm, vừa loại bỏ hơn 90% người dùng ở xa trên bản đồ!

---

## 4. Hệ Thống 6 Chỉ Số Đánh Giá Chất Lượng Phân Cụm (Slides 43–50)

Để so sánh khách quan phân cụm trên **Không gian gốc** vs. **Không gian giảm chiều SVD** (đúng yêu cầu **Labwork 2 Mục 2.3**), đồ án sử dụng trọn bộ 6 chỉ số trong slide bài giảng (đã cài đặt trong `src/protocol.py`):

### 4.1. Internal Validation — Đánh Giá Nội Tại Không Cần Nhãn (Slides 43–44)
1. **Quantization Error (Intra-class distance sum — Slide 43) [Càng NHỎ càng tốt $\downarrow$]:**
   $$\text{QE} = \sum_{k=1}^{K} \sum_{\mathbf{x}_i \in C_k} \|\mathbf{x}_i - \mathbf{w}_k\|_2$$
2. **Davies-Bouldin Index (Slide 44) [Càng NHỎ càng tốt $\downarrow$]:** Đo tỷ số giữa độ phình nội cụm $(\mu_i + \mu_j)$ và khoảng cách giữa hai tâm cụm $d(\mathbf{w}_i, \mathbf{w}_j)$ trong trường hợp xấu nhất:
   $$\text{DB} = \frac{1}{K} \sum_{i=1}^{K} \max_{j \neq i} \left( \frac{\mu_i + \mu_j}{\|\mathbf{w}_i - \mathbf{w}_j\|_2} \right), \qquad \text{với } \mu_i = \frac{1}{n_i} \sum_{\mathbf{x} \in C_i} \|\mathbf{x} - \mathbf{w}_i\|_2$$
3. **Dunn Index (Slide 44) [Càng LỚN càng tốt $\uparrow$]:** Tỷ số giữa khoảng cách ngắn nhất của hai cụm bất kỳ chia cho đường kính cụm phình to nhất $\max_l \Delta(l)$:
   $$\text{Dunn} = \min_{1 \le i \le K} \min_{j \neq i} \left( \frac{\|\mathbf{w}_i - \mathbf{w}_j\|_2}{\max_{1 \le l \le K} \Delta(l)} \right)$$

### 4.2. External Validation — Đối Chiếu Với Nhãn Danh Mục Thật (Slides 45–50)
Khi phân cụm các sản phẩm Amazon và đối chiếu với nhãn danh mục phụ kiện thật $\mathcal{B} = \{B_1, \dots, B_L\}$ qua ma trận liên hợp $n_{lk} = |B_l \cap C_k|$ (**Slide 45**):
4. **Normalized Mutual Information — NMI (Slide 46 & 49) [Tiến về `1.0` càng tốt $\uparrow$]:** Đo lượng thông tin chung (tính bằng bit, $\log_2$) giữa phân hoạch cụm và nhãn thật.
5. **Rand Index (Slide 47 & 50) [Tiến về `1.0` càng tốt $\uparrow$]:** Tỷ lệ các cặp điểm được xếp đồng thuận (cùng cụm ở cả hai bên $N_{11}$ hoặc khác cụm ở cả hai bên $N_{00}$):
   $$\text{Rand} = \frac{N_{00} + N_{11}}{N_{00} + N_{01} + N_{10} + N_{11}} = \frac{N_{00} + N_{11}}{\binom{N}{2}}$$
6. **Jaccard Index (Slide 47 & 50) [Tiến về `1.0` càng tốt $\uparrow$]:** Khắt khe hơn Rand Index vì bỏ qua $N_{00}$ (rất lớn khi số cụm nhiều), chỉ tập trung vào các cặp thực sự cùng nhóm:
   $$\text{Jaccard} = \frac{N_{11}}{N_{11} + N_{10} + N_{01}}$$

---

## 5. Giới Hạn Của Phân Cụm 1 Chiều & Lý Do Cần Tiếp Tục Sang Bi-Clustering (Phase 3B)

Mặc dù **1-Way Clustering (K-Means++, DBSCAN, SOM)** tăng tốc mạnh mẽ và gom nhóm tốt trên không gian SVD, nó vẫn gom người dùng dựa trên **toàn bộ vector đặc trưng** (hoặc gom sản phẩm trên toàn bộ người dùng). Trong thực tế thương mại điện tử:
> *Hai khách hàng có thể đồng sở thích 100% ở nhóm "Cáp sạc nhanh Anker/UGREEN", nhưng lại hoàn toàn trái ngược nhau ở nhóm "Ốp lưng thời trang".*

Phân cụm 1 chiều không tách riêng được **cặp đồng sở thích cục bộ `(Nhóm User A × Nhóm Item B)`** — đây chính là cầu nối trực tiếp dẫn sang mô-đun **2-Way Bi-Clustering / Co-Clustering (`WBS-22..25` của Leader Tiệp)**!

---

## 6. Tủ Câu Hỏi Vấn Đáp Nhanh Cho Nhóm (Oral Defense Cheat-Sheet)

- **Câu 1 (Thầy hỏi — Câu tủ của thầy Quang): *Điểm khác biệt cốt lõi nhất giữa quy tắc cập nhật trọng số của K-Means và Self-Organizing Map (SOM) là gì?***  
  $\rightarrow$ **Trả lời:** K-Means cập nhật theo cơ chế *"Winner-Take-All"* (chỉ tâm cụm gần nhất dịch chuyển, các tâm khác đứng yên và không có quan hệ thứ tự hình học với nhau). Ngược lại, SOM gắn các nơ-ron trên một lưới liên kết topo 2D và cập nhật theo quy tắc *"Winner-Take-Most"* (Slide 41): khi nơ-ron thắng cuộc BMU $\mathbf{w}_0$ dịch chuyển với hệ số $\alpha$, nó kéo theo các nơ-ron hàng xóm trên lưới 2D cùng dịch chuyển với hệ số $\beta = \alpha \cdot h < \alpha$. Nhờ đó các cụm gần nhau trên bản đồ 2D cũng có sở thích gần nhau trong không gian gốc.
- **Câu 2 (Thầy hỏi): *Tại sao nhóm em không chạy K-Means và DBSCAN trực tiếp trên ma trận User–Item hàng nghìn chiều mà phải chạy sau bước Truncated SVD?***  
  $\rightarrow$ **Trả lời:** Vì trong không gian hàng nghìn chiều cực thưa (*Curse of Dimensionality*), khoảng cách Euclidean giữa hai điểm bất kỳ hội tụ về xấp xỉ bằng nhau và bị chi phối bởi các ô khuyết, làm DBSCAN và K-Means mất ý nghĩa hình học (như yêu cầu đối chiếu trong *Labwork 2 Mục 2.3*). Chạy trên không gian nhúng SVD $p$ chiều vừa khử nhiễu, vừa biến dữ liệu thành vector đặc giúp giảm thời gian phân cụm $\Theta(K \cdot n \cdot p \cdot t)$ đi hàng trăm lần.
- **Câu 3 (Thầy hỏi): *Khi nào Rand Index cao giả tạo mà Jaccard Index lại thấp?***  
  $\rightarrow$ **Trả lời:** Khi số lượng cụm $K$ lớn (ví dụ $K = 20$), đại đa số các cặp điểm bất kỳ đều nằm ở hai cụm khác nhau nên số cặp khác cụm $N_{00}$ cực lớn, kéo $\text{Rand} = \frac{N_{00}+N_{11}}{\binom{N}{2}}$ lên gần `0.90+` dù gom cụm bên trong chưa tốt. Jaccard Index loại bỏ $N_{00}$ khỏi cả tử và mẫu ($\frac{N_{11}}{N_{11}+N_{10}+N_{01}}$) nên phản ánh trung thực hơn nhiều độ chính xác của các cặp cùng cụm.
