# Phân tích & Thiết kế Bổ sung Hard Negative cho RAA-KGC

> **Mục tiêu:** Bổ sung thêm các **Hard Negatives** nối vào phía sau ma trận `hr_logits` (không làm thay đổi các In-batch Negatives gốc), tận dụng embedding từ mô hình BERT cũ tính 1 lần để tiết kiệm phần cứng, giảm thiểu **False Negatives (FN)** ẩn, và đánh giá xem có phương án nào tối ưu hơn không.

---

## 1. Kiến trúc nối thêm Hard Negative vào phía sau (Không phá vỡ Negative của Batch)

Hiện tại trong `RAA-KGC/models.py` (hàm `compute_logits`, nhánh `output_dict['related'] == True`, dòng 203–222):
- `hr_logits` ban đầu có kích thước `(B, B)` từ phép nhân `hr_vector.mm(tail_vector.t())` — đây là tập **In-batch Negatives** gốc.
- Khi bật `use_self_negative`, code nối thêm 1 cột vào cuối (`dim=-1`), thành `(B, B + 1)`.
- Trong `RAA-KGC/trainer.py`:
  - Dòng 171 (`self.criterion(hr_logits, hr_labels)`): `hr_labels = [0, 1, ..., B-1]` vẫn khớp đúng với vị trí đường chéo của `B` cột đầu tiên, còn tất cả các cột nối thêm ở phía sau tự động đóng vai trò là **mẫu âm** trong mẫu số của Softmax.
  - Dòng 173 (`self.criterion(hr_logits[:, :self.args.batch_size].t(), hr_labels)`): Đã cắt sẵn `[:, :batch_size]` trước khi chuyển vị để tính loss chiều ngược (`tail -> hr`), nên việc nối thêm `K` cột ở cuối hoàn toàn **không làm hỏng** logic tính loss 2 chiều hiện tại.

### Dòng chảy tensor khi nối thêm `K` Hard Negatives:

$$\text{hr\_logits } (B, B) \xrightarrow{\text{nối Self-Neg}} (B, B+1) \xrightarrow{\text{nối } K \text{ Hard Neg}} (B, B + 1 + K)$$

Cụ thể, với mỗi mẫu $i$ trong batch, ta có `K` vector hard negative `hard_neg_vecs[i]` kích thước `(K, 768)`:
1. Tính tích vô hướng riêng cho từng hàng:
   $$\text{hard\_logits} = \text{bmm}(\text{hr\_vector.unsqueeze}(1), \text{hard\_neg\_vecs.transpose}(1, 2)).\text{squeeze}(1) \quad \text{shape: } (B, K)$$
2. Nhân với nhiệt độ `self.log_inv_t.exp()` và một hệ số trọng số `hard_neg_weight` (ví dụ `0.3` – `0.5`, tương tự cách `models.py:L265` đang làm cho `pre_batch_weight`).
3. Nối vào cuối `hr_logits` bằng `torch.cat([hr_logits, hard_logits], dim=-1)`.

---

## 2. Đánh giá phương án: Dùng BERT cũ embed toàn bộ Tail 1 lần rồi lưu lại

### Cách hoạt động dự kiến
1. **Tiền xử lý (chạy 1 lần duy nhất trước khi train):**
   - Dùng `tail_bert` của mô hình cũ (hoặc `bert-base-uncased` / checkpoint đã train sẵn) chạy qua `predict_by_entities` (trong `RAA-KGC/predict.py:L85-L105`, có `@torch.no_grad()` nên rất nhẹ) để tạo ma trận embedding toàn bộ thực thể `E_cache` kích thước `(N_entities, 768)` và lưu ra đĩa (`.pt` / `.npy`).
   - Ví dụ với WN18RR (~40.943 thực thể, vector `768` chiều):
     - `float32` chỉ tốn ~**125 MB** RAM/VRAM (`float16` chỉ ~**63 MB**). Hoàn toàn nhẹ cho phần cứng.
2. **Tìm Hard Negatives cho từng mẫu train:**
   - Tính độ tương đồng giữa tail đúng `t` (hoặc vector `hr` từ model cũ) với `E_cache` để lấy ra danh sách `K` ID tương đồng cao nhất cho mỗi triplet/entity, lưu kèm index.
3. **Khi vào vòng lặp Train:**
   - Có **2 cách dùng** bảng `E_cache` này:
     - **Cách 2A (Dùng luôn vector tĩnh từ `E_cache`):** Không cần chạy lại BERT, chỉ index `E_cache[hard_neg_ids]` rồi nhân với `hr_vector` hiện tại.
     - **Cách 2B (Chỉ lấy ID từ `E_cache`, không dùng vector tĩnh):** Mỗi batch chỉ lấy `K` ID cứng, nhưng encode lại bằng `tail_bert` hiện tại (hoặc trong `with torch.no_grad():`).

### Phân tích Ưu / Nhược điểm của phương án dùng BERT cũ lưu 1 lần

| Tiêu chí | Cách 2A (Lưu & dùng luôn vector tĩnh của BERT cũ) | Cách 2B (Chỉ lưu ID, encode lại bằng `tail_bert` lúc train) |
| :--- | :--- | :--- |
| **Chi phí phần cứng lúc train** | **Gần như 0%** (chỉ tốn tra bảng tensor + nhân ma trận nhỏ `(B, K)`). | Tốn thêm `B * K` lần forward qua `tail_bert` (nếu bọc `no_grad` thì không tốn VRAM cho graph backprop, nhưng vẫn chậm thời gian forward). |
| **Vấn đề Lệch không gian (Embedding Drift / Staleness)** | **Nặng.** `hr_bert` liên tục cập nhật trọng số mỗi step nên không gian vector của `hr_vector` bị xoay/dịch chuyển dần. Sau vài epoch, `hr_vector` (không gian mới) nhân với `E_cache` (không gian cũ) không còn khớp nhau $\implies$ tín hiệu phạt bị sai lệch. | **Không bị lệch.** Vector hard negative luôn nằm cùng không gian với `tail_bert` hiện tại. |
| **Chất lượng "Hard" nếu dùng BERT chưa fine-tune (`bert-base-uncased`)** | Nếu là BERT gốc chưa học KGC, độ tương đồng chỉ phản ánh **giống mặt chữ / ngữ nghĩa văn bản chung**, chưa chắc đã là cặp dễ gây nhầm lẫn về mặt **quan hệ đồ thị**. | Tương tự ở khâu chọn ID ban đầu nếu lọc bằng BERT chưa fine-tune. |
| **Cập nhật trọng số BERT** | Chỉ đẩy `hr_bert` ra xa vector tĩnh; `tail_bert` **không nhận được gradient** từ nhóm hard negative này. | Nếu có gradient thì cập nhật cả 2 nhánh (tốn VRAM); nếu bọc `no_grad` thì chỉ cập nhật `hr_bert` nhưng vẫn chuẩn không gian. |

> **Kết luận cho điểm này:** Nếu dùng BERT cũ tính 1 lần để **tìm trước ID** thì khá ổn (đặc biệt nếu "model cũ" là một checkpoint đã train KGC trước đó thay vì `bert-base-uncased` trắng). Nhưng nếu dùng luôn **vector tĩnh đóng băng suốt 20 epoch** để nhân với `hr_vector` đang biến đổi liên tục (Cách 2A), chất lượng ở các epoch sau sẽ bị giảm do **lệch pha không gian vector (Representation Staleness)**.

---

## 3. Các cách giảm thiểu False Negative (FN) ẩn (chưa có trong Train nhưng đúng ở Test)

Trong Knowledge Graph, tập dữ liệu luôn bị **thiếu cạnh (Open-World Assumption)**. Nhiều thực thể có điểm tương đồng rất cao thực chất lại là đáp án **ĐÚNG** nhưng nằm ở tập `valid`/`test` (hoặc chưa được gán nhãn). Nếu ép phạt chúng làm Hard Negative, mô hình sẽ học ngược (tụt MRR và Hit@1).

*(Nguyên tắc bắt buộc: **Không được** đọc `valid`/`test` để lọc lúc train vì sẽ gây rò rỉ dữ liệu - data leakage).*

Dưới đây là **5 kỹ thuật thực tế** (có thể kết hợp cùng nhau) để giảm FN ẩn chỉ dùng thông tin hợp lệ của tập `train`:

### Cách 1: Semi-Hard Negative Mining (Bỏ qua vùng Top đầu quá giống)
- **Ý tưởng:** Những thực thể đứng **Top 1 đến Top $M$** (ví dụ Top 1–5, hoặc có `cosine_similarity > 0.90`) có xác suất cực cao là từ đồng nghĩa hoàn hảo hoặc cạnh bị thiếu nằm trong tập Test.
- **Cách làm:** Sau khi sort điểm tương đồng từ cao xuống thấp và đã loại bỏ các cạnh đã biết trong `train`, **cắt bỏ Top $M$ đầu tiên** (ví dụ bỏ `0:5`), chỉ lấy **vùng kế cận (Semi-Hard Band)**, chẳng hạn từ hạng `5` đến hạng `25`, rồi bốc ngẫu nhiên `K` mẫu trong vùng này.
- Đây là kỹ thuật khử nhiễu (Denoised Hard Negative) hiệu quả và dễ cài đặt nhất.

### Cách 2: Lọc theo khoảng cách đồ thị (Graph-Distance Filtering)
- **Ý tưởng:** Trong đồ thị tri thức (như WN18RR, FB15k-237), các thực thể nằm ở **1-hop hoặc 2-hop** từ `head` có tỷ lệ xuất hiện làm đáp án đúng ở tập Test rất cao (chính file `RAA-KGC/rerank.py` cũng cộng điểm thưởng cho 2-hop neighbors vì lý do này).
- **Cách làm:** Khi chọn Hard Negative cho triplet `(h, r, t)`:
  1. Bắt buộc loại bỏ mọi `tail'` đã từng nối với `(h, r)` trong `train_triplet_dict` (giống `RAA-KGC/triplet_mask.py`).
  2. **Loại thêm** các thực thể là hàng xóm **1-hop / 2-hop** của `h` trong `LinkGraph` (lấy từ `get_link_graph().get_n_hop_entity_indices(h, n_hop=2)`).
  - Các thực thể có khoảng cách đồ thị $\ge 3$ hop nhưng lại có **ngữ nghĩa text rất giống `t`** thường là Hard Negative "sạch" nhất (rất dễ gây nhầm cho BERT, nhưng rất ít khả năng là cạnh nối thật bị thiếu của `h`).

### Cách 3: Hủy phạt động khi phát hiện nghi vấn FN (False Negative Cancellation / Margin Gate)
- **Ý tưởng:** Trong lúc train, nếu một Hard Negative $t_{neg}$ nào đó có điểm tương đồng với `hr_vector` **cao hơn hẳn cả mẫu dương thật $t_{pos}$** (hoặc vượt quá một ngưỡng $\tau_{fn}$), nhiều khả năng $t_{neg}$ là một đáp án đúng bị thiếu nhãn.
- **Cách làm:** Trước khi đưa `hard_logits` vào CrossEntropy, tạo mask động:
  - Nếu `sim(hr, t_neg) > sim(hr, t_pos) + delta` (hoặc thuộc top phần trăm quá bất thường sau khi model đã warm-up), gán giá trị của ô đó thành `-1e4` (bỏ qua, không phạt ở step đó).

### Cách 4: Giảm trọng số phạt cho nhóm Hard Negative (Soft Weighting)
- Không đánh đồng Hard Negative ngang hàng với In-batch Negative.
- Nhân `hard_logits` với hệ số nhỏ hơn `1.0` (ví dụ `0.3` – `0.5`) hoặc áp dụng cơ chế giảm dần nhiệt độ cho riêng nhóm hard negative. Nếu lỡ dính 1 mẫu FN ẩn, lực gradient đẩy sai sẽ bị hãm lại, được bù đắp bởi số lượng lớn In-batch Negatives sạch xung quanh.

### Cách 5: Kết hợp Hard + Random (Giữ nguyên In-batch + Trộn thêm)
- Việc giữ nguyên toàn bộ `B - 1` In-batch Negatives và chỉ nối thêm một số lượng vừa phải `K` Hard Negatives (ví dụ `K = 3` đến `8`) bản thân nó đã là một tỷ lệ trộn an toàn (nhiều random/in-batch + một phần hard), tránh hiện tượng mô hình chỉ tập trung vào vài mẫu khó mà sụp đổ cấu trúc không gian chung.

---

## 4. Đánh giá: Có cách nào TỐT HƠN phương án dùng BERT cũ lưu 1 lần không?

Câu trả lời là **CÓ**. Dựa trên đúng codebase hiện tại của `RAA-KGC` và ràng buộc phần cứng của bạn, dưới đây là xếp hạng các phương án từ **tối ưu nhất** đến **dự phòng**:

### Phương án Tối ưu nhất (Khuyên dùng): **Bật & Nâng cấp `Pre-batch Negatives` thành Online Semi-Hard Mining**
- **Thực trạng trong code:** File `RAA-KGC/models.py` (dòng 33–40 và 257–274) **đã viết sẵn** bộ nhớ đệm `self.pre_batch_vectors` (lưu `tail_vector` của `pre_batch` batch gần nhất), nhưng ở nhánh `if output_dict['related'] == True:` (dòng 184–222) tác giả lại **chưa gọi** `_compute_pre_batch_logits`!
- **Tại sao cách này ăn đứt việc dùng BERT cũ lưu 1 lần?**
  1. **Tốn 0% thêm chi phí chạy BERT:** `pre_batch_vectors` tái sử dụng trực tiếp các `tail_vector` vừa tính xong ở các mini-batch ngay trước đó $\implies$ không tốn thêm một lần forward BERT nào.
  2. **Không bị lỗi thời không gian vector:** Vector chỉ cũ hơn hiện tại vài batch (rất gần với trọng số `tail_bert` hiện tại), chứ không bị đóng băng từ epoch 0 như BERT cũ.
  3. **Mở rộng kho ứng viên để lọc Hard Negative:** Nếu đặt `pre_batch = 8` hoặc `16` (với `batch_size = 32`, bạn có sẵn `256` đến `512` tail mới nhất trong VRAM chỉ tốn chưa tới **2 MB** bộ nhớ!).
  4. **Áp dụng lọc Semi-Hard ngay trên Queue:** Từ kho `pre_batch_vectors` đó:
     - Lọc `construct_mask` (loại cạnh đã biết trong train).
     - (Tùy chọn) Loại top 1–2 cao nhất để tránh FN ẩn.
     - Dùng `torch.topk` bốc ra `K` mẫu có điểm cao nhất (Hard) + một ít mẫu ngẫu nhiên (hoặc giữ toàn bộ batch hiện tại làm Random) rồi nối vào cuối `hr_logits`.

### Phương án Tốt thứ 2: **Huấn luyện 2 Giai đoạn (Warm-up $\to$ Mine 1 lần bằng Model đã Warm-up)**
Nếu bạn vẫn muốn tìm Hard Negative trên **toàn bộ 40k+ thực thể** chứ không chỉ trong `pre_batch`:
- **Đừng dùng `bert-base-uncased` gốc ở bước 0.**
- **Giai đoạn 1:** Train `RAA-KGC` bình thường (chỉ dùng In-batch + Self-negative) khoảng 5–10 epochs để model học hiểu bài toán KGC trước (hoặc lấy luôn `model_best.mdl` nếu bạn đã train rồi).
- **Giai đoạn 2:** Dùng checkpoint vừa train xong chạy `predict_by_entities` 1 lần (mất vài chục giây – vài phút với `@torch.no_grad()`, không lo tràn VRAM) để trích xuất `E_cache` đã hiểu ngữ nghĩa KGC $\implies$ lọc **Semi-Hard + Graph-Distance (khác 1–2 hop)** $\implies$ lấy danh sách ID hoặc refresh lại bảng `E_cache` **1 lần duy nhất sau mỗi 2–3 epoch** (chi phí cực thấp, nhưng giải quyết triệt để vấn đề lệch pha không gian vector).

### Phương án Tốt thứ 3: **Lọc lại chất lượng `related_triplets` (Sửa ngay điểm yếu của RAA-KGC)**
Ngoài Hard Negative, một điểm dễ cải thiện khác ngay trong `RAA-KGC/doc.py:L143-L176`:
- Hiện tại `get_related_triplets` đang lấy **3 triplet đầu tiên theo thứ tự file** có cùng `relation` (`related_triplets[:3]`), không phải lấy theo độ tương đồng hay đa dạng.
- Nếu kết hợp:
  1. Kích hoạt `pre_batch` + Semi-Hard Mining cho nhánh `hr_logits`, **và**
  2. Cải thiện cách chọn 3 triplet neo (ví dụ chọn ngẫu nhiên mỗi epoch thay vì cố định 3 dòng đầu tiên của file JSON, hoặc chọn các neo có `head` gần ngữ nghĩa với `head` hiện tại như đoạn code `# topk` tác giả từng thử nghiệm ở `models.py:L118-L175`)
  thì độ chính xác thường tăng ổn định hơn nhiều so với chỉ ép thêm hard negative từ BERT cũ.

---

## 5. Tóm tắt lộ trình đề xuất (Chưa sửa code)

1. **Nếu muốn nhẹ phần cứng tuyệt đối và hiệu quả nhanh nhất:**
   - Bổ sung gọi hàng đợi `pre_batch_vectors` vào nhánh `related == True` trong `models.py:compute_logits`, kết hợp lọc `construct_mask` + bỏ top đầu (Semi-Hard) rồi nối `K` cột vào sau `hr_logits`.
2. **Nếu vẫn muốn giữ ý tưởng Embed 1 lần toàn bộ tập thực thể:**
   - Nên dùng **checkpoint KGC đã warm-up** (thay vì BERT trắng chưa train) để tạo `E_cache`.
   - Áp dụng **Semi-Hard Band** (bỏ Top 1–5) + **loại 1–2 hop neighbors** để giảm False Negative ẩn.
   - Đặt trọng số `hard_neg_weight < 1.0` (ví dụ `0.3`–`0.5`) cho các cột nối thêm ở cuối `hr_logits`, và nếu phần cứng cho phép thì refresh lại `E_cache` bằng `@torch.no_grad()` sau mỗi vài epoch để tránh lệch pha vector.

---

## 6. Thiết kế chi tiết: Pre-batch Random-in-Top + Xử lý Hop 1 / Hop 2 + Global Hard Negative

Đây là kiến trúc kết hợp **3 tầng mẫu âm** nối đuôi nhau trong ma trận `hr_logits` (giữ nguyên toàn bộ `B` cột In-batch Negatives gốc ở đầu):

$$\text{hr\_logits} = \Big[\, \underbrace{\text{In-batch }(B)}_{\text{giữ nguyên}} \;\Big|\; \underbrace{\text{Self-Neg }(1)}_{\text{head}} \;\Big|\; \underbrace{\text{Pre-batch Random-in-Top }(K_{pb})}_{\text{tươi, cùng không gian}} \;\Big|\; \underbrace{\text{Global Hard }(K_{gl})}_{\text{khó toàn đồ thị}} \,\Big]$$

* Nhờ giữ nguyên `B` cột đầu tiên, hàm loss trong `RAA-KGC/trainer.py:L171-L173` (`hr_labels = [0..B-1]` và `hr_logits[:, :self.args.batch_size].t()`) **hoạt động bình thường mà không cần đổi công thức loss**.

---

### 6.1. Cơ chế tìm Hard Negative bằng cách "Lấy Random trong Top" của `pre_batch`

Giả sử kho `pre_batch_vectors` lưu $M = \text{pre\_batch} \times \text{batch\_size}$ vector (ví dụ `256` – `512` vector từ các batch gần nhất):

1. **Chấm điểm & Lọc cạnh đã biết trong Train:**
   - Tính điểm tương đồng thô: `sim = hr_vector.mm(pre_batch_vectors.t())` kích thước `(B, M)`.
   - Dùng `construct_mask(batch_exs, pre_batch_exs)` gán `-1e4` cho các cặp đã biết là đúng trong tập train.
   - *(Lưu ý quan trọng)*: Chỉ tính trên những ô hàng đợi **đã được nạp vector thật**, tránh lấy nhầm các vector ngẫu nhiên khởi tạo ban đầu ở `models.py:L35-L37` trong vài step đầu của epoch 0.
2. **Xử lý Hop 1 / Hop 2 (chi tiết ở mục 6.2):**
   - Áp dụng lọc hoặc giảm trọng số đối với các entity nằm trong 1-hop / 2-hop của `head`.
3. **Lấy Random trong Top (`Semi-Hard Band`):**
   - Dùng `torch.topk(sim, k=T, dim=-1)` để lấy ra Top `T` ứng viên cao điểm nhất cho mỗi mẫu (ví dụ `T = 25` hoặc `30`).
   - *(Khuyến nghị chống FN)*: Nếu muốn an toàn hơn, có thể **bỏ `S` vị trí đầu** (ví dụ bỏ hạng `0..1`, lấy từ `S` đến `T`), sau đó bốc **ngẫu nhiên `K_pb` ứng viên** (ví dụ `K_pb = 8` hoặc `12`) trong nhóm Top này bằng `torch.randperm`.
   - **Tác dụng của "Random trong Top":**
     - Không bị kẹt vào 1–2 mẫu giống nhất (nơi dễ chứa False Negative ẩn).
     - Giữ độ đa dạng giữa các batch/epoch, đồng thời tất cả mẫu được chọn đều nằm trong vùng có độ tương đồng cao (vẫn đảm bảo tính *hard*).
4. **Áp trọng số & nối đuôi:**
   - Nhân các logits vừa chọn với `self.log_inv_t.exp() * self.args.pre_batch_weight` (ví dụ `0.5`) rồi `torch.cat` vào cuối `hr_logits`.

---

### 6.2. Đối với Hop 1 và Hop 2 trong đồ thị: Nên "Giảm ảnh hưởng" hay "Loại luôn"?

Trong đồ thị tri thức (lấy từ `LinkGraph` chỉ xây trên `train.txt.json`, hoàn toàn **không leak test**), các node thuộc 1-hop và 2-hop của `head` có tính chất rất đặc thù:
- **1-hop của `head`** (nối qua quan hệ khác `r'`): Có xác suất xuất hiện song song thêm quan hệ `r` ở tập test, nhưng đôi khi cũng là hard negative phân biệt quan hệ.
- **2-hop của `head`**: Trong WN18RR và FB15k-237, tỷ lệ đáp án đúng của tập test rơi vào 2-hop là **rất cao** (đó là lý do `RAA-KGC/rerank.py` cộng điểm thưởng cho 2-hop).

#### Khuyến nghị xử lý theo từng nhóm mẫu âm:

| Nhóm mẫu âm | Nên làm gì với Hop 1 & Hop 2? | Lý do |
| :--- | :--- | :--- |
| **Global Hard Negative** & **Top Hard của Pre-batch** | **Nên LOẠI LUÔN** (gán `-1e4` / bỏ qua khi mine hoặc trước `topk`) | Nhóm này chuyên tìm các điểm có độ tương đồng cực cao. Nếu để lọt 1-hop/2-hop vào vùng Top, xác suất dính **False Negative ẩn (đáp án đúng ở test)** rất lớn, dễ làm tụt MRR/Hit@1. Trong khi ngoài 2-hop vẫn còn hàng chục nghìn entity giống ngữ nghĩa để làm hard negative sạch. |
| **Nếu vẫn muốn giữ 1 phần thông tin Hop 1–2** *(phương án mềm)* | **Giảm mạnh trọng số** (Soft Down-weighting) thay vì loại sạch | Nếu đồ thị nhỏ hoặc bạn sợ mất khả năng phân biệt các node cùng cụm lân cận (vì lúc test `rerank.py` cộng điểm cho toàn bộ 2-hop nên model vẫn cần phân biệt node 2-hop đúng và sai): giữ lại nhưng nhân logits với hệ số nhỏ (ví dụ **Hop 1: `0.1`**, **Hop 2: `0.2`**, ngoài 2-hop: **`1.0`**) hoặc chỉ **giảm điểm `sim`** trước khi `topk` (ví dụ trừ `delta_hop` khỏi điểm tương đồng) để chúng ít có cơ hội lọt Top trừ khi cực kỳ khác biệt. |
| **In-batch Negatives gốc (`B x B`)** | **Giữ nguyên** (chỉ dùng `construct_mask` gốc) | Không nên loại toàn bộ 1–2 hop khỏi batch chính, để model vẫn giữ khả năng phân biệt cấu trúc cục bộ trong batch. |

> **Tóm lại lựa chọn tối ưu:** Với **Global Hard** và **Pre-batch Top-K**, mặc định nên **LOẠI LUÔN 1-hop và 2-hop** (hoặc dùng flag cấu hình để thử nghiệm so sánh trực tiếp giữa chế độ `'mask'` loại luôn và `'downweight'` giảm trọng số `0.1–0.2`).

---

### 6.3. Thêm Global Hard Negative như thế nào?

Để vừa có được độ khó toàn đồ thị (40k+ entity) vừa phù hợp với giới hạn phần cứng:

#### Bước 1: Tạo kho Global Hard IDs (chạy trước khi train hoặc từ model warm-up)
1. Dùng mô hình BERT (tốt nhất là checkpoint đã train warm-up KGC vài epoch; nếu chưa có thì dùng `bert-base-uncased`) chạy qua `predict_by_entities` (`@torch.no_grad()`, `float16`) để thu ma trận `E_cache` kích thước `(N_entities, 768)`.
2. Với mỗi triplet `(h, r, t)` (hoặc theo từng `tail_id` để tiết kiệm thời gian tiền xử lý):
   - Tính cosine similarity với `E_cache` theo từng chunk nhỏ (ví dụ mỗi lần 512 query) để không tràn VRAM.
   - **Lọc sạch:** loại `t`, `h`, mọi neighbor đã nối với `(h, r)` trong `train_triplet_dict`, và loại **1-hop / 2-hop** của `h` từ `LinkGraph`.
   - **Bỏ Top đầu (Semi-Hard):** bỏ Top `0..2`, lấy vùng Top `3..30` lưu thành danh sách ID (hoặc entity index) cho mỗi mẫu vào file cache (ví dụ `global_hard_negs.json`).

#### Bước 2: Đưa `K_global` mẫu vào `hr_logits` khi Train (2 lựa chọn theo phần cứng)
- **Lựa chọn A — Nhẹ VRAM & nhanh nhất (dùng `E_cache` + refresh nhẹ mỗi vài epoch):**
  - Mỗi batch, `Dataset.__getitem__` bốc ngẫu nhiên `K_global` (ví dụ `4` – `6`) index từ vùng `3..30` đã lọc sẵn.
  - `models.py` tra bảng `E_cache[global_hard_indices]` kích thước `(B, K_global, 768)` (có thể lưu `E_cache` dạng `float16` trên CPU hoặc GPU chỉ tốn ~63 MB), tính:
    $$\text{global\_logits} = \text{bmm}(\text{hr\_vector.unsqueeze}(1), \text{global\_vecs.transpose}(1, 2)).\text{squeeze}(1) \times \frac{1}{\tau} \times w_{\text{global}}$$
    với $w_{\text{global}} \approx 0.2 - 0.35$.
  - Nối vào cuối `hr_logits` cùng với `pre_batch_hard_logits`.
  - **Chống lệch pha không gian:** Cuối mỗi `2–3` epoch (trong `Trainer.train_loop`), chạy lại `tail_bert` ở chế độ `@torch.no_grad()` để cập nhật `E_cache` (không cần chạy gradient nên cực nhẹ VRAM, chỉ mất ~30–60 giây).
- **Lựa chọn B — Chuẩn không gian 100%, không cần lưu `E_cache`:**
  - Chỉ bốc `K_global = 2` đến `3` entity mỗi sample, tokenize sẵn ở `doc.py`, và đưa qua `self.tail_bert` bên trong `with torch.no_grad():` trong `models.py:forward`.
  - Bọc `no_grad()` giúp **không lưu đồ thị gradient** (tiết kiệm phần lớn VRAM so với train thường), vector luôn khớp 100% với `tail_bert` hiện tại, nhưng tốc độ mỗi batch sẽ chậm hơn Lựa chọn A.

---

## 7. Danh sách chi tiết: Cần chỉnh sửa những gì, ở đâu và file nào?

*(Dưới đây là checklist kỹ thuật đối chiếu trực tiếp với codebase hiện tại trong thư mục `RAA-KGC/RAA-KGC/` — chưa sửa vào code).*

### File 1: Tạo script mới `RAA-KGC/mine_hard_negatives.py` *(cho Global Hard Negative)*
- **Nhiệm vụ:**
  - Load `EntityDict`, `TripletDict` (chỉ `train_path`), `LinkGraph` (chỉ `train_path`).
  - Dùng `BertPredictor.predict_by_entities` (`predict.py:L85-L105`) hoặc `CustomBertModel.predict_ent_embedding` (`models.py:L277-L282`) tính `E_cache` (`(N, 768)`), lưu ra `entity_emb_cache.pt`.
  - Tính Top Semi-Hard IDs (bỏ Top đầu + loại train edges + loại 1-hop & 2-hop của `head` từ `LinkGraph.get_n_hop_entity_indices`), lưu ra `global_hard_negs.pt` hoặc `.json` theo key `(head_id, relation, tail_id)` (hoặc index triplet).

### File 2: `RAA-KGC/config.py`
- **Vị trí:** Sau dòng 41 (nhóm `--pre-batch`, `--pre-batch-weight`).
- **Cần thêm các tham số cấu hình mới:**
  - Cho Pre-batch Random-in-Top:
    - `--pre-batch-top-k` (ví dụ `30`: lấy vùng Top 30).
    - `--pre-batch-skip-top` (ví dụ `0` hoặc `2`: bỏ qua vài ứng viên đứng đầu).
    - `--pre-batch-sample-k` (ví dụ `8`: số mẫu bốc ngẫu nhiên trong Top).
  - Cho xử lý Hop 1 / Hop 2:
    - `--hop-filter-mode` (`'none'`, `'mask'`, `'downweight'`).
    - `--hop1-weight` (ví dụ `0.1`), `--hop2-weight` (ví dụ `0.2`) khi dùng `'downweight'`.
  - Cho Global Hard Negative:
    - `--global-hard-path`, `--global-emb-cache-path`.
    - `--global-hard-k` (ví dụ `4`), `--global-hard-weight` (ví dụ `0.3`).
    - `--refresh-cache-epochs` (ví dụ `2` hoặc `0` nếu không refresh).

### File 3: `RAA-KGC/triplet_mask.py`
- **Vị trí:** Mở rộng bên dưới `construct_self_negative_mask` (sau dòng 52).
- **Cần thêm:**
  - Cache sẵn tập 1-hop và 2-hop của các entity từ `get_link_graph()` (`dict_hub.py:L57` và `triplet.py:L100-L122`) theo dạng `head_id -> set(entity_idx)` để **tránh chạy lại BFS ở mỗi mini-batch** (nếu không sẽ chậm CPU).
  - Viết hàm mới `construct_hop_mask_or_weights(row_exs, col_exs, mode, hop1_weight, hop2_weight)`:
    - Trả về ma trận trọng số `hop_weights` kích thước `(len(row_exs), len(col_exs))` (hoặc boolean mask nếu `mode == 'mask'`) để `models.py` loại bỏ hoặc giảm ảnh hưởng các cột rơi vào 1-hop / 2-hop của `row_exs[i].head_id`.

### File 4: `RAA-KGC/doc.py`
- **Vị trí 1 — `Dataset.__init__` & `Dataset.__getitem__` (dòng 126–181):**
  - Nếu bật `--global-hard-path`: nạp dictionary danh sách Global Semi-Hard IDs khi khởi tạo `Dataset` (chỉ khi `not self.test_set`).
  - Trong `__getitem__`: bốc ngẫu nhiên `K_global` ID từ danh sách đó cho triplet hiện tại.
    - Nếu dùng **Lựa chọn A (`E_cache`)**: chỉ cần trả về list index `global_hard_indices`.
    - Nếu dùng **Lựa chọn B (encode live `tail_bert`)**: tokenize `K_global` entity text tương ứng bằng `_custom_tokenize`.
- **Vị trí 2 — Hàm `collate` (dòng 246–268):**
  - **Sửa lỗi thiếu field bắt buộc:** Thêm `'batch_data': batch_exs` vào `batch_dict` trả về (hiện tại `collate` thiếu dòng này trong khi `collate_test` ở dòng 310 có, và `_compute_pre_batch_logits` ở `models.py:L261` bắt buộc phải đọc `batch_dict['batch_data']`).
  - Đóng gói `global_hard_indices` thành `torch.LongTensor` shape `(B, K_global)` (hoặc gom `global_hard_token_ids` + `mask` nếu dùng Lựa chọn B) đưa vào `batch_dict`.

### File 5: `RAA-KGC/models.py`
- **Vị trí 1 — `CustomBertModel.__init__` (dòng 26–43):**
  - Cải thiện quản lý hàng đợi `pre_batch`: thêm biến đếm `self.pre_batch_filled = 0` (hoặc kiểm tra vị trí hợp lệ) để tận dụng các slot đã nạp ngay từ những batch đầu mà không dính vector random khởi tạo.
  - Nếu dùng Lựa chọn A cho Global Hard: load `entity_emb_cache.pt` và đăng ký buffer (hoặc giữ trên CPU/float16 rồi chỉ chuyển phần `(B, K_global, 768)` lên GPU mỗi step để tiết kiệm VRAM).
- **Vị trí 2 — `CustomBertModel.forward` (dòng 91–181):**
  - Nếu dùng Lựa chọn B cho Global Hard: chạy `with torch.no_grad(): self._encode(self.tail_bert, ...)` cho các global hard tokens và trả về trong `output_dict`.
- **Vị trí 3 — `CustomBertModel.compute_logits` (nhánh `if output_dict['related'] == True:`, dòng 184–222):**
  - Nhánh này hiện **chưa gọi** pre-batch! Bổ sung gọi:
    1. `pre_batch_hard_logits = self._compute_pre_batch_logits(...)` (phiên bản nâng cấp có Random-in-Top + Hop filter).
    2. `global_hard_logits = self._compute_global_hard_logits(...)` (tính dot product cho `K_global` vector + nhân nhiệt độ + nhân `global_hard_weight`).
    3. Nối cả 2 vào cuối `hr_logits`:
       `hr_logits = torch.cat([hr_logits, pre_batch_hard_logits, global_hard_logits], dim=-1)`.
- **Vị trí 4 — `CustomBertModel._compute_pre_batch_logits` (dòng 257–274):**
  - Nâng cấp logic bên trong:
    1. Chỉ lấy slice các vector hợp lệ đã nạp trong `self.pre_batch_vectors`.
    2. Tính `sim = hr_vector.mm(valid_pb_vecs.t())`.
    3. Áp `construct_mask(batch_exs, valid_pb_exs)` (gán `-1e4` cho train positives).
    4. Áp `construct_hop_mask_or_weights` từ `triplet_mask.py` cho 1-hop / 2-hop (gán `-1e4` nếu `'mask'`, hoặc nhân hệ số / trừ điểm trước `topk` nếu `'downweight'`).
    5. Lấy `torch.topk(sim, k=T, dim=-1)`, cắt `[skip_top : T]`, rồi bốc ngẫu nhiên `K_pb` cột bằng `torch.randperm`.
    6. Nhân `self.log_inv_t.exp() * self.args.pre_batch_weight` (và nhân `hop_weight` của các cột được chọn nếu dùng chế độ giảm trọng số) rồi trả về `(B, K_pb)`.

### File 6: `RAA-KGC/trainer.py`
- **Vị trí 1 — `Trainer.train_epoch` (dòng 168–175):**
  - **Giữ nguyên** dòng 171 và dòng 173 (`hr_logits[:, :self.args.batch_size].t()`), vì các cột hard negative mới đều nằm ở phía sau chỉ số `batch_size`.
  - *(Kiểm tra an toàn)*: Lưu ý `eval_epoch` (dòng 107–124) chạy với `self.model.eval()`, trong `models.py` các khối `pre_batch`, `self_negative`, `global_hard` đều phải bọc điều kiện `and self.training` để không chạy vào lúc validation.
- **Vị trí 2 — `Trainer.train_loop` (dòng 71–79):**
  - Nếu dùng Lựa chọn A và bật `--refresh-cache-epochs > 0`: cứ sau mỗi `N` epoch, gọi hàm phụ cập nhật lại `entity_emb_cache` của model bằng `@torch.no_grad()` (và nếu cần thì cập nhật lại top index).

### Ghi chú nếu bạn chạy bằng Colab script gộp (`colab_train_full.py`)
- Hiện trong workspace có `build_colab_script.py` và `colab_train_full.py`. Nếu bạn chỉnh các file trong `RAA-KGC/RAA-KGC/` mà lại chạy train bằng `colab_train_full.py` thì cần chạy lại `build_colab_script.py` (hoặc đồng bộ code vào `colab_train_full.py`) thì thay đổi mới có hiệu lực trên Colab.

