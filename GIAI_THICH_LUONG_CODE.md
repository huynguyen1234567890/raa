# Giải thích Luồng chạy (Flow) của Code: Quá trình Train và Test

Tài liệu này giải thích cách mã nguồn RAA-KGC hoạt động ở bên dưới, các hàm nào được gọi trong quá trình huấn luyện (Train) và kiểm thử (Test).

---

## 1. Quá trình Huấn luyện (Train Flow)

Luồng đi chính của quá trình huấn luyện:
`main.py` ➡️ `trainer.py` (Lớp Trainer) ➡️ `models.py` (CustomModel)

### Bước 1: Khởi tạo (File `main.py`)
- Khi bạn chạy lệnh `python main.py ...`, code đầu tiên sẽ đọc toàn bộ cấu hình từ **`config.py`** (các tham số như `--lr`, `--batch-size`, `--task`).
- Khởi tạo đối tượng `Trainer` (truyền vào cấu hình).
- Gọi hàm `trainer.train_loop()` để bắt đầu huấn luyện.

### Bước 2: Chuẩn bị DataLoader và Optimizer (File `trainer.py` - Hàm `__init__`)
- **Model:** Gọi `build_model(args)` (từ `models.py`) để tạo mạng Neural dựa trên BERT (hoặc RoBERTa).
- **Dữ liệu:** Tạo các đối tượng `Dataset` (từ `triplet.py` / `doc.py`) để đọc dữ liệu JSON. Dữ liệu này được đưa vào `DataLoader` để chia thành từng lô (batch).
- **Optimizer:** Khởi tạo bộ tối ưu hóa `AdamW` và hàm mất mát `CrossEntropyLoss`.

### Bước 3: Vòng lặp Huấn luyện (File `trainer.py` - Hàm `train_loop` và `train_epoch`)
Vòng lặp sẽ duyệt qua số lượng `epochs`. Với mỗi epoch:
1. Lặp qua từng lô dữ liệu (`batch_dict`) từ `train_loader`.
2. Truyền dữ liệu vào mô hình: Gọi `output_dict = self.model(batch_dict)` (tức là kích hoạt hàm `forward` trong `models.py`).
3. Tính hàm mất mát: So sánh kết quả dự đoán `hr_logits` với nhãn đúng `hr_labels`.
4. Cập nhật trọng số: Gọi `loss.backward()` và `optimizer.step()`.

### Bước 4: Xử lý bên trong Mô hình (File `models.py` - Hàm `forward`)
Đây là trái tim của mạng RAA-KGC:
- Nó nhận đầu vào là các chuỗi văn bản của `head` (thực thể đầu) và `relation` (mối quan hệ).
- Đi qua kiến trúc BERT để tạo ra Vector đặc trưng (Embeddings) của `head_relation` (gọi là `hr_vector`) và `tail` (`tail_vector`).
- **Đóng góp của RAA-KGC:** Sử dụng kỹ thuật Anchor. Code sẽ tìm các "Anchor" (các thực thể lân cận có chung mối quan hệ) để kéo vector `hr_vector` về phía các anchor này, giúp mô hình phân biệt mục tiêu (tail) tốt hơn so với baseline SimKGC.
- Tính toán điểm số tương đồng (cosine similarity) giữa `hr_vector` và `tail_vector`, trả về `hr_logits` và `hr_labels`.

---

## 2. Quá trình Kiểm thử (Test/Evaluation Flow)

Kiểm thử (Test) không chạy qua `main.py` mà được chạy qua file **`evaluate.py`** (thông qua hàm `compute_metrics`).

Luồng đi chính:
`evaluate.py` ➡️ `predict.py` (Lớp BertPredictor) ➡️ `models.py` (CustomModel)

### Bước 1: Trích xuất Vector (File `predict.py`)
- Lớp `BertPredictor` sẽ load file trọng số mô hình đã được lưu (ví dụ `model_best.mdl`).
- Do việc so sánh 1 câu truy vấn `(head, relation)` với toàn bộ hàng chục ngàn `tail` (thực thể đuôi) cùng lúc là quá tốn kém, mô hình sẽ tính toán **Vector của tất cả các thực thể (Entity Embeddings)** và **Vector của tất cả các câu truy vấn (HR Embeddings)** ra trước.

### Bước 2: Tính toán xếp hạng (File `evaluate.py` - Hàm `compute_metrics`)
- Code dùng phép nhân ma trận (Matrix Multiplication) giữa ma trận `HR Vectors` và `Tail Vectors` để lấy ra điểm số tương đồng cho mọi cặp.
- Kỹ thuật **Graph Re-ranking** (trong `rerank.py`): Được áp dụng thêm để thay đổi điểm số dựa trên cấu trúc đồ thị thực tế (thêm trọng số nếu chúng là các node lân cận k-hop).
- Cuối cùng, hàm sẽ tính toán ra các chỉ số chuẩn của KGC:
  - **MRR (Mean Reciprocal Rank):** Trung bình nghịch đảo của thứ hạng đúng.
  - **Hits@1, Hits@3, Hits@10:** Tỷ lệ dự đoán trúng lọt vào top 1, top 3 và top 10.
