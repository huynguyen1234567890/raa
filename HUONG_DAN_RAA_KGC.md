# Hướng dẫn Chạy và Đánh giá Mô hình RAA-KGC

Tài liệu này mô tả chi tiết các bước từ chuẩn bị môi trường, tiền xử lý dữ liệu cho đến việc huấn luyện (Train) và đánh giá (Evaluate) mô hình RAA-KGC, đặc biệt là trên hệ điều hành **Windows**.

---

## 1. Cài đặt Môi trường
Trước tiên, bạn cần đảm bảo đã cài đặt Python (>= 3.7) và tạo một môi trường ảo.

```bash
# Kích hoạt môi trường ảo (Windows)
.venv\Scripts\activate

# Cài đặt các thư viện bắt buộc
pip install torch transformers numpy tqdm
```
*(Nếu bạn có GPU của NVIDIA, hãy cài đặt PyTorch phiên bản hỗ trợ CUDA từ trang chủ của PyTorch để tối ưu tốc độ huấn luyện).*

---

## 2. Tiền xử lý dữ liệu (Preprocess)
Dự án không đính kèm dữ liệu sẵn. Bạn cần tải dữ liệu thô (ví dụ: WN18RR hoặc FB15k-237) từ dự án gốc `SimKGC` và đặt vào thư mục `data/` (ví dụ: `data/WN18RR/train.txt`, v.v.).

> [!WARNING]
> **Lưu ý Quan Trọng Trên Windows:** 
> Code gốc sử dụng đa luồng (`multiprocessing`) không tương thích tốt với Windows và sẽ gây lỗi `KeyError`. Bạn cần sửa file `SimKGC/preprocess.py`:
> 1. Đổi `mp.set_start_method('fork')` thành `mp.set_start_method('spawn', force=True)`
> 2. Đổi các dòng dùng `pool.map` thành `list(map(...))` chạy đồng bộ đơn luồng.

Chạy lệnh tiền xử lý để tạo các file JSON:
```bash
cd SimKGC
python preprocess.py \
  --task WN18RR \
  --train-path ../data/WN18RR/train.txt \
  --valid-path ../data/WN18RR/valid.txt \
  --test-path ../data/WN18RR/test.txt
cd ..
```
*Kết quả:* Các file `train.txt.json`, `valid.txt.json`, `test.txt.json` sẽ được tạo ra trong thư mục `data/WN18RR/`.

---

## 3. Huấn luyện Mô hình (Training)
Để chạy mô hình RAA-KGC, bạn không dùng thư mục `SimKGC` nữa mà sẽ dùng mã nguồn chính nằm trong `RAA-KGC/RAA-KGC/`.

Ví dụ lệnh chạy cho bộ dữ liệu **WN18RR**:

```bash
cd RAA-KGC/RAA-KGC/

python main.py \
  --task WN18RR \
  --train-path ../data/WN18RR/train.txt.json \
  --valid-path ../data/WN18RR/valid.txt.json \
  --model-dir ../checkpoint/RAA_WN18RR \
  --pretrained-model bert-base-uncased \
  --pooling mean \
  --lr 5e-5 \
  --use-link-graph \
  --batch-size 32 \
  --print-freq 20 \
  --additive-margin 0.02 \
  --use-self-negative \
  --pre-batch 0 \
  --finetune-t \
  --epochs 50 \
  --workers 2 
```

> [!TIP]
> - **Nếu gặp lỗi hết bộ nhớ (Out of Memory - OOM):** Hãy giảm `--batch-size` xuống 16 hoặc 8.
> - **Nếu muốn chạy nháp kiểm tra:** Đổi `--epochs` thành 1 hoặc 2 để mô hình dừng sớm.
> - **Nếu có GPU tốt:** Thêm cờ `--use-amp` để huấn luyện bằng Mixed Precision giúp tăng tốc.

---

## 4. Đánh giá Mô hình (Evaluation / Testing)
Sau khi quá trình huấn luyện hoàn tất, mô hình tốt nhất sẽ được lưu lại dưới dạng file `model_best.mdl` tại thư mục bạn đã chỉ định (ví dụ: `../checkpoint/RAA_WN18RR/model_best.mdl`).

Để chạy kiểm thử (Test) lấy kết quả cuối cùng, bạn chạy lại file `main.py` với cờ `--is-test` và truyền đường dẫn tới mô hình:

```bash
python main.py \
  --task WN18RR \
  --is-test \
  --eval-model-path ../checkpoint/RAA_WN18RR/model_best.mdl \
  --train-path ../data/WN18RR/train.txt.json \
  --valid-path ../data/WN18RR/valid.txt.json 
```

Khi chạy lệnh này, mô hình sẽ không cập nhật trọng số nữa mà sẽ đọc tập dữ liệu kiểm tra để đưa ra các chỉ số đánh giá (như **MRR, Hits@1, Hits@3, Hits@10**).
