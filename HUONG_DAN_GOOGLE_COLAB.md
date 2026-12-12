# Hướng dẫn Chạy Mô hình RAA-KGC trên Google Colab

Google Colab là môi trường lý tưởng để chạy mô hình này vì nó cung cấp GPU miễn phí (như Tesla T4) và chạy trên nền tảng Linux (giúp tránh được các lỗi tương thích của Windows).

Dưới đây là các bước chi tiết để đưa toàn bộ code này lên Colab và chạy.

---

## Bước 1: Đưa Code và Dữ liệu lên Google Drive
Để không bị mất dữ liệu khi Colab khởi động lại, bạn nên lưu toàn bộ code trên Google Drive.
1. Nén toàn bộ thư mục `RAA-KGC` hiện tại thành file `.zip`.
2. Tải file `.zip` lên Google Drive của bạn.
3. Giải nén nó ngay trên Google Drive (hoặc giải nén bằng lệnh trên Colab ở Bước 3).

---

## Bước 2: Khởi tạo Notebook và Bật GPU
1. Vào [Google Colab](https://colab.research.google.com/) và tạo một Notebook mới.
2. Bật GPU: Chọn tab **Runtime (Thời gian chạy)** -> **Change runtime type (Thay đổi loại thời gian chạy)** -> Chọn Hardware accelerator là **T4 GPU** -> Nhấn Save.

---

## Bước 3: Kết nối Drive và Cài đặt thư viện
Tạo một ô code (Cell) mới trong Colab và dán đoạn mã sau để kết nối với Google Drive của bạn:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Sau khi cấp quyền truy cập, tạo một ô code mới để di chuyển vào thư mục code và cài đặt các thư viện cần thiết:

```bash
# Thay đổi đường dẫn này trỏ tới đúng thư mục RAA-KGC trên Drive của bạn
# Ví dụ: nếu bạn để ngoài cùng Drive thì đường dẫn là:
%cd /content/drive/MyDrive/RAA-KGC

# Cài đặt thư viện transformers (Colab đã có sẵn PyTorch)
!pip install transformers
```

---

## Bước 4: Tiền xử lý dữ liệu (Preprocess)
Vì Colab chạy trên Linux, quá trình xử lý đa luồng (multiprocessing) hoạt động cực kỳ mượt mà. Bạn không bị dính lỗi `spawn` như trên Windows nữa.

Chạy lệnh sau trong 1 ô code:
```bash
%cd /content/drive/MyDrive/RAA-KGC/SimKGC

!python preprocess.py \
  --task WN18RR \
  --train-path ../data/WN18RR/train.txt \
  --valid-path ../data/WN18RR/valid.txt \
  --test-path ../data/WN18RR/test.txt

# Quay lại thư mục gốc
%cd ..
```

---

## Bước 5: Bắt đầu Huấn luyện (Train)
Bây giờ bạn chỉ việc di chuyển vào thư mục code chính và chạy lệnh Train.
*Lưu ý: Mọi câu lệnh chạy trong Colab đều phải có dấu chấm than `!` ở đầu.*

```bash
%cd /content/drive/MyDrive/RAA-KGC/RAA-KGC

!python main.py \
  --task WN18RR \
  --train-path ../data/WN18RR/train.txt.json \
  --valid-path ../data/WN18RR/valid.txt.json \
  --model-dir ../checkpoint/RAA_WN18RR \
  --pretrained-model bert-base-uncased \
  --pooling mean \
  --lr 5e-5 \
  --use-link-graph \
  --batch-size 128 \
  --print-freq 20 \
  --additive-margin 0.02 \
  --use-self-negative \
  --pre-batch 0 \
  --finetune-t \
  --epochs 50 \
  --use-amp \
  --workers 2 
```

> [!TIP]
> **Tối ưu Batch Size trên Colab:**
> GPU T4 của Colab có 16GB VRAM. Do đó, bạn có thể tăng `--batch-size` lên mức `64` hoặc `128` (so với mức 32 ở máy tính cá nhân) để mô hình học nhanh hơn và chuẩn xác hơn. Đồng thời, nhớ luôn giữ cờ `--use-amp` để tiết kiệm bộ nhớ.

---

## Bước 6: Đánh giá mô hình (Test)
Sau khi train xong (hết 50 epochs), mô hình sẽ tự động được lưu vào thư mục `checkpoint` trên Google Drive của bạn (không sợ bị mất khi tắt máy).

Chạy ô code này để đánh giá:
```bash
%cd /content/drive/MyDrive/RAA-KGC/RAA-KGC

!python main.py \
  --task WN18RR \
  --is-test \
  --eval-model-path ../checkpoint/RAA_WN18RR/model_best.mdl \
  --train-path ../data/WN18RR/train.txt.json \
  --valid-path ../data/WN18RR/valid.txt.json 
```

---

## Các Lỗi Thường Gặp Khi Dùng Colab

1. **Lỗi ngắt kết nối (Disconnected):** 
   - Colab miễn phí sẽ tự động ngắt nếu bạn không thao tác gì trên màn hình trong 90 phút. Hãy thỉnh thoảng quay lại click chuột vào màn hình, hoặc tìm các đoạn mã Javascript "Keep Alive Colab" trên mạng để treo máy qua đêm.
2. **Lỗi "CUDA Out of Memory":**
   - Nếu bạn tăng Batch size quá lớn (ví dụ 512 hay 1024), GPU 16GB sẽ bị tràn. Chỉ cần giảm `--batch-size` xuống một nửa và chạy lại.
