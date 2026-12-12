# Cấu trúc Code Gộp (Single Cell) cho Google Colab

Dưới đây là đoạn code chuẩn bị sẵn bao gồm **Toàn bộ thư viện (Imports)** và **Class mô phỏng `Args`** (thay thế cho `argparse` trong `config.py`) kèm theo giải thích chi tiết chức năng của từng tham số.

Bạn hãy chép nguyên nội dung này đặt ở **trên cùng** của một ô Code (Cell) trong Colab. Sau đó lần lượt copy phần thân (thực thi) của các file khác gắn xuống bên dưới.

```python
# ==========================================
# 1. KHAI BÁO THƯ VIỆN (IMPORTS)
# ==========================================
import os
import json
import torch
import shutil
import random
import logging
import warnings
from abc import ABC
from copy import deepcopy
from typing import Dict, List, Tuple

import torch.nn as nn
import torch.utils.data
import torch.backends.cudnn as cudnn
from dataclasses import dataclass

from transformers import (
    AutoModel, 
    AutoConfig, 
    AutoTokenizer,
    AdamW,
    get_linear_schedule_with_warmup, 
    get_cosine_schedule_with_warmup
)

# ==========================================
# 2. GIẢ LẬP CONFIG / THAM SỐ (Args)
# ==========================================
class Args:
    # --- Cấu hình chung và Đường dẫn ---
    pretrained_model = 'bert-base-uncased'  # Đường dẫn hoặc tên model pretrained của Huggingface (VD: bert-base-uncased)
    task = 'wn18rr'                         # Tên dataset (wn18rr, fb15k237, wiki5m_ind, wiki5m_trans)
    
    # LƯU Ý COLAB: Đổi đường dẫn thành /content/drive/MyDrive/... tương ứng với dữ liệu của bạn
    train_path = 'data/WN18RR/train.txt.json' # Đường dẫn đến file dữ liệu huấn luyện (dạng json)
    valid_path = 'data/WN18RR/valid.txt.json' # Đường dẫn đến file dữ liệu validation
    model_dir = 'checkpoint/'                 # Thư mục lưu checkpoint sau khi train
    eval_model_path = 'checkpoint/model_best.mdl' # Đường dẫn checkpoint dùng cho chế độ Test
    
    # --- Cấu hình Huấn luyện (Training Hyperparameters) ---
    epochs = 1                             # Số vòng lặp huấn luyện (Epochs)
    batch_size = 64                         # Kích thước Batch size. Colab T4 16GB nên đặt 64 hoặc 128
    lr = 5e-5                               # Tốc độ học (Learning Rate) ban đầu
    lr_scheduler = 'linear'                 # Hàm thay đổi learning rate ('linear' hoặc 'cosine')
    warmup = 400                            # Số bước tăng dần LR (Warmup steps) ban đầu
    weight_decay = 1e-4                     # Trọng số suy giảm (Weight decay) cho quá trình tối ưu (chống Overfit)
    grad_clip = 10.0                        # Ngưỡng cắt gradient (Gradient clipping) để tránh bùng nổ gradient
    dropout = 0.1                           # Tỷ lệ Dropout của lớp Linear cuối cùng
    additive_margin = 0.02                  # Margin cộng thêm dùng cho hàm Loss (InfoNCE)
    t = 0.05                                # Hệ số nhiệt độ (Temperature) trong InfoNCE Loss
    finetune_t = True                       # Cho phép hệ số nhiệt độ T được học/hiệu chỉnh cùng với mạng
    
    # --- Cấu hình Kiến trúc và Negative Sampling ---
    pooling = 'mean'                        # Phương thức Pooling của BERT ('cls', 'mean', 'max')
    max_num_tokens = 50                     # Độ dài tối đa của Token/văn bản
    use_link_graph = True                   # Sử dụng cấu trúc đồ thị (các node hàng xóm) làm context bổ sung
    use_self_negative = True                # Tái sử dụng chính Head entity làm Negative sample trong Batch
    pre_batch = 0                           # Số lượng batch trước đó dùng làm Negative samples (Memory bank)
    pre_batch_weight = 0.5                  # Trọng số ảnh hưởng của pre-batch negatives
    
    # --- Tiện ích và Tối ưu (Utility & Optimization) ---
    workers = 2                             # Số luồng chuẩn bị dữ liệu (DataLoader Workers - Mặc định 2)
    use_amp = True                          # BẬT TÍNH NĂNG Mixed Precision (AMP) để tiết kiệm VRAM, tăng tốc GPU T4
    print_freq = 20                         # Tần suất (số bước) in thông số (Loss, Acc) ra màn hình
    eval_every_n_step = 10000               # Chạy Validation sau mỗi N bước (Nếu Dataset lớn)
    max_to_keep = 4                         # Số lượng file Checkpoint lưu trữ tối đa (Xóa file cũ, tránh đầy ổ cứng Drive)
    seed = 42                               # Khởi tạo Seed cố định để có thể chạy lại ra cùng kết quả (Reproducibility)
    
    # --- Cấu hình Đánh giá (Evaluation - Không bắt buộc cho Training) ---
    is_test = False                         # Cờ báo hiệu (False = Train, True = Test)
    rerank_n_hop = 2                        # Số hop lân cận dùng để rerank các thực thể
    neighbor_weight = 0.02                  # Trọng số của việc rerank thực thể

# Khởi tạo biến args để các hàm bên dưới sử dụng
args = Args()

# Các đoạn lệnh kiểm tra tính hợp lệ giống như config.py gốc
assert args.pooling in ['cls', 'mean', 'max']
assert args.task.lower() in ['wn18rr', 'fb15k237', 'wiki5m_ind', 'wiki5m_trans']
assert args.lr_scheduler in ['linear', 'cosine']

if args.model_dir:
    os.makedirs(args.model_dir, exist_ok=True)
else:
    assert os.path.exists(args.eval_model_path)
    args.model_dir = os.path.dirname(args.eval_model_path)

if args.seed is not None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    cudnn.deterministic = True

# ==========================================
# 3. SETUP LOGGER
# ==========================================
def _setup_logger():
    log_format = logging.Formatter("[%(asctime)s %(levelname)s] %(message)s")
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(log_format)
    logger.handlers = [console_handler]
    return logger

logger = _setup_logger()

# ==============================================================================
# BÊN DƯỚI ĐÂY BẠN LẦN LƯỢT COPY THÊM CODE CỦA CÁC FILE THEO THỨ TỰ SAU:
# 1. Các hàm từ metric.py, triplet_mask.py, utils.py
# 2. Toàn bộ dict_hub.py
# 3. Toàn bộ doc.py (hoặc doc_norela.py)
# 4. Toàn bộ models.py
# 5. Toàn bộ trainer.py
# 6. Viết hàm `main()` và kích hoạt chạy
# ==============================================================================
```

## Cách chạy thử 1 vài test (Ví dụ 10 test)

Nếu bạn chỉ muốn lấy 10 query để test xem mô hình chạy ra sao, bạn làm như sau:
1. Tạo một file tên là `my_custom_test.txt` và nạp khoảng 10 dòng (10 triplets) vào đó (ví dụ copy 10 dòng từ `test.txt`).
2. Chạy lệnh preprocess lên file đó để nó sinh ra `my_custom_test.txt.json`.
3. Trong biến `Args` bên trên, sửa cờ báo hiệu và đường dẫn:
   - `is_test = True`
   - `valid_path = '/content/drive/.../my_custom_test.txt.json'`
   - Đảm bảo `eval_model_path` đang trỏ đến đúng file trọng số `model_best.mdl` mà bạn đã train xong.
4. Thay vì gọi `trainer.train_loop()` ở cuối file, bạn sẽ copy toàn bộ code trong file `predict.py` và `evaluate.py` và gọi hàm `predict_by_split()`. Hệ thống sẽ tính toán và in ra file JSON chứa top-k các đáp án cho 10 câu hỏi của bạn.

---

## Mô hình chọn đáp án dựa theo tiêu chí nào?

Trong quá trình đánh giá (Test), việc chấm điểm và chọn đáp án nằm ở hàm `compute_metrics` trong file **`evaluate.py`**.

Tiêu chí chọn đáp án dựa trên **Độ tương đồng Cosine (Cosine Similarity / Inner Product)** giữa 2 vector:
- **Vector truy vấn (Query Vector)**: Là vector kết hợp của `(Head + Relation)` được sinh ra qua mô hình BERT.
- **Vector ứng viên (Candidate Vectors)**: Là vector của **TOÀN BỘ** các thực thể (Tail) đang có trong bộ từ điển `entities.json`.

**Công thức trong code (Dòng 89, evaluate.py):**
```python
# hr_tensor: Vector câu hỏi, entities_tensor: Vector mọi đáp án có thể
batch_score = torch.mm(hr_tensor[start:end, :], entities_tensor.t())
```
Lệnh `torch.mm` chính là phép nhân ma trận (tích vô hướng). Điểm số `batch_score` nào cao nhất đồng nghĩa với việc vector của Tail đó gần gũi với ngữ nghĩa của câu hỏi nhất. Mô hình sẽ dùng hàm `torch.sort(batch_score, descending=True)` để **xếp hạng (rank) điểm số từ cao xuống thấp** và đưa ra quyết định dự đoán cuối cùng (Top 1, Top 3, Top 10).
