import json
import os

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Hướng dẫn Train RAA-KGC (Từng bước chi tiết)\n",
                "Notebook này bóc tách quá trình huấn luyện (training) từ file `trainer.py` thành các block nhỏ để bạn dễ debug và tùy chỉnh."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import torch\n",
                "import torch.nn as nn\n",
                "import torch.utils.data\n",
                "from transformers import AdamW, get_linear_schedule_with_warmup\n",
                "\n",
                "from config import args\n",
                "from models import build_model, ModelOutput\n",
                "from dict_hub import build_tokenizer\n",
                "from doc import Dataset, collate\n",
                "from utils import AverageMeter, move_to_cuda, get_model_obj\n",
                "from metric import accuracy"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Bước 1: Khai báo Cấu hình (Config) và Khởi tạo Tokenizer"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Ghi đè các cấu hình quan trọng mà không cần truyền arg bash\n",
                "args.train_path = '../data/WN18RR/train.txt.json'\n",
                "args.valid_path = '../data/WN18RR/valid.txt.json'\n",
                "args.batch_size = 4  # Để 4 cho demo đỡ tốn RAM\n",
                "args.epochs = 1\n",
                "args.lr = 3e-5\n",
                "args.weight_decay = 1e-4\n",
                "args.use_amp = True  # Khuyến khích dùng AMP để train nhanh hơn\n",
                "args.workers = 0\n",
                "args.max_num_tokens = 50\n",
                "\n",
                "build_tokenizer(args)\n",
                "device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')\n",
                "print(\"Đang sử dụng thiết bị:\", device)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Bước 2: Tải Dữ Liệu (Dataset & DataLoader)"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "print(\"Đang load Train Dataset...\")\n",
                "train_dataset = Dataset(path=args.train_path, teset_set=False)\n",
                "train_loader = torch.utils.data.DataLoader(\n",
                "    train_dataset, batch_size=args.batch_size, shuffle=True,\n",
                "    collate_fn=collate, num_workers=args.workers, drop_last=True\n",
                ")\n",
                "\n",
                "print(f\"Đã load xong! Tổng số batch: {len(train_loader)}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Bước 3: Khởi tạo Model, Loss (Criterion) và Optimizer"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "model = build_model(args)\n",
                "model.to(device)\n",
                "\n",
                "criterion = nn.CrossEntropyLoss().to(device)\n",
                "optimizer = AdamW([p for p in model.parameters() if p.requires_grad],\n",
                "                  lr=args.lr, weight_decay=args.weight_decay)\n",
                "\n",
                "num_training_steps = args.epochs * len(train_loader)\n",
                "args.warmup = min(args.warmup, num_training_steps // 10)\n",
                "\n",
                "scheduler = get_linear_schedule_with_warmup(\n",
                "    optimizer=optimizer, num_warmup_steps=args.warmup, \n",
                "    num_training_steps=num_training_steps\n",
                ")\n",
                "\n",
                "scaler = torch.cuda.amp.GradScaler() if args.use_amp else None\n",
                "\n",
                "print(\"Đã khởi tạo xong toàn bộ kiến trúc!\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Bước 4: Vòng lặp Huấn Luyện (Training Loop)"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "model.train()\n",
                "\n",
                "for i, batch_dict in enumerate(train_loader):\n",
                "    batch_dict = move_to_cuda(batch_dict)\n",
                "    \n",
                "    # 1. Forward Pass\n",
                "    if args.use_amp:\n",
                "        with torch.cuda.amp.autocast():\n",
                "            outputs = model(**batch_dict)\n",
                "    else:\n",
                "        outputs = model(**batch_dict)\n",
                "        \n",
                "    # 2. Tính toán Logits từ Output\n",
                "    outputs = get_model_obj(model).compute_logits(output_dict=outputs, batch_dict=batch_dict)\n",
                "    outputs = ModelOutput(**outputs)\n",
                "    \n",
                "    # 3. Tính Loss \n",
                "    # 3.1. Related Loss\n",
                "    related_logits, related_labels = outputs.related_logits, outputs.related_labels\n",
                "    related_loss = criterion(related_logits, related_labels)\n",
                "    related_loss = related_loss + criterion(related_logits[:, :args.batch_size].t(), related_labels)\n",
                "    \n",
                "    # 3.2. HR Loss (Head + Relation -> Tail)\n",
                "    hr_logits, hr_labels = outputs.hr_logits, outputs.hr_labels\n",
                "    hr_loss = criterion(hr_logits, hr_labels)\n",
                "    hr_loss = hr_loss + criterion(hr_logits[:, :args.batch_size].t(), hr_labels)\n",
                "    \n",
                "    # 3.3. Total Loss theo công thức của bài báo\n",
                "    loss = 0.2 * related_loss + hr_loss\n",
                "    \n",
                "    # 4. Backward Pass & Optimize\n",
                "    optimizer.zero_grad()\n",
                "    if args.use_amp:\n",
                "        scaler.scale(loss).backward()\n",
                "        scaler.unscale_(optimizer)\n",
                "        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)\n",
                "        scaler.step(optimizer)\n",
                "        scaler.update()\n",
                "    else:\n",
                "        loss.backward()\n",
                "        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)\n",
                "        optimizer.step()\n",
                "        \n",
                "    scheduler.step()\n",
                "    \n",
                "    # Tính độ chính xác và in ra Terminal\n",
                "    acc1, _ = accuracy(hr_logits, hr_labels, topk=(1, 3))\n",
                "    \n",
                "    if i % 5 == 0:\n",
                "        print(f\"Batch [{i}/{len(train_loader)}] | Tổng Loss: {loss.item():.4f} | Accuracy@1: {acc1.item():.2f}\")\n",
                "        \n",
                "    if i >= 30:\n",
                "        print(\"\\n--- Dừng demo chạy thử sau 30 batch ---\")\n",
                "        break"
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

out_path = "c:\\\\Users\\\\ADMIN\\\\OneDrive\\\\Desktop\\\\New folder (2)\\\\RAA-KGC\\\\RAA-KGC\\\\create_train_notebook.py"
# Lệnh lưu ra JSON trực tiếp
with open("c:\\\\Users\\\\ADMIN\\\\OneDrive\\\\Desktop\\\\New folder (2)\\\\RAA-KGC\\\\RAA-KGC\\\\demo_train.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, ensure_ascii=False, indent=2)

print("Đã tạo thành công file demo_train.ipynb!")
