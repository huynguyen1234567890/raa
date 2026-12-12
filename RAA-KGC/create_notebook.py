import json

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Hướng dẫn Test RAA-KGC (Dạng chạy từ trên xuống dưới)\n",
                "Notebook này mô phỏng lại quá trình dự đoán mà không dùng Class hay gọi hàm gián tiếp."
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
                "from collections import OrderedDict\n",
                "from config import args\n",
                "from models import build_model\n",
                "from dict_hub import build_tokenizer, get_entity_dict\n",
                "from doc import Example, Dataset, collate, collate_test\n",
                "from rerank import rerank_by_graph"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Bước 1: Khai báo đường dẫn và Load cấu hình"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# [!] BẠN CẦN THAY ĐỔI ĐƯỜNG DẪN NÀY THÀNH ĐƯỜNG DẪN CHECKPOINT CỦA BẠN\n",
                "ckt_path = \"model_dir/model_best.mdl\"\n",
                "\n",
                "if not os.path.exists(ckt_path):\n",
                "    print(f\"Cảnh báo: Không tìm thấy file {ckt_path}. Bạn nhớ sửa lại đường dẫn nhé!\")\n",
                "\n",
                "# Load config từ checkpoint\n",
                "if os.path.exists(ckt_path):\n",
                "    ckt_dict = torch.load(ckt_path, map_location='cpu')\n",
                "    for k, v in ckt_dict['args'].items():\n",
                "        args.__dict__[k] = v\n",
                "        \n",
                "args.is_test = True\n",
                "build_tokenizer(args)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Bước 2: Khởi tạo mô hình và Load trọng số"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "model = build_model(args)\n",
                "\n",
                "if os.path.exists(ckt_path):\n",
                "    state_dict = ckt_dict['state_dict']\n",
                "    new_state_dict = OrderedDict()\n",
                "    for k, v in state_dict.items():\n",
                "        if k.startswith('module.'):\n",
                "            k = k[len('module.'):]\n",
                "        new_state_dict[k] = v\n",
                "        \n",
                "    model.load_state_dict(new_state_dict, strict=True)\n",
                "\n",
                "model.eval()\n",
                "device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')\n",
                "model.to(device)\n",
                "print(\"Đã load mô hình thành công lên:\", device)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Bước 3: Chuẩn bị danh sách Thực thể và nhúng (Embed) tất cả"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "entity_dict = get_entity_dict()\n",
                "\n",
                "# Bọc các thực thể thành Example giả để cho vào Dataloader\n",
                "ent_examples = [Example(head_id='', relation='', tail_id=ex.entity_id) for ex in entity_dict.entity_exs]\n",
                "ent_dataset = Dataset(path='', examples=ent_examples, teset_set=True)\n",
                "ent_loader = torch.utils.data.DataLoader(ent_dataset, batch_size=args.batch_size, collate_fn=collate_test, shuffle=False)\n",
                "\n",
                "ent_tensor_list = []\n",
                "print(\"Đang nhúng (embedding) tất cả thực thể... (Có thể mất chút thời gian)\")\n",
                "with torch.no_grad():\n",
                "    for batch_dict in ent_loader:\n",
                "        batch_dict['only_ent_embedding'] = True\n",
                "        # Move sang GPU\n",
                "        for k, v in batch_dict.items():\n",
                "            if torch.is_tensor(v):\n",
                "                batch_dict[k] = v.to(device)\n",
                "                \n",
                "        outputs = model(**batch_dict)\n",
                "        ent_tensor_list.append(outputs['ent_vectors'])\n",
                "        \n",
                "entity_tensor = torch.cat(ent_tensor_list, dim=0)\n",
                "print(\"Kích thước tensor các thực thể:\", entity_tensor.shape)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Bước 4: Khai báo dữ liệu Test (Hardcode)"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Đây là dữ liệu test khai báo tay, bạn có thể thay đổi ID tùy ý dựa theo dataset của bạn\n",
                "test_data = [\n",
                "    {\"head_id\": \"00260881\", \"relation\": \"_hypernym\", \"tail_id\": \"00260622\"},\n",
                "    {\"head_id\": \"01332730\", \"relation\": \"_derivationally_related_form\", \"tail_id\": \"03125890\"}\n",
                "]\n",
                "\n",
                "examples = [Example(**obj) for obj in test_data]\n",
                "\n",
                "# Cho dữ liệu test vào DataLoader\n",
                "query_dataset = Dataset(path='', examples=examples, teset_set=False)\n",
                "query_loader = torch.utils.data.DataLoader(query_dataset, batch_size=args.batch_size, collate_fn=collate, shuffle=False)\n",
                "\n",
                "hr_tensor_list, related_hr_tensor_list = [], []\n",
                "\n",
                "with torch.no_grad():\n",
                "    for batch_dict in query_loader:\n",
                "        for k, v in batch_dict.items():\n",
                "            if torch.is_tensor(v):\n",
                "                batch_dict[k] = v.to(device)\n",
                "                \n",
                "        outputs = model(**batch_dict)\n",
                "        hr_tensor_list.append(outputs['hr_vector'])\n",
                "        related_hr_tensor_list.append(outputs['related_hr_vector'])\n",
                "\n",
                "hr_tensor = torch.cat(hr_tensor_list, dim=0)\n",
                "related_hr_tensor = torch.cat(related_hr_tensor_list, dim=0)\n",
                "print(\"Kích thước tensor truy vấn (hr_tensor):\", hr_tensor.shape)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Bước 5: Tính điểm (Dot Product), Rerank và In kết quả"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Nhân ma trận để tính điểm tương đồng giữa Query và Toàn bộ thực thể\n",
                "batch_score = torch.mm(hr_tensor, entity_tensor.t())\n",
                "\n",
                "# Rerank lại điểm số bằng đồ thị (bước này điều chỉnh điểm trong batch_score)\n",
                "related_batch_score = torch.mm(related_hr_tensor, entity_tensor.t())\n",
                "rerank_by_graph(related_batch_score, batch_score, examples, entity_dict=entity_dict)\n",
                "\n",
                "# Sắp xếp lấy Top\n",
                "batch_sorted_score, batch_sorted_indices = torch.sort(batch_score, dim=-1, descending=True)\n",
                "\n",
                "print(\"\\n========== KẾT QUẢ DỰ ĐOÁN ==========\\n\")\n",
                "for i, ex in enumerate(examples):\n",
                "    print(f\"🔹 CÂU HỎI {i+1}: ({ex.head}, {ex.relation}, ?)\")\n",
                "    print(f\"   Đáp án đúng là: {ex.tail} (ID: {ex.tail_id})\")\n",
                "    print(f\"   Top 5 dự đoán của mô hình:\")\n",
                "    \n",
                "    for j in range(5):\n",
                "        pred_idx = batch_sorted_indices[i][j].item()\n",
                "        pred_score = batch_sorted_score[i][j].item()\n",
                "        pred_entity = entity_dict.get_entity_by_idx(pred_idx).entity\n",
                "        pred_id = entity_dict.get_entity_by_idx(pred_idx).entity_id\n",
                "        \n",
                "        marker = \"✅\" if pred_id == ex.tail_id else \"❌\"\n",
                "        print(f\"      {j+1}. {marker} {pred_entity} (ID: {pred_id}) - Score: {pred_score:.4f}\")\n",
                "    print(\"-\" * 50)"
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open("c:\\\\Users\\\\ADMIN\\\\OneDrive\\\\Desktop\\\\New folder (2)\\\\RAA-KGC\\\\RAA-KGC\\\\demo_test.ipynb", "w", encoding='utf-8') as f:
    json.dump(notebook, f, ensure_ascii=False, indent=2)

print("Đã tạo xong file demo_test.ipynb")
