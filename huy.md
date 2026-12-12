1. Nhóm chạy ngầm của Dữ liệu (DataLoader & Dataset)
Khi bạn viết vòng lặp for batch_dict in train_loader:, cỗ máy DataLoader của PyTorch sẽ tự động kích hoạt 3 hàm sau ở chế độ chạy ngầm (thậm chí chạy trên đa luồng - multi-threading):

__len__(self) (trong Dataset): Được gọi ngầm ngay từ đầu để PyTorch biết tổng cộng có bao nhiêu dữ liệu, từ đó chia ra số lượng batch.
__getitem__(self, index) (trong Dataset): Thay vì bạn phải gọi dataset[0], dataset[1], DataLoader sẽ tự động gọi hàm này liên tục để bốc ngẫu nhiên từng dòng dữ liệu ra.
Hàm gộp lô collate() hoặc collate_test() (trong doc.py): Sau khi __getitem__ bốc đủ 64 dòng (batch_size), DataLoader tự động "ném" 64 dòng đó vào hàm collate này để đệm số 0 (padding) và ép thành ma trận chuẩn. Bạn không bao giờ gọi hàm collate bằng tay!
2. Nhóm chạy ngầm của Mô hình (Model & GPU)
Hàm forward(self, ...) (trong CustomBertModel): Mỗi khi bạn truyền dữ liệu vào mô hình bằng cú pháp outputs = model(**batch_dict), PyTorch sẽ kích hoạt một hàm đặc biệt của Python là __call__. Hàm __call__ này sẽ kiểm tra các hook (điểm neo) và cuối cùng tự động gọi hàm forward(). Tuyệt đối không ai viết code là model.forward().
Hàm loss.backward() (trong trainer.py): Khi hàm này chạy, nó tự động gọi ngầm hàng ngàn phép tính Đạo hàm (Derivatives) chằng chịt ngược từ cuối mô hình lên đầu mô hình dựa trên đồ thị tính toán (Computational Graph) mà GPU đã âm thầm ghi lại trong lúc chạy forward.
3. Nhóm chạy ngầm của thuộc tính Python (@property)
Nếu bạn để ý trong file doc.py (từ dòng 74 đến 92), tác giả sử dụng decorator @property cho các hàm như head_desc, tail_desc, head, tail.

Chạy ngầm như thế nào? Ở dòng 95, tác giả viết:

python
head_desc, tail_desc = self.head_desc, self.tail_desc
Nhìn lướt qua, có vẻ như self.head_desc chỉ là một biến (variable) bình thường lưu một chuỗi chữ. Nhưng thực chất, nhờ có @property, Python sẽ tự động chạy ngầm cái hàm bên dưới nó:

python
def head_desc(self):
    return entity_dict.get_entity_by_id(self.head_id).entity_desc
Điều này giúp code nhìn bên ngoài rất gọn gàng (như truy cập biến thông thường) nhưng bên trong lại đang tự động thực hiện một thao tác tra cứu chéo khá phức tạp (lấy ID chạy sang EntityDict lấy text về).