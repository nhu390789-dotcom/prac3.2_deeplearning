# Báo cáo chọn cấu hình fine-tune DistilBERT trên IMDb

**Mục tiêu:** Tìm ra cấu hình dự đoán tốt trên tập Validation với điều kiện tiết kiệm tài nguyên và thời gian huấn luyện phù hợp. Sau đó dùng cấu hình được chọn cho tập Test để đánh giá kết quả.

## 1. Cách thử các cấu hình

Dữ liệu lấy từ ba tập IMDb đã chia sẵn. Nghiên cứu dùng **2.000 review
train** để cập nhật trọng số, **400 review validation** để so sánh cấu
hình và **500 review test** để đánh giá model được chọn. Mỗi tập có số
mẫu tích cực và tiêu cực bằng nhau. Các lượt dùng cùng mẫu với seed 42,
cùng DistilBERT, AdamW, giới hạn 384 token và batch đánh giá 8.

Cấu hình mốc A dùng learning rate `2e-5`, batch train 8 và 1 epoch.
Learning rate quy định mức điều chỉnh trọng số, batch train là số review
đưa vào mỗi lần cập nhật, còn một epoch là một lượt qua tập train. Mỗi
lượt B–D2 thay đổi một tham số so với A. Bảng dùng kết quả validation ở
epoch cuối. Thời gian train được lấy từ Hugging Face Trainer khi chạy
trên Apple MPS. [Chi tiết từng lượt](Hyperparameter_Tuning_Log.md)

## 2. Kết quả trên validation

Accuracy là tỷ lệ dự đoán đúng. F1 phản ánh cả độ chính xác khi dự đoán
nhãn tích cực và khả năng tìm được các review thực sự tích cực. Bảng dùng
kết quả của các lượt ghi train loss mỗi 50 bước cho cả bảy cấu hình.

| Lượt | Thay đổi so với A | Learning rate | Batch train | Epoch | Accuracy | F1 | Train (giây) |
|---|---|---:|---:|---:|---:|---:|---:|
| A | Cấu hình mốc | `2e-5` | 8 | 1 | 89,25% | 0,8889 | 95,43 |
| B | Tăng số epoch | `2e-5` | 8 | 2 | **91,25%** | **0,9105** | 186,83 |
| C1 | Giảm learning rate | `1e-5` | 8 | 1 | 88,75% | 0,8831 | 92,98 |
| **C2** | **Tăng learning rate** | **`3e-5`** | **8** | **1** | **90,00%** | **0,8969** | **95,24** |
| C3 | Tăng learning rate | `5e-5` | 8 | 1 | 89,00% | 0,8883 | 96,22 |
| D1 | Tăng batch train | `2e-5` | 16 | 1 | 87,00% | 0,8610 | **90,28** |
| D2 | Giảm batch train | `2e-5` | 4 | 1 | 88,25% | 0,8779 | 102,52 |

<img src="outputs/training/validation_accuracy_vs_time.png" alt="So sánh thời gian train và validation accuracy" width="640">


## 3. Chọn cấu hình dùng để đánh giá test

- **Epoch:** Tăng từ 1 lên 2 epoch giúp accuracy tăng từ 89,25% lên
  91,25%, nhưng thời gian train gần gấp đôi (95,43 → 186,83 giây).
  Chọn **1 epoch**.
- **Learning rate:** Trong các mức đã thử, **`3e-5`** đạt accuracy
  cao nhất (90,00%) với thời gian gần bằng A (95,24 so với 95,43 giây).
- **Batch train:** Batch 16 nhanh hơn batch 8 khoảng 5 giây nhưng accuracy
  giảm từ 89,25% xuống 87,00%. Batch 4 vừa chậm hơn vừa có accuracy thấp
  hơn. Giữ **batch 8**.

Chọn **C2 (`lr=3e-5`, batch 8, 1 epoch)** để đánh giá test vì đạt
90,00% accuracy và F1 0,8969 trên validation trong 95,24 giây.

## 4. Kết quả đánh giá test của cấu hình C2

Sau khi chọn cấu hình C2 dựa trên validation, notebook nạp checkpoint C2
đã fine-tune và đánh giá trên **500 review test** với seed lấy mẫu 42.
Model đạt **88,20% accuracy** (đúng **441/500 review**), **F1 0,8808**
và **test loss 0,3014**.
[Kết quả test](outputs/training/test_metrics.json)

<img src="outputs/training/test_confusion_matrix.png" alt="Ma trận nhầm lẫn của C2 trên tập test" width="520">

Trong 250 review tiêu cực, C2 dự đoán đúng **223 mẫu (89,2%)** và nhầm
27 mẫu thành tích cực. Trong 250 review tích cực, model dự đoán đúng
**218 mẫu (87,2%)** và nhầm 32 mẫu thành tiêu cực. Số lỗi ở hai chiều
khá gần nhau, với lớp tích cực bị bỏ sót nhiều hơn 5 review.

Accuracy trên test thấp hơn validation **1,80 điểm phần trăm**. Kết quả
này cho thấy C2 vẫn phân loại đúng gần 9 trên 10 review ở cả hai lớp
trên tập test đã chọn.

Trọng số của model C2 nằm trong thư mục `checkpoints/finetuned_model/`.
Để tạo lại hai hình từ dữ liệu và model đã lưu, chạy
`python visualize_results.py`.
