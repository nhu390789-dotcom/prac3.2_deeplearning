# Nhật ký bảy lượt thử cấu hình DistilBERT trên IMDb

File này ghi kết quả của **bảy lượt thử A–D2** khi fine-tune DistilBERT
để phân loại review phim thành tích cực hoặc tiêu cực. Mỗi lượt dùng
cùng **2.000 review để huấn luyện** và **400 review để kiểm tra trong lúc
chọn cấu hình** (tập validation). Mỗi tập có số mẫu hai nhãn bằng nhau
và được chọn với seed 42.

Learning rate là mức điều chỉnh trọng số, batch train là số review trong
một nhóm huấn luyện và một epoch là một lượt qua tập train. Accuracy là
tỷ lệ dự đoán đúng. F1 phản ánh cả độ chính xác khi dự đoán nhãn tích cực
và khả năng tìm được các review thực sự tích cực.

Bảng so sánh, lý do chọn bộ cấu hình phù hợp để test nằm trong [Report_Tuning.md](Report_Tuning.md).

## A. Cấu hình mốc

Learning rate `2e-5`, batch train 8, 1 epoch.

Validation accuracy **89.25%**, F1 **0.8889**, thời gian train **95.43 giây**. Train loss **0.4391**, validation loss **0.2894**.

<details>
<summary>Xem train loss mỗi 50 bước của lượt chạy lại</summary>

| Bước | Epoch | Train loss trung bình trong 50 bước vừa qua |
|---:|---:|---:|
| 50 | 0.2 | 0.6729 |
| 100 | 0.4 | 0.4758 |
| 150 | 0.6 | 0.3546 |
| 200 | 0.8 | 0.3651 |
| 250 | 1 | 0.3269 |

**Validation cuối epoch (bước 250)** — loss **0.2894**, accuracy **89.25%**, F1 **0.8889**.

</details>

## B. Tăng lên hai epoch

Learning rate `2e-5`, batch train 8, 2 epoch.

Validation accuracy **91.25%**, F1 **0.9105**, thời gian train **186.83 giây**. Train loss **0.3342**, validation loss **0.3133**.

<details>
<summary>Xem train loss mỗi 50 bước của lượt chạy lại</summary>

| Bước | Epoch | Train loss trung bình trong 50 bước vừa qua |
|---:|---:|---:|
| 50 | 0.2 | 0.6715 |
| 100 | 0.4 | 0.4656 |
| 150 | 0.6 | 0.3489 |
| 200 | 0.8 | 0.3857 |
| 250 | 1 | 0.3421 |
| 300 | 1.2 | 0.2476 |
| 350 | 1.4 | 0.2585 |
| 400 | 1.6 | 0.1982 |
| 450 | 1.8 | 0.2109 |
| 500 | 2 | 0.2129 |

**Validation cuối epoch 1 (bước 250)** — loss **0.2926**, accuracy **89.75%**, F1 **0.8978**.

**Validation cuối epoch 2 (bước 500)** — loss **0.3133**, accuracy **91.25%**, F1 **0.9105**.

</details>

## C1. Giảm learning rate xuống 1e-5

Learning rate `1e-5`, batch train 8, 1 epoch.

Validation accuracy **88.75%**, F1 **0.8831**, thời gian train **92.98 giây**. Train loss **0.5213**, validation loss **0.3309**.

<details>
<summary>Xem train loss mỗi 50 bước của lượt chạy lại</summary>

| Bước | Epoch | Train loss trung bình trong 50 bước vừa qua |
|---:|---:|---:|
| 50 | 0.2 | 0.6877 |
| 100 | 0.4 | 0.6343 |
| 150 | 0.6 | 0.4837 |
| 200 | 0.8 | 0.4224 |
| 250 | 1 | 0.3782 |

**Validation cuối epoch (bước 250)** — loss **0.3309**, accuracy **88.75%**, F1 **0.8831**.

</details>

## C2. Tăng learning rate lên 3e-5

Learning rate `3e-5`, batch train 8, 1 epoch.

Validation accuracy **90.00%**, F1 **0.8969**, thời gian train **95.24 giây**. Train loss **0.4200**, validation loss **0.2812**.

<details>
<summary>Xem train loss mỗi 50 bước của lượt chạy lại</summary>

| Bước | Epoch | Train loss trung bình trong 50 bước vừa qua |
|---:|---:|---:|
| 50 | 0.2 | 0.6350 |
| 100 | 0.4 | 0.3998 |
| 150 | 0.6 | 0.3646 |
| 200 | 0.8 | 0.3786 |
| 250 | 1 | 0.3220 |

**Validation cuối epoch (bước 250)** — loss **0.2812**, accuracy **90.00%**, F1 **0.8969**.

</details>

## C3. Tăng learning rate lên 5e-5

Learning rate `5e-5`, batch train 8, 1 epoch.

Validation accuracy **89.00%**, F1 **0.8883**, thời gian train **96.22 giây**. Train loss **0.4245**, validation loss **0.2981**.

<details>
<summary>Xem train loss mỗi 50 bước của lượt chạy lại</summary>

| Bước | Epoch | Train loss trung bình trong 50 bước vừa qua |
|---:|---:|---:|
| 50 | 0.2 | 0.6345 |
| 100 | 0.4 | 0.3989 |
| 150 | 0.6 | 0.3886 |
| 200 | 0.8 | 0.3763 |
| 250 | 1 | 0.3240 |

**Validation cuối epoch (bước 250)** — loss **0.2981**, accuracy **89.00%**, F1 **0.8883**.

</details>

## D1. Tăng batch train lên 16

Learning rate `2e-5`, batch train 16, 1 epoch.

Validation accuracy **87.00%**, F1 **0.8610**, thời gian train **90.28 giây**. Train loss **0.5093**, validation loss **0.3288**.

<details>
<summary>Xem train loss mỗi 50 bước của lượt chạy lại</summary>

| Bước | Epoch | Train loss trung bình trong 50 bước vừa qua |
|---:|---:|---:|
| 50 | 0.4 | 0.6501 |
| 100 | 0.8 | 0.4339 |

**Validation cuối epoch (bước 125)** — loss **0.3288**, accuracy **87.00%**, F1 **0.8610**.

</details>

## D2. Giảm batch train xuống 4

Learning rate `2e-5`, batch train 4, 1 epoch.

Validation accuracy **88.25%**, F1 **0.8779**, thời gian train **102.52 giây**. Train loss **0.4994**, validation loss **0.3958**.

<details>
<summary>Xem train loss mỗi 50 bước của lượt chạy lại</summary>

| Bước | Epoch | Train loss trung bình trong 50 bước vừa qua |
|---:|---:|---:|
| 50 | 0.1 | 0.6932 |
| 100 | 0.2 | 0.6502 |
| 150 | 0.3 | 0.4286 |
| 200 | 0.4 | 0.4362 |
| 250 | 0.5 | 0.5207 |
| 300 | 0.6 | 0.3609 |
| 350 | 0.7 | 0.4813 |
| 400 | 0.8 | 0.4482 |
| 450 | 0.9 | 0.3720 |
| 500 | 1 | 0.6027 |

**Validation cuối epoch (bước 500)** — loss **0.3958**, accuracy **88.25%**, F1 **0.8779**.

</details>





## C2

Learning rate `3e-5`, batch train 8, 1 epoch.

Validation accuracy **90.00%**, F1 **0.8969**, thời gian train **99.51 giây**. Train loss **0.4200**, validation loss **0.2812**.

Cấu hình C2 đã chọn dựa trên validation.

<details>
<summary>Xem loss và kết quả theo tiến độ</summary>

| Bước | Epoch | Train loss | Validation loss | Validation accuracy | Validation F1 |
|---:|---:|---:|---:|---:|---:|
| 50 | 0.2 | 0.6350 | — | — | — |
| 100 | 0.4 | 0.3998 | — | — | — |
| 150 | 0.6 | 0.3646 | — | — | — |
| 200 | 0.8 | 0.3786 | — | — | — |
| 250 | 1 | 0.3220 | — | — | — |
| 250 | 1 | — | 0.2812 | 90.00% | 0.8969 |

</details>
