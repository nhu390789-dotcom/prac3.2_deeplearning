# Practice 3 · Exercise 2 — Fine-tune DistilBERT trên IMDb

Bài thực hành dùng Hugging Face Trainer để fine-tune `distilbert-base-uncased` cho bài toán phân loại cảm xúc review phim IMDb thành **Negative (0)** và **Positive (1)**. Hai notebook thực hiện lần lượt phần chuẩn bị dữ liệu (bước 1–4) và phần fine-tune, đánh giá (bước 5–7).

## 1. Báo cáo và kết quả

- Báo cáo chọn cấu hình: [Report_Tuning.md](Report_Tuning.md)
- Nhật ký bảy lượt tuning: [Hyperparameter_Tuning_Log.md](Hyperparameter_Tuning_Log.md)
- Kết quả đánh giá test: [outputs/training/test_metrics.json](outputs/training/test_metrics.json)

**Cấu hình được chọn là C2** với AdamW, learning rate `3e-5`, batch train `8`, `1` epoch và giới hạn `384` token. Notebook dùng tập con gồm **2.000 train, 400 validation và 500 test**. Mỗi tập cân bằng hai nhãn và được lấy mẫu với seed 42.

| Tập | Số mẫu | Accuracy | F1 |
|---|---:|---:|---:|
| Validation | 400 | 90,00% | 0,8969 |
| Test | 500 | 88,20% (441/500) | 0,8808 |

## 2. Cấu trúc dự án

```text
prac3.2_deeplearning/
├── notebooks/
│   ├── data_preparation.ipynb      # Bước 1–4: chuẩn bị dữ liệu
│   └── training_evaluation.ipynb   # Bước 5–7: fine-tune và đánh giá
├── src/                            # Hàm xử lý dữ liệu, huấn luyện và đánh giá
├── data/
│   ├── raw/imdb/                   # Cache IMDb gốc nếu có
│   └── processed/                  # Ba tập đã tokenize và cấu hình tiền xử lý
├── checkpoints/
│   ├── tokenizer/                  # Tokenizer DistilBERT đã lưu
│   ├── experiments/                # Checkpoint của từng lượt thử
│   └── finetuned_model/             # Model cuối dùng để đánh giá
├── outputs/
│   ├── eda/                        # Thống kê và biểu đồ dữ liệu
│   ├── logs/                       # Log kiểm tra dữ liệu đã lưu
│   └── training/                   # Kết quả train, validation và test
├── Report_Tuning.md
├── Hyperparameter_Tuning_Log.md
├── prompting.log
└── requirements.txt
```

## 3. Cài đặt môi trường

Từ thư mục gốc, tạo môi trường bằng Python 3.13 rồi cài thư viện. Ví dụ trên macOS hoặc Linux:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

Khi mở notebook, chọn kernel trỏ tới `.venv/bin/python`. Lần đầu chạy cần kết nối để Hugging Face tải IMDb và DistilBERT nếu máy chưa có cache. Git bỏ qua cache dữ liệu gốc và trọng số model. Trên máy mới, chạy lần đầu với `MODE = "train_and_test"` để tạo model trên máy đó.

## 4. Thứ tự chạy

### Bước 1–4 · Chuẩn bị dữ liệu

Mở [data_preparation.ipynb](notebooks/data_preparation.ipynb) và chọn **Run All**. Notebook tải IMDb, nạp DistilBERT và tokenizer, kiểm tra và loại trùng dữ liệu, chia tập rồi tokenize. Kết quả chính là ba tập **22.302 train, 2.479 validation, 25.000 test** trong `data/processed/` và tokenizer trong `checkpoints/tokenizer/`.

### Bước 5–7 · Fine-tune và đánh giá

Mở [training_evaluation.ipynb](notebooks/training_evaluation.ipynb) sau khi bước chuẩn bị hoàn tất. Notebook đọc ba tập đã tokenize, lấy tập con theo seed 42 và chạy theo `MODE` ở **Bước 5**.

| `MODE` | Cách chạy |
|---|---|
| `train_and_test` **(mặc định)** | Fine-tune C2, đánh giá trên test và lưu model cuối. Dùng khi chạy dự án lần đầu. |
| `tune` | Thử cấu hình ở bước 5, đánh giá trên validation và ghi kết quả vào nhật ký tuning. |
| `evaluate_saved` | Nạp model có sẵn từ `checkpoints/finetuned_model/` để chấm lại test. |

Giữ validation để so sánh cấu hình và dùng test cho kết quả cuối. Notebook lưu điểm test vào `outputs/training/test_metrics.json`.

## 5. Phân công nhóm

| Thành viên | Công việc | Phạm vi phụ trách |
|---|---|---|
| Quỳnh Như | Chuẩn bị dữ liệu | Bước 1–4. Tải và kiểm tra IMDb, nạp model và tokenizer, chia tập, tokenize và lưu dữ liệu. [notebooks/data_preparation.ipynb](notebooks/data_preparation.ipynb) |
| Minh Thư | Fine-tune và đánh giá mô hình | Bước 5–7. Cấu hình Trainer, thử siêu tham số, chọn cấu hình dựa trên validation, đánh giá test và viết báo cáo tuning. [notebooks/training_evaluation.ipynb](notebooks/training_evaluation.ipynb) |
