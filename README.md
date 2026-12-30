# Practice 3 – Exercise 2: IMDb Data Preparation

Pipeline chuẩn bị dữ liệu cho bài toán Binary Sentiment Classification với dataset `stanfordnlp/imdb` và tokenizer `distilbert-base-uncased`. Phần này khám phá, kiểm tra chất lượng, loại trùng, chia tập và tokenization dữ liệu. Không fine-tune, không gọi `Trainer.train()` và không đánh giá dự đoán.

## Cấu trúc chính

```text
Practice3_Exercise2/
├── data/raw/imdb/                         # DatasetDict IMDb gốc
├── data/processed/{train,validation,test}/ # Dataset đã tokenization
├── checkpoints/tokenizer/
├── notebooks/exercise2_data_preparation.ipynb
├── outputs/eda/                           # CSV, JSON, summary và biểu đồ
├── outputs/logs/
├── src/
├── main_preparation.py
├── requirements.txt
└── README.md
```

Notebook được tổ chức theo các phase data understanding, data quality, deduplication, EDA, tokenization và dataset preparation.

## Các phase đã thực hiện

### Phase 1 — Data understanding

Tải `stanfordnlp/imdb`. Dataset gốc có 25.000 mẫu train có nhãn, 25.000 mẫu test có nhãn và 50.000 mẫu unsupervised. Chỉ train và test được dùng; unsupervised không tham gia quy trình supervised.

Các cột sử dụng là `text` (nội dung review) và `label` (0 = Negative, 1 = Positive).

### Phase 2 — Data quality và deduplication

Kiểm tra null, review rỗng, nhãn ngoài `{0,1}` và review trùng. Khóa trùng được tạo bằng cách bỏ khoảng trắng ở hai đầu và gộp khoảng trắng liên tiếp. Văn bản gốc không bị sửa trước khi đưa vào tokenizer.

- Train gốc có 25.000 mẫu; không có text/label thiếu, review rỗng hoặc nhãn sai.
- Có 92 nhóm review trùng cùng nhãn; bỏ 96 bản ghi dư, giữ một mẫu trong mỗi nhóm.
- Không có nhóm review trùng khác nhãn.
- Có 123 review key đồng thời xuất hiện ở Train gốc và Test; loại 123 bản ghi phía Train.
- Test được giữ nguyên 25.000 mẫu, bao gồm các duplicate vốn có trong split này.
- Sau xử lý, số review trùng giữa Train/Validation/Test theo từng cặp đều bằng 0.

### Phase 3 — EDA

EDA độ dài review dùng tập Train cuối gồm 22.302 mẫu. Độ dài trung bình là 1.326,55 ký tự, trung vị 981, độ lệch chuẩn 1.003,77 và lớn nhất 13.704 ký tự. Skewness là 2,171, phân phối lệch phải. IQR đánh dấu 1.645 review dài; các review này vẫn được giữ lại.

Review Positive dài trung bình 1.345,01 ký tự; Negative dài trung bình 1.307,93 ký tự. Đây là thống kê mô tả, không dùng để loại mẫu.

### Phase 4 — Tokenizer và tokenization

Tokenizer DistilBERT chuyển review thành token IDs và attention mask. Tokenizer xử lý văn bản theo cách phù hợp với pretrained model; không lowercase thủ công, bỏ stopwords, stemming hoặc lemmatization.

Token length được đo trên **22.302 review của tập Train sau khi chia**. Thống kê bao gồm special tokens:

| MAX_LENGTH | Review vượt giới hạn | Tỷ lệ review | Token bị cắt | Tỷ lệ token bị cắt |
|---:|---:|---:|---:|---:|
| 256 | 9.888 / 22.302 | 44,337% | 2.370.271 | 33,820% |
| 384 | 5.538 / 22.302 | 24,832% | 1.415.124 | 20,192% |

Token bị cắt là tổng `max(token_length - MAX_LENGTH, 0)` trên tập Train. Project chọn **MAX_LENGTH=384** cho preprocessing vì trong hai mức đã so sánh, 384 giữ lại nhiều ngữ cảnh review hơn: tỷ lệ review vượt giới hạn giảm từ 44,337% xuống 24,832%. Đánh đổi là chuỗi dài hơn có thể tăng bộ nhớ và thời gian tính toán. Hai mức này chỉ là các cấu hình đã được phân tích, không chứng minh 384 là tối ưu hay cho accuracy cao hơn; điều đó cần được kiểm nghiệm trong giai đoạn fine-tuning.

Tokenization không padding cố định. Nhiệm vụ fine-tuning dùng `DataCollatorWithPadding` để padding động theo batch.

### Phase 5 — Split và lưu dữ liệu

Pool Train sau deduplication được chia stratified 90/10 với seed 42. Test giữ nguyên.

| Split | Mẫu | Negative (0) | Positive (1) |
|---|---:|---:|---:|
| Train | 22.302 | 11.103 | 11.199 |
| Validation | 2.479 | 1.234 | 1.245 |
| Test | 25.000 | 12.500 | 12.500 |

Dataset đã tokenization được lưu và nạp lại thành công tại `data/processed/{train,validation,test}`. Các cột gồm `text`, `label`, `input_ids`, `attention_mask`; nhãn được giữ nguyên. Độ dài chuỗi không vượt 384.

## Chạy pipeline

Từ thư mục `Practice3_Exercise2`:

```powershell
python main_preparation.py
```

Mặc định pipeline dùng `MAX_LENGTH=384`. Có thể chọn cấu hình 256 bằng:

```powershell
python main_preparation.py --max-length 256
```

Mỗi lần chạy bắt đầu từ raw IMDb, sau đó cập nhật processed datasets, cấu hình, báo cáo và log. Cài dependencies nếu cần:

```powershell
python -m pip install -r requirements.txt
```

Mở notebook bằng:

```powershell
jupyter lab notebooks/exercise2_data_preparation.ipynb
```


## Artifacts EDA

- `outputs/eda/label_distribution.png` và `label_distribution.csv`
- `outputs/eda/review_length_histogram.png`
- `outputs/eda/review_length_boxplot.png`
- `outputs/eda/review_length_descriptive_statistics.csv`
- `outputs/eda/review_length_by_label.csv`
- `outputs/eda/token_length_histogram.png`
- `outputs/eda/token_length_comparison.csv`
- `outputs/eda/quality_report.json`, `deduplication_report.json`
- `outputs/eda/eda_summary.json`
- `data/processed/preparation_config.json`
- `outputs/logs/preparation_validation.txt`
