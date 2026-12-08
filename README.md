# Phân biệt tài khoản bot và người trên Reddit

Dự án phân loại **tài khoản** qua hai nguồn thông tin: đặc trưng hoạt động cho Linear SVM và lịch sử văn bản cho RoBERTa–RNN. Logistic Regression kết hợp hai xác suất bằng dự đoán ngoài fold (OOF). BotSim-24 và owner được huấn luyện, đánh giá độc lập.

## Chạy trên Windows

Từ thư mục gốc, dùng môi trường Python của dự án. Pipeline dùng NumPy, pandas, SciPy, scikit-learn, PyTorch, Transformers và tqdm. Lần đầu mã hóa văn bản cần có tokenizer và trọng số `roberta-base` trong cache Hugging Face hoặc kết nối để tải chúng.

```powershell
.\venv\Scripts\python.exe -m binary_classification.model.run_pipeline --datasets botsim24 owner --seeds 42 43 44 45 46
```

Pipeline chạy tuần tự trên CPU. Mỗi lần chạy tạo thư mục mới dưới `binary_classification/exports/`. CSV đặc trưng xuất hiện trước, tiếp theo là cache chuỗi, kết quả từng bộ và cuối cùng là báo cáo chung.

## Đọc kết quả

Với đủ đặc trưng, Macro-F1 trung bình của Stacking đạt 0,9985 trên BotSim-24 và 0,8538 trên owner. Riêng trên BotSim-24, một điều kiện về upvote đã tách đúng 2.906/2.907 tài khoản. Cần tính đến dấu hiệu này khi diễn giải kết quả.

- [Cấu trúc dự án](binary_classification/README.md)
- [Quy trình, công thức và phân tích thực nghiệm](binary_classification/docs/quy-trinh-va-ket-qua.md)
- [Bảng điểm đủ sáu chỉ số](binary_classification/exports/0932c3b18b0d41e98299cb0e72387460/final_results.md)
