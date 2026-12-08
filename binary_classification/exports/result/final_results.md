# Kết Quả Thực Nghiệm: Formula SVM, Formula RNN & Stacking Logistic Regression

Các mô hình được cài đặt theo công thức toán học (chạy thuần CPU, không CUDA):
- **SVM:** Linear SVM (Hinge Loss + L2 + Subgradient Descent) + Platt Scaling (5-fold OOF nội bộ).
- **RNN:** RoBERTa-base (đóng băng) + One-hot (3) + Projection/LayerNorm/GELU/Masking + Many-to-One Tanh RNN + Dropout + Sigmoid.
- **Stacking:** 5-Fold OOF Logistic Regression với `Z = [P_svm, P_rnn, |P_svm - P_rnn|, P_svm * P_rnn]`.
- **Nhãn mục tiêu đánh giá:** Lớp dương tính = **Bot** (`Precision (Bot)`, `Recall (Bot)`, `F1 (Bot)`), cùng `Accuracy`, `Macro-F1`, `ROC-AUC`.

## Bộ dữ liệu: `botsim24` (N = 2907, seeds = [42, 43, 44, 45, 46])

### Nhóm đặc trưng SVM: `full_18`

| Mô hình | Accuracy | Precision (Bot) | Recall (Bot) | F1 (Bot) | Macro-F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Formula Linear SVM | 0.9993 ± 0.0015 | 0.9980 ± 0.0044 | 1.0000 ± 0.0000 | 0.9990 ± 0.0022 | 0.9992 ± 0.0017 | 1.0000 ± 0.0000 |
| Formula RNN (RoBERTa) | 0.9952 ± 0.0052 | 0.9920 ± 0.0083 | 0.9940 ± 0.0089 | 0.9930 ± 0.0076 | 0.9947 ± 0.0058 | 0.9999 ± 0.0001 |
| **Stacking (SVM + RNN -> LogReg)** | 0.9986 ± 0.0031 | 1.0000 ± 0.0000 | 0.9960 ± 0.0089 | 0.9980 ± 0.0045 | 0.9985 ± 0.0034 | 1.0000 ± 0.0000 |

*Trọng số trung bình meta `LogisticRegression` `[P_svm, P_rnn, |P_svm - P_rnn|, P_svm * P_rnn]`*: `[2.1376, 2.0806, 0.1024, 2.0571]`

### Nhóm đặc trưng SVM: `behavioral_only`

| Mô hình | Accuracy | Precision (Bot) | Recall (Bot) | F1 (Bot) | Macro-F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Formula Linear SVM | 0.7079 ± 0.0271 | 0.5541 ± 0.0301 | 0.7860 ± 0.0152 | 0.6495 ± 0.0212 | 0.6994 ± 0.0251 | 0.7910 ± 0.0119 |
| Formula RNN (RoBERTa) | 0.9952 ± 0.0052 | 0.9920 ± 0.0083 | 0.9940 ± 0.0089 | 0.9930 ± 0.0076 | 0.9947 ± 0.0058 | 0.9999 ± 0.0001 |
| **Stacking (SVM + RNN -> LogReg)** | 0.9959 ± 0.0045 | 0.9941 ± 0.0089 | 0.9940 ± 0.0089 | 0.9940 ± 0.0065 | 0.9954 ± 0.0050 | 0.9999 ± 0.0002 |

*Trọng số trung bình meta `LogisticRegression` `[P_svm, P_rnn, |P_svm - P_rnn|, P_svm * P_rnn]`*: `[0.5072, 3.6805, 0.0867, 2.0377]`

## Bộ dữ liệu: `owner` (N = 1944, seeds = [42, 43, 44, 45, 46])

### Nhóm đặc trưng SVM: `full_18`

| Mô hình | Accuracy | Precision (Bot) | Recall (Bot) | F1 (Bot) | Macro-F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Formula Linear SVM | 0.8472 ± 0.0183 | 0.9511 ± 0.0189 | 0.8032 ± 0.0237 | 0.8707 ± 0.0161 | 0.8419 ± 0.0187 | 0.9296 ± 0.0127 |
| Formula RNN (RoBERTa) | 0.8092 ± 0.0142 | 0.8558 ± 0.0115 | 0.8448 ± 0.0184 | 0.8502 ± 0.0118 | 0.7937 ± 0.0149 | 0.9018 ± 0.0167 |
| **Stacking (SVM + RNN -> LogReg)** | 0.8585 ± 0.0287 | 0.9638 ± 0.0167 | 0.8096 ± 0.0381 | 0.8797 ± 0.0262 | 0.8538 ± 0.0287 | 0.9423 ± 0.0125 |

*Trọng số trung bình meta `LogisticRegression` `[P_svm, P_rnn, |P_svm - P_rnn|, P_svm * P_rnn]`*: `[2.1333, 1.1703, -0.3434, 1.9167]`

### Nhóm đặc trưng SVM: `behavioral_only`

| Mô hình | Accuracy | Precision (Bot) | Recall (Bot) | F1 (Bot) | Macro-F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Formula Linear SVM | 0.8513 ± 0.0181 | 0.9550 ± 0.0217 | 0.8064 ± 0.0222 | 0.8742 ± 0.0156 | 0.8461 ± 0.0188 | 0.9290 ± 0.0151 |
| Formula RNN (RoBERTa) | 0.8092 ± 0.0142 | 0.8558 ± 0.0115 | 0.8448 ± 0.0184 | 0.8502 ± 0.0118 | 0.7937 ± 0.0149 | 0.9018 ± 0.0167 |
| **Stacking (SVM + RNN -> LogReg)** | 0.8595 ± 0.0303 | 0.9621 ± 0.0187 | 0.8128 ± 0.0398 | 0.8808 ± 0.0276 | 0.8547 ± 0.0303 | 0.9420 ± 0.0133 |

*Trọng số trung bình meta `LogisticRegression` `[P_svm, P_rnn, |P_svm - P_rnn|, P_svm * P_rnn]`*: `[2.1382, 1.16, -0.3653, 1.9123]`
