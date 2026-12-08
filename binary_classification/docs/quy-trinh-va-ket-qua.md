# Phân loại tài khoản Reddit bằng SVM, RoBERTa–RNN và Stacking

## 1. Mẫu dữ liệu và thiết kế đánh giá

Một mẫu là một tài khoản. Pipeline đọc Users.csv, gán nhãn trước khi sắp xếp và chỉ giữ các user_id ghép được với JSON hoạt động. Ở BotSim-24, character_setting có giá trị chỉ ra tài khoản mô phỏng. Ở owner, report.json xác định số dòng đầu mang nhãn người. Nhãn nguồn là 0 cho bot và 1 cho người. Khi huấn luyện, $y=1$ biểu thị Bot, nên mọi xác suất trong tài liệu đều là xác suất Bot.

| Bộ | Bot | Người | Train | Validation | Test |
|---|---:|---:|---:|---:|---:|
| BotSim-24 | 1.000 | 1.907 | 2.034 | 582 | 291 |
| owner | 1.240 | 704 | 1.360 | 389 | 195 |

Với mỗi seed từ 42 đến 46, chia phân tầng theo tài khoản thành 70/20/10. Hai nhánh dùng chung tài khoản trong từng tập và từng fold. Validation chọn cấu hình, test đo kết quả cuối của seed. Hai bộ có các mô hình được fit riêng. [Mã chia tập](../model/data_loader.py)

## 2. Từ dữ liệu thô đến 18 đặc trưng

| Nhóm | Cách tính theo tài khoản |
|---|---|
| Hoạt động và hồ sơ (6) | Số bài, số bình luận, tỷ lệ bình luận cấp 1 và cấp 2, tỷ lệ bài trên bình luận, độ dài mô tả. Ba tỷ lệ dùng mẫu số là số bình luận cộng 1. |
| Thời gian (7) | Sắp mốc UTC rồi tính khoảng cách liên tiếp theo giây. Lấy trung bình, trung vị, min, max, độ lệch chuẩn mẫu, burstiness và entropy giờ hoạt động. Ưu tiên thời điểm đăng bài nếu có ít nhất hai mốc đăng, nếu thiếu thì dùng cả bình luận. |
| Tương tác và cộng đồng (5) | Trung bình và độ lệch chuẩn mẫu của score và upvote_ratio trên bài đăng, cùng số subreddit phân biệt trong các hoạt động. |

Với trung bình khoảng cách $\mu$ và độ lệch chuẩn $s$, burstiness là $(s-\mu)/(s+\mu)$ khi mẫu số dương và có đủ khoảng cách. Entropy giờ là $-\sum_{h:p_h>0}p_h\log p_h$ với $p_h$ là tỷ lệ hoạt động ở giờ UTC thứ $h$ trong các mốc được chọn.

Ghi CSV trước khi điền thiếu, kèm 11 cờ thiếu. Trong phần train của từng fold, điền 0 cho dt_std, score_std, upvote_ratio_std và circadian_entropy. Bảy cột còn lại trong nhóm cần điền dùng trung vị train, dùng 0 nếu cả cột thiếu. Áp dụng Yeo–Johnson cho các cột đủ điều kiện có độ lệch tuyệt đối trên 1 rồi chuẩn hóa đặc trưng số theo $(x-\mu_{train})/s_{train}$. Giữ cờ thiếu dạng nhị phân. Dùng lại tham số của fold cho validation, phần giữ lại và test. full_18 dùng đủ đặc trưng và cờ; behavioral_only loại các cột bắt đầu bằng score_, upvote_ratio_ và description_len. ID và nhãn được loại khỏi ma trận SVM.

## 3. Linear SVM và hiệu chỉnh xác suất

Với $t_i=2y_i-1$, điểm quyết định là $f_i=w^\top x_i+b$. Đặt $a_i=n/(2n_{y_i})$ để hai lớp có cùng tổng trọng số. Mục tiêu huấn luyện là

$$
J(w,b)=\frac{\lambda}{2}\lVert w\rVert^2+
\frac1n\sum_i a_i\max(0,1-t_if_i).
$$

Chỉ các mẫu có $t_if_i<1$ đóng góp vào phần gradient của hinge loss. Mỗi bước cập nhật $w$ theo $\lambda w-\sum_{i:t_if_i<1}a_it_ix_i/n$ và cập nhật $b$ theo $-\sum_{i:t_if_i<1}a_it_i/n$. Mã dùng 1.500 bước, tốc độ $0.2/(1+0.003k)$ và lấy trung bình tham số ở khoảng 30% bước cuối.

Trong mỗi lần fit SVM, chia thêm 5 fold nội bộ để lấy điểm quyết định ngoài fold. Fit sigmoid $p_s=\sigma(Af+B)$ trên các điểm này bằng binary cross-entropy có trọng số và phạt nhẹ trên $A$. Fit siêu phẳng cuối trên toàn bộ phần train được cấp. Thử $\lambda$ trong $\{10^{-4},10^{-3},10^{-2},10^{-1}\}$ và chọn theo $F1_{Bot}+0.05\,AUC$ trên validation. [Cài đặt SVM](../model/svm/linear_svm.py)

## 4. RoBERTa và RNN theo chuỗi hoạt động

1. Gom bài, bình luận cấp 1 và cấp 2, lọc văn bản trống và thời điểm không hợp lệ, sắp thời gian tăng dần và giữ tối đa 64 hoạt động gần nhất. Đệm ở đầu chuỗi, đặt mask $m_t=0$ cho đệm và 1 cho hoạt động thật.
2. Token hóa từng hoạt động, tối đa 128 token. RoBERTa-base đóng băng trả về vector 768 chiều cho từng token. Lấy trung bình theo attention mask ở chiều token rồi nối one-hot 3 chiều chỉ loại hoạt động. Mỗi tài khoản có tensor $64\times771$. Cache lưu vector ở float16, khi train chuyển batch sang float32.
3. Chiếu mỗi hoạt động về 128 chiều và tính trạng thái ẩn từ cũ đến mới. Với $v_t$ là vector đầu vào, phương trình đúng theo mask trong mã là

$$
x_t=m_t\,\mathrm{GELU}(\mathrm{LayerNorm}(W_pv_t+b_p)),\qquad
h_t=m_t\tanh(W_xx_t+W_hh_{t-1}+b_h),\quad h_0=0.
$$

4. Áp dropout 0,3 lên trạng thái cuối khi train rồi tính $p_r=\sigma(w_o^\top h_{64}+b_o)$, với $\sigma(u)=1/(1+e^{-u})$. Mất mát là $-\sum_i a_i[y_i\log p_i+(1-y_i)\log(1-p_i)]/n$. Lan truyền ngược qua chuỗi, cập nhật AdamW với learning rate 0,001, batch 64, weight decay 0,0001 cho ma trận và giới hạn norm gradient ở 1.
5. Chạy tối đa 25 epoch, giữ trạng thái có $F1_{Bot}+0.05\,AUC$ validation tốt nhất, dừng sau 6 epoch liên tiếp không cải thiện. [Mã tạo chuỗi](../model/rnn/sequence_extractor.py) · [Mã RNN](../model/rnn/rnn_model.py)

## 5. OOF và Logistic Regression

Chia train thành 5 fold phân tầng. Với mỗi fold, hai nhánh học từ 4 fold còn lại, dự đoán fold giữ lại và test. Sau 5 lượt, mỗi tài khoản train có đúng một cặp xác suất ngoài fold. Mỗi tài khoản test nhận trung bình 5 dự đoán của từng nhánh. RNN chỉ cần train một lần cho mỗi fold vì lựa chọn nhóm đặc trưng chỉ thay đổi SVM.

Từ hai xác suất tạo $z=[p_s,p_r,|p_s-p_r|,p_sp_r]$. Hai thành phần cuối lần lượt biểu diễn mức bất đồng và tín hiệu đồng thuận cao. Mô hình meta tính $p=\sigma(\beta^\top z+c)$, tối ưu BCE có trọng số lớp cộng $0.01\lVert\beta\rVert^2/2$. Mã fit 5 mô hình meta, mỗi mô hình dùng 4/5 các hàng OOF, rồi lấy trung bình xác suất test. Dùng ngưỡng 0,5 để gán nhãn Bot. [Điều phối](../model/run_pipeline.py) · [Tầng meta](../model/stacking/logistic_regression.py)

## 6. Đo lường và kết quả

TP là bot phát hiện đúng, FP là người bị báo bot, FN là bot bỏ sót và TN là người được nhận đúng. Accuracy bằng $(TP+TN)/N_{test}$. Precision Bot bằng $TP/(TP+FP)$, Recall Bot bằng $TP/(TP+FN)$ và F1 Bot bằng $2TP/(2TP+FP+FN)$. Macro-F1 lấy trung bình F1 Bot và F1 Người với trọng số bằng nhau. ROC-AUC đo khả năng xếp bot cao hơn người khi thay đổi ngưỡng. Báo cáo lấy trung bình và độ lệch chuẩn mẫu qua 5 seed. Các seed có thể dùng lại tài khoản trong tập test nên độ lệch chuẩn mô tả độ dao động theo cách chia.

| Bộ | Nhóm SVM | Macro-F1 SVM | Macro-F1 RNN | Macro-F1 Stacking | Accuracy Stacking |
|---|---|---:|---:|---:|---:|
| BotSim-24 | full_18 | 0,9992 | 0,9947 | 0,9985 ± 0,0034 | 0,9986 |
| BotSim-24 | behavioral_only | 0,6994 | 0,9947 | 0,9954 ± 0,0050 | 0,9959 |
| owner | full_18 | 0,8419 | 0,7937 | 0,8538 ± 0,0287 | 0,8585 |
| owner | behavioral_only | 0,8461 | 0,7937 | 0,8547 ± 0,0303 | 0,8595 |

**BotSim-24.** Với full_18, SVM chỉ sai một lượt dự đoán trên năm tập test, còn Stacking sai hai lượt. Trong CSV, 999/1.000 bot có upvote_ratio_mean bằng 0, một bot thiếu giá trị và không tài khoản người nào có giá trị bằng 0. Quy tắc gán Bot khi giá trị bằng 0 phân đúng 2.906/2.907 tài khoản trên toàn bộ dữ liệu. Đây là kiểm tra mô tả sau thí nghiệm. Khi bỏ nhóm tương tác và độ dài mô tả, Macro-F1 của SVM giảm gần 30 điểm phần trăm. OOF vẫn giữ dấu hiệu này ở cả train và test.

**Kiểm tra văn bản.** Trong phép đối chiếu riêng ở seed 42, TF-IDF và Linear SVM dùng riêng văn bản đạt 290/291 tài khoản test đúng. Có 77/291 tài khoản test chứa ít nhất một đoạn trùng nguyên văn với tập train. Điều này cho thấy văn bản chứa tín hiệu phân lớp mạnh. Mức đóng góp riêng của chủ đề, văn phong và nội dung trùng vẫn chưa được định lượng. So sánh với benchmark gốc cần khớp danh sách tài khoản, trường đầu vào và split. [Bài BotSim, Bảng 3](https://doi.org/10.1609/aaai.v39i13.33575)

**owner.** Với behavioral_only, Stacking đạt Precision Bot 0,9621 và Recall Bot 0,8128. RNN phát hiện được tỷ lệ bot cao hơn (Recall 0,8448) nhưng báo nhầm nhiều hơn (Precision 0,8558). Stacking hơn SVM về Macro-F1 trung bình 0,0086, với điểm cao hơn ở 3/5 seed. Chênh lệch Macro-F1 giữa hai cấu hình Stacking chỉ 0,0009. Kết quả hỗ trợ kết luận Stacking có điểm trung bình tốt nhất trên owner theo giao thức này. Khả năng tổng quát sang tài khoản từ nguồn khác cần một tập đánh giá độc lập.

## 7. Tái lập và truy vết

Dùng lệnh trong [README gốc](../../README.md). Mỗi lần chạy xuất một thư mục riêng với hash dữ liệu và cấu hình trong JSON, CSV đặc trưng và cache chuỗi riêng cho từng bộ. Kiểm tra số tài khoản, seed, nhóm đặc trưng và ma trận nhầm lẫn trước khi so sánh hai lần chạy. Bảng đầy đủ và số liệu từng seed của lần chạy được phân tích ở đây nằm trong [báo cáo Markdown](../exports/0932c3b18b0d41e98299cb0e72387460/final_results.md) và [kết quả JSON](../exports/0932c3b18b0d41e98299cb0e72387460/final_results.json).
