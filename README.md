# Ứng dụng học máy đa nhiệm trong dự đoán thông tin chuyến bay

Hệ thống sử dụng dữ liệu lịch sử để ước tính giá vé INR, tổng thời lượng hành trình và mức giá tương đối từ một mẫu đầu vào. Ba Pipeline Scikit-learn được huấn luyện độc lập và tích hợp khi suy luận; không có joint training hoặc chia sẻ tham số. Kết quả chỉ để tham khảo, không phải giá bán thời gian thực.

## Dữ liệu và phạm vi

Tệp gốc có 300.153 dòng, 12 cột: chỉ mục, hãng, mã chuyến, thành phố đi, giờ khởi hành, số điểm dừng, giờ đến, thành phố đến, hạng vé, thời lượng, số ngày đặt trước và giá. Nguồn tham khảo do đề bài nêu: [Flight Price Prediction trên Kaggle](https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction). Giấy phép, thời gian thu thập và mức độ trùng khớp của tệp cục bộ với nguồn chưa được xác minh.

Bảy đầu vào là hãng, thành phố đi, thành phố đến, khung giờ khởi hành, số điểm dừng, hạng vé và ngày đặt trước. Không dùng mã chuyến, giờ đến, giá hay thời lượng thực làm đầu vào. Mã chuyến được giữ làm nhóm trong GroupKFold. Không có giá trị thiếu trong dữ liệu hiện tại. Không xóa các dòng hợp lệ chỉ vì trùng đặc trưng; thống kê IQR là mô tả, không phải quy tắc xóa ngoại lệ.

| Nhiệm vụ | Thuật toán ứng viên |
|---|---|
| Giá vé | Linear Regression, KNN Regressor, Decision Tree Regressor |
| Thời lượng | Linear Regression, KNN Regressor, Decision Tree Regressor |
| Mức giá | KNN Classifier, Decision Tree Classifier |

Nhãn mức giá được dẫn xuất từ giá lịch sử theo tuyến và hạng vé, không phải cột gốc. Ngưỡng là phân vị 1/3 và 2/3 của Train: dưới ngưỡng thấp là Cheap, trên ngưỡng cao là Expensive, ở giữa hoặc bằng ngưỡng là Medium. Nhóm dưới 30 mẫu dự phòng theo hạng, rồi toàn cục. Trong CV, ngưỡng được học lại từ phần huấn luyện của từng fold.

```mermaid
flowchart LR
  A[Bảy đặc trưng] --> B[Pipeline giá]
  A --> C[Pipeline thời lượng]
  A --> D[Pipeline phân loại]
  B --> E[Giá INR]
  C --> F[Thời lượng]
  D --> G[Mức giá]
```

## Phương pháp thực nghiệm

Mẫu chính 30.000 dòng được lấy phân tầng theo tuyến và hạng với seed 42: 21.000 Train, 4.500 Validation và 4.500 Test lịch sử. Trước đợt tìm kiếm này đã khóa thêm 4.500 dòng xác nhận từ phần còn lại, không trùng row_id với mẫu chính. Không có thông tin đầy đủ để xác nhận các dòng này chưa từng được dùng trong các nghiên cứu khác.

Sáu biến phân loại được one-hot; ngày đặt trước được chuẩn hóa cho Linear Regression và KNN. Cây dùng ngày gốc. Các Pipeline được fit lại trong từng fold, không fit trên Test hoặc xác nhận. Tìm kiếm dùng 5-fold phân tầng trên mẫu con 10.000 dòng Train; cấu hình được chọn bằng CV, sau đó chọn thuật toán theo RMSE hoặc Macro F1 trên Validation. GroupKFold theo mã chuyến là phân tích bổ sung, không phải nested CV hay đánh giá dự đoán tương lai. Điểm Train trong bảng tính trên mẫu con ngẫu nhiên cố định 2.000 dòng, không phải toàn bộ Train.

IQR của giá, thời lượng và ngày đặt trước được tính trên dữ liệu phát triển, gồm cả theo hạng vé; bảng ở results/data_quality.csv. Các fold CV và các tập trong thí nghiệm này đều có đủ hỗ trợ theo tuyến và hạng để tạo ngưỡng; tỷ lệ fallback được lưu trong metadata và bảng CV.

## Kết quả

| Nhiệm vụ | Linear Regression | KNN | Decision Tree | Metric Validation |
|---|---:|---:|---:|---|
| Giá | 6.861,03 | 5.032,34 | **4.674,04** | RMSE INR, nhỏ hơn tốt hơn |
| Thời lượng | 5,384 | 5,151 | **5,142** | RMSE giờ, nhỏ hơn tốt hơn |
| Mức giá | — | 0,7352 | **0,7371** | Macro F1, lớn hơn tốt hơn |

Ba Pipeline triển khai đều là Decision Tree, lần lượt có cấu hình depth12_leaf10, depth8_leaf5 và depth16_leaf10. Việc chọn dựa trên Validation, không dựa trên Test hay xác nhận.

| Tập đánh giá | Giá MAE / RMSE (INR) | Thời lượng MAE / RMSE (giờ) | Mức giá accuracy / Macro F1 |
|---|---:|---:|---:|
| Test lịch sử | 2.591,71 / 4.617,93 | 3,618 / 5,043 | 0,7440 / 0,7457 |
| Xác nhận bổ sung | 2.542,95 / 4.477,28 | 3,616 / 5,060 | 0,7460 / 0,7486 |

Baseline trung bình trên Test có RMSE giá 22.590,89 INR và thời lượng 7,157 giờ; baseline lớp phổ biến có Macro F1 0,1978. Trên Test, phân loại trực tiếp đạt Macro F1 0,7457, phân loại gián tiếp từ giá dự đoán đạt 0,6775; hai cách bất đồng 28,07%. Nhãn trực tiếp không bị ghi đè bằng nhãn gián tiếp.

Trên cùng 5 fold, KNN k=11, uniform, Euclidean có chuẩn hóa so với không chuẩn hóa cho RMSE giá 5.770,47 so với 7.640,32 INR, RMSE thời lượng 5,262 so với 5,872 giờ và Macro F1 0,6941 so với 0,6408. Đây là đối chứng của một cấu hình, không chứng minh mọi cấu hình KNN đều có cùng mức cải thiện.

GroupKFold cho các cấu hình được chọn có RMSE giá 5.455,43 ± 219,88 INR, RMSE thời lượng 5,322 ± 0,113 giờ và Macro F1 0,6581 ± 0,0075. Do kết quả chọn mô hình theo CV và Validation không phải nested CV, không diễn giải điểm CV sau chọn là ước lượng không thiên lệch.

Sai số thời lượng trên Test: bay thẳng 529 mẫu có MAE 4,42 phút; một điểm dừng 3.776 mẫu có MAE 244,48 phút; từ hai điểm dừng 195 mẫu có MAE 263,72 phút. Việc thiếu sân bay trung gian, thời gian chờ và lịch trình chi tiết có thể góp phần làm tăng sai số. Phân tích theo điểm dừng lưu tại results/duration_by_stops.csv.

Đối chứng bổ sung trên dữ liệu phát triển với cùng cây depth 8, min_samples_leaf 5: bảy đặc trưng gốc đạt RMSE CV 5,141 giờ và Validation 5,142 giờ; thêm tương tác tuyến và tuyến–điểm dừng đạt tương ứng 5,167 và 5,161 giờ. Các tương tác này không được đưa vào model triển khai. Đây là phân tích thăm dò sau khi tập xác nhận đã được đánh giá; không dùng tập đó để lựa chọn lại cấu hình. Chi tiết nằm trong results/duration_features.csv.

## Cấu trúc và thực thi

- preprocessing.py: kiểm tra, chia dữ liệu, ngưỡng giá, mã hóa, metric và CV.
- linear_regression.py, knn.py, decision_tree.py: cấu hình và huấn luyện từng thuật toán.
- model_comparison.py: điều phối thí nghiệm, chọn mô hình, đánh giá và lưu kết quả.
- app.py: giao diện bốn tab, nạp model và dự đoán; không huấn luyện khi khởi động.
- data/: dữ liệu gốc; models/: ba Pipeline và metadata; results/: split, bảng số liệu, dự đoán và hình.

Python 3.11.9 và các phiên bản trong requirements.txt đã được kiểm tra trong môi trường chính:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe preprocessing.py
.\.venv\Scripts\python.exe linear_regression.py
.\.venv\Scripts\python.exe knn.py
.\.venv\Scripts\python.exe decision_tree.py
.\.venv\Scripts\python.exe model_comparison.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Chỉ cần chạy model_comparison.py rồi Streamlit để thực hiện quy trình chung. Các file thuật toán có thể chạy riêng mà không ghi đè model chính thức. results/split_indices.csv lưu row_id và partition; split_config.json lưu hash dữ liệu, seed và phiên bản quy tắc làm sạch.

## Demo, giới hạn và hướng phát triển

results/test_predictions.csv có cột partition và demo_case, gồm 13 row_id Test đại diện cho hạng vé, điểm dừng, các mức giá, thời lượng ngắn/dài, sai số lớn, phân loại sai và hai cách phân loại bất đồng. Ví dụ row_id 284982 là trường hợp hai cách phân loại bất đồng; nhãn thực không được đưa vào model. Các hình nằm trong results/figures/.

KNN có thể hòa khoảng cách tại ranh giới K, dẫn đến kết quả phụ thuộc thứ tự hoặc phiên bản thư viện. Trên môi trường chính, mô hình hỗ trợ nhãn chuỗi; không cam kết artifact Scikit-learn tương thích giữa các phiên bản. Xác suất phân loại chưa hiệu chỉnh. Tập Test lịch sử đã từng được xem; tập xác nhận mới không thể chứng minh độc lập với mọi nghiên cứu trước đây. Sai số thời lượng chuyến quá cảnh còn lớn. Chưa kiểm thử môi trường sạch hay nghiệm thu trình duyệt trên nhiều kích thước màn hình.

Hướng tiếp theo là thu thập lịch trình và điểm trung gian, đánh giá theo thời gian, kiểm tra calibration, và đánh giá các tương tác đặc trưng trên một quy trình phát triển với tập xác nhận mới. Tham khảo thêm [Scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html).
