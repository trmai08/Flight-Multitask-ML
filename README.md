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
