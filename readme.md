# Car Price Prediction - Machine Learning Project

Dự án dự đoán giá xe sử dụng Decision Tree và Random Forest Regressor.

##  Mô tả

Project này xây dựng và so sánh hai mô hình machine learning để dự đoán giá xe:
- Decision Tree Regressor
- Random Forest Regressor (có tối ưu hóa tham số)

##  Công nghệ sử dụng

- Python 3.10
- pandas - Xử lý dữ liệu
- scikit-learn - Machine Learning
- matplotlib - Vẽ biểu đồ
- joblib - Lưu/tải models

##  Cấu trúc thư mục
.
├── AI.py                               # Script chính
├── car_sales_data.csv                  # Dữ liệu training
├── Dockerfile                          # Docker configuration
├── requirements.txt                    # Python dependencies
├── README.md                           # Tài liệu này
└── output                              # Thư mục chứa kết quả
	└── decision_tree_model.joblib
        ├── random_forest_optimized_model.joblib
	└── comparison_plot.png

##  Cách chạy với Docker
```bash
# Build Docker image
docker build -t car-sales-model .

# Chạy container
docker run --rm -v $(pwd)/output:/app/output car-sales-model


##  Kết quả

Sau khi chạy, bạn sẽ có:
1. **Models**: 2 file .joblib chứa trained models
2. **Visualization**: File comparison_plot.png so sánh hiệu suất
3. **Metrics**: RMSE của từng model trong console

## 🔧 Tùy chỉnh

Để thay đổi tham số Grid Search, sửa trong `AI.py`:
```python
param_grid = {
    'regressor__n_estimators': [10, 50, 100],   # Số cây
    'regressor__max_depth': [10, 20, 30]        # Độ sâu
}
```

##  Features

-  Data preprocessing với StandardScaler và OneHotEncoder
-  Train/test split
-  Hyperparameter tuning với GridSearchCV
-  Model comparison và visualization
-  Save trained models
-  Docker support

##  Troubleshooting

**Lỗi: Module not found**
```bash
pip install -r requirements.txt
```

**Lỗi: Permission denied (Docker)**
```bash
# Trên Linux/Mac
sudo docker run --rm -v $(pwd)/output:/app/output car-price-prediction
```

