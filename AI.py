import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os  # THÊM IMPORT NÀY

# ======================================================================
# TẠO THỦ MỤC OUTPUT (THÊM ĐOẠN NÀY)
# ======================================================================
# --- 1. Tải và chuẩn bị dữ liệu ---
file_path = 'car_sales_data.csv'
df = pd.read_csv(file_path)

X = df.drop('Price', axis=1)
y = df['Price']

categorical_features = ['Manufacturer', 'Model', 'Fuel type']
numerical_features = ['Engine size', 'Year of manufacture', 'Mileage']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 2. Decision Tree Regressor ---
dt_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', DecisionTreeRegressor(random_state=42))
])

print("Đang huấn luyện Decision Tree Regressor...")
dt_pipeline.fit(X_train, y_train)

# Tính RMSE cho Decision Tree
y_pred_dt = dt_pipeline.predict(X_test)
rmse_dt = np.sqrt(mean_squared_error(y_test, y_pred_dt))
print(f"Decision Tree RMSE: {rmse_dt:.2f}")

# --- 3. Random Forest Regressor (chưa tối ưu) ---
rf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=10, max_depth=10,
                                        random_state=42, n_jobs=-1))
])

print("\nĐang huấn luyện Random Forest Regressor (chưa tối ưu)...")
rf_pipeline.fit(X_train, y_train)

y_pred_rf = rf_pipeline.predict(X_test)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
print(f"Random Forest Regressor (chưa tối ưu) RMSE: {rmse_rf:.2f}")

# --- 4. Tối ưu bằng Grid Search ---
param_grid = {
    'regressor__n_estimators': [10, 50],
    'regressor__max_depth': [10, 20]
}

tuning_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(random_state=42, n_jobs=-1))
])

print("\nĐang tối ưu tham số (Grid Search)...")
grid_search = GridSearchCV(
    tuning_pipeline, param_grid, cv=3,
    scoring='neg_mean_squared_error', verbose=1
)
grid_search.fit(X_train, y_train)

print(f"\nBộ tham số tốt nhất: {grid_search.best_params_}")

best_rf_model = grid_search.best_estimator_
y_pred_rf_optimized = best_rf_model.predict(X_test)
rmse_rf_optimized = np.sqrt(mean_squared_error(y_test, y_pred_rf_optimized))

print("\n--- So sánh RMSE ---")
print(f"Decision Tree:               {rmse_dt:.2f}")
print(f"Random Forest (chưa tối ưu):    {rmse_rf:.2f}")
print(f"Random Forest (đã tối ưu):       {rmse_rf_optimized:.2f}")


# ======================================================================
# --- 4.5 LƯU MODELS RA FILE OUTPUT/ ---
# ======================================================================
print("\nĐang lưu các mô hình đã huấn luyện...")

# 1. Lưu mô hình Decision Tree VÀO THỦ MỤC OUTPUT
output_dir = 'output'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
dt_model_path = os.path.join(output_dir, 'decision_tree_model.joblib')
joblib.dump(dt_pipeline, dt_model_path)

# 2. Lưu mô hình Random Forest (đã tối ưu) VÀO THỦ MỤC OUTPUT
rf_model_path = os.path.join(output_dir, 'random_forest_optimized_model.joblib')
joblib.dump(best_rf_model, rf_model_path)

print(f"Đã lưu models vào thư mục {output_dir}/")
print(f"  - {dt_model_path}")
print(f"  - {rf_model_path}")


# ======================================================================
# --- 5. Vẽ 2 biểu đồ song song để so sánh ---
# ======================================================================

# Tạo 1 cửa sổ (fig) chứa 1 hàng, 2 cột (axs)
fig, axs = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle("So sánh biểu đồ hồi quy: Actual vs Predicted", fontsize=16, fontweight='bold')

# 1. Tìm min/max chung để đồng bộ 2 biểu đồ
min_val = min(y_test.min(), y_pred_dt.min(), y_pred_rf_optimized.min())
max_val = max(y_test.max(), y_pred_dt.max(), y_pred_rf_optimized.max())

# --- Biểu đồ (1): Decision Tree (vẽ trên axs[0]) ---
axs[0].scatter(y_test, y_pred_dt, alpha=0.6, edgecolor='k', color='orange')
axs[0].plot([min_val, max_val], [min_val, max_val], 'r--')
axs[0].set_xlabel("Giá trị thật (Actual Price)")
axs[0].set_ylabel("Giá trị dự đoán (Predicted Price)")
axs[0].set_title(f"Decision Tree (RMSE: {rmse_dt:.2f})")
axs[0].set_xlim(min_val, max_val)
axs[0].set_ylim(min_val, max_val)

# --- Biểu đồ (2): Random Forest (vẽ trên axs[1]) ---
axs[1].scatter(y_test, y_pred_rf_optimized, alpha=0.6, edgecolor='k', color='blue')
axs[1].plot([min_val, max_val], [min_val, max_val], 'r--')
axs[1].set_xlabel("Giá trị thật (Actual Price)")
axs[1].set_ylabel("Giá trị dự đoán (Predicted Price)")
axs[1].set_title(f"Random Forest Tối ưu (RMSE: {rmse_rf_optimized:.2f})")
axs[1].set_xlim(min_val, max_val)
axs[1].set_ylim(min_val, max_val)

# Tinh chỉnh layout
plt.tight_layout(rect=[0, 0, 1, 0.94])

# Lưu biểu đồ VÀO THỦ MỤC OUTPUT 
plot_filename = os.path.join(output_dir, 'comparison_plot.png')
plt.savefig(plot_filename)
print(f"\nĐã lưu biểu đồ so sánh vào: {plot_filename}")
