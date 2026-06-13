import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import classification_report, accuracy_score
from xgboost import XGBClassifier

# 1. Cấu hình đường dẫn
DATASET_PATH = os.path.join(os.path.dirname(__file__), "..", "dataset", "hotel_bookings_enriched.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")
os.makedirs(MODEL_DIR, exist_ok=True)

print("⏳ Loading dữ liệu...")
df = pd.read_csv(DATASET_PATH, low_memory=False)

# 2. Định nghĩa các trường dữ liệu
X_cols = ['lead_time', 'arrival_date_month', 'market_segment', 'has_children']
Y_cols = ['meal', 'reserved_room_type']

# Làm sạch dữ liệu missing cơ bản
df['has_children'] = df['has_children'].fillna(0).astype(int)
df = df.dropna(subset=X_cols + Y_cols)

# 3. Khởi tạo bộ mã hóa LabelEncoder cho các trường dạng chữ
encoders = {}
X_encoded = df.copy()

for col in ['arrival_date_month', 'market_segment']:
    le = LabelEncoder()
    X_encoded[col] = le.fit_transform(df[col])
    encoders[f'X_{col}'] = le

for col in Y_cols:
    le = LabelEncoder()
    X_encoded[col] = le.fit_transform(df[col])
    encoders[f'Y_{col}'] = le

# Tách ma trận X, Y
X = X_encoded[X_cols].values
Y = X_encoded[Y_cols].values

# 4. Chia tỉ lệ CHUẨN 70/15/15
# Bước 1: Tách 70% cho Train, 30% còn lại cho (Val + Test)
X_train, X_temp, Y_train, Y_temp = train_test_split(X, Y, test_size=0.30, random_state=42)
# Bước 2: Chia đôi 30% temp thành 15% Validation và 15% Test
X_val, X_test, Y_val, Y_test = train_test_split(X_temp, Y_temp, test_size=0.50, random_state=42)

print(f"📊 Đã chia tập dữ liệu: Train={X_train.shape[0]} | Val={X_val.shape[0]} | Test={X_test.shape[0]}")

# 5. Huấn luyện mô hình XGBoost Multi-Output
print("🚀 Đang huấn luyện XGBoost Multi-Output (Vui lòng chờ)...")
base_model = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    eval_metric='mlogloss'
)
model = MultiOutputClassifier(base_model)
model.fit(X_train, Y_train)

# 6. ĐÁNH GIÁ MÔ HÌNH TRÊN TẬP TEST (ĐỂ LẤY LOG)
Y_pred = model.predict(X_test)

print("\n================ 🔥 LOG METRICS CHO SLIDE REPORT ================")
for i, col in enumerate(Y_cols):
    acc = accuracy_score(Y_test[:, i], Y_pred[:, i])
    print(f"\n🎯 NHÃN DỰ ĐOÁN: {col.upper()}")
    print(f"👉 Accuracy (Độ chính xác): {round(acc * 100, 2)}%")
    print("-" * 50)
    
    # Giải mã nhãn số ngược lại chữ để in báo cáo tường minh
    target_names = [str(cls) for cls in encoders[f'Y_{col}'].classes_]
    
    # Đã fix: Ép tham số labels theo toàn bộ danh mục mã hóa gốc và thêm zero_division=0 để tắt cảnh báo
    print(classification_report(
        Y_test[:, i], 
        Y_pred[:, i], 
        labels=list(range(len(target_names))),
        target_names=target_names,
        zero_division=0
    ))
print("================================================================")

# 7. Lưu đè model và encoder mới lên để đồng bộ với web app.py luôn
joblib.dump(model, os.path.join(MODEL_DIR, "xgb_bundle_model.pkl"))
joblib.dump(encoders, os.path.join(MODEL_DIR, "ai_encoders.pkl"))
print("\n💾 Đã lưu đè file xgb_bundle_model.pkl và ai_encoders.pkl thành công!")