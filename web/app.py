from mlxtend.frequent_patterns import apriori, association_rules
import pandas as pd
import numpy as np
import os
import joblib  # <-- Thêm thư viện để load model AI
from flask import Flask, render_template, request

app = Flask(__name__)

# =====================================================================
# 🔥 TẦNG ÁNH XẠ DỊCH DỮ LIỆU TOÀN DIỆN (ĐÃ QUÉT SẠCH TOÀN BỘ DATASET)
# =====================================================================
data_translator = {
    # 1. Phân khúc thị trường (Market Segment)
    "market_segment_Direct": "Khách đặt trực tiếp tại khách sạn",
    "market_segment_Online TA": "Đặt qua mạng (Agoda, Booking, Expedia...)",
    "market_segment_Offline TA/TO": "Đại lý lữ hành truyền thống / Tour đoàn",
    "market_segment_Corporate": "Doanh nghiệp đặt phòng (Đi công tác)",
    "market_segment_Groups": "Khách đoàn lớn / Nhóm sự kiện / Hội nghị",
    "market_segment_Complementary": "Phòng miễn phí / Suất tặng kèm (Complementary)",
    "market_segment_Aviation": "Đoàn tổ bay / Tổ tiếp viên hàng không",
    "market_segment_Undefined": "Phân khúc thị trường chưa xác định",

    # 2. Gói dịch vụ ăn uống (Meal) - Bao bọc cả dạng viết tắt lẫn viết đầy đủ
    "meal_BB": "Gói kèm bữa ăn sáng (BB)",
    "meal_Bed & Breakfast": "Gói kèm bữa ăn sáng",
    "meal_SC": "Tự túc ăn uống (Không kèm bữa)",
    "meal_Self Catering": "Tự túc ăn uống (Không kèm bữa)",
    "meal_HB": "Gói ăn sáng + 1 bữa chính (Trưa hoặc Tối)",
    "meal_Half Board": "Gói ăn sáng + 1 bữa chính",
    "meal_FB": "Gói ăn trọn gói 3 bữa (Sáng, Trưa, Tối)",
    "meal_Full Board": "Gói ăn trọn gói 3 bữa",
    "meal_Undefined": "Chưa đăng ký dịch vụ ăn uống",

    # 3. Loại phòng đăng ký (Reserved Room Type) - Đầy đủ từ ma trận bảng chữ cái A-P
    "reserved_room_type_A": "Phòng Tiêu chuẩn Đơn/Đôi (Loại A)",
    "reserved_room_type_B": "Phòng Tiêu chuẩn có ban công (Loại B)",
    "reserved_room_type_C": "Phòng Hạng trung (Loại C)",
    "reserved_room_type_D": "Phòng VIP / Superior (Loại D)",
    "reserved_room_type_E": "Phòng Gia đình / Deluxe (Loại E)",
    "reserved_room_type_F": "Phòng Suite cao cấp (Loại F)",
    "reserved_room_type_G": "Phòng Thượng hạng / Executive Suite (Loại G)",
    "reserved_room_type_H": "Phòng Căn hộ / Apartment VIP (Loại H)",
    "reserved_room_type_I": "Phòng đặc biệt kết nối liền kề (Loại I)",
    "reserved_room_type_K": "Phòng Studio hiện đại (Loại K)",
    "reserved_room_type_L": "Phòng Tổng thống / Presidential (Loại L)",
    "reserved_room_type_P": "Phòng đặc biệt phục vụ sự kiện (Loại P)",

    # 4. Đặc trưng đi cùng trẻ nhỏ (Has Children) - Đề phòng mọi kiểu ép dữ liệu (float/int/string)
    "has_children_1": "Có trẻ nhỏ đi cùng đoàn",
    "has_children_0": "Đoàn toàn người lớn (Không có trẻ nhỏ)",
    "has_children_1.0": "Có trẻ nhỏ đi cùng đoàn",
    "has_children_0.0": "Đoàn toàn người lớn (Không có trẻ nhỏ)",
    "has_children_True": "Có trẻ nhỏ đi cùng đoàn",
    "has_children_False": "Đoàn toàn người lớn (Không có trẻ nhỏ)",
    "has_children_nan": "Không xác định thông tin trẻ em"
}

def get_dataset_path(filename):
    return os.path.join(os.path.dirname(__file__), "..", "dataset", filename)

def get_model_path(filename):
    return os.path.join(os.path.dirname(__file__), "..", "model", filename)

def clean_set(value):
    """Làm sạch chuỗi frozenset để hiển thị đẹp"""
    if isinstance(value, str):
        return (value.replace("frozenset", "")
                     .replace("(", "")
                     .replace(")", "")
                     .replace("{", "")
                     .replace("}", "")
                     .replace("'", "")
                     .strip())
    return str(value)

def translate_comma_string(text):
    if not isinstance(text, str) or text == "":  
        return text
    items = [item.strip() for item in text.split(",")]
    translated_items = [data_translator.get(item, item) for item in items]
    return ", ".join(translated_items)

# 🔥 HÀM TẢI MÔ HÌNH AI XGBOOST LÊN BỘ NHỚ
def load_ai_model():
    model_path = get_model_path("xgb_bundle_model.pkl")
    encoder_path = get_model_path("ai_encoders.pkl")
    if os.path.exists(model_path) and os.path.exists(encoder_path):
        model = joblib.load(model_path)
        encoders = joblib.load(encoder_path)
        return model, encoders
    return None, None

@app.route("/")
def index():
    return render_template("index.html", title="Home")

@app.route("/dashboard")
def dashboard():
    file_path = get_dataset_path("hotel_bookings_enriched.csv")
    if not os.path.exists(file_path):
        return "❌ File dữ liệu chưa được tạo."
    df = pd.read_csv(file_path, low_memory=False)

    stats = {
        "total_bookings": int(len(df)),
        "canceled": int(df['is_canceled'].sum()),
        "avg_lead_time": float(round(df['lead_time'].mean(), 2))
    }

    canceled_counts = df['is_canceled'].value_counts().to_dict()
    chart_labels = ["Not Canceled", "Canceled"]
    chart_values = [int(canceled_counts.get(0, 0)), int(canceled_counts.get(1, 0))]

    country_counts = df['country'].value_counts().head(5)
    country_labels = list(country_counts.index)
    country_values = [int(v) for v in country_counts.values]

    monthly_cancel = df.groupby('arrival_date_month')['is_canceled'].sum()
    month_labels = list(monthly_cancel.index)
    month_values = [int(v) for v in monthly_cancel.values]

    return render_template("dashboard.html",
                           title="Dashboard",
                           stats=stats,
                           chart_labels=chart_labels,
                           chart_values=chart_values,
                           country_labels=country_labels,
                           country_values=country_values,
                           month_labels=month_labels,
                           month_values=month_values)

@app.route("/rules")
def rules():
    file_path = get_model_path("rules.csv")
    if not os.path.exists(file_path):
        return "❌ Chưa có file luật Apriori."
    rules = pd.read_csv(file_path, low_memory=False)
    
    rules['antecedents'] = rules['antecedents'].apply(clean_set)
    rules['consequents'] = rules['consequents'].apply(clean_set)
    
    rules['antecedents'] = rules['antecedents'].apply(translate_comma_string)
    rules['consequents'] = rules['consequents'].apply(translate_comma_string)
    
    return render_template("rules.html", title="Rules", rules=rules.to_dict(orient="records"))

@app.route("/map", methods=["GET", "POST"])
def map_view():
    file_path = get_dataset_path("hotel_bookings_enriched.csv")
    if not os.path.exists(file_path):
        return "❌ File dữ liệu chưa được tạo."
    df = pd.read_csv(file_path, low_memory=False)

    df['reservation_status_date'] = pd.to_datetime(df['reservation_status_date'], errors='coerce')
    df['year'] = df['reservation_status_date'].dt.year
    df['month'] = df['reservation_status_date'].dt.month

    years = sorted(df['year'].dropna().unique())
    months = sorted(df['month'].dropna().unique())

    selected_year = request.form.get("year")
    selected_month = request.form.get("month")

    filtered_df = df.copy()
    if selected_year:
        filtered_df = filtered_df[filtered_df['year'] == int(selected_year)]
    if selected_month:
        filtered_df = filtered_df[filtered_df['month'] == int(selected_month)]

    country_counts = filtered_df['country'].value_counts().to_dict()

    return render_template("map.html",
                           title="Map",
                           country_counts=country_counts,
                           years=years,
                           months=months,
                           selected_year=selected_year,
                           selected_month=selected_month)

def apriori_analysis(df):
    basket = df[['meal', 'market_segment', 'reserved_room_type', 'has_children']]
    basket['has_children'] = basket['has_children'].astype(str)
    basket_encoded = pd.get_dummies(basket)

    rules_list = []
    try:
        frequent_itemsets = apriori(basket_encoded, min_support=0.05, use_colnames=True)
        if frequent_itemsets.empty:
            return rules_list
            
        rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.0)
        
        for _, row in rules.iterrows():
            translated_antecedents = [data_translator.get(item, item) for item in row['antecedents']]
            translated_consequents = [data_translator.get(item, item) for item in row['consequents']]
            
            rules_list.append({
                "antecedents": translated_antecedents,
                "consequents": translated_consequents,
                "support": round(row['support'], 3),
                "confidence": round(row['confidence'], 3),
                "lift": round(row['lift'], 3)
            })
    except Exception as e:
        print(f"⚠️ Cảnh báo Apriori: {e}")
        
    return rules_list

# =====================================================================
# 🛠️ DANH MỤC MỚI 1: KHAI PHÁ XU HƯỚNG HÀNH VI (CHUYỂN TỪ APRIORI CŨ SANG)
# =====================================================================
@app.route("/trends", methods=["GET", "POST"])
def trends():
    file_path = get_dataset_path("hotel_bookings_enriched.csv")
    if not os.path.exists(file_path):
        return "❌ File dữ liệu chưa được tạo."
    df = pd.read_csv(file_path, low_memory=False)

    df['reservation_status_date'] = pd.to_datetime(df['reservation_status_date'], errors='coerce')
    df['year'] = df['reservation_status_date'].dt.year
    df['month'] = df['reservation_status_date'].dt.month

    countries = sorted(df['country'].dropna().unique())
    months = list(range(1, 13))

    selected_country = request.form.get("country")
    selected_month = request.form.get("month")

    filtered_df = df.copy()
    if selected_country:
        filtered_df = filtered_df[filtered_df['country'] == selected_country]
    if selected_month:
        filtered_df = filtered_df[filtered_df['month'] == int(selected_month)]

    rules = apriori_analysis(filtered_df)

    return render_template("trends.html",  # <-- Đổi sang render file trends.html
                           title="Xu Hướng Hành Vi",
                           rules=rules,
                           countries=countries,
                           months=months,
                           selected_country=selected_country,
                           selected_month=selected_month)

# =====================================================================
# 🤖 DANH MỤC MỚI 2: TRỢ LÝ AI GỢI Ý COMBO CÁ NHÂN HÓA (ỨNG DỤNG XGBOOST)
# =====================================================================
@app.route("/recommendation", methods=["GET", "POST"])
def recommendation():
    file_path = get_dataset_path("hotel_bookings_enriched.csv")
    if not os.path.exists(file_path):
        return "❌ File dữ liệu chưa được tạo."
    df = pd.read_csv(file_path, low_memory=False)

    # Đọc danh mục động để hiển thị lên Form của giao diện
    months = sorted(df['arrival_date_month'].dropna().unique())
    segments = sorted(df['market_segment'].dropna().unique())

    ai_combo_result = None
    form_data = {}

    if request.method == "POST":
        try:
            # 1. Thu thập dữ liệu khách hàng nhập từ giao diện Web
            lead_time = int(request.form.get("lead_time", 0))
            month = request.form.get("month")
            segment = request.form.get("segment")
            has_children = int(request.form.get("has_children", 0))

            # Lưu lại dữ liệu cũ để giữ trạng thái Form sau khi submit
            form_data = {
                "lead_time": lead_time,
                "month": month,
                "segment": segment,
                "has_children": has_children
            }

            # 2. Gọi hàm nạp mô hình học máy XGBoost
            ai_model, ai_encoders = load_ai_model()
            
            if ai_model and ai_encoders:
                # 3. Sử dụng LabelEncoder đã lưu lúc train để mã hóa chữ -> số tương ứng
                encoded_month = ai_encoders['X_arrival_date_month'].transform([month])[0]
                encoded_segment = ai_encoders['X_market_segment'].transform([segment])[0]

                # 4. Gom các feature thành vector ma trận đầu vào 2D theo đúng thứ tự lúc huấn luyện
                input_vector = np.array([[lead_time, encoded_month, encoded_segment, has_children]])
                
                # 5. AI thực hiện suy luận dự đoán Combo song song
                prediction = ai_model.predict(input_vector)[0]
                
                # 6. Giải mã nhãn số từ mô hình AI ngược lại thành chữ thô
                raw_meal = ai_encoders['Y_meal'].inverse_transform([prediction[0]])[0]
                raw_room = ai_encoders['Y_reserved_room_type'].inverse_transform([prediction[1]])[0]

                # 7. Ánh xạ chữ thô sang tiếng Việt thông qua từ điển data_translator
                ai_combo_result = {
                    "meal": data_translator.get(f"meal_{raw_meal}", raw_meal),
                    "room_type": data_translator.get(f"reserved_room_type_{raw_room}", raw_room)
                }
            else:
                print("⚠️ Cảnh báo: File pkl của mô hình AI hoặc Bộ mã hóa không tồn tại!")
        except Exception as e:
            print(f"⚠️ Đã xảy ra lỗi khi AI dự đoán Combo: {e}")

    return render_template("recommendation.html",
                           title="Trợ Lý Gợi Ý Combo AI",
                           ai_combo_result=ai_combo_result,
                           months=months,
                           segments=segments,
                           form_data=form_data)

if __name__ == "__main__":
    app.run(debug=True)