import pandas as pd

def clean_hotel_bookings(input_file="dataset/hotel_bookings.csv", output_file="dataset/hotel_bookings_clean.csv"):
    # Đọc dữ liệu
    df = pd.read_csv(input_file)

    # Thay NULL bằng NaN
    df.replace("NULL", pd.NA, inplace=True)

    # Chuyển tháng từ chữ sang số
    try:
        df['arrival_date_month'] = pd.to_datetime(df['arrival_date_month'], format='%B').dt.month
    except Exception:
        # Nếu dữ liệu tháng không chuẩn, giữ nguyên
        pass

    # Chuyển reservation_status_date sang datetime
    df['reservation_status_date'] = pd.to_datetime(df['reservation_status_date'], errors='coerce')

    # Loại bỏ trùng lặp
    df.drop_duplicates(inplace=True)

    # Mapping meal
    meal_map = {"BB": "Bed & Breakfast", "HB": "Half Board", "FB": "Full Board"}
    df['meal'] = df['meal'].map(meal_map).fillna(df['meal'])

    # Mapping distribution_channel
    channel_map = {
        "TA/TO": "Travel Agent/Operator",
        "Direct": "Direct",
        "Corporate": "Corporate",
        "Undefined": "Undefined"
    }
    df['distribution_channel'] = df['distribution_channel'].map(channel_map).fillna(df['distribution_channel'])

    # Mapping deposit_type
    deposit_map = {"No Deposit": "None", "Non Refund": "NonRefund", "Refundable": "Refundable"}
    df['deposit_type'] = df['deposit_type'].map(deposit_map).fillna(df['deposit_type'])

    # Điền giá trị thiếu cho children/babies bằng 0
    df['children'] = df['children'].fillna(0)
    df['babies'] = df['babies'].fillna(0)

    # Xuất file sạch
    df.to_csv(output_file, index=False)
    print(f"✅ File sạch đã được tạo: {output_file}")

if __name__ == "__main__":
    clean_hotel_bookings()
