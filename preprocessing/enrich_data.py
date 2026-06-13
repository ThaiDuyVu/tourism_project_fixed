import pandas as pd

def enrich_data(input_file="dataset/hotel_bookings_clean.csv", output_file="dataset/hotel_bookings_enriched.csv"):
    df = pd.read_csv(input_file)

    # Thêm cột tổng số đêm
    df['total_nights'] = df['stays_in_weekend_nights'] + df['stays_in_week_nights']

    # Thêm cột có trẻ em
    df['has_children'] = (df['children'] + df['babies'] > 0).astype(int)

    # Thêm cột canceled flag
    df['is_canceled'] = df['is_canceled'].astype(int)

    df.to_csv(output_file, index=False)
    print(f"✅ File enrich đã tạo: {output_file}")

if __name__ == "__main__":
    enrich_data()
