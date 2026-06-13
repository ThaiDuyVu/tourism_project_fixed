import pandas as pd

def transform_for_apriori(input_file="dataset/transactions.csv", output_file="dataset/transactions_apriori.csv"):
    df = pd.read_csv(input_file)

    # Giả sử mỗi dòng là 1 giao dịch với nhiều item
    # Chuyển thành danh sách item cho Apriori
    transactions = df.apply(lambda row: [col for col in df.columns if row[col] == 1], axis=1)

    transactions.to_csv(output_file, index=False)
    print(f"✅ Transactions đã transform: {output_file}")

if __name__ == "__main__":
    transform_for_apriori()
