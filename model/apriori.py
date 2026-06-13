import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

def apriori_from_dataset(input_file="dataset/transactions_apriori.csv", output_file="model/rules.csv"):
    df = pd.read_csv(input_file)

    # Tìm itemsets thường xuyên
    frequent_itemsets = apriori(df, min_support=0.05, use_colnames=True)

    # Sinh luật
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.0)

    # Xuất ra CSV
    rules.to_csv(output_file, index=False)
    print(f"✅ Luật Apriori đã lưu: {output_file}")

if __name__ == "__main__":
    apriori_from_dataset()
