import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

def run_apriori(input_file="dataset/transactions_apriori.csv", rules_file="model/rules.csv"):
    df = pd.read_csv(input_file)

    # Apriori
    frequent_itemsets = apriori(df, min_support=0.05, use_colnames=True)
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.0)

    rules.to_csv(rules_file, index=False)
    print(f"✅ Rules đã tạo: {rules_file}")

if __name__ == "__main__":
    run_apriori()
