import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
BASE_DATA_PATH = DATA_DIR / "kfc_dataset.csv"
NEW_ORDER_PATH = DATA_DIR / "KFC_Orders.xlsx"
CLEANED_PATH = DATA_DIR / "kfc_cleaned.csv"


def load_and_clean_data(
    base_path: Path = BASE_DATA_PATH,
    new_order_path: Path = NEW_ORDER_PATH,
    cleaned_path: Path = CLEANED_PATH,
) -> pd.DataFrame:
    print("Data cleaning process started...")
    print(f"- Base data path: {base_path}")

    datasets = []

    if base_path.exists():
        df_base = pd.read_csv(base_path)
        datasets.append(df_base)
        print(f"- Loaded {len(df_base)} rows from {base_path.name}")
    else:
        raise FileNotFoundError(
            f"Base data file not found: {base_path}"
        )

    if new_order_path.exists():
        df_new = pd.read_excel(new_order_path)
        print(f"- Loaded {len(df_new)} rows from {new_order_path.name}")
        if "order_time" in df_new.columns:
            df_new = df_new.drop(columns=["order_time"])
            print("- Removed order_time column from KFC_Orders.xlsx")
        datasets.append(df_new)
    else:
        print(
            f"Warning: Additional file not found: {new_order_path}. Using base data only."
        )

    df = pd.concat(datasets, ignore_index=True, sort=False)

    if "order_time" in df.columns:
        df = df.drop(columns=["order_time"])

    expected_columns = [
        "order_id",
        "customer_id",
        "food",
        "quantity",
        "price",
        "total_price",
    ]
    existing_columns = [c for c in expected_columns if c in df.columns]
    df = df.loc[:, existing_columns]

    print("\nInitial merged dataset head:")
    # Loại bỏ print df.head() trực tiếp ra console để tránh UnicodeEncodeError
    # print(df.head())

    print("\nChecking for null values:")
    # Loại bỏ print null check trực tiếp ra console
    # print(df.isnull().sum())

    df = df.dropna()
    df = df.drop_duplicates()

    df["quantity"] = df["quantity"].astype(int)
    df["price"] = df["price"].astype(float)
    df["total_price"] = df["total_price"].astype(float)

    df = df[df["quantity"] > 0]
    df = df[df["price"] > 0]
    df = df[df["total_price"] > 0]

    df = df.reset_index(drop=True)

    df.to_csv(cleaned_path, index=False)

    print("\nData cleaning successfully completed!")
    print(f"- Cleaned file saved to: {cleaned_path}")
    print("\nFinal dataset size:")
    print(df.shape)

    return df


if __name__ == "__main__":
    load_and_clean_data()
