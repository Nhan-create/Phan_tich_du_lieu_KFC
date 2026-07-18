import pandas as pd
from mlxtend.frequent_patterns import (
    fpgrowth,
    association_rules
)
from mlxtend.preprocessing import TransactionEncoder

# =========================================
# FOOD CATEGORY
# =========================================

MAIN_FOODS = [
    "Gà Rán",
    "Burger Bò",
    "Cơm Gà",
    "Mì Ý"
]

SIDE_FOODS = [
    "Khoai Tây Chiên",
    "Salad",
    "Phô Mai Viên"
]

DRINKS = [
    "Pepsi",
    "7Up",
    "Trà Chanh"
]

# =========================================
# TRAIN FP-GROWTH (REPLACED APRIORI)
# =========================================

def train_apriori(
    df,
    minsup,
    minconf
):
    """
    Huấn luyện mô hình khai phá luật kết hợp sử dụng thuật toán FP-Growth.
    (Hàm giữ tên train_apriori để tương thích tốt với app.py hiện tại)
    """
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Nhóm các mặt hàng được mua cùng nhau theo mã hóa đơn
    transactions = df.groupby("order_id")["food"].apply(list).tolist()

    te = TransactionEncoder()
    te_array = te.fit(transactions).transform(transactions)

    basket = pd.DataFrame(
        te_array,
        columns=te.columns_
    )

    # Sử dụng fpgrowth thay thế cho apriori để tăng tốc độ chạy và tiết kiệm RAM
    frequent_itemsets = fpgrowth(
        basket,
        min_support=minsup,
        use_colnames=True
    )

    if frequent_itemsets.empty:
        return frequent_itemsets, pd.DataFrame()

    # Khai phá luật kết hợp dựa trên mức độ tin cậy tối thiểu
    rules = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=minconf
    )

    return frequent_itemsets, rules

# =========================================
# RECOMMEND FOOD
# =========================================

def recommend_food(
    selected_foods,
    rules,
    menu_prices
):
    """
    Đưa ra gợi ý món ăn đính kèm dựa trên các luật kết hợp và business logic của KFC.
    """
    if rules.empty or len(selected_foods) == 0:
        return pd.DataFrame()

    has_main = any(
        item in MAIN_FOODS
        for item in selected_foods
    )

    has_side = any(
        item in SIDE_FOODS
        for item in selected_foods
    )

    has_drink = any(
        item in DRINKS
        for item in selected_foods
    )

    main_count = len([
        item for item in selected_foods
        if item in MAIN_FOODS
    ])

    side_count = len([
        item for item in selected_foods
        if item in SIDE_FOODS
    ])

    recommendations = []

    for _, row in rules.iterrows():
        antecedents = list(row["antecedents"])
        consequents = list(row["consequents"])

        # Kiểm tra xem giỏ hàng hiện tại có chứa đầy đủ tập tiền đề (antecedents) không
        if all(item in selected_foods for item in antecedents):
            for item in consequents:
                # Không gợi ý món đã có trong giỏ hàng
                if item in selected_foods:
                    continue

                # BUSINESS RULE 1: Đã có món chính -> không gợi ý món chính khác
                if has_main and item in MAIN_FOODS:
                    continue

                # BUSINESS RULE 2: Đã có món phụ -> không gợi ý món phụ khác
                if has_side and item in SIDE_FOODS:
                    continue

                # BUSINESS RULE 3: Đã có nước -> không gợi ý nước khác
                if has_drink and item in DRINKS:
                    continue

                # PRIORITY SCORE
                priority = 0

                # RULE 4: Nếu khách chọn nhiều món chính (ví dụ ăn nhóm), ưu tiên nước ngọt
                if main_count >= 2 and item in DRINKS:
                    priority += 3

                # RULE 5: Nếu món chính nhiều hơn món ăn kèm, ưu tiên giới thiệu món ăn kèm
                if main_count > side_count and item in SIDE_FOODS:
                    priority += 2

                item_price = menu_prices.get(item, 50000)
                discount_price = item_price * 0.95
                saving = item_price - discount_price

                if item in MAIN_FOODS:
                    category = "🍔 Món chính"
                elif item in SIDE_FOODS:
                    category = "🍟 Món phụ"
                else:
                    category = "🥤 Nước"

                recommendations.append({
                    "Món gợi ý": item,
                    "Loại": category,
                    "Ưu tiên": priority,
                    "Giá gốc": f"{item_price:,.0f} VNĐ",
                    "Giảm 5%": f"{discount_price:,.0f} VNĐ",
                    "Tiết kiệm": f"{saving:,.0f} VNĐ",
                    "Confidence": round(row["confidence"], 2),
                    "Lift": round(row["lift"], 2)
                })

    result_df = pd.DataFrame(recommendations)

    if len(result_df) > 0:
        # Loại bỏ các gợi ý trùng lặp sản phẩm (chọn luật tốt nhất cho mỗi sản phẩm gợi ý)
        result_df = result_df.drop_duplicates(subset=["Món gợi ý"])

        # Cải tiến: Sắp xếp theo Ưu tiên gợi ý -> Độ mạnh kết hợp thực chất (Lift) -> Độ tin cậy (Confidence)
        result_df = result_df.sort_values(
            by=[
                "Ưu tiên",
                "Lift",
                "Confidence"
            ],
            ascending=False
        )

    return result_df