import pandas as pd
import random
import os

# Tạo thư mục data nếu chưa tồn tại
os.makedirs("data", exist_ok=True)

# ==========================================
# 1. SINH DỮ LIỆU GIAO DỊCH (TRANSACTIONS)
# ==========================================

foods = [
    "Gà Rán",
    "Pepsi",
    "Khoai Tây Chiên",
    "Burger Bò",
    "Cơm Gà",
    "Trà Chanh",
    "Mì Ý",
    "Phô Mai Viên",
    "Salad",
    "7Up"
]

prices = {
    "Gà Rán": 80000,
    "Pepsi": 20000,
    "Khoai Tây Chiên": 45000,
    "Burger Bò": 70000,
    "Cơm Gà": 65000,
    "Trà Chanh": 25000,
    "Mì Ý": 60000,
    "Phô Mai Viên": 35000,
    "Salad": 30000,
    "7Up": 20000
}

# Quy luật kết hợp thực tế (Combo Rules)
combos_rules = [
    {"main": "Burger Bò", "side": "Khoai Tây Chiên", "drink": "Pepsi", "prob_side": 0.85, "prob_drink": 0.80},
    {"main": "Cơm Gà", "side": "Salad", "drink": "Trà Chanh", "prob_side": 0.75, "prob_drink": 0.85},
    {"main": "Gà Rán", "side": "Phô Mai Viên", "drink": "Pepsi", "prob_side": 0.70, "prob_drink": 0.75},
    {"main": "Mì Ý", "side": "Salad", "drink": "7Up", "prob_side": 0.65, "prob_drink": 0.70}
]

transaction_data = []

for order_id in range(1, 1201):
    cust_num = random.randint(1, 250)
    if cust_num <= 25:
        customer_id = f"C{cust_num}"
    else:
        customer_id = f"C{random.randint(1, 250)}"

    order_items = []
    
    if random.random() < 0.75:
        rule = random.choice(combos_rules)
        order_items.append(rule["main"])
        
        if random.random() < rule["prob_side"]:
            order_items.append(rule["side"])
            
        if random.random() < rule["prob_drink"]:
            order_items.append(rule["drink"])
            
        if random.random() < 0.20:
            extra = random.choice(foods)
            if extra not in order_items:
                order_items.append(extra)
    else:
        num_items = random.randint(1, 4)
        order_items = random.sample(foods, num_items)

    for food in order_items:
        quantity = random.randint(1, 2) if food in ["Burger Bò", "Cơm Gà", "Mì Ý"] else random.randint(1, 3)
        total_price = prices[food] * quantity
        
        transaction_data.append({
            "order_id": order_id,
            "customer_id": customer_id,
            "food": food,
            "quantity": quantity,
            "price": prices[food],
            "total_price": total_price
        })

df_trans = pd.DataFrame(transaction_data)
df_trans.to_csv("data/kfc_dataset.csv", index=False)
print(f"Transaction dataset created: {len(df_trans)} rows.")

# ==========================================
# 2. SINH DỮ LIỆU REVIEW CẢM XÚC (SENTIMENT)
# ==========================================

positive_reviews = [
    "Gà rán giòn ngon, phục vụ nhanh, xuất sắc luôn nha kfc!",
    "burger bò ngon xỉu, phô mai viên béo ngậy, cho 10 điểm chất lượng",
    "khoai tây chiên giòn rụm, ship nhanh cực kì, sẽ ủng hộ dài dài",
    "đồ ăn ngon lắm nha, sạch sẽ vệ sinh, khuyên mn nên mua ăn thử",
    "kfc thì lúc nào cũng ngon r, trà chanh mát lạnh sảng khoái cực kì",
    "giao hàng nhanh lắm, đồ ăn đóng gói cẩn thận, gà vẫn còn nóng hổi luôn á",
    "gà chiên ráo dầu, ăn ko bị ngấy chút nào, nhân viên thân thiện dã man",
    "mì ý ngon chuẩn vị, sốt siêu nhiều, 7up lạnh đã khát, tuyệt vời quá shop",
    "combo gà giá hợp lý, ăn no nê luôn á, nói chung rất hài lòng",
    "thích nhất salad kfc tươi ngon sốt béo, gà giòn cay đỉnh chóp luôn",
    "đồ ăn ngon, nóng hổi, giao hàng nhanh chóng, shipper lịch sự nữa chớ",
    "quán sạch sẽ, không gian thoáng đãng, phục vụ chu đáo tận tình 5 sao",
    "gà giòn cay kfc ngon nhất hệ mặt trời, tuần nào cũng phải đặt ăn mới chịu đc",
    "phô mai viên ngon xuất sắc, béo ngậy kéo sợi dài thích cực",
    "burger ăn vừa miệng, nước ngọt lạnh buốt đã khát ghê"
]

negative_reviews = [
    "gà nguội ngắt ăn chán quá đi, giao hàng lâu ơi là lâu bực mình ghê",
    "burger bò bị khô cứng, khoai tây chiên thì bị ỉu xìu ko còn giòn nữa",
    "thái độ nv phục vụ tệ quá, càu nhàu và gắt gỏng với khách hàng",
    "chờ hơn 1 tiếng mới giao tới nơi, đồ ăn nguội tanh nguội ngắt hết ngon rồi",
    "đắt quá đi mất thôi, phần cơm gà ít xỉu ăn ko bõ dính răng nữa",
    "gà rán bị ngấm dầu nhiều quá ăn ngấy vđ ko chịu nổi",
    "thiếu đồ của khách nha shop, đặt combo có nước ngọt mà ko giao pepsi kèm theo",
    "gà chiên bị khét đen thùi lùi đắng nghét, ko dám cho con ăn luôn",
    "quán phục vụ chậm quá trời, xếp hàng chờ mòn mỏi cả buổi tối",
    "sốt mì ý bị chua quá khó ăn, phô mai viên nguội lạnh mất hết độ béo ngậy",
    "giao sai món rồi shop ơi, đặt salad gà mà giao thành khoai tây chiên là sao",
    "gà rán bên trong còn đỏ đỏ chưa chín kĩ, sợ bị ngộ động ghê, làm ăn cẩu thả",
    "giao hàng chậm trễ, shipper thái độ lồi lõm khó chịu vô cùng",
    "không gian quán quá ồn ào và mất vệ sinh, sàn nhà đầy giấy ăn rác rưởi",
    "gà ăn nhạt nhẽo quá, tương ớt tương cà cho kèm thì quá ít"
]

review_data = []

for i in range(600):
    if random.random() < 0.52:
        review_text = random.choice(positive_reviews)
        sentiment = 1
    else:
        review_text = random.choice(negative_reviews)
        sentiment = 0
    
    suffix = random.choice(["", "!", " :D", " :(", " s2", " thui", " ghê", " á", " nha", " qa", " ko biết nữa"])
    if sentiment == 0 and suffix in [" :D", " s2"]:
        suffix = " :("
    if sentiment == 1 and suffix in [" :(", " ghê"]:
        suffix = " nha"
        
    review_text = review_text + suffix
    
    review_data.append({
        "review_text": review_text,
        "sentiment": sentiment
    })

df_reviews = pd.DataFrame(review_data)
df_reviews.to_csv("data/kfc_reviews.csv", index=False)
print(f"Review dataset created: {len(df_reviews)} rows.")