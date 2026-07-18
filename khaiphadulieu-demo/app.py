import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import urllib.parse
from pathlib import Path

# Import các mô hình nâng cấp và sửa lỗi
from apriori_model import (
    train_apriori,
    recommend_food
)
from data_cleaning import load_and_clean_data
from kmeans_model import customer_segmentation
from sentiment_model import (
    train_sentiment_model,
    predict_sentiment,
    get_top_negative_keywords
)

# =========================================
# CONFIG
# =========================================
st.set_page_config(
    page_title="KFC AI Customer Behavior Analytics Platform",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================
# PREMIUM KFC AESTHETICS (CSS INJECTION)
# =========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700;800&family=Playfair+Display:ital,wght@0,700;1,700&display=swap');

/* MAIN STYLE OVERRIDES */
.stApp {
    background-color: #fcfcfc;
    font-family: 'Outfit', 'Segoe UI', sans-serif;
}

/* SIDEBAR STYLING */
section[data-testid="stSidebar"] {
    background-color: #111111; /* Sleek dark mode sidebar */
    border-right: 1px solid #222222;
}
section[data-testid="stSidebar"] * {
    color: #eeeeee !important;
}
section[data-testid="stSidebar"] .stSlider > label {
    font-weight: 600;
    font-size: 14px;
}

/* PREMIUM HEADINGS */
h1, h2, h3, h4, h5, h6 {
    font-family: 'Outfit', 'Segoe UI', sans-serif;
    font-weight: 700 !important;
    color: #c8102e !important; /* KFC Crimson Red */
}
.main-title {
    font-size: 2.8rem;
    font-weight: 800 !important;
    text-transform: uppercase;
    letter-spacing: -0.5px;
    margin-bottom: 5px;
    background: linear-gradient(90deg, #c8102e 0%, #ff4d6d 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* PREMIUM CARDS WITH GLASSMORPHISM TOUCH */
.kfc-card {
    background-color: #ffffff;
    padding: 25px;
    border-radius: 16px;
    border-left: 6px solid #c8102e;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.04);
    margin-bottom: 20px;
    border-top: 1px solid #f0f0f0;
    border-right: 1px solid #f0f0f0;
    border-bottom: 1px solid #f0f0f0;
    transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
}
.kfc-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 30px rgba(200, 16, 46, 0.08);
}
.kfc-card h2 {
    margin-top: 0;
    font-size: 1.6rem;
    color: #111111 !important;
}
.kfc-card h4 {
    font-size: 1.1rem;
    color: #c8102e !important;
    margin-bottom: 15px;
}

/* BUTTONS */
.stButton > button {
    background: linear-gradient(135deg, #c8102e 0%, #a00c22 100%);
    color: white !important;
    border-radius: 10px;
    border: none;
    padding: 12px 28px;
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 0.5px;
    box-shadow: 0 4px 15px rgba(200, 16, 46, 0.25);
    transition: all 0.3s;
    width: 100%;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #a00c22 0%, #7c0717 100%);
    box-shadow: 0 6px 20px rgba(200, 16, 46, 0.35);
    transform: translateY(-2px);
}
.stButton > button:active {
    transform: translateY(0);
}

/* METRICS DISPLAY */
[data-testid="metric-container"] {
    background-color: #ffffff;
    border: 1px solid #eaeaea;
    padding: 20px;
    border-radius: 16px;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.02);
    text-align: center;
    border-top: 3px solid #c8102e;
}
[data-testid="stMetricValue"] {
    font-size: 2.2rem !important;
    font-weight: 800 !important;
    color: #111111 !important;
}
[data-testid="stMetricLabel"] {
    font-size: 0.95rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    color: #666666 !important;
}

/* TABS STYLING */
button[data-baseweb="tab"] {
    font-size: 16px;
    font-weight: 600;
    color: #666666;
    border-bottom-width: 3px;
    padding: 12px 20px;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #c8102e !important;
    border-bottom-color: #c8102e !important;
}

/* DATA FRAME STYLING */
[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid #eaeaea;
}

/* FOOTER */
.footer-text {
    color: #888888;
    font-size: 13px;
    text-align: center;
    margin-top: 50px;
}
</style>
""", unsafe_allow_html=True)

# =========================================
# MENU PRICE & IMAGES
# =========================================
MENU_PRICES = {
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

def image_url(food: str) -> str:
    IMAGE_DIR = Path(__file__).parent / "image"
    IMAGE_MAP = {
        "Gà Rán": IMAGE_DIR / "GaRan.jpg",
        "Pepsi": IMAGE_DIR / "Pepsi.jpg",
        "Khoai Tây Chiên": IMAGE_DIR / "KhoaiTayChien.jpg",
        "Burger Bò": IMAGE_DIR / "Burger.jpg",
        "Cơm Gà": IMAGE_DIR / "ComGa.jpg",
        "Trà Chanh": IMAGE_DIR / "TraChanh.jpg",
        "Mì Ý": IMAGE_DIR / "MiY.jpg",
        "Phô Mai Viên": IMAGE_DIR / "PhoMaiVien.jpg",
        "Salad": IMAGE_DIR / "Salad.jpg",
        "7Up": IMAGE_DIR / "7Up.jpg",
    }

    path = IMAGE_MAP.get(food)
    if path and path.exists():
        return str(path)

    # fallback
    svg = (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='80' height='80'>"
        f"<rect width='100%' height='100%' fill='%23f8d7da'/>"
        f"<text x='50%' y='50%' dominant-baseline='middle' text-anchor='middle' "
        f"font-size='12' fill='%23c8102e' font-family='Arial, Helvetica, sans-serif'>"
        f"{food}</text></svg>"
    )
    return f"data:image/svg+xml;utf8,{urllib.parse.quote(svg)}"

def logo_url() -> str:
    IMAGE_DIR = Path(__file__).parent / "image"
    logo2_path = IMAGE_DIR / "Logo2.jpg"
    logo_path = IMAGE_DIR / "Logo.jpg"

    if logo2_path.exists():
        return str(logo2_path)
    if logo_path.exists():
        return str(logo_path)

    svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' width='180' height='180'>"
        "<rect width='100%' height='100%' fill='%23c8102e'/>"
        "<text x='50%' y='50%' dominant-baseline='middle' text-anchor='middle' "
        "font-size='32' fill='white' font-family='Arial, Helvetica, sans-serif'>KFC</text></svg>"
    )
    return f"data:image/svg+xml;utf8,{urllib.parse.quote(svg)}"

# =========================================
# DATA & MODEL CACHING
# =========================================
@st.cache_data
def get_cleaned_transactions():
    return load_and_clean_data()

@st.cache_resource
def get_sentiment_classifier():
    # Huấn luyện mô hình phân tích cảm xúc khi khởi động ứng dụng
    model, vectorizer = train_sentiment_model(Path(__file__).parent / "data" / "kfc_reviews.csv")
    return model, vectorizer

# Tải dữ liệu giao dịch sạch
df = get_cleaned_transactions()

# Tải mô hình phân tích cảm xúc
sentiment_model, sentiment_vectorizer = get_sentiment_classifier()

# Tải dữ liệu review để vẽ biểu đồ tổng quan
try:
    df_reviews = pd.read_csv(Path(__file__).parent / "data" / "kfc_reviews.csv")
except Exception:
    df_reviews = pd.DataFrame(columns=["review_text", "sentiment"])

# =========================================
# TITLE & BANNER
# =========================================
col_logo, col_title = st.columns([1, 5])
with col_logo:
    st.image(logo_url(), width=130)
with col_title:
    st.markdown('<div class="main-title">KFC AI recommendation & analytics platform</div>', unsafe_allow_html=True)
    st.markdown('**Hệ thống AI Hỗ trợ Quản lý ra Quyết định dựa trên Dữ liệu hành vi Khách hàng (KFC Việt Nam)**')

# =========================================
# EXECUTIVE KPI METRICS
# =========================================
col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)

total_spent_kfc = df["total_price"].sum()
total_orders_kfc = df["order_id"].nunique()
aov_kfc = total_spent_kfc / total_orders_kfc
total_customers = df["customer_id"].nunique()

col_kpi1.metric("🍔 Số món trên Menu", f"{len(df['food'].unique())} món")
col_kpi2.metric("🧾 Tổng đơn hàng", f"{total_orders_kfc:,}")
col_kpi3.metric("💰 Giá trị Đơn trung bình (AOV)", f"{aov_kfc:,.0f} đ")
col_kpi4.metric("👥 Tập Khách hàng", f"{total_customers:,} khách")

# =========================================
# SIDEBAR CONFIGURATION
# =========================================
st.sidebar.image(logo_url(), width=140)
st.sidebar.markdown("<h3 style='color:white !important; margin-top:10px;'>⚙️ CẤU HÌNH THAM SỐ AI</h3>", unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.markdown("**1. Luật kết hợp (FP-Growth)**")
minsup = st.sidebar.slider(
    "Độ phổ biến tối thiểu (Min Support)",
    0.01, 0.50, 0.02, step=0.01,
    help="Tỷ lệ đơn hàng tối thiểu chứa combo để được coi là phổ biến."
)

minconf = st.sidebar.slider(
    "Độ tin cậy tối thiểu (Min Confidence)",
    0.10, 1.00, 0.30, step=0.05,
    help="Xác suất mua sản phẩm đề xuất khi đã mua sản phẩm ban đầu."
)

st.sidebar.markdown("---")
st.sidebar.markdown("**2. Phân cụm (K-Means)**")
cluster_k = st.sidebar.slider(
    "Số nhóm khách hàng (K)",
    2, 6, 3, step=1,
    help="Số lượng cụm để phân nhóm hành vi chi tiêu của khách hàng."
)

st.sidebar.markdown("---")
st.sidebar.markdown("<p style='font-size:12px; color:#888888;'>Phiên bản: KFC Analytics v2.0-Alpha<br>Ngân sách: 0đ (Open-source)</p>", unsafe_allow_html=True)

# =========================================
# AI COMPUTATION PIPELINE
# =========================================
# 1. Chạy luật kết hợp FP-Growth
frequent_itemsets, rules = train_apriori(df, minsup, minconf)

# 2. Phân cụm khách hàng
customer_data = customer_segmentation(df, cluster_k)

# Gộp nhãn cụm vào bảng giao dịch để phục vụ phân tích chi tiết nếu cần
df_merged = df.merge(
    customer_data[["customer_id", "cluster", "cluster_name", "customer_type"]],
    on="customer_id",
    how="left"
)

# Helper function cho Tab 2
def is_valid_party_combo(itemset, people):
    itemset = list(itemset)
    MAIN_FOODS = ["Gà Rán", "Burger Bò", "Cơm Gà", "Mì Ý"]
    SIDE_FOODS = ["Khoai Tây Chiên", "Salad", "Phô Mai Viên"]
    DRINKS = ["Pepsi", "7Up", "Trà Chanh"]

    main_count = len([item for item in itemset if item in MAIN_FOODS])
    side_count = len([item for item in itemset if item in SIDE_FOODS])
    drink_count = len([item for item in itemset if item in DRINKS])

    # Một combo chuẩn cho X người: gồm X món chính, X món phụ, X đồ uống
    return (
        len(itemset) == 3 * people
        and main_count == people
        and side_count == people
        and drink_count == people
    )

def get_party_combos(df, people, minsup, minconf):
    if df.empty or frequent_itemsets.empty:
        return pd.DataFrame(columns=["itemsets", "support"])

    combos = frequent_itemsets[
        frequent_itemsets["itemsets"].apply(
            lambda x: is_valid_party_combo(x, people)
        )
    ].sort_values(by="support", ascending=False)

    return combos

# =========================================
# WORKSPACE TABS
# =========================================
tab1, tab2, tab3, tab4 = st.tabs([
    "🛒 Gợi ý giỏ hàng (Upsell)",
    "🏪 Khai phá Combo bán chạy",
    "👥 Phân cụm Khách hàng",
    "💬 Đánh giá & Cảm xúc (NLP)"
])

# -----------------------------------------
# TAB 1: GỢI Ý GIỎ HÀNG (UPSELL)
# -----------------------------------------
with tab1:
    st.subheader("🛒 Mô phỏng Bán hàng tại quầy / Đặt hàng App")
    st.write("Chọn các món ăn khách hàng đang gọi để AI gợi ý sản phẩm bán kèm (Upsell) tối ưu nhất.")
    
    col_menu, col_bill = st.columns([3, 2])
    
    selected_foods = []
    food_quantities = {}
    food_list = sorted(df["food"].unique())
    
    with col_menu:
        st.markdown("##### 📦 Thực đơn KFC")
        # Phân chia theo cột để hiển thị gọn gàng
        for food in food_list:
            col_img, col_label, col_qty = st.columns([1, 3, 1])
            
            with col_img:
                st.image(image_url(food), width=50)
                
            with col_label:
                checked = st.checkbox(
                    f"**{food}** — {MENU_PRICES.get(food, 50000):,} VNĐ",
                    key=f"chk_{food}"
                )
                
            with col_qty:
                qty = st.number_input(
                    "SL",
                    min_value=1,
                    max_value=10,
                    value=1,
                    key=f"qty_{food}",
                    label_visibility="collapsed"
                )
                
            if checked:
                food_quantities[food] = qty
                selected_foods.extend([food] * qty)
                
    with col_bill:
        st.markdown("##### 🧾 Hóa đơn tạm tính")
        if len(selected_foods) > 0:
            bill_data = []
            total_bill = 0
            
            for food, qty in food_quantities.items():
                food_price = MENU_PRICES.get(food, 50000)
                subtotal = food_price * qty
                total_bill += subtotal
                
                bill_data.append({
                    "Món ăn": food,
                    "Số lượng": qty,
                    "Đơn giá": f"{food_price:,.0f} đ",
                    "Thành tiền": f"{subtotal:,.0f} đ"
                })
                
            st.dataframe(pd.DataFrame(bill_data), use_container_width=True)
            st.markdown(f"### 💰 Tổng tiền: {total_bill:,.0f} VNĐ")
            
            st.write("---")
            st.markdown("##### 🎯 Khuyến nghị thông minh từ AI (FP-Growth)")
            
            if st.button("🔍 PHÂN TÍCH VÀ GỢI Ý MÓN KÈM"):
                result_df = recommend_food(
                    list(food_quantities.keys()),  # Truyền danh sách các món duy nhất đã chọn
                    rules,
                    MENU_PRICES
                )
                
                if len(result_df) > 0:
                    st.success("Hệ thống đề xuất các sản phẩm sau để Upsell (đã được ưu đãi 5%):")
                    # Hiển thị kết quả gợi ý
                    st.dataframe(
                        result_df[["Món gợi ý", "Loại", "Giá gốc", "Giảm 5%", "Tiết kiệm", "Confidence", "Lift"]],
                        use_container_width=True
                    )
                    
                    # Mô tả chi tiết lý do gợi ý dựa trên chỉ số Lift
                    top_rec = result_df.iloc[0]
                    st.info(
                        f"💡 **Lý do kinh doanh:** Sản phẩm **{top_rec['Món gợi ý']}** có độ liên kết **Lift = {top_rec['Lift']}** "
                        f"với các món trong giỏ hàng. Đề xuất nhân viên thu ngân giới thiệu món này để gia tăng AOV."
                    )
                else:
                    st.warning("Chưa có quy luật kết hợp phù hợp với giỏ hàng này. Hãy thử chọn thêm món chính hoặc đồ uống.")
        else:
            st.info("Vui lòng tích chọn món ăn bên thực đơn để tạo hóa đơn và nhận gợi ý từ AI.")

# -----------------------------------------
# TAB 2: KHAI PHÁ COMBO BÁN CHẠY
# -----------------------------------------
with tab2:
    st.subheader("🏪 Khai phá Combo Đầy đủ Tiềm năng (Gợi ý Thiết kế Menu)")
    st.write("Dựa trên toàn bộ lịch sử đơn hàng, AI tìm ra các tập sản phẩm (gồm 1 Món chính + 1 Món phụ + 1 Nước ngọt) "
             "thường xuyên được mua cùng nhau để đề xuất thiết kế thành các Combo Menu cố định giúp khách hàng ra quyết định nhanh hơn.")
    
    col_size, col_desc = st.columns([1, 3])
    with col_size:
        selected_party_size = st.number_input("Số người trong nhóm Combo", min_value=1, max_value=3, value=1)
    with col_desc:
        st.write("")
        st.write(f"Đang tìm các combo chuẩn dành cho **{selected_party_size} người** (gồm {selected_party_size} món chính, "
                 f"{selected_party_size} món phụ, {selected_party_size} nước ngọt).")

    combo_df = get_party_combos(df, selected_party_size, minsup, minconf)
    
    if combo_df.empty:
        st.warning("Không tìm thấy tổ hợp sản phẩm nào đáp ứng ngưỡng Support và Confidence đã cấu hình ở sidebar. "
                   "Hãy thử hạ 'Minimum Support' hoặc 'Minimum Confidence' xuống thấp hơn.")
    else:
        st.success(f"Tìm thấy **{len(combo_df)}** combo tiềm năng. Top 3 combo hàng đầu được đề xuất thương mại hóa:")
        
        # Lấy tối đa 3 combo hàng đầu để tạo thẻ hiển thị sang trọng
        for rank, (_, row) in enumerate(combo_df.head(3).iterrows(), start=1):
            items = list(row["itemsets"])
            support = round(row["support"] * 100, 2)
            
            original_price = sum(MENU_PRICES.get(item, 0) for item in items)
            # Combo giảm giá 10% so với mua lẻ
            combo_price = original_price * 0.90
            saving = original_price - combo_price
            
            hot_badge = "🔥 COMBO NÓNG NHẤT (HOT SELLER)" if rank == 1 else f"✨ COMBO ĐỀ XUẤT #{rank}"
            
            st.markdown(f"""
            <div class="kfc-card">
                <span style="background-color: #c8102e; color: white; padding: 4px 10px; border-radius: 20px; font-size: 12px; font-weight: bold;">{hot_badge}</span>
                <h2 style="margin-top: 10px; margin-bottom: 5px;">🍗 {" + ".join(items)}</h2>
                <div style="display: flex; gap: 30px; margin-top: 15px;">
                    <div>📉 Độ phổ biến: <b>{support}% đơn hàng</b></div>
                    <div>💰 Giá bán lẻ gốc: <del>{original_price:,.0f} đ</del></div>
                    <div style="color: #c8102e;">🏷️ Giá bán Combo (Giảm 10%): <b>{combo_price:,.0f} đ</b></div>
                    <div style="color: green;">🎁 Tiết kiệm cho khách: <b>{saving:,.0f} đ</b></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
        st.write("---")
        st.markdown("##### 📊 Bảng danh sách toàn bộ các tập sản phẩm kết hợp phổ biến")
        # Định dạng hiển thị tập sản phẩm đẹp hơn
        display_df = combo_df.copy()
        display_df["itemsets"] = display_df["itemsets"].apply(lambda x: " + ".join(list(x)))
        display_df["support"] = display_df["support"].apply(lambda x: f"{x*100:.2f}%")
        display_df.columns = ["Tổ hợp sản phẩm", "Tỷ lệ đơn hàng (Support)"]
        st.dataframe(display_df, use_container_width=True)

# -----------------------------------------
# TAB 3: PHÂN CỤM KHÁCH HÀNG (K-MEANS)
# -----------------------------------------
with tab3:
    st.subheader("👥 Phân khúc Khách hàng Dựa trên Hành vi Tiêu dùng (K-Means)")
    st.write("Hệ thống tự động gom nhóm khách hàng dựa trên Tần suất mua hàng, Tổng chi tiêu, và Giá trị bill trung bình.")
    
    col_table, col_chart = st.columns([1, 1])
    
    with col_table:
        st.markdown("##### 👥 Danh sách Phân khúc Khách hàng (Đã chuẩn hóa scale & sửa nhãn)")
        st.dataframe(
            customer_data[["customer_id", "total_orders", "total_spent", "avg_bill", "cluster_name"]],
            use_container_width=True
        )
        
    with col_chart:
        st.markdown("##### 📊 Trực quan hóa Không gian Phân cụm")
        fig, ax = plt.subplots(figsize=(8, 5))
        
        # Thiết lập bảng màu đẹp cho cụm
        colors = ['#c8102e', '#ffb703', '#2a9d8f', '#457b9d', '#e76f51', '#a2d2ff']
        
        for idx, cluster_name in enumerate(customer_data["cluster_name"].unique()):
            cluster_sub = customer_data[customer_data["cluster_name"] == cluster_name]
            ax.scatter(
                cluster_sub["total_spent"] / 1000,  # Đổi sang nghìn đồng cho dễ nhìn
                cluster_sub["total_orders"],
                label=cluster_name,
                color=colors[idx % len(colors)],
                alpha=0.8,
                s=70,
                edgecolors='none'
            )
            
        ax.set_xlabel("Tổng chi tiêu (Nghìn VNĐ)", fontweight='bold')
        ax.set_ylabel("Tổng số đơn hàng", fontweight='bold')
        ax.set_title("Biểu đồ phân bố cụm khách hàng", fontsize=12, fontweight='bold', pad=15)
        ax.grid(True, linestyle='--', alpha=0.3)
        ax.legend(frameon=True, facecolor='white', edgecolor='none')
        
        st.pyplot(fig)

    st.markdown("##### 📈 Báo cáo Chi tiết Đặc trưng & Chiến lược Tiếp thị cho từng Cụm")
    
    # Tính toán bảng thống kê đặc trưng cụm
    cluster_summary = customer_data.groupby("cluster_name").agg({
        "customer_id": "count",
        "total_spent": "mean",
        "total_orders": "mean",
        "avg_bill": "mean"
    })
    
    cluster_summary.columns = ["Số lượng Khách hàng", "Chi tiêu Trung bình (đ)", "Tần suất mua hàng TB (đơn)", "Giá trị Bill TB (đ)"]
    st.dataframe(cluster_summary.style.format({
        "Số lượng Khách hàng": "{:,}",
        "Chi tiêu Trung bình (đ)": "{:,.0f}",
        "Tần suất mua hàng TB (đơn)": "{:,.1f}",
        "Giá trị Bill TB (đ)": "{:,.0f}"
    }), use_container_width=True)

    # Đưa ra Actionable Insights dựa trên các cụm đã gán nhãn động
    st.markdown("##### 💡 Khuyến nghị Chiến dịch Marketing Cá nhân hóa:")
    for cluster_name in customer_data["cluster_name"].unique():
        sub_c = customer_data[customer_data["cluster_name"] == cluster_name]
        mean_spent = sub_c["total_spent"].mean()
        mean_orders = sub_c["total_orders"].mean()
        
        if "VIP" in cluster_name:
            st.info(
                f"🌟 **{cluster_name}:** Chi tiêu trung bình cực lớn ({mean_spent:,.0f}đ), mua hàng nhiều ({mean_orders:.1f} lần). "
                f"**Chiến lược:** Tặng thẻ thành viên đặc quyền (Gold/Platinum), gửi mã ưu đãi dịch vụ giao hàng nhanh miễn phí, "
                f"chăm sóc khách hàng ưu tiên."
            )
        elif "tiết kiệm" in cluster_name or "thấp" in cluster_name:
            st.warning(
                f"🥦 **{cluster_name}:** Chi tiêu ít ({mean_spent:,.0f}đ) và ít khi mua. "
                f"**Chiến lược:** Gửi voucher giảm giá sâu các combo giá rẻ (ví dụ combo 39k, 49k ăn trưa ngày thường) để kích cầu."
            )
        else:
            st.success(
                f"👤 **{cluster_name}:** Nhóm khách hàng tiêu chuẩn chi tiêu vừa phải. "
                f"**Chiến lược:** Gửi voucher khuyến khích mua kèm nước uống hoặc khoai tây chiên (Upsell/Cross-sell) để tăng AOV."
            )

# -----------------------------------------
# TAB 4: PHÂN TÍCH CẢM XÚC (NLP)
# -----------------------------------------
with tab4:
    st.subheader("💬 Phân tích Cảm xúc Phản hồi Khách hàng (NLP Tiếng Việt)")
    st.write("Sử dụng mô hình học máy TF-IDF + Logistic Regression để đánh giá đánh giá từ khách hàng trên GrabFood/ShopeeFood/Google Maps.")
    
    col_input, col_stats = st.columns([1, 1])
    
    with col_input:
        st.markdown("##### 🔍 Kiểm tra Cảm xúc Đơn lẻ")
        user_review = st.text_area(
            "Nhập ý kiến phản hồi của khách hàng (hỗ trợ tiếng Việt và teencode):",
            placeholder="Ví dụ: gà rán ngon giòn rất thích, nhưng phục vụ hơi lâu nha shop...",
            height=120
        )
        
        if st.button("🚀 PHÂN TÍCH CẢM XÚC"):
            if user_review.strip():
                label, conf = predict_sentiment(user_review, sentiment_model, sentiment_vectorizer)
                
                # Hiển thị kết quả bắt mắt
                if "Tích cực" in label:
                    st.success(f"### Kết quả: {label} (Độ tin cậy: {conf}%)")
                else:
                    st.error(f"### Kết quả: {label} (Độ tin cậy: {conf}%)")
            else:
                st.warning("Vui lòng nhập nội dung đánh giá.")

    with col_stats:
        st.markdown("##### 📊 Thống kê Chỉ số Trải nghiệm Khách hàng (CSAT/NPS)")
        if not df_reviews.empty:
            pos_count = len(df_reviews[df_reviews["sentiment"] == 1])
            neg_count = len(df_reviews[df_reviews["sentiment"] == 0])
            total_reviews = len(df_reviews)
            pos_ratio = (pos_count / total_reviews) * 100
            
            # Vẽ biểu đồ hình tròn tỷ lệ cảm xúc
            fig_pie, ax_pie = plt.subplots(figsize=(5, 3))
            ax_pie.pie(
                [pos_count, neg_count], 
                labels=["Tích cực", "Tiêu cực"], 
                autopct='%1.1f%%',
                colors=["#2a9d8f", "#c8102e"],
                startangle=90,
                textprops={'fontweight': 'bold'}
            )
            ax_pie.axis('equal')  # Đảm bảo hình tròn đều
            fig_pie.patch.set_facecolor('none')  # Background trong suốt
            st.pyplot(fig_pie)
            
            st.markdown(f"Tổng số review phân tích: **{total_reviews}** | Tỷ lệ Hài lòng: **{pos_ratio:.1f}%**")
        else:
            st.info("Chưa có dữ liệu review khách hàng để thống kê tổng thể.")

    st.write("---")
    st.markdown("##### 🚨 Bản đồ Cảnh báo Pain Points (Các từ khóa tiêu cực xuất hiện nhiều nhất)")
    st.write("Hệ thống tự động lọc và gom nhóm các từ đơn/từ đôi trong các đánh giá Tiêu cực để tìm ra nguyên nhân chính khiến khách hàng không hài lòng.")
    
    if not df_reviews.empty:
        df_neg_words = get_top_negative_keywords(df_reviews, top_n=10)
        
        col_word_table, col_word_chart = st.columns([2, 3])
        
        with col_word_table:
            st.dataframe(df_neg_words, use_container_width=True)
            
        with col_word_chart:
            # Vẽ biểu đồ ngang các từ khóa tiêu cực
            fig_bar, ax_bar = plt.subplots(figsize=(7, 4))
            
            # Sắp xếp ngược lại để từ khóa nhiều nhất nằm trên cùng của biểu đồ ngang
            df_plot = df_neg_words.iloc[::-1]
            
            ax_bar.barh(
                df_plot["Từ khóa"],
                df_plot["Tần suất"],
                color="#c8102e",
                alpha=0.9
            )
            ax_bar.set_xlabel("Tần suất xuất hiện (Điểm số trọng số)", fontweight='bold')
            ax_bar.set_title("Top Pain Points khiến khách hàng không hài lòng", fontsize=11, fontweight='bold')
            ax_bar.grid(True, axis='x', linestyle='--', alpha=0.3)
            
            st.pyplot(fig_bar)
            
        # Actionable Business Recommendation
        top_pain_point = df_neg_words.iloc[0]["Từ khóa"]
        st.error(
            f"📢 **Khuyến nghị hành động gấp cho Quản lý:** Từ khóa tiêu cực xuất hiện nhiều nhất là '**{top_pain_point}**'. "
            f"Đề xuất rà soát lại quy trình vận hành và nhân sự liên quan đến khâu này tại các chi nhánh bị báo động."
        )
    else:
        st.info("Chưa có dữ liệu phản hồi tiêu cực để phân tích pain points.")

# =========================================
# FOOTER
# =========================================
st.markdown("<div class='footer-text'>---<br>© 2026 KFC AI Data Mining & Analytics System. Chuẩn bị cho đồ án thực tế KFC Việt Nam.</div>", unsafe_allow_html=True)