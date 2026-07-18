import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler

# =========================================
# CUSTOMER SEGMENTATION WITH DYNAMIC K-MEANS
# =========================================

def customer_segmentation(
    df,
    k=3
):
    """
    Phân cụm khách hàng dựa trên hành vi tiêu dùng (RFM-like features)
    sử dụng K-Means kết hợp MinMaxScaler và gán nhãn cụm động.
    """
    if df.empty:
        return pd.DataFrame()

    # 1. Tổng hợp dữ liệu ở cấp độ khách hàng
    customer_data = df.groupby("customer_id").agg({
        "order_id": "nunique",   # Tương đương Frequency (F)
        "quantity": "sum",       # Tổng số lượng sản phẩm đã mua
        "total_price": "sum"     # Tương đương Monetary (M)
    }).reset_index()

    customer_data.columns = [
        "customer_id",
        "total_orders",
        "total_quantity",
        "total_spent"
    ]

    # Tính giá trị hóa đơn trung bình (Average Bill)
    customer_data["avg_bill"] = (
        customer_data["total_spent"]
        / customer_data["total_orders"]
    )

    # Các đặc trưng dùng để phân cụm
    feature_cols = [
        "total_orders",
        "total_quantity",
        "total_spent",
        "avg_bill"
    ]
    X = customer_data[feature_cols]

    # 2. Chuẩn hóa dữ liệu (Feature Scaling)
    # K-Means nhạy cảm với độ lớn của biến số. Chi tiêu (hàng trăm ngàn) sẽ lấn át số đơn hàng (vài đơn) nếu không scale.
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. Huấn luyện mô hình K-Means
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )
    customer_data["cluster"] = kmeans.fit_predict(X_scaled)

    # 4. GÁN NHÃN CỤM ĐỘNG (Dynamic Labeling)
    # Tính toán chi tiêu trung bình (mean of total_spent) của mỗi cụm để xếp hạng
    cluster_spent = customer_data.groupby("cluster")["total_spent"].mean().reset_index()
    # Sắp xếp các cụm theo chi tiêu trung bình tăng dần
    cluster_spent = cluster_spent.sort_values(by="total_spent").reset_index(drop=True)
    
    # Tạo ánh xạ từ mã cụm ngẫu nhiên của K-Means sang nhãn nghiệp vụ F&B thực tế
    cluster_names = {}
    
    if k == 2:
        # Xếp hạng chi tiêu: cụm 0 (thấp nhất) -> cụm 1 (cao nhất)
        cluster_names[cluster_spent.loc[0, "cluster"]] = "👤 Khách bình thường"
        cluster_names[cluster_spent.loc[1, "cluster"]] = "🔥 Khách VIP"
    elif k == 3:
        cluster_names[cluster_spent.loc[0, "cluster"]] = "🥦 Khách tiết kiệm"
        cluster_names[cluster_spent.loc[1, "cluster"]] = "👤 Khách tiêu chuẩn"
        cluster_names[cluster_spent.loc[2, "cluster"]] = "🔥 Khách VIP"
    elif k == 4:
        cluster_names[cluster_spent.loc[0, "cluster"]] = "🥦 Khách tiết kiệm"
        cluster_names[cluster_spent.loc[1, "cluster"]] = "👤 Khách vãng lai"
        cluster_names[cluster_spent.loc[2, "cluster"]] = "⭐ Khách thân thiết"
        cluster_names[cluster_spent.loc[3, "cluster"]] = "🔥 Khách VIP"
    else:
        # Với k lớn hơn, tự động gán nhãn theo thứ tự chi tiêu tăng dần
        for rank in range(k):
            orig_cluster = cluster_spent.loc[rank, "cluster"]
            avg_spent = cluster_spent.loc[rank, "total_spent"]
            cluster_names[orig_cluster] = f"Nhóm {rank + 1} (Chi tiêu TB: {avg_spent:,.0f}đ)"

    # Ánh xạ nhãn động vào dataframe
    customer_data["cluster_name"] = customer_data["cluster"].map(cluster_names)
    
    # Để giữ tính tương thích ngược với app.py, gán customer_type tương tự cluster_name
    customer_data["customer_type"] = customer_data["cluster_name"]

    return customer_data