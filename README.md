# KFC AI Recommendation & Customer Analytics Platform 🍗📊

Hệ thống AI Hỗ trợ Quản lý ra Quyết định dựa trên Khai phá Dữ liệu hành vi Khách hàng tại chuỗi cửa hàng KFC Việt Nam. Ứng dụng được phát triển trên nền tảng **Streamlit (Python)**, tích hợp các thuật toán Học máy và Khai phá dữ liệu thực tế giúp tối ưu doanh thu (AOV) và nâng cao trải nghiệm khách hàng (CSAT/NPS).

---

## 🚀 Tính Năng Chính

Ứng dụng bao gồm 4 phân hệ chính (tương ứng với 4 Tab trong giao diện Streamlit):

### 1. 🛒 Gợi ý giỏ hàng (Upsell & Cross-sell)
*   Sử dụng luật kết hợp từ thuật toán **FP-Growth** (được nâng cấp từ Apriori để tăng tốc độ chạy và tiết kiệm RAM).
*   Đưa ra các gợi ý món ăn bán kèm thông minh (Món phụ, Nước ngọt) khi nhân viên thu ngân nhập hóa đơn của khách tại quầy hoặc trên ứng dụng.
*   Áp dụng các **Business Rules** thực tế của KFC:
    *   Đã chọn món chính -> Không gợi ý món chính khác.
    *   Đã chọn món phụ/nước ngọt -> Không gợi ý lặp lại nhóm đó.
    *   Ưu tiên gợi ý nước ngọt/món phụ dựa trên số lượng người ăn (Party Size).
    *   Áp dụng chính sách ưu đãi giảm 5% cho sản phẩm đề xuất để tăng tỷ lệ chốt đơn.

### 2. 🏪 Khai phá Combo Bán chạy (Menu Engineering)
*   Quét toàn bộ lịch sử đơn hàng để tìm ra các tổ hợp sản phẩm chuẩn (gồm **1 Món chính + 1 Món phụ + 1 Nước ngọt**) có tần suất xuất hiện cùng nhau cao nhất.
*   Đề xuất các tổ hợp này thành Combo Menu cố định (ví dụ: Combo 1 người, Combo 2 người) với mức chiết khấu 10% để kích thích quyết định mua hàng nhanh của người dùng.

### 3. 👥 Phân cụm Khách hàng (Customer Segmentation)
*   Sử dụng thuật toán **K-Means Clustering** để gom nhóm khách hàng dựa trên:
    *   *Tần suất mua hàng (Frequency)*
    *   *Tổng chi tiêu (Monetary)*
    *   *Giá trị đơn hàng trung bình (Average Order Value - AOV)*
*   **Gán nhãn động (Dynamic Labeling):** Tự động phân loại khách hàng thành các nhóm: *Khách VIP*, *Khách tiêu chuẩn*, *Khách tiết kiệm*, *Khách vãng lai* tùy thuộc vào tham số $K$ cấu hình.
*   Trực quan hóa không gian phân cụm qua biểu đồ phân tán (Scatter Plot) và đưa ra các đề xuất chiến dịch marketing cá nhân hóa tương ứng cho từng nhóm đối tượng.

### 4. 💬 Đánh giá & Phân tích Cảm xúc (NLP Tiếng Việt)
*   Sử dụng mô hình học máy **TF-IDF Vectorizer + Logistic Regression** để dự đoán cảm xúc (Tích cực / Tiêu cực) của phản hồi khách hàng.
*   **Tiền xử lý tiếng Việt chuyên sâu:** Loại bỏ ký tự đặc biệt, chuẩn hóa *Teencode/Viết tắt* phổ biến (ví dụ: `ko` -> `không`, `nv` -> `nhân viên`, `ship` -> `giao hàng`) và loại bỏ Stopwords tiếng Việt.
*   **Bản đồ cảnh báo Pain Points:** Tự động thống kê các từ khóa tiêu cực xuất hiện nhiều nhất (ví dụ: "chờ lâu", "nguội ngắt", "thái độ tệ") để giúp cấp quản lý phát hiện nhanh vấn đề vận hành tại các chi nhánh.

---

## 🛠️ Công Nghệ Sử Dụng

*   **Ngôn ngữ:** Python 3.10+
*   **Giao diện:** Streamlit (được tùy biến CSS theo nhận diện thương hiệu KFC Premium)
*   **Khoa học dữ liệu & Học máy:** 
    *   `pandas` (Xử lý và làm sạch dữ liệu giao dịch)
    *   `scikit-learn` (Phân cụm K-Means, Phân loại cảm xúc Logistic Regression, TF-IDF)
    *   `mlxtend` (Thuật toán khai phá luật kết hợp FP-Growth)
    *   `matplotlib` (Vẽ biểu đồ phân cụm và biểu đồ từ khóa tiêu cực)
*   **Xử lý dữ liệu Excel:** `openpyxl`

---

## 📁 Cấu Trúc Thư Mục Dự Án

```text
Phan_tich_du_lieu_KFC/
│
├── khaiphadulieu-demo/       # Thư mục chứa mã nguồn chính của ứng dụng
│   ├── data/                 # Chứa dữ liệu đầu vào và dữ liệu sau làm sạch
│   │   ├── kfc_dataset.csv   # Dữ liệu giao dịch gốc
│   │   ├── kfc_cleaned.csv   # Dữ liệu giao dịch đã làm sạch
│   │   └── kfc_reviews.csv   # Dữ liệu phản hồi khách hàng để huấn luyện NLP
│   │
│   ├── image/                # Chứa logo KFC và ảnh món ăn hiển thị trên Menu
│   │
│   ├── app.py                # Mã nguồn chính chạy giao diện Streamlit Dashboard
│   ├── data_cleaning.py      # Module làm sạch dữ liệu, tích hợp tệp Excel mới
│   ├── dataset_generator.py  # Script tạo dữ liệu giả lập (giao dịch & review)
│   ├── apriori_model.py      # Module khai phá luật kết hợp (FP-Growth) & Recommendation
│   ├── kmeans_model.py       # Module phân cụm khách hàng (K-Means)
│   └── sentiment_model.py    # Module xử lý NLP và phân tích cảm xúc phản hồi
│
├── .gitignore                # Chỉ định các tệp/thư mục Git bỏ qua (như .venv)
├── requirements.txt          # Danh sách các thư viện cần cài đặt
└── README.md                 # Tài liệu hướng dẫn sử dụng dự án
```

---

## 🚀 Hướng Dẫn Cài Đặt & Chạy Ứng Dụng

### Bước 1: Clone dự án từ GitHub
Chạy lệnh sau trong Terminal/Command Prompt:
```bash
git clone https://github.com/Nhan-create/Phan_tich_du_lieu_KFC.git
cd Phan_tich_du_lieu_KFC
```

### Bước 2: Tạo môi trường ảo (Virtual Environment)
*Trên Windows:*
```bash
python -m venv .venv
.venv\Scripts\activate
```

*Trên macOS/Linux:*
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Bước 3: Cài đặt các thư viện phụ thuộc
```bash
pip install -r requirements.txt
```

### Bước 4: Chạy ứng dụng Streamlit
```bash
streamlit run khaiphadulieu-demo/app.py
```
Sau khi chạy lệnh trên, trình duyệt sẽ tự động mở trang dashboard tại địa chỉ mặc định: `http://localhost:8501`.

---

## 📊 Tạo mới dữ liệu kiểm thử (Optional)
Nếu muốn khởi tạo lại dữ liệu giao dịch mẫu và review mới, hãy chạy script:
```bash
python khaiphadulieu-demo/dataset_generator.py
```
Script này sẽ ghi đè các tệp dữ liệu ngẫu nhiên mới vào thư mục `khaiphadulieu-demo/data/`.
