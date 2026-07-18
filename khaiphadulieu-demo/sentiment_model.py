import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ==========================================
# 1. TỪ ĐIỂN CHUẨN HÓA TEENCODE & STOPWORDS
# ==========================================

TEENCODE_DICT = {
    "ko": "không",
    "k": "không",
    "khg": "không",
    "kg": "không",
    "oke": "tốt",
    "ok": "tốt",
    "nv": "nhân viên",
    "shop": "cửa hàng",
    "qán": "quán",
    "wa": "quá",
    "qa": "quá",
    "vđ": "rất nhiều",
    "vc": "rất nhiều",
    "đc": "được",
    "dc": "được",
    "mn": "mọi người",
    "ib": "nhắn tin",
    "rep": "trả lời",
    "ship": "giao hàng",
    "shipper": "người giao hàng",
    "iu": "yêu",
    "hùi": "hồi",
    "thui": "thôi",
    "vs": "với",
    "gút chóp": "tuyệt vời",
    "tệ": "xấu",
    "bực": "khó chịu"
}

VIETNAMESE_STOPWORDS = {
    "thì", "là", "mà", "cái", "chiếc", "và", "có", "của", "tự", "bị", "được",
    "nha", "á", "ơ", "nhé", "nè", "nhen", "hén", "ta", "tôi", "anh", "chị", "em", "nó"
}

def clean_text(text):
    """
    Hàm làm sạch và chuẩn hóa văn bản tiếng Việt:
    - Chuyển chữ thường
    - Loại bỏ ký tự đặc biệt, dấu câu, emoji (giữ lại khoảng trắng và dấu chữ Việt)
    - Chuẩn hóa teencode
    - Xóa khoảng trắng thừa
    """
    if not isinstance(text, str):
        return ""
        
    text = text.lower()
    
    # Loại bỏ link, email nếu có
    text = re.sub(r'http\S+|www\S+|mailto:\S+', '', text)
    
    # Giữ lại chữ cái tiếng Việt, số, và khoảng trắng
    # Loại bỏ emoji và hầu hết các ký tự đặc biệt
    text = re.sub(r'[^a-z0-9A-Z_àáảãạâầấẩẫậăằắẳẵặèéẻẽẹêềếểễệđìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ\s]', ' ', text)
    
    # Tách từ để xử lý teencode
    words = text.split()
    cleaned_words = []
    for word in words:
        # Chuẩn hóa teencode nếu có trong từ điển
        cleaned_word = TEENCODE_DICT.get(word, word)
        cleaned_words.append(cleaned_word)
        
    cleaned_text = " ".join(cleaned_words)
    # Loại bỏ khoảng trắng thừa
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()
    
    return cleaned_text

# ==========================================
# 2. HUẤN LUYỆN MÔ HÌNH (TRAINING)
# ==========================================

def train_sentiment_model(csv_path="data/kfc_reviews.csv"):
    """
    Đọc tệp đánh giá, tiền xử lý và huấn luyện mô hình phân loại cảm xúc.
    """
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        # Fallback tạo dữ liệu mẫu nếu file không tồn tại
        print(f"Warning: File {csv_path} not found. Using fallback sample data.")
        df = pd.DataFrame({
            "review_text": [
                "đồ ăn ngon quá trời, giao hàng nhanh", 
                "gà rán nguội ngắt ăn chán quá, phục vụ tệ",
                "hài lòng tuyệt vời",
                "quá đắt, ăn dở tệ hại, chờ lâu"
            ],
            "sentiment": [1, 0, 1, 0]
        })

    # Tiền xử lý dữ liệu
    df["cleaned_text"] = df["review_text"].apply(clean_text)
    
    # Vector hóa văn bản bằng TF-IDF (sử dụng cả từ đơn và cụm 2 từ để bắt ngữ cảnh phủ định)
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        preprocessor=None,
        tokenizer=None
    )
    
    X = vectorizer.fit_transform(df["cleaned_text"])
    y = df["sentiment"]
    
    # Huấn luyện mô hình Logistic Regression
    model = LogisticRegression(random_state=42, C=1.0)
    model.fit(X, y)
    
    return model, vectorizer

# ==========================================
# 3. DỰ ĐOÁN CẢM XÚC (INFERENCE)
# ==========================================

def predict_sentiment(text, model, vectorizer):
    """
    Dự đoán cảm xúc của một câu đánh giá cụ thể.
    Trả về: Label (Tích cực/Tiêu cực) và Confidence (Độ tự tin %)
    """
    cleaned = clean_text(text)
    if not cleaned:
        return "Trung lập", 50.0
        
    vectorized = vectorizer.transform([cleaned])
    
    prediction = model.predict(vectorized)[0]
    probabilities = model.predict_proba(vectorized)[0]
    
    label = "🔥 Tích cực" if prediction == 1 else "⚠️ Tiêu cực"
    confidence = probabilities[prediction] * 100
    
    return label, round(confidence, 1)

# ==========================================
# 4. TRÍCH XUẤT TỪ KHÓA TIÊU CỰC (PAIN POINTS)
# ==========================================

def get_top_negative_keywords(df_reviews, top_n=10):
    """
    Lọc ra các review tiêu cực, tách các từ/cụm từ phổ biến nhất
    (đã loại bỏ stopword) để tìm ra pain points cụ thể của cửa hàng.
    """
    neg_reviews = df_reviews[df_reviews["sentiment"] == 0]["review_text"]
    
    word_freq = {}
    
    for review in neg_reviews:
        cleaned = clean_text(review)
        words = cleaned.split()
        
        # 1. Tính tần suất từ đơn (Unigram)
        for word in words:
            # Bỏ qua từ quá ngắn, số, và stopwords
            if len(word) > 1 and word not in VIETNAMESE_STOPWORDS and not word.isdigit():
                word_freq[word] = word_freq.get(word, 0) + 1
                
        # 2. Tính tần suất cụm từ đôi (Bigram) để có ý nghĩa rõ ràng hơn (ví dụ: "chờ lâu", "nguội ngắt")
        for i in range(len(words) - 1):
            w1, w2 = words[i], words[i+1]
            if (w1 not in VIETNAMESE_STOPWORDS and w2 not in VIETNAMESE_STOPWORDS 
                and not w1.isdigit() and not w2.isdigit()
                and len(w1) > 1 and len(w2) > 1):
                bigram = f"{w1} {w2}"
                word_freq[bigram] = word_freq.get(bigram, 0) + 2  # Ưu tiên bigram có ý nghĩa rõ ràng hơn

    # Chuyển thành DataFrame và sắp xếp
    df_words = pd.DataFrame(list(word_freq.items()), columns=["Từ khóa", "Tần suất"])
    df_words = df_words.sort_values(by="Tần suất", ascending=False).head(top_n).reset_index(drop=True)
    
    return df_words
