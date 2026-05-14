# 🛡️ Fake News Detection System

Hệ thống phát hiện tin giả kết hợp giữa Machine Learning truyền thống (Logistic Regression) và Deep Learning (DistilBERT).

## 📂 Cấu trúc Project

- **ModelTrainColab/**: Chứa Notebook để huấn luyện mô hình trên Google Colab.
- **app.py**: Ứng dụng Flask chính (Chạy tại đây).
- **models/**: Nơi chứa các file model đã huấn luyện.
- **static/ & templates/**: Giao diện người dùng.
- **Data Test/**: Dữ liệu mẫu dùng để kiểm thử.

## 🚀 Hướng dẫn triển khai

### Bước 1: Huấn luyện mô hình (Google Colab)
1. Mở file `ModelTrainColab/fake_news_training.ipynb` trên Google Colab.
2. Upload 2 file `Fake.csv` và `True.csv` khi được yêu cầu.
3. Chạy toàn bộ các Cell để huấn luyện.
4. Tải file `fakenews_models.zip` về máy sau khi kết thúc.

### Bước 2: Setup Web App
1. Giải nén file models đã tải về vào thư mục `models/`.
2. Cài đặt thư viện:
   ```bash
   pip install -r requirements.txt
   ```
3. Chạy ứng dụng:
   ```bash
   python app.py
   ```
4. Truy cập `http://localhost:5000` để trải nghiệm.

---
**Tác giả:** Cuong Le
