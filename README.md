# Cat Breed Recognizer – Nhận diện giống mèo từ ảnh/video

Ứng dụng web nhận diện giống mèo từ **ảnh hoặc video**, kết hợp một mô hình CNN tự huấn luyện với CLIP (zero-shot) để tăng độ tin cậy và nhận thêm các giống hiếm.

## Tính năng
- Nhận ảnh hoặc video (tối đa 50MB); với video, tự lấy tối đa 6 khung hình và loại bỏ khung hình mờ.
- **Ensemble 2 mô hình**: EfficientNet-B0 tự huấn luyện (`timm`) + CLIP ViT-B/16, trọng số 0.5 / 0.5.
- CLIP bổ sung 15 giống mà bộ dữ liệu huấn luyện không có (Cymric, LaPerm, Singapura, Lykoi, Khao Manee...).
- Phát hiện ảnh không có mèo; cảnh báo "có thể là mèo lai" khi hai mô hình bất đồng hoặc độ chắc chắn thấp.
- Trả về top-3 giống kèm độ tin cậy, tên tiếng Việt, giải thích kết quả.
- Giới hạn 15 lượt / 10 phút cho mỗi người dùng.
- Giao diện web dùng được trên điện thoại.

## Công nghệ
Python, PyTorch, timm, Hugging Face Transformers (CLIP), FastAPI, OpenCV.

## Cách hoạt động
1. Mô hình tự huấn luyện dự đoán xác suất trên `[SỐ_LỚP]` giống.
2. CLIP so khớp ảnh với mô tả văn bản của từng giống (gồm cả giống mở rộng).
3. Hai phân phối xác suất được gộp theo trọng số, lấy top-3.
4. Nếu hai mô hình đồng ý và độ tin cậy ≥ 45% thì kết luận chắc chắn, ngược lại báo khả năng mèo lai.

## Dữ liệu và kết quả
- Bộ dữ liệu: `[TÊN DATASET, SỐ ẢNH, SỐ GIỐNG]`
- Độ chính xác trên tập kiểm tra: `[XX]%`  (điền sau khi bạn kiểm tra lại)

## Cài đặt và chạy
```bash
git clone https://github.com/tuongpraoypk11-spec/cat-breed-recognizer.git
cd cat-breed-recognizer
python -m pip install -r requirements.txt
python main_ensemble.py
```
Mở http://localhost:8000. Lần chạy đầu cần mạng để tải CLIP (~600MB), các lần sau chạy offline.

Thư mục cần có: `main_ensemble.py`, `cat_model.pt`, `classes.json`, `index.html`.

## API
`POST /analyze` (multipart, trường `file`) trả về JSON gồm `has_cat`, `breeds`, `conclusion`, `explanation`, `is_likely_mixed`, `frames_used`.
`GET /health` kiểm tra trạng thái.
