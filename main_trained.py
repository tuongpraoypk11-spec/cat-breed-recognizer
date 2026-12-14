"""Backend dùng MÔ HÌNH TỰ HUẤN LUYỆN (offline, không cần API key).

Cần đặt cạnh file này 2 file tải từ Colab: cat_model.pt và classes.json

Cài đặt:
    python -m pip install torch torchvision timm pillow fastapi uvicorn python-multipart opencv-python-headless numpy
Chạy:
    python main_trained.py
"""
import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from torchvision import transforms as T

HERE = Path(__file__).parent
MAX_FRAMES = 6
MAX_UPLOAD_MB = 50

# Ngưỡng (điều chỉnh sau khi thử với ảnh thật của bạn)
MIN_CONF_TO_ACCEPT = 0.15   # dưới mức này: coi như không nhận diện được
CONFIDENT = 0.50            # từ mức này trở lên: kết luận chắc chắn
MIN_MARGIN = 0.15           # chênh lệch giữa giống #1 và #2 tối thiểu
DOMESTIC_CLASS = "Domestic Mixed"   # lớp "mèo nhà / lai" của notebook v2

# Tên tiếng Việt cho một số giống phổ biến (giống nào không có sẽ hiện tên gốc)
VI_NAMES = {
    "Persian": "Mèo Ba Tư", "Siamese": "Mèo Xiêm", "Maine Coon": "Mèo Maine Coon",
    "Bengal": "Mèo Bengal", "Ragdoll": "Mèo Ragdoll", "British Shorthair": "Mèo Anh lông ngắn",
    "Sphynx": "Mèo không lông", "Abyssinian": "Mèo Abyssinian", "Russian Blue": "Mèo Nga xanh",
    "Birman": "Mèo Birman", "American Shorthair": "Mèo Mỹ lông ngắn", "Munchkin": "Mèo chân ngắn",
    "Exotic Shorthair": "Mèo Exotic lông ngắn", "Siberian": "Mèo Siberia", "Burmese": "Mèo Miến Điện",
    "Domestic Short Hair": "Mèo ta / mèo nhà lông ngắn", "Domestic Long Hair": "Mèo nhà lông dài",
    "Domestic Medium Hair": "Mèo nhà lông vừa", "Tabby": "Mèo vằn (tabby)",
    "Domestic Mixed": "Mèo nhà / mèo lai (không rõ giống)", "Oriental": "Mèo Oriental",
    "Sphynx": "Mèo không lông", "Sphynx - Hairless Cat": "Mèo không lông",
    "Balinese": "Mèo Balinese", "Chartreux": "Mèo Chartreux", "Korat": "Mèo Korat",
    "Havana": "Mèo Havana", "Himalayan": "Mèo Himalayan", "Scottish Fold": "Mèo tai cụp",
    "Norwegian Forest Cat": "Mèo rừng Na Uy", "Turkish Angora": "Mèo Angora Thổ Nhĩ Kỳ",
    "Turkish Van": "Mèo Van Thổ Nhĩ Kỳ", "Somali": "Mèo Somali", "Ragamuffin": "Mèo Ragamuffin",
}

meta = json.load(open(HERE / "classes.json", encoding="utf-8"))
if isinstance(meta, list):      # định dạng cũ (notebook v1)
    classes, arch = meta, "efficientnet_b0"
else:                           # định dạng mới (notebook v2)
    classes, arch = meta["classes"], meta["arch"]
device = "cuda" if torch.cuda.is_available() else "cpu"
model = timm.create_model(arch, pretrained=False, num_classes=len(classes))
model.load_state_dict(torch.load(HERE / "cat_model.pt", map_location=device))
model.to(device).eval()

tf = T.Compose([
    T.Resize(256), T.CenterCrop(224), T.ToTensor(),
    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])
print(f"Đã nạp mô hình với {len(classes)} giống trên {device}")

app = FastAPI(title="Cat Breed Recognizer (trained)")


def _label(name: str) -> str:
    vi = VI_NAMES.get(name)
    return f"{vi} ({name})" if vi else name


def _frames_from_video(path: str) -> list[Image.Image]:
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise HTTPException(400, "Không đọc được video")
    n = min(MAX_FRAMES, total)
    out = []
    for i in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i * total / n + total / (2 * n)))
        ok, frame = cap.read()
        if not ok:
            continue
        if cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() < 20:
            continue  # bỏ khung mờ
        out.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()
    if not out:
        raise HTTPException(400, "Không lấy được khung hình rõ nét từ video")
    return out


def _predict(images: list[Image.Image]) -> list[float]:
    x = torch.stack([tf(im) for im in images]).to(device)
    with torch.no_grad():
        p = model(x).softmax(-1).mean(0)  # trung bình xác suất qua các khung hình
    return p.cpu().tolist()


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File quá lớn (tối đa {MAX_UPLOAD_MB}MB)")

    name = (file.filename or "").lower()
    is_video = (file.content_type or "").startswith("video/") or name.endswith((".mp4", ".mov", ".avi", ".mkv"))

    if is_video:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        try:
            images = _frames_from_video(tmp_path)
        finally:
            os.remove(tmp_path)
    else:
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(400, "File không phải ảnh hợp lệ")
        images = [Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))]

    probs = _predict(images)
    order = sorted(range(len(classes)), key=lambda i: probs[i], reverse=True)[:3]
    p1, p2 = probs[order[0]], probs[order[1]]
    best = _label(classes[order[0]])

    if p1 < MIN_CONF_TO_ACCEPT:
        return {
            "has_cat": False, "breeds": [], "features": [],
            "explanation": "Mô hình không nhận ra được giống mèo nào một cách đáng tin. "
                           "Có thể ảnh không có mèo, mèo quá nhỏ/bị che, hoặc ảnh quá mờ.",
            "is_likely_mixed": False, "conclusion": "Chưa nhận diện được.", "tips": "",
            "frames_used": len(images),
        }

    is_domestic = classes[order[0]] == DOMESTIC_CLASS
    mixed = is_domestic or p1 < CONFIDENT or (p1 - p2) < MIN_MARGIN
    if is_domestic:
        conclusion = (f"Có vẻ đây là mèo nhà / mèo lai ({p1:.0%}), không mang nét đặc trưng "
                      f"rõ ràng của một giống thuần nào. Giống gần nhất tiếp theo: "
                      f"{_label(classes[order[1]])} ({p2:.0%}).")
    elif mixed:
        conclusion = (f"Chưa chắc chắn. Bé mèo có nét giống '{best}' nhất ({p1:.0%}), "
                      f"nhưng có thể là mèo lai hoặc mèo nhà không thuần giống.")
    else:
        conclusion = f"Nhiều khả năng đây là {best} (độ tin cậy {p1:.0%})."

    return {
        "has_cat": True,
        "breeds": [{"name": _label(classes[i]), "confidence": round(probs[i], 3)} for i in order],
        "features": [
            f"Giống gần nhất trong dữ liệu đã huấn luyện: {best}",
            f"Số khung hình được phân tích: {len(images)}",
        ],
        "explanation": (f"Mô hình so sánh hình dáng, màu lông và họa tiết trong ảnh với các giống "
                        f"đã học. '{best}' đạt {p1:.0%}, '{_label(classes[order[1]])}' đạt {p2:.0%}."),
        "is_likely_mixed": mixed,
        "conclusion": conclusion,
        "tips": "",
        "frames_used": len(images),
    }


@app.get("/health")
def health():
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)