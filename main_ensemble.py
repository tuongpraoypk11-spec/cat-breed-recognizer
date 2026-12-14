"""Backend GHÉP: mô hình tự huấn luyện + CLIP (offline, không cần API key).

Đặt file này cùng thư mục với cat_model.pt và classes.json.

Cài thêm (một lần):
    python -m pip install transformers
Chạy:
    python main_ensemble.py
Lần chạy đầu sẽ tải mô hình CLIP (~600MB, cần mạng một lần), các lần sau chạy offline.
"""
import collections
import json
import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from torchvision import transforms as T
from transformers import CLIPModel, CLIPProcessor

HERE = Path(__file__).parent
MAX_FRAMES = 6
MAX_UPLOAD_MB = 50

CLIP_NAME = "openai/clip-vit-base-patch16"   # đổi sang "openai/clip-vit-large-patch14" nếu muốn chính xác hơn (nặng hơn)
W_TRAINED = 0.5          # trọng số mô hình tự huấn luyện
W_CLIP = 0.5             # trọng số CLIP (hai số cộng lại = 1)
USE_EXTRA_BREEDS = True  # cho CLIP nhận thêm các giống mà mô hình tự huấn luyện chưa học
CAT_MIN = 0.5            # dưới mức này coi như ảnh không có mèo
CONFIDENT = 0.45         # từ mức này trở lên và hai mô hình đồng ý: kết luận chắc chắn
MIN_MARGIN = 0.12        # chênh lệch tối thiểu giữa giống #1 và #2
DOMESTIC_CLASS = "Domestic Mixed"

# Các giống CLIP biết nhưng bộ dữ liệu huấn luyện không có
EXTRA_BREEDS = [
    "British Longhair", "Cymric", "LaPerm", "Singapura", "Burmilla", "Chausie", "Toyger",
    "Lykoi", "Khao Manee", "Peterbald", "American Wirehair", "Kurilian Bobtail",
    "Neva Masquerade", "Thai", "Highlander",
]

# Tên dùng khi hỏi CLIP (nếu khác tên lớp trong dữ liệu)
CLIP_NAMES = {
    DOMESTIC_CLASS: "common domestic mixed-breed house",
    "Oriental": "Oriental Shorthair",
    "Sphynx": "Sphynx hairless",
    "Havana": "Havana Brown",
}

VI_NAMES = {
    "Persian": "Mèo Ba Tư", "Siamese": "Mèo Xiêm", "Maine Coon": "Mèo Maine Coon",
    "Bengal": "Mèo Bengal", "Ragdoll": "Mèo Ragdoll", "British Shorthair": "Mèo Anh lông ngắn",
    "British Longhair": "Mèo Anh lông dài", "Sphynx": "Mèo không lông",
    "Abyssinian": "Mèo Abyssinian", "Russian Blue": "Mèo Nga xanh", "Birman": "Mèo Birman",
    "American Shorthair": "Mèo Mỹ lông ngắn", "Munchkin": "Mèo chân ngắn",
    "Exotic Shorthair": "Mèo Exotic lông ngắn", "Siberian": "Mèo Siberia", "Burmese": "Mèo Miến Điện",
    "Domestic Mixed": "Mèo nhà / mèo lai (không rõ giống)", "Oriental": "Mèo Oriental",
    "Balinese": "Mèo Balinese", "Chartreux": "Mèo Chartreux", "Korat": "Mèo Korat",
    "Havana": "Mèo Havana", "Himalayan": "Mèo Himalayan", "Scottish Fold": "Mèo tai cụp",
    "Norwegian Forest Cat": "Mèo rừng Na Uy", "Turkish Angora": "Mèo Angora Thổ Nhĩ Kỳ",
    "Turkish Van": "Mèo Van Thổ Nhĩ Kỳ", "Somali": "Mèo Somali", "Ragamuffin": "Mèo Ragamuffin",
    "Cymric": "Mèo Cymric", "LaPerm": "Mèo LaPerm", "Singapura": "Mèo Singapura",
    "Burmilla": "Mèo Burmilla", "Toyger": "Mèo Toyger", "Lykoi": "Mèo Lykoi (mèo sói)",
    "Khao Manee": "Mèo Khao Manee", "Thai": "Mèo Thái", "Tonkinese": "Mèo Tonkinese",
    "Manx": "Mèo Manx (cụt đuôi)", "Snowshoe": "Mèo Snowshoe",
}

device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- Mô hình tự huấn luyện ----------
meta = json.load(open(HERE / "classes.json", encoding="utf-8"))
if isinstance(meta, list):
    classes, arch = meta, "efficientnet_b0"
else:
    classes, arch = meta["classes"], meta["arch"]
trained = timm.create_model(arch, pretrained=False, num_classes=len(classes))
trained.load_state_dict(torch.load(HERE / "cat_model.pt", map_location=device))
trained.to(device).eval()
tf = T.Compose([
    T.Resize(256), T.CenterCrop(224), T.ToTensor(),
    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

# ---------- Không gian giống chung ----------
U = list(classes) + ([b for b in EXTRA_BREEDS if b not in classes] if USE_EXTRA_BREEDS else [])

# ---------- CLIP ----------
print(f"Đang nạp CLIP ({CLIP_NAME}) trên {device}...")
clip = CLIPModel.from_pretrained(CLIP_NAME).to(device).eval()
clip_proc = CLIPProcessor.from_pretrained(CLIP_NAME)


def _as_tensor(x):
    if isinstance(x, torch.Tensor):
        return x
    return getattr(x, "pooler_output", x[0])


def _text_features(prompts):
    inputs = clip_proc(text=prompts, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        f = _as_tensor(clip.get_text_features(**inputs))
    return f / f.norm(dim=-1, keepdim=True)


TEMPLATES = ["a photo of a {} cat", "a close-up photo of a {} cat",
             "a {} cat sitting", "a photo of a {} kitten"]
SUBJECTS = ["a photo of a cat", "a photo of a dog", "a photo of a person",
            "a photo of an object, a place or scenery without animals"]


def _build_breed_features():
    feats = []
    for n in U:
        name = CLIP_NAMES.get(n, n)
        f = _text_features([t.format(name) for t in TEMPLATES]).mean(0)
        feats.append(f / f.norm())
    return torch.stack(feats)


BREED_F = _build_breed_features()
SUBJECT_F = _text_features(SUBJECTS)
SCALE = clip.logit_scale.exp().item()
print(f"Sẵn sàng! {len(classes)} giống từ mô hình tự huấn luyện, {len(U)} giống cho CLIP.")

app = FastAPI(title="Cat Breed Recognizer (ensemble)")


def _label(name: str) -> str:
    if name == DOMESTIC_CLASS:
        return VI_NAMES[DOMESTIC_CLASS]
    vi = VI_NAMES.get(name)
    return f"{vi} ({name})" if vi else name


def _frames_from_video(path: str):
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
            continue
        out.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()
    if not out:
        raise HTTPException(400, "Không lấy được khung hình rõ nét từ video")
    return out


def _predict_trained(images):
    x = torch.stack([tf(im) for im in images]).to(device)
    with torch.no_grad():
        p = trained(x).softmax(-1).mean(0).cpu().numpy()
    full = np.zeros(len(U))
    full[:len(classes)] = p
    return full


def _predict_clip(images):
    inputs = clip_proc(images=images, return_tensors="pt").to(device)
    with torch.no_grad():
        f = _as_tensor(clip.get_image_features(**inputs))
    f = f / f.norm(dim=-1, keepdim=True)
    breed_p = (SCALE * f @ BREED_F.T).softmax(-1).mean(0).cpu().numpy()
    cat_p = (SCALE * f @ SUBJECT_F.T).softmax(-1)[:, 0].mean().item()
    return breed_p, cat_p


RATE_LIMIT, RATE_WINDOW = 15, 600   # tối đa 15 lượt / 10 phút / mỗi người dùng
_hits = collections.defaultdict(collections.deque)


def _check_rate(request: Request):
    ip = request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "?")
    now = time.time()
    q = _hits[ip]
    while q and now - q[0] > RATE_WINDOW:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        raise HTTPException(429, "Bạn thử hơi nhiều lần rồi, vui lòng đợi vài phút rồi thử lại.")
    q.append(now)


@app.post("/analyze")
async def analyze(request: Request, file: UploadFile = File(...)):
    _check_rate(request)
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

    p_t = _predict_trained(images)
    p_c, cat_p = _predict_clip(images)

    if cat_p < CAT_MIN:
        return {
            "has_cat": False, "breeds": [], "features": [],
            "explanation": "Không thấy rõ một chú mèo trong ảnh/video này. Hãy thử ảnh gần hơn, rõ nét hơn.",
            "is_likely_mixed": False, "conclusion": "Không phát hiện mèo.", "tips": "",
            "frames_used": len(images),
        }

    p = W_TRAINED * p_t + W_CLIP * p_c
    order = np.argsort(-p)[:3]
    p1, p2 = float(p[order[0]]), float(p[order[1]])
    best = U[order[0]]
    t_best, c_best = U[int(p_t.argmax())], U[int(p_c.argmax())]
    agree = t_best == c_best

    is_domestic = best == DOMESTIC_CLASS
    mixed = is_domestic or (not agree) or p1 < CONFIDENT or (p1 - p2) < MIN_MARGIN

    if is_domestic:
        conclusion = (f"Có vẻ đây là mèo nhà / mèo lai, không mang nét đặc trưng rõ của giống thuần nào. "
                      f"Giống gần nhất tiếp theo: {_label(U[order[1]])}.")
        explanation = "Hai mô hình đều không tìm thấy nét đặc trưng đủ rõ của một giống thuần."
    elif not agree:
        conclusion = (f"Chưa chắc chắn. Hai mô hình nghiêng về hai giống khác nhau; kết quả tổng hợp "
                      f"gần nhất là '{_label(best)}' ({p1:.0%}). Có thể là mèo lai hoặc giống hiếm.")
        explanation = (f"Mô hình tự huấn luyện chọn '{_label(t_best)}', còn CLIP chọn '{_label(c_best)}'. "
                       f"Khi hai mô hình bất đồng, hãy xem cả top-3 thay vì tin riêng giống đầu tiên.")
    elif mixed:
        conclusion = (f"Hai mô hình cùng nghiêng về '{_label(best)}' nhưng độ chắc chắn chưa cao ({p1:.0%}). "
                      f"Có thể là mèo lai.")
        explanation = f"Cả hai mô hình đều chọn '{_label(best)}', nhưng điểm số không vượt trội so với giống kế tiếp."
    else:
        conclusion = f"Nhiều khả năng đây là {_label(best)} (độ tin cậy tổng hợp {p1:.0%})."
        explanation = f"Cả hai mô hình độc lập đều chọn '{_label(best)}', nên kết quả này đáng tin hơn."

    return {
        "has_cat": True,
        "breeds": [{"name": _label(U[i]), "confidence": round(float(p[i]), 3)} for i in order],
        "features": [
            f"Mô hình tự huấn luyện nghiêng về: {_label(t_best)} ({p_t.max():.0%})",
            f"CLIP (kiến thức tổng quát) nghiêng về: {_label(c_best)} ({p_c.max():.0%})",
            f"Số khung hình được phân tích: {len(images)}",
        ],
        "explanation": explanation,
        "is_likely_mixed": bool(mixed),
        "conclusion": conclusion,
        "tips": "",
        "frames_used": len(images),
    }


@app.get("/")
def index():
    """Trang web app giao diện điện thoại (index.html cùng thư mục)."""
    return FileResponse(HERE / "index.html")


@app.get("/health")
def health():
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
