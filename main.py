import io
import os
import zipfile
from contextlib import asynccontextmanager
from datetime import datetime

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor

# ── 옷으로 분류되는 레이블 (segformer_b2_clothes 모델 기준) ──────────────────
# 4: Upper-clothes  5: Skirt  6: Pants  7: Dress  8: Belt  17: Scarf
CLOTHING_LABELS = {4, 5, 6, 7, 8, 17}

# 모델 컨테이너 (앱 전체에서 공유)
_model: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("AI 모델 로딩 중... (최초 1회, 약 1~2분 소요)")
    _model["processor"] = SegformerImageProcessor.from_pretrained(
        "mattmdjaga/segformer_b2_clothes"
    )
    _model["net"] = AutoModelForSemanticSegmentation.from_pretrained(
        "mattmdjaga/segformer_b2_clothes"
    )
    _model["net"].eval()
    print("모델 로딩 완료!")
    yield
    _model.clear()


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── 핵심 처리 함수 ──────────────────────────────────────────────────────────
def extract_clothing(image: Image.Image) -> Image.Image:
    """이미지에서 옷 영역만 남기고 배경·얼굴·신체를 투명하게 만든다."""
    image = image.convert("RGB")

    # 큰 이미지는 1024px 이내로 축소 (속도 향상)
    MAX = 1024
    orig_w, orig_h = image.size
    if max(orig_w, orig_h) > MAX:
        ratio = MAX / max(orig_w, orig_h)
        proc_img = image.resize(
            (int(orig_w * ratio), int(orig_h * ratio)), Image.LANCZOS
        )
    else:
        proc_img = image

    processor = _model["processor"]
    net = _model["net"]

    inputs = processor(images=proc_img, return_tensors="pt")
    with torch.no_grad():
        outputs = net(**inputs)

    # 원본 크기로 업샘플링
    logits = outputs.logits.cpu()
    upsampled = torch.nn.functional.interpolate(
        logits,
        size=(orig_h, orig_w),
        mode="bilinear",
        align_corners=False,
    )
    seg = upsampled.argmax(dim=1)[0].numpy()

    # 옷 레이블 마스크 생성
    mask = np.zeros_like(seg, dtype=np.uint8)
    for label in CLOTHING_LABELS:
        mask[seg == label] = 255

    # 원본 이미지에 알파 채널 적용
    rgba = image.convert("RGBA")
    arr = np.array(rgba)
    arr[:, :, 3] = mask
    result = Image.fromarray(arr)

    # 옷 영역 바운딩박스로 크롭 (여백 20px 추가)
    bbox = result.getbbox()
    if bbox:
        pad = 20
        bbox = (
            max(0, bbox[0] - pad),
            max(0, bbox[1] - pad),
            min(orig_w, bbox[2] + pad),
            min(orig_h, bbox[3] + pad),
        )
        result = result.crop(bbox)

    return result


# ── API 엔드포인트 ──────────────────────────────────────────────────────────
@app.post("/process")
async def process_images(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="파일이 없습니다.")

    date_str = datetime.now().strftime("%Y-%m-%d")
    zip_buf = io.BytesIO()
    processed_count = 0

    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in files:
            if not file.content_type or not file.content_type.startswith("image/"):
                continue
            try:
                contents = await file.read()
                image = Image.open(io.BytesIO(contents))
                result = extract_clothing(image)

                out_buf = io.BytesIO()
                result.save(out_buf, format="PNG")
                out_buf.seek(0)

                base = os.path.splitext(file.filename)[0]
                zf.writestr(f"{date_str}/{base}_clothes.png", out_buf.read())
                processed_count += 1
            except Exception as e:
                print(f"[오류] {file.filename}: {e}")
                continue

    if processed_count == 0:
        raise HTTPException(status_code=422, detail="처리 가능한 이미지가 없습니다.")

    zip_buf.seek(0)
    filename = f"clothes_{date_str}.zip"
    return Response(
        content=zip_buf.read(),
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


# 정적 파일 (프론트엔드) 서빙
app.mount("/", StaticFiles(directory="static", html=True), name="static")
