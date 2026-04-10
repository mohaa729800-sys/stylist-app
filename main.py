import io
import os
import zipfile
from datetime import datetime

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from huggingface_hub import InferenceClient
from PIL import Image

# 옷으로 분류되는 레이블
CLOTHING_LABELS = {"Upper-clothes", "Skirt", "Pants", "Dress", "Belt", "Scarf"}

HF_TOKEN = os.environ.get("HF_TOKEN", "")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def extract_clothing(image: Image.Image) -> Image.Image:
    """HuggingFace API를 이용해 옷 영역만 남기고 배경·얼굴·신체를 투명하게 만든다."""
    image = image.convert("RGB")

    img_buf = io.BytesIO()
    image.save(img_buf, format="JPEG", quality=90)
    img_buf.seek(0)

    client = InferenceClient(token=HF_TOKEN)
    segments = client.image_segmentation(
        img_buf.read(),
        model="mattmdjaga/segformer_b2_clothes"
    )

    w, h = image.size
    combined_mask = np.zeros((h, w), dtype=np.uint8)
    for seg in segments:
        if seg["label"] in CLOTHING_LABELS:
            mask_arr = np.array(seg["mask"].convert("L"))
            combined_mask = np.maximum(combined_mask, mask_arr)

    rgba = image.convert("RGBA")
    arr = np.array(rgba)
    arr[:, :, 3] = combined_mask
    result = Image.fromarray(arr)

    bbox = result.getbbox()
    if bbox:
        pad = 20
        bbox = (
            max(0, bbox[0] - pad),
            max(0, bbox[1] - pad),
            min(w, bbox[2] + pad),
            min(h, bbox[3] + pad),
        )
        result = result.crop(bbox)

    return result


@app.post("/process")
async def process_images(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="파일이 없습니다.")
    if not HF_TOKEN:
        raise HTTPException(status_code=500, detail="HF_TOKEN 환경변수가 설정되지 않았습니다.")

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


app.mount("/", StaticFiles(directory="static", html=True), name="static")
