import base64
import io
import os
import zipfile
from datetime import datetime

import numpy as np
import requests
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

CLOTHING_LABELS = {"Upper-clothes", "Skirt", "Pants", "Dress", "Belt", "Scarf"}
HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_API_URL = "https://api-inference.huggingface.co/models/mattmdjaga/segformer_b2_clothes"

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def extract_clothing(image: Image.Image) -> Image.Image:
    image = image.convert("RGB")

    img_buf = io.BytesIO()
    image.save(img_buf, format="JPEG", quality=90)
    img_buf.seek(0)

    headers = {"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "image/jpeg"}
    resp = requests.post(HF_API_URL, headers=headers, data=img_buf.read(), timeout=60)
    resp.raise_for_status()
    segments = resp.json()

    w, h = image.size
    combined_mask = np.zeros((h, w), dtype=np.uint8)
    for seg in segments:
        if seg.get("label") in CLOTHING_LABELS:
            mask_bytes = base64.b64decode(seg["mask"])
            mask_img = Image.open(io.BytesIO(mask_bytes)).convert("L")
            mask_arr = np.array(mask_img)
            if mask_arr.shape != (h, w):
                mask_img = mask_img.resize((w, h), Image.NEAREST)
                mask_arr = np.array(mask_img)
            combined_mask = np.maximum(combined_mask, mask_arr)

    rgba = image.convert("RGBA")
    arr = np.array(rgba)
    arr[:, :, 3] = combined_mask
    result = Image.fromarray(arr)

    bbox = result.getbbox()
    if bbox:
        pad = 20
        bbox = (max(0, bbox[0]-pad), max(0, bbox[1]-pad), min(w, bbox[2]+pad), min(h, bbox[3]+pad))
        result = result.crop(bbox)
    return result


@app.post("/process")
async def process_images(files: list[UploadFile] = File(...)):
    if not HF_TOKEN:
        raise HTTPException(status_code=500, detail="HF_TOKEN이 설정되지 않았습니다.")

    date_str = datetime.now().strftime("%Y-%m-%d")
    zip_buf = io.BytesIO()
    processed_count = 0
    last_error = ""

    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in files:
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
                last_error = str(e)
                continue

    if processed_count == 0:
        raise HTTPException(status_code=422, detail=f"처리 실패: {last_error}")

    zip_buf.seek(0)
    return Response(
        content=zip_buf.read(),
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename=clothes_{date_str}.zip"},
    )


app.mount("/", StaticFiles(directory="static", html=True), name="static")
