import os
import io
import cv2
import numpy as np
import textwrap
from pathlib import Path
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

# Load environment
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")  
DEEPL_API_KEY = os.getenv("DEEPL_API_KEY")
YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "model/best.pt")
FONT_PATH = os.getenv("FONT_PATH", "fonts/AnimeAce20Bb-K97.ttf")

# OCR controls
OCR_BACKEND = os.getenv("OCR_BACKEND", "manga").lower()       
TEXT_MASK_SOURCE = os.getenv("TEXT_MASK_SOURCE", "vision").lower() 
INPAINT = os.getenv("INPAINT", "1") not in ("0", "false", "False")

# Optional / lazy imports
manga_ocr_model = None
def get_manga_ocr():
    global manga_ocr_model
    if manga_ocr_model is None:
        from manga_ocr import MangaOcr
        manga_ocr_model = MangaOcr()  
    return manga_ocr_model

vision_client = None
def get_vision_client():
    """Builds a Vision client from GOOGLE_APPLICATION_CREDENTIALS in .env (relative OK)."""
    global vision_client
    if vision_client is None:
        from google.cloud import vision
        cred_setting = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "service-account.json")
        cred_path = Path(cred_setting)
        if not cred_path.is_absolute():
            cred_path = (BASE_DIR / cred_setting).resolve()
        if not cred_path.exists():
            raise FileNotFoundError(
                f"Google credentials JSON not found at: {cred_path}\n"
                "Set GOOGLE_APPLICATION_CREDENTIALS in .env to a valid path "
                "(relative to the project folder or absolute)."
            )
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(cred_path)
        vision_client = vision.ImageAnnotatorClient()
    return vision_client

# Model(s)
model = YOLO(YOLO_MODEL_PATH)

# DeepL translate
import requests
def translate_text_deepl(text: str) -> str:
    if not DEEPL_API_KEY:
        raise ValueError("DeepL API key not found.")
    url = "https://api.deepl.com/v2/translate"
    params = {
        "auth_key": DEEPL_API_KEY,
        "text": text,
        "source_lang": "JA",
        "target_lang": "EN",
    }
    r = requests.post(url, data=params)
    if r.status_code != 200:
        raise Exception(f"DeepL API Error: {r.text}")
    return r.json()["translations"][0]["text"]

# Bubble detection (YOLO)
def detect_bubbles(image_path):
    results = model(image_path)[0]
    return [tuple(map(int, box)) for box in results.boxes.xyxy]

# MASK BUILDERS
def build_symbol_mask_with_google(image_np: np.ndarray) -> np.ndarray:
    """
    Use Google Vision DOCUMENT_TEXT_DETECTION to get SYMBOL-level polygons.
    Returns a binary mask where text pixels ==255.
    """
    from google.cloud import vision as gvision
    client = get_vision_client()

    ok, encoded = cv2.imencode(".jpg", image_np)
    if not ok:
        return np.zeros(image_np.shape[:2], np.uint8)
    image = gvision.Image(content=encoded.tobytes())
    ctx = gvision.ImageContext(language_hints=["ja", "en"])

    resp = client.document_text_detection(image=image, image_context=ctx)
    if resp.error.message:
        raise Exception(f"Google OCR API error: {resp.error.message}")

    h, w = image_np.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    # Walk symbols -> tighter than words
    for page in resp.full_text_annotation.pages:
        for block in page.blocks:
            for para in block.paragraphs:
                for word in para.words:
                    for symbol in word.symbols:
                        if not symbol.bounding_box or not symbol.bounding_box.vertices:
                            continue
                        pts = []
                        for v in symbol.bounding_box.vertices:
                            x = int(max(0, min(w - 1, (v.x or 0))))
                            y = int(max(0, min(h - 1, (v.y or 0))))
                            pts.append([x, y])
                        if len(pts) >= 3:
                            cv2.fillPoly(mask, [np.asarray(pts, np.int32)], 255)

    # Slight dilation to catch anti-aliased edges
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)
    return mask

def build_text_mask_with_cv(image_np: np.ndarray) -> np.ndarray:
    """
    Pure OpenCV mask builder: targets dark strokes only, keeps bubbles intact.
    Works for vertical/horizontal manga text without any OCR geometry.
    """
    gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)

    # Local contrast helps on screentones
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g = clahe.apply(gray)

    # Invert-binary: text (dark) -> white
    bw = cv2.adaptiveThreshold(
        g, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV,
        31, 7
    )

    # Remove tiny specks
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # Keep only "text-like" components by area/shape
    num, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    mask = np.zeros_like(bw)
    H, W = gray.shape
    page_area = H * W

    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < 12:             
            continue
        if area > 0.03 * page_area: 
            continue
        ar = h / max(1, w)        
        if 0.15 < ar < 8.0:
            mask[labels == i] = 255

    # Gentle dilation to close letter gaps
    mask = cv2.dilate(mask, np.ones((2, 2), np.uint8), iterations=1)
    return mask

def clean_with_mask(image_np: np.ndarray, mask: np.ndarray, inpaint: bool = True) -> np.ndarray:
    if inpaint:
        return cv2.inpaint(image_np, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    cleaned = image_np.copy()
    cleaned[mask > 0] = (255, 255, 255)
    return cleaned

# OCR front-end (text only)
def ocr_text(image_np: np.ndarray, backend: str = OCR_BACKEND) -> str:
    if backend == "manga":
        pil = Image.fromarray(cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB))
        text = get_manga_ocr()(pil)
        return text.strip()
    else:
        # Google full text
        from google.cloud import vision as gvision
        client = get_vision_client()
        ok, encoded = cv2.imencode(".jpg", image_np)
        if not ok:
            return ""
        image = gvision.Image(content=encoded.tobytes())
        ctx = gvision.ImageContext(language_hints=["ja", "en"])
        resp = client.text_detection(image=image, image_context=ctx)
        if resp.error.message:
            raise Exception(f"Google OCR API error: {resp.error.message}")
        anns = resp.text_annotations
        return (anns[0].description.strip() if anns else "")

# Text drawing
def draw_translated_text(image_cv, text, box, font_path):
    x1, y1, x2, y2 = box
    bubble_w = max(1, int((x2 - x1) * 0.7))
    bubble_h = max(1, int((y2 - y1) * 0.7))
    off_x = int(((x2 - x1) - bubble_w) / 2)
    off_y = int(((y2 - y1) - bubble_h) / 2)

    pil_img = Image.fromarray(cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    best = None
    for size in range(48, 9, -1):
        font = ImageFont.truetype(font_path, size)
        line_gap = int(size * 1.25)

        for wrap in range(10, 40):
            lines = textwrap.wrap(text, width=wrap)
            if not lines:
                continue
            total_h = len(lines) * line_gap
            max_w = max(draw.textlength(s, font=font) for s in lines)
            if total_h <= bubble_h and max_w <= bubble_w:
                best = (font, lines, line_gap, total_h)
                break
        if best:
            break

    if not best:
        return image_cv

    font, lines, line_gap, total_h = best
    y = y1 + off_y + (bubble_h - total_h) // 2
    for line in lines:
        lw = draw.textlength(line, font=font)
        x = x1 + off_x + (bubble_w - lw) // 2
        draw.text((x, y), line, font=font, fill=(0, 0, 0))
        y += line_gap

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

# Main pipeline
def run_autoscan_pipeline(input_path, output_path, progress_data=None):
    logs = []

    files = [f for f in os.listdir(input_path) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    files.sort()
    if not files:
        raise ValueError(f"No valid image files found in {input_path}")

    for idx, name in enumerate(files):
        try:
            img_path = os.path.join(input_path, name)
            image = cv2.imread(img_path)
            if image is None:
                logs.append(f"[ERROR] Failed to read image: {img_path}")
                continue

            H, W = image.shape[:2]
            logs.append(f"[INFO] OCR backend: {OCR_BACKEND}")
            logs.append(f"[INFO] Mask source: {TEXT_MASK_SOURCE}")

            if progress_data:
                progress_data["step"] = f"Processing {name}"
                progress_data["percent"] = int(100 * (idx + 1) / len(files))

            logs.append("[INFO] Detecting speech bubbles...")
            boxes = detect_bubbles(img_path)
            logs.append(f"[INFO] Detected {len(boxes)} bubbles")
            if not boxes:
                logs.append("[WARNING] No bubbles detected.")
                cv2.imwrite(os.path.join(output_path, name), image)
                continue

            for i, (x1, y1, x2, y2) in enumerate(boxes):
                logs.append(f"[INFO] Bubble #{i+1} -> {(x1, y1, x2, y2)}")

                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(W, x2), min(H, y2)
                if x2 <= x1 or y2 <= y1:
                    continue

                crop = image[y1:y2, x1:x2]

                # --- Build mask (character-level), independent of text backend ---
                try:
                    if TEXT_MASK_SOURCE == "vision":
                        mask = build_symbol_mask_with_google(crop)
                    else:
                        mask = build_text_mask_with_cv(crop)
                except Exception as e:
                    logs.append(f"  [ERROR] Mask build failed: {e}")
                    mask = np.zeros(crop.shape[:2], np.uint8)

                # --- Clean original text pixels only ---
                cleaned_crop = clean_with_mask(crop, mask, inpaint=INPAINT)

                # --- OCR text with selected backend ---
                try:
                    original_text = ocr_text(crop, backend=OCR_BACKEND)
                    logs.append(f"  [OCR] {original_text.strip()[:100]}")
                except Exception as e:
                    logs.append(f"  [ERROR] OCR failed: {e}")
                    image[y1:y2, x1:x2] = cleaned_crop
                    continue

                # --- Translate ---
                try:
                    translated = translate_text_deepl(original_text or "")
                    logs.append(f"  [TL] {translated.strip()[:100]}")
                except Exception as e:
                    logs.append(f"  [ERROR] Translation failed: {e}")
                    image[y1:y2, x1:x2] = cleaned_crop
                    continue

                # --- Draw translation ---
                try:
                    final_crop = draw_translated_text(cleaned_crop, translated, (0, 0, x2 - x1, y2 - y1), FONT_PATH)
                    image[y1:y2, x1:x2] = final_crop
                except Exception as e:
                    logs.append(f"  [ERROR] Draw failed: {e}")
                    image[y1:y2, x1:x2] = cleaned_crop

            out_path = os.path.join(output_path, name)
            cv2.imwrite(out_path, image)
            logs.append(f"[SUCCESS] Saved: {out_path}")

        except Exception as e:
            logs.append(f"[FATAL] {name}: {e}")

    if progress_data:
        progress_data["step"] = "Done!"
        progress_data["percent"] = 100

    for line in logs:
        print(line)
    return logs
