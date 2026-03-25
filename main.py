# =============================================================================
# Image Decoder & OCR API
# =============================================================================
# Ubuntu Installation Commands:
#   sudo apt update && sudo apt install tesseract-ocr -y
#   pip install fastapi uvicorn python-multipart Pillow pytesseract opencv-python-headless
#
# Run:
#   uvicorn soul:app --host 0.0.0.0 --port 8090
# =============================================================================

import io
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, ImageFilter, ImageEnhance, ImageOps
from PIL.ExifTags import TAGS, GPSTAGS
import pytesseract
import numpy as np

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

app = FastAPI(
    title="Image Decoder & OCR API",
    description="Upload images to extract text (OCR) and metadata.",
    version="2.0.0"
)

# Directory for saving decoded data
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def detect_text_regions(image: Image.Image) -> List[Image.Image]:
    """Detect and crop potential text regions (dialogs, UI elements)."""
    regions = []
    width, height = image.size
    
    # Common dialog/popup regions (center of screen) - these get 3x scale
    center_crops = [
        (0.25, 0.2, 0.75, 0.8),   # Medium center (best for dialogs)
        (0.2, 0.15, 0.8, 0.85),   # Large center
        (0.3, 0.25, 0.7, 0.75),   # Small center
    ]
    
    for left_pct, top_pct, right_pct, bottom_pct in center_crops:
        try:
            left = int(width * left_pct)
            top = int(height * top_pct)
            right = int(width * right_pct)
            bottom = int(height * bottom_pct)
            cropped = image.crop((left, top, right, bottom))
            if cropped.size[0] > 100 and cropped.size[1] > 50:
                # Scale up cropped regions 3x for better OCR
                scaled = cropped.resize(
                    (cropped.width * 3, cropped.height * 3), 
                    Image.Resampling.LANCZOS
                )
                regions.append(scaled)
        except:
            pass
    
    # Also include full image (scaled 2x)
    full_scaled = image.resize((width * 2, height * 2), Image.Resampling.LANCZOS)
    regions.append(full_scaled)
    
    return regions


def preprocess_image_for_ocr(image: Image.Image) -> List[Image.Image]:
    """Preprocess image for better OCR results. Returns multiple versions to try."""
    processed_images = []
    
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # 1. Scale up small images (helps with game UI text)
    width, height = image.size
    if width < 2000:
        scale_factor = 2
        scaled = image.resize((width * scale_factor, height * scale_factor), Image.Resampling.LANCZOS)
    else:
        scaled = image
    processed_images.append(scaled)
    
    # 2. Larger scale for small text
    if width < 1500:
        big_scale = image.resize((width * 3, height * 3), Image.Resampling.LANCZOS)
        processed_images.append(big_scale)
    
    # 3. Grayscale with enhanced contrast
    gray = scaled.convert('L')
    enhancer = ImageEnhance.Contrast(gray)
    high_contrast = enhancer.enhance(2.5)
    processed_images.append(high_contrast)
    
    # 4. Inverted for light text on dark background (common in games)
    inverted = ImageOps.invert(high_contrast)
    processed_images.append(inverted)
    
    # 5. Binary threshold versions
    for thresh in [100, 128, 160]:
        binary = high_contrast.point(lambda x: 255 if x > thresh else 0, 'L')
        processed_images.append(binary)
    
    if CV2_AVAILABLE:
        try:
            img_array = np.array(scaled)
            gray_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            
            # CLAHE for better local contrast
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            clahe_img = clahe.apply(gray_cv)
            processed_images.append(Image.fromarray(clahe_img))
            
            # Adaptive threshold
            adaptive = cv2.adaptiveThreshold(
                clahe_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY, 15, 2
            )
            processed_images.append(Image.fromarray(adaptive))
            
        except Exception:
            pass
    
    return processed_images


def extract_text_ocr(image: Image.Image) -> str:
    """Extract text from image using Tesseract OCR with multiple preprocessing methods."""
    try:
        all_results = []
        
        # Get text regions (cropped + full image, all pre-scaled)
        regions = detect_text_regions(image)
        
        # PSM 6 works best for uniform blocks of text
        psm_modes = [6, 3]
        
        for region in regions:
            # Direct OCR on scaled region
            for psm in psm_modes:
                try:
                    config = f'--psm {psm} --oem 3'
                    text = pytesseract.image_to_string(region, lang='eng', config=config)
                    cleaned = text.strip()
                    if cleaned and len(cleaned) > 5:
                        all_results.append(cleaned)
                except:
                    pass
            
            # Also try grayscale version
            try:
                gray = region.convert('L')
                text = pytesseract.image_to_string(gray, lang='eng', config='--psm 6')
                if text.strip() and len(text.strip()) > 5:
                    all_results.append(text.strip())
            except:
                pass
        
        if not all_results:
            return ""
        
        # Score each result - prioritize quality over quantity
        def score_text(text: str) -> float:
            score = 0
            text_lower = text.lower()
            
            # Heavy bonus for common words (most important signal)
            common_words = ['the', 'and', 'for', 'your', 'please', 'check', 'server', 'match', 
                          'notice', 'error', 'ok', 'network', 'timed', 'out', 'response', 
                          'connection', 'failed', 'try', 'again', 'loading', 'wait']
            word_matches = sum(1 for word in common_words if word in text_lower)
            score += word_matches * 50  # Heavy weight for real words
            
            # Calculate character quality ratio
            alpha_count = sum(1 for c in text if c.isalnum())
            space_count = sum(1 for c in text if c.isspace())
            special_count = sum(1 for c in text if not c.isalnum() and not c.isspace())
            total = len(text)
            
            if total > 0:
                # Good ratio of alphanumeric + spaces
                quality_ratio = (alpha_count + space_count) / total
                score += quality_ratio * 30
                
                # Penalize high special character ratio
                if special_count / total > 0.2:
                    score -= 50
            
            # Bonus for proper sentence structure (has periods, proper spacing)
            if '. ' in text or '.\n' in text:
                score += 20
            
            # Penalize garbage patterns heavily
            garbage_chars = sum(1 for c in text if c in '{}[]|~^`<>@#$%&*+=')
            score -= garbage_chars * 5
            
            # Mild length bonus (cap it to avoid favoring garbage)
            score += min(len(text), 100) * 0.1
            
            return score
        
        # Return best scored result
        best_result = max(all_results, key=score_text)
        return best_result
        
    except Exception as e:
        return f"OCR Error: {str(e)}"


def extract_exif_data(image: Image.Image) -> Optional[Dict[str, Any]]:
    """Extract EXIF metadata from image."""
    try:
        exif_data = image._getexif()
        if not exif_data:
            return None
        
        decoded_exif = {}
        for tag_id, value in exif_data.items():
            tag_name = TAGS.get(tag_id, str(tag_id))
            
            # Handle bytes and other non-serializable types
            if isinstance(value, bytes):
                try:
                    value = value.decode('utf-8', errors='ignore')
                except:
                    value = str(value)
            elif hasattr(value, 'numerator'):  # Handle IFDRational
                value = float(value)
            
            # Handle GPS Info specially
            if tag_name == 'GPSInfo':
                gps_data = {}
                for gps_tag_id, gps_value in value.items():
                    gps_tag_name = GPSTAGS.get(gps_tag_id, str(gps_tag_id))
                    if isinstance(gps_value, bytes):
                        gps_value = gps_value.decode('utf-8', errors='ignore')
                    elif hasattr(gps_value, 'numerator'):
                        gps_value = float(gps_value)
                    elif isinstance(gps_value, tuple):
                        gps_value = [float(v) if hasattr(v, 'numerator') else v for v in gps_value]
                    gps_data[gps_tag_name] = gps_value
                decoded_exif['GPSInfo'] = gps_data
            else:
                decoded_exif[tag_name] = value
        
        return decoded_exif if decoded_exif else None
    except Exception:
        return None


def extract_color_palette(image: Image.Image, num_colors: int = 10) -> Optional[List[Dict]]:
    """Extract dominant colors from image."""
    try:
        if image.mode not in ('RGB', 'RGBA'):
            img_rgb = image.convert('RGB')
        else:
            img_rgb = image
        
        img_small = img_rgb.copy()
        img_small.thumbnail((150, 150))
        
        quantized = img_small.quantize(colors=num_colors)
        palette = quantized.getpalette()
        
        if not palette:
            return None
        
        color_counts = quantized.getcolors()
        if not color_counts:
            return None
        
        colors = []
        for count, color_index in sorted(color_counts, reverse=True)[:num_colors]:
            r = palette[color_index * 3]
            g = palette[color_index * 3 + 1]
            b = palette[color_index * 3 + 2]
            colors.append({
                "rgb": [r, g, b],
                "hex": f"#{r:02x}{g:02x}{b:02x}",
                "pixel_count": count
            })
        
        return colors
    except Exception:
        return None


def extract_histogram(image: Image.Image) -> Dict[str, Any]:
    """Extract histogram data from image."""
    try:
        histogram = image.histogram()
        
        if image.mode == 'RGB':
            return {
                "red": histogram[0:256],
                "green": histogram[256:512],
                "blue": histogram[512:768]
            }
        elif image.mode == 'RGBA':
            return {
                "red": histogram[0:256],
                "green": histogram[256:512],
                "blue": histogram[512:768],
                "alpha": histogram[768:1024]
            }
        elif image.mode == 'L':
            return {"grayscale": histogram}
        else:
            return {"raw": histogram}
    except Exception:
        return {}


def save_decoded_data(data: Dict[str, Any], filename: str) -> Dict[str, str]:
    """Save decoded data to JSON and TXT files."""
    base_name = os.path.splitext(filename)[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # JSON file
    json_filename = f"{base_name}_{timestamp}_decoded.json"
    json_path = os.path.join(OUTPUT_DIR, json_filename)
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, default=str)
    
    # TXT file
    txt_filename = f"{base_name}_{timestamp}_decoded.txt"
    txt_path = os.path.join(OUTPUT_DIR, txt_filename)
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(f"Image Decode & OCR Report\n")
        f.write(f"{'='*60}\n\n")
        f.write(f"Status: {data.get('status', 'N/A')}\n")
        f.write(f"Filename: {filename}\n\n")
        f.write(f"{'='*60}\n")
        f.write(f"METADATA\n")
        f.write(f"{'='*60}\n")
        metadata = data.get('metadata', {})
        f.write(f"Format: {metadata.get('format', 'N/A')}\n")
        f.write(f"Size: {metadata.get('size', 'N/A')}\n")
        f.write(f"Mode: {metadata.get('mode', 'N/A')}\n\n")
        f.write(f"{'='*60}\n")
        f.write(f"EXTRACTED TEXT (OCR)\n")
        f.write(f"{'='*60}\n")
        f.write(f"{data.get('extracted_text', 'No text found')}\n\n")
        if data.get('exif_data'):
            f.write(f"{'='*60}\n")
            f.write(f"EXIF DATA\n")
            f.write(f"{'='*60}\n")
            for key, value in data['exif_data'].items():
                f.write(f"{key}: {value}\n")
        f.write(f"\nDecoded at: {timestamp}\n")
    
    return {
        "json_file": json_path,
        "txt_file": txt_path
    }


@app.post("/decode", response_class=JSONResponse)
async def decode_image(file: UploadFile = File(...)):
    """
    Decode an uploaded image and extract text using OCR.
    
    Returns:
        - status: success/error
        - extracted_text: Full text found in image
        - metadata: format, size, mode
        - exif_data: EXIF metadata if available
        - color_palette: dominant colors
        - histogram: color distribution
    """
    # Validate file type
    allowed_types = ['image/jpeg', 'image/png', 'image/gif', 'image/bmp', 'image/tiff', 'image/webp']
    
    if file.content_type and file.content_type not in allowed_types:
        return JSONResponse(
            status_code=400,
            content={
                "status": "error",
                "message": f"Invalid file type: {file.content_type}. Allowed: JPEG, PNG, GIF, BMP, TIFF, WEBP",
                "extracted_text": None,
                "metadata": None
            }
        )
    
    try:
        # Read file content into memory
        contents = await file.read()
        
        if len(contents) == 0:
            return JSONResponse(
                status_code=400,
                content={
                    "status": "error",
                    "message": "Empty file uploaded",
                    "extracted_text": None,
                    "metadata": None
                }
            )
        
        # Create BytesIO stream for PIL
        image_stream = io.BytesIO(contents)
        
        # Open image with PIL
        image = Image.open(image_stream)
        image.load()  # Force decode
        
        # Extract text using OCR
        extracted_text = extract_text_ocr(image)
        
        # Check if OCR found any text
        has_text = bool(extracted_text) and not extracted_text.startswith("OCR Error")
        
        # Build response
        response_data = {
            "status": "success" if has_text else "success_no_text",
            "extracted_text": extracted_text if has_text else "No text found in image",
            "metadata": {
                "format": image.format,
                "size": [image.width, image.height],
                "mode": image.mode
            },
            "exif_data": extract_exif_data(image),
            "color_palette": extract_color_palette(image),
            "histogram": extract_histogram(image),
            "file_info": {
                "filename": file.filename,
                "file_size_bytes": len(contents)
            }
        }
        
        # Save to local files
        saved_files = save_decoded_data(response_data, file.filename or "uploaded_image")
        response_data["saved_files"] = saved_files
        
        return JSONResponse(content=response_data)
        
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "message": f"Error processing image: {str(e)}",
                "extracted_text": None,
                "metadata": None
            }
        )


@app.get("/")
async def root():
    """API health check and info."""
    return {
        "message": "Image Decoder & OCR API",
        "version": "2.0.0",
        "endpoints": {
            "POST /decode": "Upload image for OCR text extraction and metadata",
            "GET /": "This info page"
        },
        "usage": "curl -X POST -F 'file=@your_image.jpg' http://localhost:8090/decode",
        "installation": {
            "ubuntu": "sudo apt update && sudo apt install tesseract-ocr -y",
            "python": "pip install fastapi uvicorn python-multipart Pillow pytesseract"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8090)
