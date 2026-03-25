# 🧠 Image OCR & Decoder API

A high-performance **FastAPI-based image processing API** that extracts text (OCR) and analyzes images including metadata, color palette, and histogram data.

---

## 🚀 Features

* 🔍 Advanced OCR using Tesseract
* 🧠 Multi-stage image preprocessing for better accuracy
* 🎯 Smart text region detection (UI/dialog focus)
* 🎨 Dominant color palette extraction
* 📊 Histogram analysis
* 🧾 EXIF metadata extraction (including GPS)
* 💾 Auto-save results (JSON + TXT)
* ⚡ FastAPI backend (high performance)

---

## 📦 Repository

👉 https://github.com/vikrant-project/image-ocr-api

---

## ⚙️ Installation

### 🐧 Ubuntu (Tesseract)

```bash
sudo apt update
sudo apt install tesseract-ocr -y
```

---

### 🐍 Python Dependencies

```bash
pip install fastapi uvicorn python-multipart Pillow pytesseract opencv-python-headless numpy
```

---

## ▶️ Run Server

```bash
uvicorn main:app --host 0.0.0.0 --port 8090
```

---

## 📡 API Usage

### 🔹 Upload Image for OCR

```bash
curl -X POST -F "file=@image.jpg" http://localhost:8090/decode
```

---

### ✅ Response Example

```json
{
  "status": "success",
  "extracted_text": "Sample detected text...",
  "metadata": {
    "format": "JPEG",
    "size": [1920, 1080],
    "mode": "RGB"
  },
  "color_palette": [...],
  "histogram": {...}
}
```

---

## 🧠 How It Works

### 1. Image Upload

* Accepts multiple formats (JPEG, PNG, WEBP, etc.)
* Validates file type and size

---

### 2. Smart Region Detection

* Crops center UI/dialog regions
* Scales regions for better OCR accuracy

---

### 3. Multi-Stage Preprocessing

* Scaling (2x, 3x)
* Grayscale conversion
* Contrast enhancement
* Thresholding
* Adaptive CV2 processing (if available)

---

### 4. OCR Extraction

* Uses Tesseract engine
* Multiple PSM modes tested
* Best result selected using scoring algorithm

---

### 5. Data Extraction

* EXIF metadata (camera, GPS)
* Color palette (dominant colors)
* Histogram analysis

---

### 6. Output Generation

* JSON file (structured data)
* TXT report (human-readable)

---

## ❓ Why Use This API?

### ✅ Problems Solved

* Poor OCR accuracy on UI/game screenshots
* Lack of metadata extraction tools
* No combined OCR + image analysis solution

---

### ✅ Benefits

* 🧠 Better OCR accuracy with preprocessing
* ⚡ Fast API for integration
* 🔍 Useful for automation, scraping, analysis
* 📊 Rich image insights beyond text

---

## ⚖️ Comparison

| Feature          | This API   | Basic OCR Scripts |
| ---------------- | ---------- | ----------------- |
| Preprocessing    | ✅ Advanced | ❌ Minimal         |
| Region Detection | ✅ Yes      | ❌ No              |
| Metadata         | ✅ Yes      | ❌ No              |
| API Ready        | ✅ Yes      | ❌ No              |
| Accuracy         | 🔥 High    | ⚠️ Medium         |

---

## 🔥 Advanced Features

* Multi-pass OCR scoring system
* Adaptive thresholding (OpenCV)
* Smart garbage filtering
* UI/dialog optimized detection

---

## 🚀 Future Improvements

* 🌐 Web UI frontend
* 🧠 AI-based OCR correction
* 📦 Docker support
* 🔍 Language detection
* 📊 Batch processing

---

## ⚠️ Disclaimer

* OCR accuracy depends on image quality
* Tesseract must be installed on system
* Large images may increase processing time

---

## 🙌 Contribution

Pull requests are welcome!

---

## ⭐ Support

If you like this project:

* ⭐ Star the repo
* 🍴 Fork it
* 🚀 Build something amazing

---

## 👨‍💻 Author

**Vikrant Project**
https://github.com/vikrant-project
