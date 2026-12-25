# Neural OCR profiles (optional CPU only)

The default OCR engine is unchanged (Tesseract). To opt in to the measured
RapidOCR 3.9.0 / ONNX Runtime 1.32.0 CPU profile, install those two packages
in a compatible Python 3.13 environment and explicitly copy the bundled
three ONNX weights into the operator-selected models directory, under
rapidocr/. The adapter pins the exact bundled model bytes; missing or
different weights fail closed. There is no download or model fallback during
analysis.

Use python -m pixelcue.media_analysis IMAGE --models ocr --models-dir MODELS
--ocr-profile rapidocr for raw model boxes. Use rapidocr-tight instead for
conservative foreground-based box refinement on near-uniform backgrounds.
Refinement never changes recognized text or model confidence, and falls
back to the original box when the background or foreground is uncertain.
Both emit the distinguishable rapidocr_recognition_confidence metadata.
No OCR confidence, text or region grants UI action or identity authority.
