# app/services/extractor.py
"""
خدمة استخراج النص من PDF

تكتشف تلقائياً نوع الـ PDF:
- رقمي  → PyMuPDF مباشرة (سريع)
- ممسوح → pdf2image + Tesseract OCR (أبطأ)
"""

import fitz                          # PyMuPDF
from pdf2image import convert_from_bytes
import pytesseract
from fastapi import HTTPException, status
import logging

logger = logging.getLogger(__name__)


def extract_text_from_pdf(file_bytes: bytes, filename: str = "") -> str:
    """
    يستخرج النص من ملف PDF (bytes).

    يُعيد النص العربي الكامل.
    يُرمى HTTPException إذا فشل الاستخراج.
    """
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        full_text = ""

        for page_num, page in enumerate(doc):
            page_text = page.get_text("text")
            full_text += page_text

        doc.close()

        # هل الـ PDF رقمي أم ممسوح؟
        is_digital = len(full_text.strip()) > 100

        if is_digital:
            logger.info(f"PDF رقمي — استُخرج {len(full_text)} حرف من '{filename}'")
            return _clean_text(full_text)

        else:
            logger.info(f"PDF ممسوح — تطبيق OCR على '{filename}'")
            return _ocr_extract(file_bytes, filename)

    except Exception as e:
        logger.error(f"فشل استخراج النص من '{filename}': {e}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"تعذّر استخراج النص من الملف. تأكد أن الملف صالح وغير مشفّر."
        )


def _ocr_extract(file_bytes: bytes, filename: str) -> str:
    """OCR للـ PDF الممسوح."""
    try:
        images = convert_from_bytes(file_bytes, dpi=300)
        text = ""
        for img in images:
            page_text = pytesseract.image_to_string(img, lang="ara+eng")
            text += page_text + "\n"

        logger.info(f"OCR — استُخرج {len(text)} حرف من '{filename}'")
        return _clean_text(text)

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="فشل الـ OCR. تأكد من جودة الملف الممسوح."
        )


def _clean_text(text: str) -> str:
    """
    تنظيف أساسي للنص المستخرج:
    - إزالة الأسطر الفارغة المتكررة
    - إزالة المسافات الزائدة
    """
    import re
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)
    text = text.strip()
    return text
