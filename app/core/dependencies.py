# app/core/dependencies.py
"""
Dependency Injection — FastAPI يحقن هذه التبعيات تلقائياً

هذا النمط يضمن:
1. RAG service يُنشأ مرة واحدة فقط (Singleton)
2. التحقق من الملف يحدث قبل أي معالجة
3. سهولة الاختبار (يمكن استبدال الـ dependencies في الـ tests)
"""

import time
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, HTTPException, UploadFile, status

from app.core.config import get_settings, Settings
from advanced_rag import AraContractRAG


# ── RAG Service Singleton ─────────────────────────────────────

_rag_instance: AraContractRAG | None = None


def get_rag_service() -> AraContractRAG:
    """
    يُعيد نفس instance في كل request —
    النماذج تُحمَّل مرة واحدة عند أول استدعاء.
    """
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = AraContractRAG()
    return _rag_instance


# ── Session Store ─────────────────────────────────────────────

# في الإنتاج: استبدل بـ Redis
# هنا: dict بسيط كافٍ للمشروع الجامعي
_session_store: dict[str, dict] = {}


def get_session_store() -> dict:
    return _session_store


# ── File Validation ───────────────────────────────────────────

async def validate_pdf_file(
    file: UploadFile,
    settings: Annotated[Settings, Depends(get_settings)]
) -> UploadFile:
    """
    يتحقق من:
    1. نوع الملف (PDF فقط)
    2. حجم الملف (أقصى 20 MB)

    يُرمى HTTPException مباشرةً — FastAPI يتولى إرسال الـ error response
    """
    # التحقق من الامتداد
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="نوع الملف غير مدعوم. يُقبل PDF فقط."
        )

    # التحقق من الحجم
    content = await file.read()
    size_mb = len(content) / (1024 * 1024)

    if size_mb > settings.MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"حجم الملف {size_mb:.1f} MB يتجاوز الحد المسموح {settings.MAX_FILE_SIZE_MB} MB."
        )

    # إعادة مؤشر القراءة للبداية بعد read()
    await file.seek(0)
    return file


# ── Session Validation ────────────────────────────────────────

def validate_session(
    session_id: str,
    session_store: Annotated[dict, Depends(get_session_store)]
) -> dict:
    """
    يتحقق من وجود الـ session وأنها لم تنتهِ صلاحيتها.
    """
    if session_id not in session_store:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"الجلسة '{session_id}' غير موجودة. ارفع العقد أولاً عبر POST /api/v1/contracts/analyze"
        )

    session = session_store[session_id]

    # التحقق من انتهاء الصلاحية
    if time.time() > session["expires_at"]:
        del session_store[session_id]
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="انتهت صلاحية الجلسة. ارفع العقد مجدداً."
        )

    return session
