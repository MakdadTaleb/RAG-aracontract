# app/api/v1/contracts.py
"""
Contracts Router — نقطة الدخول الرئيسية للـ API

Endpoints:
  POST /api/v1/contracts/analyze   — رفع العقد وتحليله
  POST /api/v1/contracts/{id}/ask  — سؤال عن العقد
  GET  /api/v1/contracts/{id}      — معلومات الجلسة
  DELETE /api/v1/contracts/{id}    — حذف الجلسة
"""

import time
import uuid
from datetime import datetime, timezone
from typing import Annotated

from fastapi import (
    APIRouter, Depends, UploadFile, File,
    HTTPException, status, BackgroundTasks
)

from app.core.config import get_settings, Settings
from app.core.dependencies import (
    get_rag_service, get_session_store,
    validate_pdf_file, validate_session
)
from app.schemas.contract import (
    AskRequest, AskResponse,
    AnalyzeResponse, SessionInfoResponse
)
from app.services.extractor import extract_text_from_pdf
from advanced_rag import AraContractRAG

import logging
logger = logging.getLogger(__name__)

router = APIRouter(prefix="/contracts", tags=["contracts"])


# ══════════════════════════════════════════════════════════════
# POST /contracts/analyze
# ══════════════════════════════════════════════════════════════

@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    status_code=status.HTTP_201_CREATED,
    summary="رفع عقد وتحليله",
    description="""
    يقبل ملف PDF لعقد تجاري عربي ويقوم بـ:
    1. استخراج النص (PyMuPDF أو OCR)
    2. تقطيع النص إلى chunks
    3. توليد Embeddings وتخزينها في Qdrant
    4. بناء BM25 Index للـ Hybrid Search
    
    يُعيد session_id يُستخدم في endpoint /ask
    """
)
async def analyze_contract(
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, Depends(validate_pdf_file)],
    rag: Annotated[AraContractRAG, Depends(get_rag_service)],
    session_store: Annotated[dict, Depends(get_session_store)],
    settings: Annotated[Settings, Depends(get_settings)],
):
    # ── قراءة الملف ──────────────────────────────────────────
    file_bytes = await file.read()
    filename = file.filename or "contract.pdf"

    logger.info(f"جارٍ تحليل: {filename} ({len(file_bytes)/1024:.1f} KB)")

    # ── استخراج النص ─────────────────────────────────────────
    contract_text = extract_text_from_pdf(file_bytes, filename)

    if len(contract_text.strip()) < 50:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="النص المستخرج قصير جداً. تأكد أن الملف يحتوي على عقد كامل."
        )

    # ── بناء الـ Index في Qdrant ──────────────────────────────
    session_id = str(uuid.uuid4())[:8]

    rag_session = rag.index(contract_text, session_id)
    chunks_count = len(rag_session["chunks"])

    # ── حفظ الـ Session metadata ──────────────────────────────
    now = time.time()
    session_store[session_id] = {
        "session_id": session_id,
        "filename": filename,
        "chunks_count": chunks_count,
        "created_at": now,
        "expires_at": now + settings.SESSION_TTL_SECONDS,
        # نحفظ BM25 هنا لأنه لا يُخزَّن في Qdrant
        "bm25_index": rag_session["bm25_index"],
        "chunks": rag_session["chunks"],
    }

    logger.info(f"✅ Session '{session_id}' — {chunks_count} chunks — '{filename}'")

    # ── حذف الـ Session تلقائياً بعد انتهاء الصلاحية ──────────
    background_tasks.add_task(
        _schedule_session_cleanup,
        session_id, session_store, rag,
        settings.SESSION_TTL_SECONDS
    )

    return AnalyzeResponse(
        session_id=session_id,
        chunks_count=chunks_count,
        filename=filename,
    )


# ══════════════════════════════════════════════════════════════
# POST /contracts/{session_id}/ask
# ══════════════════════════════════════════════════════════════

@router.post(
    "/{session_id}/ask",
    response_model=AskResponse,
    summary="سؤال عن العقد",
    description="""
    يُجيب على سؤال المستخدم بناءً على محتوى العقد المرفوع.
    
    Pipeline داخلياً:
    1. Query Expansion
    2. Hybrid Search (Dense + BM25)
    3. Cross-Encoder Reranking
    4. Contextual Compression
    5. Qwen2.5 Generation
    """
)
async def ask_question(
    session_id: str,
    body: AskRequest,
    rag: Annotated[AraContractRAG, Depends(get_rag_service)],
    session: Annotated[dict, Depends(validate_session)],
):
    logger.info(
        f"Session '{session_id}' | الطرف {body.user_party} | السؤال: {body.question[:60]}"
    )

    # نُمرِّر BM25 و chunks من الـ session store لأنهما غير مخزَّنَين في Qdrant
    result = rag.ask(
        query=body.question,
        session_id=session_id,
        user_party=int(body.user_party),
        # نُعيد تمرير البيانات المحفوظة في session_store
        _chunks=session["chunks"],
        _bm25=session["bm25_index"],
    )

    if "error" in result:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=result["error"]
        )

    return AskResponse(
        answer=result["answer"],
        sources=result["sources"],
        query_variants=result["query_variants"],
        session_id=session_id,
    )


# ══════════════════════════════════════════════════════════════
# GET /contracts/{session_id}
# ══════════════════════════════════════════════════════════════

@router.get(
    "/{session_id}",
    response_model=SessionInfoResponse,
    summary="معلومات الجلسة"
)
async def get_session_info(
    session_id: str,
    session: Annotated[dict, Depends(validate_session)],
):
    def ts(t): return datetime.fromtimestamp(t, tz=timezone.utc).isoformat()

    return SessionInfoResponse(
        session_id=session_id,
        chunks_count=session["chunks_count"],
        filename=session["filename"],
        created_at=ts(session["created_at"]),
        expires_at=ts(session["expires_at"]),
    )


# ══════════════════════════════════════════════════════════════
# DELETE /contracts/{session_id}
# ══════════════════════════════════════════════════════════════

@router.delete(
    "/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="حذف الجلسة وبياناتها"
)
async def delete_session(
    session_id: str,
    rag: Annotated[AraContractRAG, Depends(get_rag_service)],
    session_store: Annotated[dict, Depends(get_session_store)],
    session: Annotated[dict, Depends(validate_session)],
):
    rag.delete_session(session_id)
    del session_store[session_id]
    logger.info(f"🗑️ Session '{session_id}' محذوفة يدوياً.")
    # 204 لا يُعيد body


# ══════════════════════════════════════════════════════════════
# Background Task — تنظيف الجلسات المنتهية
# ══════════════════════════════════════════════════════════════

async def _schedule_session_cleanup(
    session_id: str,
    session_store: dict,
    rag: AraContractRAG,
    ttl_seconds: int
):
    """
    يُشغَّل في الخلفية بعد انتهاء الصلاحية.
    BackgroundTasks في FastAPI لا تحتاج Celery للمهام البسيطة.
    """
    import asyncio
    await asyncio.sleep(ttl_seconds + 60)   # انتظر + دقيقة إضافية

    if session_id in session_store:
        del session_store[session_id]
        rag.delete_session(session_id)
        logger.info(f"🗑️ Session '{session_id}' انتهت صلاحيتها وحُذفت تلقائياً.")
