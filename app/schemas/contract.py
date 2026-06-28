# app/schemas/contract.py
"""
Pydantic Schemas — تُعرِّف شكل الـ request والـ response

في بيئة الإنتاج هذه تُوثِّق الـ API تلقائياً في /docs
"""

from pydantic import BaseModel, Field, validator
from typing import Optional
from enum import IntEnum


class UserParty(IntEnum):
    PARTY_ONE = 1
    PARTY_TWO = 2


# ── Request Schemas ───────────────────────────────────────────

class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=500,
        description="سؤال المستخدم عن العقد"
    )
    user_party: UserParty = Field(
        default=UserParty.PARTY_ONE,
        description="هوية المستخدم في العقد: 1 أو 2"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "question": "ما هي غرامة التأخير في التسليم؟",
                "user_party": 1
            }
        }


# ── Response Schemas ──────────────────────────────────────────

class AnalyzeResponse(BaseModel):
    session_id: str = Field(..., description="معرّف الجلسة للاستخدام في /ask")
    chunks_count: int = Field(..., description="عدد الـ chunks المُخزَّنة")
    filename: str = Field(..., description="اسم الملف المرفوع")
    message: str = "تم تحليل العقد بنجاح"

    class Config:
        json_schema_extra = {
            "example": {
                "session_id": "a3f9b2c1",
                "chunks_count": 24,
                "filename": "contract.pdf",
                "message": "تم تحليل العقد بنجاح"
            }
        }


class AskResponse(BaseModel):
    answer: str = Field(..., description="إجابة النظام")
    sources: list[str] = Field(..., description="مقاطع العقد المستخدمة")
    query_variants: list[str] = Field(..., description="صياغات السؤال المُولَّدة")
    session_id: str

    class Config:
        json_schema_extra = {
            "example": {
                "answer": "غرامة التأخير هي 5% عن كل أسبوع تأخير.",
                "sources": ["المادة 2: تترتب غرامة تأخير..."],
                "query_variants": ["غرامة التأخير", "عقوبة التأخير"],
                "session_id": "a3f9b2c1"
            }
        }


class SessionInfoResponse(BaseModel):
    session_id: str
    chunks_count: int
    filename: str
    created_at: str
    expires_at: str


class HealthResponse(BaseModel):
    status: str
    version: str
    qdrant: str
    models_loaded: bool
