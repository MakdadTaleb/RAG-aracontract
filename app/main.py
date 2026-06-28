# app/main.py
"""
نقطة دخول FastAPI

يتضمن:
- CORS middleware
- Request logging middleware
- Global exception handlers
- Health check endpoint
- Lifespan (تحميل النماذج عند بدء التشغيل)
"""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1.contracts import router as contracts_router
from app.core.config import get_settings
from app.core.dependencies import get_rag_service
from app.schemas.contract import HealthResponse

# ── Logging Setup ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)
settings = get_settings()


# ══════════════════════════════════════════════════════════════
# Lifespan — تُشغَّل عند بدء وإيقاف التطبيق
# ══════════════════════════════════════════════════════════════

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan بدل on_event deprecated —
    يُحمِّل النماذج مرة واحدة عند بدء السيرفر
    """
    logger.info("🚀 بدء تشغيل AraContract Analyzer...")
    logger.info("جارٍ تحميل نماذج الـ AI (قد يستغرق دقيقة)...")

    # تحميل مسبق لنماذج الـ AI
    try:
        get_rag_service()
        logger.info("✅ النماذج محملة وجاهزة.")
    except Exception as e:
        logger.error(f"❌ فشل تحميل النماذج: {e}")

    yield  # التطبيق يعمل هنا

    logger.info("🛑 إيقاف التطبيق...")


# ══════════════════════════════════════════════════════════════
# FastAPI App
# ══════════════════════════════════════════════════════════════

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="""
## AraContract Analyzer API

نظام ذكاء اصطناعي لتحليل العقود التجارية العربية.

### الاستخدام:
1. **رفع العقد** عبر `POST /api/v1/contracts/analyze` → يُعيد `session_id`
2. **طرح الأسئلة** عبر `POST /api/v1/contracts/{session_id}/ask`

### التقنيات:
- **Advanced RAG**: Hybrid Search + Cross-Encoder Reranking
- **Vector DB**: Qdrant
- **LLM**: Qwen2.5-7B
- **Embeddings**: multilingual-MiniLM
    """,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)


# ══════════════════════════════════════════════════════════════
# Middleware
# ══════════════════════════════════════════════════════════════

# CORS — يسمح للـ React Frontend بالتواصل مع الـ API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # React dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """
    يُسجِّل كل request مع وقت الاستجابة —
    مفيد جداً في debugging ومراقبة الأداء
    """
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = (time.perf_counter() - start) * 1000

    logger.info(
        f"{request.method} {request.url.path} "
        f"→ {response.status_code} "
        f"({elapsed:.0f}ms)"
    )
    return response


# ══════════════════════════════════════════════════════════════
# Global Exception Handlers
# ══════════════════════════════════════════════════════════════

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """
    يمنع تسريب stack traces للـ client في بيئة الإنتاج
    """
    logger.error(f"Unhandled exception on {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "حدث خطأ داخلي. يرجى المحاولة لاحقاً."}
    )


# ══════════════════════════════════════════════════════════════
# Routers
# ══════════════════════════════════════════════════════════════

app.include_router(contracts_router, prefix="/api/v1")


# ══════════════════════════════════════════════════════════════
# Health Check
# ══════════════════════════════════════════════════════════════

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["system"],
    summary="فحص صحة النظام"
)
async def health_check():
    """
    يُستخدم من Docker/Kubernetes للتحقق أن السيرفر يعمل.
    يفحص أيضاً اتصال Qdrant.
    """
    from qdrant_client import QdrantClient

    qdrant_status = "unknown"
    try:
        client = QdrantClient(
            host=settings.QDRANT_HOST,
            port=settings.QDRANT_PORT,
            timeout=2
        )
        client.get_collections()
        qdrant_status = "connected"
    except Exception:
        qdrant_status = "disconnected"

    rag = get_rag_service()
    models_loaded = rag is not None

    return HealthResponse(
        status="healthy" if qdrant_status == "connected" else "degraded",
        version=settings.APP_VERSION,
        qdrant=qdrant_status,
        models_loaded=models_loaded,
    )


@app.get("/", include_in_schema=False)
async def root():
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "health": "/health",
    }
