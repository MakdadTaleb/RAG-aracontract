"""
AraContract Analyzer — Advanced RAG System
==========================================
المكونات:
  1. Indexing Pipeline   — تقطيع النص وتخزينه في Qdrant
  2. Hybrid Search       — Dense (vectors) + Sparse (BM25)
  3. Reranking           — Cross-Encoder لإعادة الترتيب
  4. Contextual Compression — حذف الجمل غير المفيدة
  5. Generation          — Qwen2.5 مع Prompt محكم

المتطلبات:
  pip install qdrant-client sentence-transformers rank-bm25
              transformers langchain langchain-community
"""

import re
import uuid
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    Filter, FieldCondition, MatchValue
)
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


# ══════════════════════════════════════════════════════════════
# 1. الإعداد والتهيئة
# ══════════════════════════════════════════════════════════════

# نموذج Dense Embedding — يدعم العربية
EMBED_MODEL   = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBED_DIM     = 384

# نموذج Reranking — Cross-Encoder متعدد اللغات
RERANK_MODEL  = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

# نموذج Generation
LLM_MODEL     = "Qwen/Qwen2.5-7B-Instruct"

# Qdrant
QDRANT_HOST   = "localhost"
QDRANT_PORT   = 6333

# ── تحميل النماذج (مرة واحدة عند بدء التشغيل) ─────────────
print("جارٍ تحميل نماذج الـ AI...")

embedder = SentenceTransformer(EMBED_MODEL)
reranker = CrossEncoder(RERANK_MODEL)

# Qwen مع 4-bit Quantization لتوفير الذاكرة
tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
llm = AutoModelForCausalLM.from_pretrained(
    LLM_MODEL,
    torch_dtype=torch.float16,
    device_map="auto",
    load_in_4bit=True          # يحتاج bitsandbytes
)

# Qdrant client
qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

print("✅ جاهز.")


# ══════════════════════════════════════════════════════════════
# 2. Indexing Pipeline — تخزين العقد في Qdrant
# ══════════════════════════════════════════════════════════════

def chunk_contract(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    """
    تقطيع نص العقد إلى chunks متداخلة.
    
    لماذا overlap؟
    لأن المعلومة المهمة قد تقع على حدود chunk —
    التداخل يضمن أنها موجودة في chunk واحد على الأقل كاملة.
    
    chunk_size=300: مناسب للبنود القانونية العربية
    overlap=50: يحافظ على السياق بين الـ chunks
    """
    # تقطيع أولي على الفقرات
    paragraphs = re.split(r'\n{2,}|(?<=\.)\s+(?=[A-Zأ-ي])', text)
    paragraphs = [p.strip() for p in paragraphs if len(p.strip()) > 20]

    chunks = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) <= chunk_size:
            current += " " + para
        else:
            if current:
                chunks.append(current.strip())
            # overlap: نأخذ آخر 50 حرف من الـ chunk السابق
            current = current[-overlap:] + " " + para if current else para

    if current:
        chunks.append(current.strip())

    return chunks


def index_contract(text: str, session_id: str) -> dict:
    """
    يُخزِّن العقد كاملاً في Qdrant ويبني BM25 Index.
    
    كل عقد يُخزَّن في collection باسم session_id —
    هكذا كل مستخدم لديه مساحة منفصلة تماماً.
    
    يُعيد: {"session_id", "chunks", "bm25_index"}
    """
    # تقطيع النص
    chunks = chunk_contract(text)

    # إنشاء Collection جديدة في Qdrant
    if qdrant.collection_exists(session_id):
        qdrant.delete_collection(session_id)

    qdrant.create_collection(
        collection_name=session_id,
        vectors_config=VectorParams(
            size=EMBED_DIM,
            distance=Distance.COSINE
        )
    )

    # توليد Dense Embeddings لكل chunk
    embeddings = embedder.encode(chunks, show_progress_bar=True)

    # تخزين في Qdrant مع metadata
    points = [
        PointStruct(
            id=i,
            vector=embeddings[i].tolist(),
            payload={
                "text": chunk,
                "chunk_id": i,
                "session_id": session_id
            }
        )
        for i, chunk in enumerate(chunks)
    ]
    qdrant.upsert(collection_name=session_id, points=points)

    # بناء BM25 Index للـ Sparse Search
    # نقطّع كل chunk إلى كلمات للـ BM25
    tokenized = [chunk.split() for chunk in chunks]
    bm25_index = BM25Okapi(tokenized)

    print(f"✅ تم تخزين {len(chunks)} chunk في Qdrant (session: {session_id})")

    return {
        "session_id": session_id,
        "chunks": chunks,
        "bm25_index": bm25_index
    }


# ══════════════════════════════════════════════════════════════
# 3. Hybrid Search — Dense + Sparse
# ══════════════════════════════════════════════════════════════

def hybrid_search(
    query: str,
    session_id: str,
    chunks: list[str],
    bm25_index: BM25Okapi,
    top_k: int = 10,
    dense_weight: float = 0.6,
    sparse_weight: float = 0.4
) -> list[dict]:
    """
    Hybrid Search يجمع بين:
    
    Dense Search (Qdrant):
      - يفهم المعنى الدلالي
      - مثال: "متى ينتهي العقد؟" يجد "مدة سريان الاتفاقية"
      - قوي في الأسئلة بأسلوب مختلف عن النص
    
    Sparse Search (BM25):
      - يبحث عن الكلمات المطابقة
      - مثال: "غرامة" يجد كل الفقرات التي تحتوي "غرامة"
      - قوي في المصطلحات القانونية المحددة
    
    الدمج بـ Reciprocal Rank Fusion (RRF):
      - لا يعتمد على scores مختلفة المقاييس
      - يعطي كل نتيجة score بناءً على ترتيبها في كلا القائمتين
    """

    # ── Dense Search ────────────────────────────────────────
    query_embedding = embedder.encode(query).tolist()

    dense_results = qdrant.search(
        collection_name=session_id,
        query_vector=query_embedding,
        limit=top_k
    )

    dense_ranking = {
        result.payload["chunk_id"]: rank
        for rank, result in enumerate(dense_results)
    }

    # ── Sparse Search (BM25) ─────────────────────────────────
    query_tokens = query.split()
    bm25_scores = bm25_index.get_scores(query_tokens)

    # ترتيب النتائج تنازلياً
    sparse_ranking = {
        chunk_id: rank
        for rank, chunk_id in enumerate(
            sorted(range(len(chunks)), key=lambda i: bm25_scores[i], reverse=True)[:top_k]
        )
    }

    # ── Reciprocal Rank Fusion (RRF) ─────────────────────────
    # RRF score = Σ ( weight / (k + rank) )
    # k=60 هو القيمة الافتراضية في الأبحاث
    k = 60
    all_ids = set(dense_ranking) | set(sparse_ranking)
    rrf_scores = {}

    for chunk_id in all_ids:
        dense_score = dense_weight / (k + dense_ranking.get(chunk_id, top_k))
        sparse_score = sparse_weight / (k + sparse_ranking.get(chunk_id, top_k))
        rrf_scores[chunk_id] = dense_score + sparse_score

    # ترتيب النهائي
    top_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]

    return [
        {
            "chunk_id": cid,
            "text": chunks[cid],
            "rrf_score": rrf_scores[cid]
        }
        for cid in top_ids
    ]


# ══════════════════════════════════════════════════════════════
# 4. Query Expansion — توسيع السؤال
# ══════════════════════════════════════════════════════════════

def expand_query(query: str) -> list[str]:
    """
    Query Expansion يولّد صياغات بديلة للسؤال.
    
    لماذا؟
    المستخدم قد يسأل: "كيف أفسخ العقد؟"
    لكن العقد مكتوب فيه: "إنهاء الاتفاقية" أو "حق الفسخ"
    
    الحل: نبحث بالسؤال الأصلي + صياغات بديلة،
    ثم ندمج النتائج.
    
    ملاحظة: في مشروعكم يمكن الاستعاضة عنه بـ Qwen
    لتوليد الصياغات البديلة تلقائياً.
    """
    # قاموس بسيط للمصطلحات القانونية العربية
    expansions = {
        "فسخ": ["إنهاء", "إلغاء", "فسخ العقد", "إنهاء الاتفاقية"],
        "دفع": ["سداد", "مبلغ", "تسديد", "مدفوعات"],
        "مدة": ["مدة العقد", "انتهاء", "سريان", "تاريخ الانتهاء"],
        "غرامة": ["تعويض", "عقوبة", "جزاء", "غرامة التأخير"],
        "التزام": ["واجب", "مسؤولية", "يلتزم", "يتعهد"],
    }

    queries = [query]
    for term, synonyms in expansions.items():
        if term in query:
            for syn in synonyms:
                queries.append(query.replace(term, syn))

    return list(set(queries))[:4]  # نحد بـ 4 صياغات


# ══════════════════════════════════════════════════════════════
# 5. Reranking — إعادة ترتيب النتائج
# ══════════════════════════════════════════════════════════════

def rerank_results(
    query: str,
    candidates: list[dict],
    top_n: int = 3
) -> list[dict]:
    """
    Cross-Encoder Reranking:
    
    الفرق عن Bi-Encoder (المستخدم في الـ Embedding):
    
    Bi-Encoder:  يُشفِّر السؤال والنص بشكل منفصل → سريع
    Cross-Encoder: يقرأ السؤال والنص معاً → أبطأ لكن أدق
    
    لهذا نستخدم Bi-Encoder للاسترجاع (top 10)
    ثم Cross-Encoder للترتيب النهائي (top 3)
    — أفضل نتائج بأقل تكلفة حسابية.
    """
    pairs = [(query, c["text"]) for c in candidates]
    scores = reranker.predict(pairs)

    # إضافة Cross-Encoder score لكل candidate
    for i, candidate in enumerate(candidates):
        candidate["rerank_score"] = float(scores[i])

    # ترتيب بناءً على Cross-Encoder score
    reranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)

    return reranked[:top_n]


# ══════════════════════════════════════════════════════════════
# 6. Contextual Compression — ضغط السياق
# ══════════════════════════════════════════════════════════════

def compress_context(query: str, chunks: list[dict]) -> str:
    """
    Contextual Compression يحذف الجمل غير المفيدة من كل chunk.
    
    مثال:
    Chunk أصلي:
      "المادة 1: تعتبر المقدمة جزءاً لا يتجزأ.
       المادة 2: يحق للطرف الأول فسخ العقد دون إشعار.
       المادة 3: يلتزم الطرف الثاني بالسداد."
    
    إذا السؤال عن الفسخ → نحتفظ بالجملة الثانية فقط.
    
    هنا نستخدم heuristic بسيطة بدل نموذج compression
    لتجنب استهلاك موارد إضافية.
    """
    query_terms = set(query.split())
    compressed_parts = []

    for chunk in chunks:
        sentences = re.split(r'[.،؟!]', chunk["text"])
        relevant = []

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            # جملة مفيدة إذا تشاركت كلمات مع السؤال
            sentence_terms = set(sentence.split())
            overlap = len(query_terms & sentence_terms)
            if overlap > 0 or len(sentence) > 50:
                relevant.append(sentence)

        if relevant:
            compressed_parts.append(" ".join(relevant))

    return "\n\n".join(compressed_parts)


# ══════════════════════════════════════════════════════════════
# 7. Generation — توليد الإجابة بـ Qwen
# ══════════════════════════════════════════════════════════════

def generate_answer(query: str, context: str, user_party: int = 1) -> str:
    """
    توليد الإجابة النهائية بـ Qwen2.5.
    
    user_party: 1 أو 2 — يؤثر على تأطير الإجابة
    
    الـ Prompt مُصمَّم بعناية:
    - يُقيِّد الموديل بالنص فقط (لا hallucination)
    - يُخبره بهوية المستخدم
    - يطلب تحذيراً إذا وجد بنداً ضاراً
    """
    party_label = "الطرف الأول" if user_party == 1 else "الطرف الثاني"

    system_prompt = f"""أنت مساعد قانوني متخصص في تحليل العقود التجارية العربية.

قواعد صارمة:
1. أجب بناءً على نص العقد المُقدَّم فقط — لا تستخدم معرفة خارجية.
2. إذا لم تجد الإجابة في النص، قل: "لم أجد هذه المعلومة في العقد."
3. المستخدم هو {party_label} في هذا العقد.
4. إذا وجدت بنداً يضر بمصلحة {party_label}، نبّه إليه صراحةً.
5. كن موجزاً ومباشراً."""

    user_message = f"""نص العقد ذو الصلة:
{context}

السؤال: {query}"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message}
    ]

    # تحويل إلى صيغة Qwen
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    inputs = tokenizer([text], return_tensors="pt").to(llm.device)

    with torch.no_grad():
        outputs = llm.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.1,     # منخفض لإجابات محددة وموثوقة
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    # استخراج النص الجديد فقط (بدون الـ prompt)
    new_tokens = outputs[0][inputs.input_ids.shape[1]:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True)

    return answer.strip()


# ══════════════════════════════════════════════════════════════
# 8. الـ Pipeline الكامل — نقطة الدخول الرئيسية
# ══════════════════════════════════════════════════════════════

class AraContractRAG:
    """
    الكلاس الرئيسي الذي يجمع كل مكونات الـ Advanced RAG.
    
    الاستخدام:
        rag = AraContractRAG()
        session = rag.index(contract_text)
        answer  = rag.ask("ما مدة العقد؟", session)
    """

    def __init__(self):
        # sessions مُخزَّنة في الذاكرة
        # في الإنتاج: استبدلها بـ Redis أو قاعدة بيانات
        self.sessions: dict[str, dict] = {}

    def index(self, contract_text: str, session_id: Optional[str] = None) -> str:
        """
        يُخزِّن العقد ويُعيد session_id للاستخدام لاحقاً.
        """
        if not session_id:
            session_id = str(uuid.uuid4())[:8]

        session_data = index_contract(contract_text, session_id)
        self.sessions[session_id] = session_data

        return session_id

    def ask(self, query: str, session_id: str, user_party: int = 1) -> dict:
        """
        Pipeline الكامل من السؤال إلى الإجابة.

        المراحل:
        1. Query Expansion   — صياغات بديلة للسؤال
        2. Hybrid Search     — Dense + BM25 مع RRF
        3. Reranking         — Cross-Encoder
        4. Compression       — حذف الجمل غير المفيدة
        5. Generation        — Qwen2.5

        يُعيد: {"answer", "sources", "query_variants"}
        """
        if session_id not in self.sessions:
            return {"error": f"Session '{session_id}' غير موجودة. ارفع العقد أولاً."}

        session = self.sessions[session_id]
        chunks = session["chunks"]
        bm25   = session["bm25_index"]

        # ── المرحلة 1: Query Expansion ──────────────────────
        query_variants = expand_query(query)
        print(f"🔍 صياغات السؤال: {query_variants}")

        # ── المرحلة 2: Hybrid Search لكل صياغة ─────────────
        all_candidates = {}
        for q_variant in query_variants:
            results = hybrid_search(q_variant, session_id, chunks, bm25, top_k=10)
            for r in results:
                cid = r["chunk_id"]
                # نحتفظ بأعلى score لكل chunk عبر الصياغات
                if cid not in all_candidates or r["rrf_score"] > all_candidates[cid]["rrf_score"]:
                    all_candidates[cid] = r

        candidates = list(all_candidates.values())
        print(f"📦 Candidates بعد Hybrid Search: {len(candidates)}")

        # ── المرحلة 3: Reranking ─────────────────────────────
        top_chunks = rerank_results(query, candidates, top_n=3)
        print(f"🏆 Top chunks بعد Reranking: {[c['chunk_id'] for c in top_chunks]}")

        # ── المرحلة 4: Contextual Compression ───────────────
        context = compress_context(query, top_chunks)
        print(f"📝 Context بعد Compression: {len(context)} حرف")

        # ── المرحلة 5: Generation ────────────────────────────
        answer = generate_answer(query, context, user_party)

        return {
            "answer": answer,
            "sources": [c["text"][:100] + "..." for c in top_chunks],
            "query_variants": query_variants
        }

    def delete_session(self, session_id: str):
        """حذف جلسة المستخدم وبياناتها من Qdrant."""
        if session_id in self.sessions:
            del self.sessions[session_id]
        if qdrant.collection_exists(session_id):
            qdrant.delete_collection(session_id)
        print(f"🗑️ Session '{session_id}' محذوفة.")


# ══════════════════════════════════════════════════════════════
# 9. مثال على الاستخدام
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # نص عقد تجريبي
    sample_contract = """
    المادة 1: تعتبر مقدمة هذا العقد جزءاً لا يتجزأ منه.
    
    المادة 2: يلتزم الطرف الثاني بتسليم البضاعة خلال ثلاثين يوماً
    من تاريخ توقيع هذا العقد، وإلا ترتبت عليه غرامة تأخير بنسبة 5%
    عن كل أسبوع تأخير.
    
    المادة 3: يحق للطرف الأول إنهاء هذا العقد دون إشعار مسبق في حال
    تأخر الطرف الثاني عن التسليم لأكثر من ستين يوماً.
    
    المادة 4: تسري أحكام هذا العقد لمدة سنة واحدة تبدأ من تاريخ
    التوقيع وتنتهي بتاريخ مثله من العام القادم.
    
    المادة 5: يخضع هذا العقد لأحكام القانون السوري وتختص محاكم
    دمشق بالفصل في أي نزاع ينشأ عنه.
    """

    rag = AraContractRAG()

    # رفع العقد وبناء الـ Index
    session_id = rag.index(sample_contract)
    print(f"\n✅ Session ID: {session_id}\n")

    # أسئلة تجريبية
    questions = [
        ("ما هي غرامة التأخير؟", 2),          # الطرف الثاني يسأل
        ("متى ينتهي العقد؟", 1),              # الطرف الأول يسأل
        ("هل يمكنني فسخ العقد؟", 1),          # الطرف الأول يسأل
    ]

    for question, party in questions:
        print(f"\n{'='*50}")
        print(f"❓ السؤال: {question}")
        print(f"👤 المستخدم: الطرف {'الأول' if party == 1 else 'الثاني'}")
        result = rag.ask(question, session_id, user_party=party)
        print(f"💬 الإجابة: {result['answer']}")
        print(f"📌 المصادر: {result['sources']}")

    # حذف الجلسة
    rag.delete_session(session_id)
