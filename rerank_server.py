import torch
from FlagEmbedding import FlagReranker  # Специализированная библиотека для BGE
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager
from typing import List, Optional
import uvicorn
import logging
import time

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Менеджер жизненного цикла приложения (загружаем модель при старте)
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: загружаем модель
    logger.info("Загрузка модели...")
    start_time = time.time()
    
    # 1. Определяем устройство
    if torch.backends.mps.is_available():
        device = "mps"
        logger.info(f"Используется Metal ускорение (MPS) на Apple Silicon")
    else:
        device = "cpu"
        logger.info("MPS не доступен, используется CPU")
    
    # 2. Загружаем модель НА ПРАВИЛЬНОЕ УСТРОЙСТВО
    # use_fp16=True для скорости (поддерживается на MPS)
    global reranker
    reranker = FlagReranker('DiTy/cross-encoder-russian-msmarco', 
                          use_fp16=True, 
                          device=device)  # Ключевой параметр!
    
    load_time = time.time() - start_time
    logger.info(f"✅ Модель загружена за {load_time:.2f} секунд на устройство: {device}")
    yield
    # Shutdown: очищаем память
    logger.info("Выгрузка модели...")
    del reranker
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# Создаем приложение с lifespan-менеджером
app = FastAPI(title="BGE Reranker API", 
              description="HTTP API для реранкинга на Apple Silicon", 
              version="1.0",
              lifespan=lifespan)

# Модели данных
class RerankRequest(BaseModel):
    query: str
    documents: List[str]
    top_k: Optional[int] = None
    batch_size: Optional[int] = 32  # Оптимально для Mac

class RankedDocument(BaseModel):
    index: int
    document: str
    score: float
    rank: int

class RerankResponse(BaseModel):
    query: str
    results: List[RankedDocument]
    processing_time_ms: float
    device: str

@app.post("/rerank", response_model=RerankResponse)
async def perform_reranking(request: RerankRequest):
    """Основной эндпоинт для реранкинга"""
    start_time = time.perf_counter()
    
    if not request.documents:
        raise HTTPException(status_code=400, detail="Список документов не может быть пустым")
    
    try:
        # 2. Подготавливаем пары для модели
        pairs = [[request.query, doc] for doc in request.documents]
        
        # 3. Вычисляем скоринговую функцию (batch-обработка встроена в compute_score)
        scores = reranker.compute_score(pairs, 
                                       normalize=True,  # Приводим к диапазону 0-1
                                       batch_size=request.batch_size)
        
        # 4. Сортируем и формируем ответ
        scored_docs = [
            {"index": idx, "document": doc, "score": float(score)}
            for idx, (doc, score) in enumerate(zip(request.documents, scores))
        ]
        scored_docs.sort(key=lambda x: x["score"], reverse=True)
        
        # 5. Применяем top_k если задан
        if request.top_k is not None and 0 < request.top_k <= len(scored_docs):
            scored_docs = scored_docs[:request.top_k]
        
        # 6. Добавляем ранги
        for rank, item in enumerate(scored_docs, 1):
            item["rank"] = rank
        
        processing_time = (time.perf_counter() - start_time) * 1000  # в мс
        
        return RerankResponse(
            query=request.query,
            results=[RankedDocument(**item) for item in scored_docs],
            processing_time_ms=round(processing_time, 2),
            device="mps" if torch.backends.mps.is_available() else "cpu"
        )
        
    except Exception as e:
        logger.error(f"Ошибка при реранкинге: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.get("/health")
async def health_check():
    """Проверка работоспособности сервиса"""
    return {
        "status": "healthy",
        "model": "BAAI/bge-reranker-v2-m3",
        "device": "mps" if torch.backends.mps.is_available() else "cpu",
        "mps_available": torch.backends.mps.is_available()
    }

@app.get("/metrics")
async def get_metrics():
    """Метрики системы (можно расширить)"""
    import psutil
    return {
        "memory_mb": psutil.Process().memory_info().rss / 1024 / 1024,
        "mps_active": torch.backends.mps.is_available()
    }

if __name__ == "__main__":
    # Автоматическое определение порта
    uvicorn.run(app, host="0.0.0.0", port=8002, log_level="info")
