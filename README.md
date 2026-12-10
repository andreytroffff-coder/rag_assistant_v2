# RAG Assistant

RAG Assistant — локальный проект для поиска по документам и генерации ответов
через LLM. Используются FastAPI, Qdrant, sentence-transformers и
OpenAI-compatible API Groq.

В проекте есть:

- загрузка документов из 'rag_assistant/docs';
- chunking и embeddings;
- dense search, BM25 и hybrid search;
- RRF-объединение результатов;
- optional reranking через 'BAAI/bge-reranker-v2-m3';
- CLI, FastAPI API и простой web-интерфейс;
- Docker Compose для FastAPI и Qdrant;
- evaluation-набор из 30 вопросов с 'Recall@k' и 'MRR'.

## Структура проекта

~~~text
.
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── evaluation/
│   ├── questions.json
│   └── evaluate_retrieval.py
└── rag_assistant/
    ├── api.py
    ├── config.py
    ├── ingest.py
    ├── llm.py
    ├── main.py
    ├── retriever.py
    ├── runtime.py
    ├── static/index.html
    └── docs/
~~~

## Архитектура

~~~text
Документы → очистка → chunking
                       ├── dense embeddings → Qdrant
                       └── текстовый payload → BM25

Вопрос → dense search + BM25 → RRF fusion → optional reranker → top-k → LLM
~~~

## Режимы поиска

### Dense

Семантический поиск по embeddings. Находит фрагменты, близкие по смыслу, даже
если формулировка вопроса отличается от текста документа.

### BM25

Лексический поиск по словам. Полезен для точных терминов, названий файлов,
параметров конфигурации и имён API.

### Hybrid

Объединяет dense и BM25 через Reciprocal Rank Fusion. Это основной режим
проекта: он учитывает и смысл вопроса, и точные совпадения слов.

### Hybrid + Reranker

Сначала выполняет hybrid search, затем пересортировывает кандидатов моделью
'BAAI/bge-reranker-v2-m3'. Режим обычно точнее, но медленнее на CPU.

По умолчанию используется 'hybrid', чтобы обычный запрос не загружал крупную
reranker-модель.

## Настройка окружения

Создайте '.env' в корне проекта:

~~~env
QDRANT_HOST=localhost
QDRANT_PORT=6333
EMBEDDING_MODEL=all-MiniLM-L6-v2
COLLECTION_NAME=docs
LLM_API_KEY=your_api_key_here
MODEL_NAME=openai/gpt-oss-20b
MODEL_CACHE_DIR=./model_cache
RETRIEVAL_MODE=hybrid
~~~

Не добавляйте '.env' в Git. Модели сохраняются в 'model_cache', чтобы не
скачиваться заново при каждом запуске.

Основные параметры retrieval находятся в 'rag_assistant/config.py':

~~~python
retrieval_mode = "hybrid"
retrieval_top_k = 15
final_top_k = 5
dense_weight = 0.6
bm25_weight = 0.4
rrf_k = 60
reranker_model = "BAAI/bge-reranker-v2-m3"
~~~

## Запуск через Docker

~~~bash
docker compose up -d
~~~

Web-интерфейс:

~~~text
http://localhost:8000/
~~~

Swagger:

~~~text
http://localhost:8000/docs
~~~

Проверка контейнеров и логов:

~~~bash
docker compose ps
docker compose logs -f api
~~~

Остановка:

~~~bash
docker compose down
~~~

В development-режиме 'rag_assistant', 'evaluation' и 'model_cache' подключены
в контейнер через volumes. После изменения Python или HTML-файлов достаточно:

~~~bash
docker compose restart api
~~~

После изменения 'Dockerfile' или 'requirements.txt':

~~~bash
docker compose build api
docker compose up -d
~~~

## Web-интерфейс

Frontend находится в 'rag_assistant/static/index.html' и доступен через '/'.
Он позволяет:

- задать вопрос;
- выбрать Dense, BM25, Hybrid или Hybrid + Reranker;
- увидеть ответ и источники;
- увидеть время полного запроса;
- проверить состояние API;
- переиндексировать документы.

Таймер измеряет путь:

~~~text
браузер → FastAPI → retrieval → LLM → браузер
~~~

Кнопка переиндексации пересоздаёт коллекцию Qdrant и загружает документы из
'rag_assistant/docs'. В production этот endpoint нужно закрыть авторизацией.

## Индексация документов

Положите документы в:

~~~text
rag_assistant/docs
~~~

Переиндексация через CLI:

~~~bash
python -m rag_assistant.main reindex
~~~

Переиндексация через API:

~~~bash
curl -X POST http://localhost:8000/reindex
~~~

## CLI

~~~bash
python -m rag_assistant.main ask "что такое FastAPI?" --retrieval-mode dense
python -m rag_assistant.main ask "что такое FastAPI?" --retrieval-mode bm25
python -m rag_assistant.main ask "что такое FastAPI?" --retrieval-mode hybrid
python -m rag_assistant.main ask "что такое FastAPI?" --retrieval-mode hybrid_rerank
~~~

## API

### GET /health

Проверяет состояние сервиса и имя коллекции.

### POST /ask

Пример запроса:

~~~json
{
  "query": "Что такое FastAPI?",
  "retrieval_mode": "hybrid"
}
~~~

Пример ответа:

~~~json
{
  "answer": "...",
  "sources": [
    {"source": "fast.md", "chunk_id": 2}
  ]
}
~~~

Поддерживаемые режимы: 'dense', 'bm25', 'hybrid', 'hybrid_rerank'.

## Evaluation

Датасет из 30 вопросов находится в:

~~~text
evaluation/questions.json
~~~

Каждый вопрос содержит эталонный документ. Оценка выполняется по 'source', а не
по фиксированному 'chunk_id', потому что при изменении 'chunk_size' границы
чанков меняются.

- 'Recall@k' — найден ли релевантный документ среди первых 'k' результатов;
- 'MRR' — насколько высоко в выдаче находится первый релевантный результат.

### Быстрый запуск локальным Python

Qdrant должен работать в Docker, а в '.env' должны быть:

~~~env
QDRANT_HOST=localhost
QDRANT_PORT=6333
~~~

~~~powershell
.\venv\Scripts\python.exe evaluation\evaluate_retrieval.py --modes hybrid --chunk-sizes 100
~~~

### Сравнение hybrid и reranker

~~~powershell
.\venv\Scripts\python.exe evaluation\evaluate_retrieval.py --modes hybrid,hybrid_rerank --chunk-sizes 100,200
~~~

### Запуск оценки в Docker

~~~bash
docker compose exec api python -m evaluation.evaluate_retrieval
~~~

Полное сравнение всех режимов и размеров чанков:

~~~bash
docker compose exec api python -m evaluation.evaluate_retrieval --modes dense,bm25,hybrid,hybrid_rerank --chunk-sizes 80,100,150,200
~~~

Результаты печатаются в консоль и сохраняются в:

~~~text
evaluation/results.json
~~~

По умолчанию сравниваются 'hybrid' и 'hybrid_rerank' для 'chunk_size=100' и
'chunk_size=200'. Скрипт создаёт временные Qdrant-коллекции и удаляет их после
проверки, поэтому основная коллекция приложения не изменяется.

## Локальный запуск без Docker API

Если Qdrant запущен через Docker, но FastAPI запускается из local virtualenv:

~~~powershell
.\venv\Scripts\python.exe -m uvicorn rag_assistant.api:app --reload
~~~

В этом случае API доступен по адресу 'http://localhost:8000/'.

При запуске API внутри Docker используйте 'QDRANT_HOST=qdrant', а при локальном
запуске — 'QDRANT_HOST=localhost'.
