# RAG Híbrido con Pinecone (BM25 + Vectorial)

Sistema de recuperación híbrido que combina búsqueda **léxica (BM25)** y **semántica (embeddings en Pinecone)** mediante un `EnsembleRetriever` de LangChain, evaluado con **Recall@5** y **Precision@5** sobre la documentación de FastAPI.

## Estructura del proyecto

```
.
├── .env.example            # Plantilla de variables de entorno
├── requirements.txt
├── check_config.py         # Verifica que las variables estén cargadas
├── evaluate.py             # Benchmark + métricas (Recall@5, Precision@5)
├── data/docs/              # Documentos descargados (FastAPI docs, markdown)
└── src/
    ├── config.py           # Carga de variables desde .env
    ├── setup_pinecone.py   # Crea el índice Serverless si no existe
    ├── download_docs.py    # Descarga el dataset
    ├── ingest.py           # Chunking + embeddings + upsert a Pinecone
    └── rag_system.py       # Clase RAGSystem con EnsembleRetriever
```

## Arquitectura

1. **Ingesta:** 8 páginas del tutorial de FastAPI → `RecursiveCharacterTextSplitter` (chunk_size=800, overlap=100) → 86 chunks → embeddings `text-embedding-3-small` (1536 dim) → Pinecone. Cada vector guarda en la metadata el contenido (`text`), la fuente (`source`) y el número de chunk (`chunk_id`).
2. **Recuperación híbrida (`RAGSystem`):**
   - `BM25Retriever` (léxico) sobre los mismos chunks, en memoria.
   - Retriever de Pinecone (semántico, similitud coseno).
   - `EnsembleRetriever` con pesos 0.5 / 0.5, que fusiona ambos rankings con *Reciprocal Rank Fusion* y devuelve el top-5.

## Cómo replicar el índice

### 1. Clonar e instalar

```bash
git clone <URL-del-repo>
cd <carpeta-del-repo>
python -m venv venv
# Windows
.\venv\Scripts\Activate.ps1
# Linux / macOS
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configurar variables de entorno

Copiar `.env.example` a `.env` y completar:

```
PINECONE_API_KEY=tu_api_key_de_pinecone
OPENAI_API_KEY=tu_api_key_de_openai
INDEX_NAME=rag-hybrid-index
```

> El nombre del índice solo admite minúsculas, números y guiones.

Verificar la configuración:

```bash
python check_config.py
```

### 3. Crear el índice en Pinecone (Serverless)

```bash
python -m src.setup_pinecone
```

Verifica si el índice existe; si no, lo crea con `dimension=1536`, `metric=cosine`, `ServerlessSpec(cloud="aws", region="us-east-1")`.

### 4. Descargar el dataset e ingestar

```bash
python -m src.download_docs
python -m src.ingest
```

La ingesta usa IDs determinísticos (`<archivo>-<chunk_id>`), así que puede ejecutarse más de una vez sin duplicar vectores. Al terminar, `python -m src.setup_pinecone` debería mostrar `total_vector_count: 86`.

### 5. Probar el recuperador

```bash
python -m src.rag_system
```

### 6. Ejecutar la evaluación

```bash
python evaluate.py
```

## Evaluación

**Benchmark:** 5 preguntas con su documento fuente conocido de antemano.

- **Recall@5:** ¿el documento correcto aparece entre los 5 recuperados? (1 / 0)
- **Precision@5:** proporción de los 5 chunks recuperados que provienen del documento correcto.

| # | Pregunta | Documento esperado | Recall@5 | Precision@5 |
|---|----------|--------------------|---------:|------------:|
| 1 | How do I return a 404 error when an item is not found? | handling-errors.md | 1.00 | 0.80 |
| 2 | How can I run a task after returning a response, like sending an email notification? | background-tasks.md | 1.00 | 1.00 |
| 3 | How do I declare optional query parameters with default values? | query-params.md | 1.00 | 0.80 |
| 4 | How do I receive a JSON request body using a Pydantic model? | body.md | 1.00 | 1.00 |
| 5 | How do I restrict a path parameter to a set of predefined values using an Enum? | path-params.md | 1.00 | 0.60 |
| | **Promedio** | | **1.00** | **0.84** |

### Conclusiones

- **Recall@5 = 1.00:** el documento correcto apareció en el top-5 en las 5 consultas, y en todos los casos ocupó la **primera posición**.
- **Precision@5 = 0.84:** en promedio, 4 de cada 5 chunks recuperados pertenecen al documento relevante. Los chunks que no coinciden vienen de páginas relacionadas temáticamente (por ejemplo, `query-params.md` cuando se pregunta por path parameters), lo que es esperable porque esos documentos comparten vocabulario y ejemplos de código.
- La combinación de BM25 y búsqueda vectorial aprovecha las coincidencias exactas de términos técnicos (`Enum`, `404`, `BackgroundTasks`) y, a la vez, la similitud semántica cuando la pregunta está formulada con otras palabras.

## Tecnologías

Python 3.12 · LangChain (`langchain-classic`, `langchain-community`, `langchain-openai`, `langchain-pinecone`) · Pinecone Serverless · OpenAI Embeddings · rank_bm25