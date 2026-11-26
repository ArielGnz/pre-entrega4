from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

from src.config import INDEX_NAME

DATA_DIR = Path("data/docs")
EMBEDDING_MODEL = "text-embedding-3-small"  # 1536 dims, coincide con el índice


def load_documents() -> list[Document]:
    docs = []
    for path in sorted(DATA_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        docs.append(Document(page_content=text, metadata={"source": path.name}))
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
    )
    chunks = splitter.split_documents(docs)
    # Numeramos los chunks por documento (sirve para IDs estables)
    counters = {}
    for chunk in chunks:
        src = chunk.metadata["source"]
        counters[src] = counters.get(src, -1) + 1
        chunk.metadata["chunk_id"] = counters[src]
    return chunks


def load_and_split() -> list[Document]:
    """Reutilizable: el BM25 del paso 4 necesita los mismos chunks."""
    return split_documents(load_documents())


def ingest():
    chunks = load_and_split()
    print(f"{len(chunks)} chunks generados a partir de {DATA_DIR}")

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = PineconeVectorStore(index_name=INDEX_NAME, embedding=embeddings)

    # IDs determinísticos: si corrés la ingesta 2 veces, sobrescribe en vez de duplicar
    ids = [f"{c.metadata['source']}-{c.metadata['chunk_id']}" for c in chunks]
    vectorstore.add_documents(chunks, ids=ids)

    print(f"✔ {len(chunks)} chunks insertados en '{INDEX_NAME}'")


if __name__ == "__main__":
    ingest()