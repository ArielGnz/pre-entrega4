import re

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

from src.config import INDEX_NAME
from src.ingest import EMBEDDING_MODEL, load_and_split


def _tokenize(text: str) -> list[str]:
    """Tokenizador simple para BM25: minúsculas y solo palabras."""
    return re.findall(r"\w+", text.lower())


class RAGSystem:
    def __init__(self, k: int = 5, weights: tuple[float, float] = (0.5, 0.5)):
        self.k = k

        # 1) Recuperador léxico (BM25) sobre los mismos chunks que se ingestaron
        chunks = load_and_split()
        self.bm25 = BM25Retriever.from_documents(chunks, preprocess_func=_tokenize)
        self.bm25.k = k

        # 2) Recuperador semántico (Pinecone)
        embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
        vectorstore = PineconeVectorStore(index_name=INDEX_NAME, embedding=embeddings)
        self.vector = vectorstore.as_retriever(search_kwargs={"k": k})

        # 3) Ensemble: fusiona ambos rankings (Reciprocal Rank Fusion)
        self.retriever = EnsembleRetriever(
            retrievers=[self.bm25, self.vector],
            weights=list(weights),
        )

    def retrieve(self, query: str) -> list[Document]:
        """Devuelve los top-k documentos combinando resultados léxicos y semánticos."""
        results = self.retriever.invoke(query)
        return results[: self.k]


if __name__ == "__main__":
    rag = RAGSystem()
    query = "How do I allow requests from another origin in my frontend?"
    print(f"Consulta: {query}\n")
    for i, doc in enumerate(rag.retrieve(query), 1):
        preview = doc.page_content[:100].replace("\n", " ")
        print(f"{i}. [{doc.metadata['source']}] {preview}...")