import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

from src.rag_system import RAGSystem  # noqa: E402

K = 5

# Benchmark: cada pregunta tiene un único documento fuente conocido de antemano
BENCHMARK = [
    {
        "question": "How do I return a 404 error when an item is not found?",
        "expected_source": "handling-errors.md",
    },
    {
        "question": "How can I run a task after returning a response, like sending an email notification?",
        "expected_source": "background-tasks.md",
    },
    {
        "question": "How do I declare optional query parameters with default values?",
        "expected_source": "query-params.md",
    },
    {
        "question": "How do I receive a JSON request body using a Pydantic model?",
        "expected_source": "body.md",
    },
    {
        "question": "How do I restrict a path parameter to a set of predefined values using an Enum?",
        "expected_source": "path-params.md",
    },
]


def recall_at_k(retrieved_sources: list[str], expected: str) -> float:
    """1.0 si el documento correcto está entre los k recuperados, 0.0 si no."""
    return 1.0 if expected in retrieved_sources else 0.0


def precision_at_k(retrieved_sources: list[str], expected: str, k: int = K) -> float:
    """Proporción de los k recuperados que pertenecen al documento correcto."""
    relevant = sum(1 for s in retrieved_sources[:k] if s == expected)
    return relevant / k


def main():
    print("Inicializando RAGSystem (BM25 + Pinecone)...\n")
    rag = RAGSystem(k=K)

    recalls, precisions = [], []

    for i, item in enumerate(BENCHMARK, 1):
        docs = rag.retrieve(item["question"])
        sources = [d.metadata.get("source", "?") for d in docs]

        r = recall_at_k(sources, item["expected_source"])
        p = precision_at_k(sources, item["expected_source"])
        recalls.append(r)
        precisions.append(p)

        print(f"[{i}] {item['question']}")
        print(f"    Esperado:     {item['expected_source']}")
        print(f"    Recuperados:  {sources}")
        print(f"    Recall@{K}: {r:.2f} | Precision@{K}: {p:.2f}\n")

    # ---- Reporte ----
    avg_recall = sum(recalls) / len(recalls)
    avg_precision = sum(precisions) / len(precisions)

    print("=" * 60)
    print("RESUMEN DE EVALUACIÓN")
    print("=" * 60)
    print(f"{'#':<3}{'Documento esperado':<24}{'Recall@5':>10}{'Precision@5':>14}")
    print("-" * 60)
    for i, (item, r, p) in enumerate(zip(BENCHMARK, recalls, precisions), 1):
        print(f"{i:<3}{item['expected_source']:<24}{r:>10.2f}{p:>14.2f}")
    print("-" * 60)
    print(f"{'PROMEDIO':<27}{avg_recall:>10.2f}{avg_precision:>14.2f}")
    print("=" * 60)
    print(
        f"El documento correcto apareció en el top-{K} en "
        f"{int(sum(recalls))}/{len(recalls)} consultas. "
        f"En promedio, {avg_precision:.0%} de los resultados recuperados "
        f"provienen del documento relevante."
    )


if __name__ == "__main__":
    main()