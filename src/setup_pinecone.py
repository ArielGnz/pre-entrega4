import time
from pinecone import Pinecone, ServerlessSpec
from src.config import PINECONE_API_KEY, INDEX_NAME

# text-embedding-3-small de OpenAI genera vectores de 1536 dimensiones
EMBEDDING_DIM = 1536


def setup_index():
    pc = Pinecone(api_key=PINECONE_API_KEY)

    existing = [idx["name"] for idx in pc.list_indexes()]

    if INDEX_NAME in existing:
        print(f"✔ El índice '{INDEX_NAME}' ya existe. No se crea de nuevo.")
    else:
        print(f"Creando índice '{INDEX_NAME}' (Serverless)...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBEDDING_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        # Esperar a que el índice esté listo
        while not pc.describe_index(INDEX_NAME).status["ready"]:
            print("  esperando que el índice esté listo...")
            time.sleep(2)
        print(f"✔ Índice '{INDEX_NAME}' creado.")

    stats = pc.Index(INDEX_NAME).describe_index_stats()
    print("Stats del índice:", stats)


if __name__ == "__main__":
    setup_index()