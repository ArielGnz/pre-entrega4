
from src.config import (
    OPENAI_API_KEY,
    PINECONE_API_KEY,
    INDEX_NAME
)

print("OpenAI configurado:", bool(OPENAI_API_KEY))
print("Pinecone configurado:", bool(PINECONE_API_KEY))
print("Índice:", INDEX_NAME)
