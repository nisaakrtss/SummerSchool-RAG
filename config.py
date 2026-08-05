import os

# Veritabanı ve veri yolları
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "rag_database.db")

# Foundry Local Model Ayarları
EMBEDDING_MODEL_NAME = "qwen3-embedding-0.6b"  # Yerel embedding modeli
LLM_MODEL_NAME = "phi-3.5-mini"                # Yerel LLM modeli