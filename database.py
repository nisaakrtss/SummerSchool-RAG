import sqlite3
import json
import numpy as np
from config import DB_PATH

def init_db():
    """SQLite veritabanını ve tabloları oluşturur."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text_content TEXT NOT NULL,
            embedding TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

def save_document_chunk(text, embedding):
    """Doküman parçasını ve embedding vektörünü kaydeder."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO documents (text_content, embedding) VALUES (?, ?)",
        (text, json.dumps(embedding))
    )
    conn.commit()
    conn.close()

def cosine_similarity(v1, v2):
    """İki vektör arasındaki Cosine Similarity değerini hesaplar."""
    a = np.array(v1)
    b = np.array(v2)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def get_top_chunks(query_embedding, top_k=3):
    """Soru embedding'ine en benzer top_k doküman parçasını getirir."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT id, text_content, embedding FROM documents")
    rows = cursor.fetchall()
    conn.close()

    results = []
    for row_id, text, emb_str in rows:
        emb = json.loads(emb_str)
        sim = cosine_similarity(query_embedding, emb)
        results.append((sim, text))

    # Benzerlik skoruna göre büyükten küçüğe sırala
    results.sort(key=lambda x: x[0], reverse=True)
    return results[:top_k]