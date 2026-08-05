# Local RAG AI Assistant (Microsoft Foundry Local)

Bu proje, Microsoft Foundry Local yaz okulu kapsamında yerel cihazda (offline) çalışan bir doküman soru-cevap asistanıdır.

## Özellikler
- **Çevrimdışı Çalışma:** İnternet bağlantısı gerektirmeden yerel model çıkarımı.
- **Vektör Arama & SQLite:** Doküman parçaları (chunks) SQLite veritabanında saklanır ve Cosine Similarity ile sorgulanır.
- **Kullanıcı Arayüzü:** Streamlit ile geliştirilmiş web arayüzü.

## Kurulum ve Çalıştırma
1. Bağımlılıkları yükleyin:
   ```bash
   pip install -r documents/data/src/requirements.txt