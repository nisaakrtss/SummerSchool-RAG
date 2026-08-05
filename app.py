import os
from database import init_db, save_document_chunk, get_top_chunks
from models import FoundryManager

def main():
    print("--- Local RAG Asistanı Başlatılıyor ---")
    init_db()

    # Foundry Local modellerini yükle
    foundry_manager = FoundryManager()

    # Örnek bilgi tabanı dokümanları
    knowledge_base = [
        "Microsoft Foundry Local, LLM ve Embedding modellerini internet bağlantısı gerektirmeden yerel cihazlarda çalıştırmak için tasarlanmış bir SDK ve çalışma zamanıdır.",
        "RAG (Retrieval-Augmented Generation) mimarisi, kullanıcının sorusuna en uygun metin parçalarını bir veritabanından çekip dil modeline bağlam olarak sunar.",
        "Zonguldak Bülent Ecevit Üniversitesi Bilgisayar Mühendisliği öğrencileri yaz okulunda çevrimdışı çalışan bir RAG projesi geliştirmektedir.",
        "SQLite veritabanı, sunucu kurulumu gerektirmeyen tek bir dosya halinde çalışan hafif bir veritabanı motorudur."
    ]

    print("\n[1/3] Dokümanlar vektörleştirilip SQLite'a kaydediliyor...")
    for doc in knowledge_base:
        emb = foundry_manager.generate_embedding(doc)
        save_document_chunk(doc, emb)
    print("Tüm dokümanlar başarıyla yüklendi!")

    print("\n--- Soru-Cevap Modu (Çıkmak için 'q' yazın) ---")
    while True:
        user_query = input("\nSoru girin: ")
        if user_query.lower() == 'q':
            break

        print("[2/3] Alakalı doküman parçaları getiriliyor...")
        query_emb = foundry_manager.generate_embedding(user_query)
        top_chunks = get_top_chunks(query_emb, top_k=2)

        retrieved_texts = [text for score, text in top_chunks]

        print("[3/3] Yanıt üretiliyor...")
        answer = foundry_manager.generate_answer(retrieved_texts, user_query)

        print("\n=== YANIT ===")
        print(answer)

if __name__ == "__main__":
    main()