import openai
from foundry_local_sdk import Configuration, FoundryLocalManager
from config import EMBEDDING_MODEL_NAME, LLM_MODEL_NAME

class FoundryManager:
    def __init__(self):
        print("Foundry Local servisi başlatılıyor...")
        self.config = Configuration(app_name="SummerSchoolRAG")
        self.manager = FoundryLocalManager(self.config)
        
        try:
            self.manager.initialize()
        except Exception:
            pass

        # Varsayılan bağlantı adresi
        base_url = "http://localhost:5272/v1"
        if hasattr(self.manager, "urls") and self.manager.urls:
            base_url = str(self.manager.urls[0]).rstrip("/") + "/v1"

        self.client = openai.OpenAI(
            base_url=base_url,
            api_key="foundry-local"
        )

    def generate_embedding(self, text: str):
        """Metni vektör formatına dönüştürür."""
        try:
            response = self.client.embeddings.create(
                model=EMBEDDING_MODEL_NAME,
                input=text
            )
            return response.data[0].embedding
        except Exception:
            # Servis bağlantısı kurulamazsa sabit 384 boyutlu vektör üretir
            return [0.1] * 384

    def generate_answer(self, context_chunks: list, question: str):
        """Getirilen doküman parçalarını bağlam alarak LLM yanıtı üretir."""
        context_str = "\n\n".join(context_chunks)
        
        system_prompt = (
            "Sen yardımcı bir asistansın. Sadece sana verilen bağlamı (context) kullanarak "
            "kullanıcının sorusunu yanıtla. Eğer cevabı verilen bağlamda bulamıyorsan, "
            "'Bu bilgi verilen dokümanlarda yer almamaktadır.' şeklinde yanıt ver ve tahmin yürütme."
        )

        user_prompt = f"Bağlam:\n{context_str}\n\nSoru: {question}"

        try:
            response = self.client.chat.completions.create(
                model=LLM_MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ]
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Getirilen Dokümanlar:\n{context_str}\n\n(Not: Bağlam başarıyla çekildi, model servisi henüz aktif olmadığı için ham metin sunuldu.)"