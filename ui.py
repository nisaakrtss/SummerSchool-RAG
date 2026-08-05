import streamlit as st
from database import init_db, save_document_chunk, get_top_chunks
from models import FoundryManager

st.set_page_config(page_title="Local RAG Assistant", page_icon="🤖", layout="wide")

@st.cache_resource
def load_system():
    init_db()
    return FoundryManager()

foundry_manager = load_system()

st.title("🤖 Local RAG AI Assistant")
st.caption("Microsoft Foundry Local & SQLite İle İnternetsiz Doküman Q&A")

# Yan Menü: Doküman Yükleme
with st.sidebar:
    st.header("📄 Veri Tabanı Yönetimi")
    new_doc = st.text_area("Yeni Doküman / Metin Ekle:")
    if st.button("Veritabanına Kaydet"):
        if new_doc.strip():
            emb = foundry_manager.generate_embedding(new_doc)
            save_document_chunk(new_doc, emb)
            st.success("Doküman başarıyla kaydedildi ve vektörleştirildi!")
        else:
            st.warning("Lütfen metin girin.")

# Sohbet Ekranı
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Sorunuzu buraya yazın..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Alakalı dokümanlar getiriliyor ve yanıt üretiliyor..."):
            query_emb = foundry_manager.generate_embedding(prompt)
            top_chunks = get_top_chunks(query_emb, top_k=2)
            retrieved_texts = [text for score, text in top_chunks]
            
            answer = foundry_manager.generate_answer(retrieved_texts, prompt)
            st.markdown(answer)
            
            with st.expander("🔍 Çekilen Bağlam Parçaları (Retrieved Chunks)"):
                for idx, text in enumerate(retrieved_texts, 1):
                    st.write(f"**Parça {idx}:** {text}")

    st.session_state.messages.append({"role": "assistant", "content": answer})