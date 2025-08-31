import os
import gradio as gr
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.llms import HuggingFacePipeline
from transformers import pipeline

# -----------------------
# Ayarlar
# -----------------------
DATA_PATH = "data"  # PDF dosyalarının bulunduğu klasör
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
NUM_RESULTS = 5

# -----------------------
# Embedding ve FAISS
# -----------------------
embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# PDF dosyalarını oku ve parçala
all_docs = []
for filename in os.listdir(DATA_PATH):
    if filename.endswith(".pdf"):
        loader = PyPDFLoader(os.path.join(DATA_PATH, filename))
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        split_docs = splitter.split_documents(docs)
        all_docs.extend(split_docs)

# Vektör store oluştur
vector_store = FAISS.from_documents(all_docs, embeddings_model)
retriever = vector_store.as_retriever(search_kwargs={"k": NUM_RESULTS})

# -----------------------
# LLM (lokal, ücretsiz)
# -----------------------
# Küçük ve hızlı bir model seçtik (CPU ile de çalışır)
pipe = pipeline("text-generation", model="tiiuae/falcon-7b-instruct", max_new_tokens=256)
llm = HuggingFacePipeline(pipeline=pipe)

# RAG chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever
)

# -----------------------
# Gradio arayüzü
# -----------------------
def respond(message, history):
    response = qa_chain.run(message)
    history = history + [(message, response)]
    return history, history

chatbot = gr.ChatInterface(
    fn=respond,
    textbox=gr.Textbox(
        placeholder="Soru yazın...",
        container=False,
        autoscroll=True,
        scale=7
    ),
)

chatbot.launch(share=True)
