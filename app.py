import os
import chainlit as cl
from dotenv import load_dotenv
from pypdf import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

# 🔹 NEW: HF Inference API embeddings (torch-free)
from langchain_huggingface import HuggingFaceEndpointEmbeddings

from langchain_groq import ChatGroq

# --------------------------------------------------
# Load env
# --------------------------------------------------
load_dotenv()

HF_API_TOKEN = os.getenv("HF_API_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# --------------------------------------------------
# Load PDF
# --------------------------------------------------
reader = PdfReader("data/Sayandeep's Resume.pdf")
text = "\n".join(
    page.extract_text()
    for page in reader.pages
    if page.extract_text()
)

# --------------------------------------------------
# Chunking
# --------------------------------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)
chunks = splitter.split_text(text)

# --------------------------------------------------
# ✅ Embeddings (REFERENCE-BASED, REMOTE)
# --------------------------------------------------
embeddings = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
    task="feature-extraction",
    huggingfacehub_api_token=HF_API_TOKEN,
)

vectorstore = FAISS.from_texts(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# --------------------------------------------------
# Groq LLM
# --------------------------------------------------
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=GROQ_API_KEY,
    temperature=0
)

# --------------------------------------------------
# Chainlit UI
# --------------------------------------------------
@cl.on_message
async def main(message: cl.Message):
    docs = retriever.invoke(message.content)

    context = "\n\n".join(doc.page_content for doc in docs)

    prompt = f"""
Answer ONLY using the context below.
If the answer is not in the context, say you don't know.

Context:
{context}

Question:
{message.content}

Answer:
"""

    response = llm.invoke(prompt)
    await cl.Message(content=response.content).send()
