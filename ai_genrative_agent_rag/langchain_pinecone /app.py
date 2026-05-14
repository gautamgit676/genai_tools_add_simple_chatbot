import os
from dotenv import load_dotenv
load_dotenv()
from pinecone import Pinecone, ServerlessSpec

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI,
)

from langchain_pinecone import PineconeVectorStore

from langchain_community.document_loaders import PyPDFLoader

from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain.chains import RetrievalQA

# ==========================================
# Load ENV
# ==========================================

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
print(GOOGLE_API_KEY,'--=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-')
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

INDEX_NAME = "gemini-rag-index"

# ==========================================
# Gemini Embeddings
# ==========================================

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=GOOGLE_API_KEY
)

# ==========================================
# Pinecone Init
# ==========================================

pc = Pinecone(api_key=PINECONE_API_KEY)

existing_indexes = [index.name for index in pc.list_indexes()]

if INDEX_NAME not in existing_indexes:

    pc.create_index(
        name=INDEX_NAME,
        dimension=768,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

print("Pinecone connected")

# ==========================================
# Load PDF
# ==========================================

loader = PyPDFLoader("sample.pdf")

documents = loader.load()

print(f"Loaded {len(documents)} pages")

# ==========================================
# Split Documents
# ==========================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

docs = text_splitter.split_documents(documents)

print(f"Created {len(docs)} chunks")

# ==========================================
# Store in Pinecone
# ==========================================

vectorstore = PineconeVectorStore.from_documents(
    docs,
    embeddings,
    index_name=INDEX_NAME
)

print("Documents stored in Pinecone")

# ==========================================
# Gemini LLM
# ==========================================

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    google_api_key=GOOGLE_API_KEY
)

# ==========================================
# Retriever
# ==========================================

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# ==========================================
# RAG Chain
# ==========================================

qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff"
)

print("\nRAG READY")
print("Type exit to quit\n")

# ==========================================
# Chat Loop
# ==========================================

while True:

    query = input("You: ")

    if query.lower() == "exit":
        break

    response = qa.invoke({"query": query})

    print("\nAI:", response["result"])
    print()