import os
from dotenv import load_dotenv

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings
)

from langchain_community.document_loaders import (
    PyPDFLoader
)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from langchain_pinecone import PineconeVectorStore

load_dotenv()

# EMBEDDINGS
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# LOAD PDF
loader = PyPDFLoader("sample.pdf")

documents = loader.load()

# SPLIT
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

docs = splitter.split_documents(documents)

# STORE IN PINECONE
vectorstore = PineconeVectorStore.from_documents(
    docs,
    embedding=embeddings,
    index_name="pdf-chatbot"
)

print("PDF uploaded successfully")



