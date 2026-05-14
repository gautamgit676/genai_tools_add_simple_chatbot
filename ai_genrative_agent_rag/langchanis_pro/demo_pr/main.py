import os
from dotenv import load_dotenv

from fastapi import FastAPI
from pydantic import BaseModel

# GOOGLE GEMINI
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)

# PDF LOADER
from langchain_community.document_loaders import PyPDFLoader

# TEXT SPLITTER
from langchain_text_splitters import RecursiveCharacterTextSplitter

# CHROMA VECTOR DB
from langchain_chroma import Chroma

# REDIS MEMORY
from langchain_redis import RedisChatMessageHistory

# MEMORY WRAPPER
from langchain_core.runnables.history import RunnableWithMessageHistory

# PROMPTS
from langchain_core.prompts import ChatPromptTemplate

# NEW RAG CHAINS
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain

# -----------------------------------
# LOAD ENV
# -----------------------------------
load_dotenv()

# -----------------------------------
# FASTAPI
# -----------------------------------
app = FastAPI()

# -----------------------------------
# LOAD PDF
# -----------------------------------
loader = PyPDFLoader("document.pdf")

docs = loader.load()

# -----------------------------------
# SPLIT DOCUMENTS
# -----------------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

split_docs = splitter.split_documents(docs)

# -----------------------------------
# EMBEDDINGS
# -----------------------------------
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# -----------------------------------
# VECTOR DB (LOCAL SQLITE)
# -----------------------------------
vectorstore = Chroma.from_documents(
    documents=split_docs,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

# -----------------------------------
# RETRIEVER
# -----------------------------------
retriever = vectorstore.as_retriever()

# -----------------------------------
# GEMINI MODEL
# -----------------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# -----------------------------------
# PROMPT
# -----------------------------------
prompt = ChatPromptTemplate.from_template(
    """
Answer the question based on the context below.

Context:
{context}

Question:
{input}
"""
)

# -----------------------------------
# DOCUMENT CHAIN
# -----------------------------------
document_chain = create_stuff_documents_chain(
    llm,
    prompt
)

# -----------------------------------
# RAG CHAIN
# -----------------------------------
rag_chain = create_retrieval_chain(
    retriever,
    document_chain
)

# -----------------------------------
# REDIS MEMORY
# -----------------------------------
def get_session_history(session_id: str):

    return RedisChatMessageHistory(
        session_id=session_id,
        redis_url="redis://localhost:6380"
    )

# -----------------------------------
# MEMORY + RAG
# -----------------------------------
chatbot = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history"
)

# -----------------------------------
# REQUEST MODEL
# -----------------------------------
class ChatRequest(BaseModel):
    session_id: str
    message: str

# -----------------------------------
# API
# -----------------------------------
@app.post("/chat")
async def chat(request: ChatRequest):

    try:

        response = chatbot.invoke(

            {
                "input": request.message
            },

            config={
                "configurable": {
                    "session_id": request.session_id
                }
            }
        )

        return {
            "response": response["answer"]
        }

    except Exception as e:

        return {
            "error": str(e)
        }