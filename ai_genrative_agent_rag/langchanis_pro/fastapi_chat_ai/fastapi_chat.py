import os
from dotenv import load_dotenv

from fastapi import FastAPI
from pydantic import BaseModel

# GEMINI
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)

# PINECONE
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore

# REDIS
from langchain_redis import RedisChatMessageHistory

# LANGCHAIN
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.prompts import ChatPromptTemplate

from langchain.chains.combine_documents import (
    create_stuff_documents_chain,
)

from langchain.chains.retrieval import (
    create_retrieval_chain,
)

# -----------------------------------
# LOAD ENV
# -----------------------------------
load_dotenv()

# -----------------------------------
# FASTAPI
# -----------------------------------
app = FastAPI()

# -----------------------------------
# GEMINI MODEL
# -----------------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
)

# -----------------------------------
# EMBEDDINGS
# -----------------------------------
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
)

# -----------------------------------
# PINECONE
# -----------------------------------
pc = Pinecone(
    api_key=os.getenv("PINECONE_API_KEY")
)

index_name = "pdf-chatbot"

vectorstore = PineconeVectorStore(
    index_name=index_name,
    embedding=embeddings,
)

# -----------------------------------
# RETRIEVER
# -----------------------------------
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# -----------------------------------
# PROMPT
# -----------------------------------
prompt = ChatPromptTemplate.from_template(
    """
You are a helpful AI assistant.

Answer ONLY from the provided context.

If answer is not available in context,
say "I don't know".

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
    prompt,
)

# -----------------------------------
# RAG CHAIN
# -----------------------------------
rag_chain = create_retrieval_chain(
    retriever,
    document_chain,
)

# -----------------------------------
# REDIS MEMORY
# -----------------------------------
def get_session_history(session_id: str):

    return RedisChatMessageHistory(
        session_id=session_id,
        redis_url="redis://localhost:6380",
    )

# -----------------------------------
# MEMORY WRAPPER
# -----------------------------------
chatbot = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
)

# -----------------------------------
# REQUEST MODEL
# -----------------------------------
class ChatRequest(BaseModel):

    session_id: str
    message: str

# -----------------------------------
# API ROUTE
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
            },
        )

        return {
            "response": response["answer"]
        }

    except Exception as e:

        return {
            "error": str(e)
        }




# import os
# from dotenv import load_dotenv

# from fastapi import FastAPI
# from pydantic import BaseModel

# # GOOGLE MODEL
# from langchain_google_genai import (
#     ChatGoogleGenerativeAI,
#     GoogleGenerativeAIEmbeddings
# )

# # PDF LOADER
# from langchain_community.document_loaders import PyPDFLoader

# # TEXT SPLITTER
# # from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# # PINECONE
# from langchain_pinecone import PineconeVectorStore

# # REDIS MEMORY
# from langchain_redis import RedisChatMessageHistory

# # MEMORY
# from langchain_core.runnables.history import RunnableWithMessageHistory

# # RAG
# # from langchain.chains import ConversationalRetrievalChain
# from langchain.chains.conversational_retrieval.base import ConversationalRetrievalChain
# # from langchain.chains.conversational_retrieval.base import ConversationalRetrievalChain
# # PINECONE CLIENT
# from pinecone import Pinecone

# load_dotenv()

# # ---------------------------------------
# # FASTAPI
# # ---------------------------------------
# app = FastAPI()

# # ---------------------------------------
# # GEMINI MODEL
# # ---------------------------------------
# llm = ChatGoogleGenerativeAI(
#     model="gemini-2.5-flash",
#     google_api_key=os.getenv("GOOGLE_API_KEY")
# )

# # ---------------------------------------
# # EMBEDDING MODEL
# # ---------------------------------------
# embeddings = GoogleGenerativeAIEmbeddings(
#     model="models/embedding-001",
#     google_api_key=os.getenv("GOOGLE_API_KEY")
# )

# # ---------------------------------------
# # LOAD PDF
# # ---------------------------------------
# loader = PyPDFLoader("pdfs/ai.pdf")

# documents = loader.load()

# # ---------------------------------------
# # SPLIT DOCUMENTS
# # ---------------------------------------
# text_splitter = RecursiveCharacterTextSplitter(
#     chunk_size=1000,
#     chunk_overlap=200
# )

# docs = text_splitter.split_documents(documents)

# # ---------------------------------------
# # PINECONE
# # ---------------------------------------
# pc = Pinecone(
#     api_key=os.getenv("PINECONE_API_KEY")
# )

# index_name = os.getenv("PINECONE_INDEX_NAME")

# # ---------------------------------------
# # VECTOR STORE
# # ---------------------------------------
# vectorstore = PineconeVectorStore.from_documents(
#     documents=docs,
#     embedding=embeddings,
#     index_name=index_name
# )

# # ---------------------------------------
# # RETRIEVER
# # ---------------------------------------
# retriever = vectorstore.as_retriever()

# # ---------------------------------------
# # CONVERSATIONAL RAG CHAIN
# # ---------------------------------------
# qa_chain = ConversationalRetrievalChain.from_llm(
#     llm=llm,
#     retriever=retriever
# )

# # ---------------------------------------
# # REDIS MEMORY
# # ---------------------------------------
# def get_session_history(session_id: str):

#     return RedisChatMessageHistory(
#         session_id=session_id,
#         redis_url=os.getenv("REDIS_URL")
#     )

# # ---------------------------------------
# # MEMORY WRAPPER
# # ---------------------------------------
# chain_with_memory = RunnableWithMessageHistory(
#     qa_chain,
#     get_session_history,
#     input_messages_key="question",
#     history_messages_key="chat_history"
# )

# # ---------------------------------------
# # REQUEST MODEL
# # ---------------------------------------
# class ChatRequest(BaseModel):
#     session_id: str
#     message: str

# # ---------------------------------------
# # CHAT API
# # ---------------------------------------
# @app.post("/chat")
# async def chat(request: ChatRequest):

#     try:

#         response = chain_with_memory.invoke(

#             {
#                 "question": request.message
#             },

#             config={
#                 "configurable": {
#                     "session_id": request.session_id
#                 }
#             }
#         )

#         return {
#             "response": response["answer"]
#         }

#     except Exception as e:

#         return {
#             "error": str(e)
#         }