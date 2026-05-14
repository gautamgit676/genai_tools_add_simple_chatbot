import os
from dotenv import load_dotenv
load_dotenv()

# =====================
# API KEYS
# =====================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("Missing GEMINI_API_KEY")

if not PINECONE_API_KEY:
    raise ValueError("Missing PINECONE_API_KEY")

# =====================
# IMPORTS
# =====================
from pinecone import Pinecone
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Pinecone as PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from fastapi import FastAPI
from pydantic import BaseModel

# =====================
# PINECONE INIT
# =====================
pc = Pinecone(api_key=PINECONE_API_KEY)

index_name = "latestone"

# Create index if not exists
if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=768,
        metric="cosine",
        spec={
            "serverless": {
                "cloud": "aws",
                "region": "us-east-1"
            }
        }
    )
    
index = pc.Index(index_name)

# =====================
# EMBEDDINGS (Gemini)
# =====================
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001"
)

# =====================
# VECTOR STORE (IMPORTANT FIX)
# =====================
vectorstore = PineconeVectorStore(
    index_name=index_name,
    embedding=embeddings
)

# =====================
# ADD DATA (only first time)
# =====================
texts = [
    "LangChain helps build AI applications",
    "Pinecone is a vector database",
    "FastAPI is used for backend APIs"
]

vectorstore.add_texts(texts)

retriever = vectorstore.as_retriever()

# =====================
# LLM (Gemini)
# =====================
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    temperature=0.7
)

# =====================
# PROMPT
# =====================
prompt = ChatPromptTemplate.from_template("""
Answer using only the context.

Context:
{context}

Question:
{question}
""")

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

# =====================
# RAG CHAIN (LCEL)
# =====================
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
)

# =====================
# FASTAPI APP
# =====================
app = FastAPI()

class Query(BaseModel):
    query: str

@app.get("/")
def home():
    return {"status": "Chatbot running"}

@app.post("/chat")
async def chat(req: Query):
    response = await rag_chain.ainvoke(req.query)
    return {"response": response.content}