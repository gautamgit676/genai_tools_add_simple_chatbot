import os
from dotenv import load_dotenv

load_dotenv()


# 2. Load PDF

from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("samples.pdf")

docs = loader.load()

print(docs[0])


# 3. Split Documents

from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

split_docs = splitter.split_documents(docs)

print(len(split_docs))


# 4. Create Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings,  ChatGoogleGenerativeAI

# from langchain_google_genai import GoogleGenerativeAIEmbeddings

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)
print(embeddings.embed_query("What is the capital of France?"))


# 5. Create FAISS Vector DB

from langchain_community.vectorstores import FAISS

vectorstore = FAISS.from_documents(
    split_docs,
    embeddings
)

print("FAISS DB Created-=-==-=-=-==-=-=-=-=-=-=-=-=-=-=-=-=")


# 6. Save FAISS DB
vectorstore.save_local("faiss_index")



# 7. Load Existing FAISS DB

# Later you can load without rebuilding embeddings:
vectorstore = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

# 8. Create Retriever
retriever = vectorstore.as_retriever()


# 9. Search

results = retriever.invoke(" who loved one another very dearly")
print(results[0].page_content)