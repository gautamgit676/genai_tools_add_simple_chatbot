import os
from dotenv import load_dotenv

# LangChain imports
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

# LangChain + Gemini
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# Memory
from langchain.memory import ConversationBufferWindowMemory

# PDF + Text Split
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Pinecone
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore

# Prompt + Chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser


# -----------------------------
# 1. Load API keys
# -----------------------------
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

# -----------------------------
# 2. Load PDF
# -----------------------------
loader = PyPDFLoader("books.pdf")   # 👈 replace with your file
documents = loader.load()

# -----------------------------
# 3. Split into chunks
# -----------------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=30
)
chunks = text_splitter.split_documents(documents)

# ⚠️ Avoid timeout during testing
chunks = chunks[:50]

# -----------------------------
# 4. Create embeddings
# -----------------------------
# embeddings = GoogleGenerativeAIEmbeddings(
#     model="models/embedding-001",
#     google_api_key=GOOGLE_API_KEY
# )

embeddings = GoogleGenerativeAIEmbeddings(
    model="text-embedding-004",
    google_api_key=GOOGLE_API_KEY
)
# embeddings = GoogleGenerativeAIEmbeddings(
#     model="models/text-embedding-004",
#     google_api_key=GOOGLE_API_KEY
# )

# -----------------------------
# 5. Setup Pinecone
# -----------------------------
pc = Pinecone(api_key=PINECONE_API_KEY)

index_name = "langchain-chatbot"

# Create index if not exists
if index_name not in [i.name for i in pc.list_indexes()]:
    pc.create_index(
        name=index_name,
        dimension=768,   # Gemini embedding size
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

# -----------------------------
# 6. Store in Pinecone
# -----------------------------
vectorstore = PineconeVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
    index_name=index_name
)

retriever = vectorstore.as_retriever()

# -----------------------------
# 7. Model
# -----------------------------
model = ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview",
    google_api_key=GOOGLE_API_KEY
)

# -----------------------------
# 8. Memory (last 5 chats)
# -----------------------------
memory = ConversationBufferWindowMemory(
    k=5,
    memory_key="chat_history",
    return_messages=True
)

# -----------------------------
# 9. Prompt
# -----------------------------
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Answer ONLY from the given context."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "Context:\n{context}\n\nQuestion:\n{input}")
])

# -----------------------------
# 10. Chain
# -----------------------------
parser = StrOutputParser()
chain = prompt | model | parser

# -----------------------------
# 11. Context function
# -----------------------------
def get_context(query):
    docs = retriever.get_relevant_documents(query)
    return "\n\n".join([doc.page_content for doc in docs])

# -----------------------------
# 12. Chat loop
# -----------------------------
print("🔥 Pinecone PDF Chatbot with Memory (type 'exit' to quit)\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    # Load memory
    chat_history = memory.load_memory_variables({})["chat_history"]

    # Get context from Pinecone
    context = get_context(user_input)

    # Generate response
    response = chain.invoke({
        "input": user_input,
        "chat_history": chat_history,
        "context": context
    })

    print("AI:", response)

    # Save memory
    memory.save_context(
        {"input": user_input},
        {"output": response}
    )