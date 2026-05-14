import os
from dotenv import load_dotenv

load_dotenv()

# =========================================================
# LOAD PDF
# =========================================================
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("samples.pdf")

docs = loader.load()

print("✅ PDF Loaded")


# =========================================================
# SPLIT DOCUMENTS
# =========================================================
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

split_docs = splitter.split_documents(docs)

print("✅ Total Chunks:", len(split_docs))


# =========================================================
# EMBEDDINGS + LLM
# =========================================================
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

print("✅ Embeddings Ready")


llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

print("✅ LLM Ready")


# =========================================================
# CREATE FAISS VECTOR DB
# =========================================================
from langchain_community.vectorstores import FAISS

vectorstore = FAISS.from_documents(
    split_docs,
    embeddings
)

print("✅ FAISS DB Created")


# =========================================================
# SAVE VECTOR DB
# =========================================================
vectorstore.save_local("faiss_index")

print("✅ FAISS Saved")


# =========================================================
# LOAD VECTOR DB
# =========================================================
vectorstore = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

print("✅ FAISS Loaded")


# =========================================================
# RETRIEVER use for RAG and question rewriting
# =========================================================
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

print("✅ Retriever Ready")


# =========================================================
# CHAT HISTORY
# =========================================================
chat_history = []


# =========================================================
# QUESTION REWRITER
# =========================================================
def rewrite_question(question, chat_history):

    recent_history = "\n".join(chat_history[-6:])

    rewrite_prompt = f"""
You are a query rewriting assistant.

Convert follow-up questions into standalone questions.

Chat History:
{recent_history}

Follow-up Question:
{question}

Standalone Question:
"""

    rewritten = llm.invoke(rewrite_prompt)

    return rewritten.content.strip()


# =========================================================
# CHAT LOOP
# =========================================================
print("\n===================================")
print(" Conversational Memory RAG Chatbot ")
print(" Type 'exit' to stop")
print("===================================")

while True:

    question = input("\nYou: ")

    if question.lower() == "exit":
        break

    # =====================================================
    # STEP 1 → REWRITE QUESTION
    # =====================================================
    standalone_question = rewrite_question(
        question,
        chat_history
    )

    print("\n✅ Standalone Question:")
    print(standalone_question)

    # =====================================================
    # STEP 2 → RETRIEVE RELEVANT DOCS
    # =====================================================
    docs = retriever.invoke(standalone_question)

    # =====================================================
    # STEP 3 → BUILD CONTEXT
    # =====================================================
    if docs:

        context = "\n\n".join(
            [doc.page_content for doc in docs]
        )

    else:

        context = ""

    # =====================================================
    # STEP 4 → FINAL PROMPT
    # =====================================================
    prompt = f"""
You are a helpful AI assistant.

Rules:

1. Use PDF context if relevant.
2. If PDF does not contain the answer,
   use your own general knowledge.
3. Understand follow-up questions.
4. Use chat history when needed.
5. Give clear answers.

CHAT HISTORY:
{chat_history}

PDF CONTEXT:
{context}

QUESTION:
{standalone_question}

"""

    # =====================================================
    # STEP 5 → GENERATE RESPONSE
    # =====================================================
    response = llm.invoke(prompt)

    # =====================================================
    # STEP 6 → SHOW PDF SOURCES
    # =====================================================
    if docs:

        print("\n========== PDF SOURCES ==========")

        for i, doc in enumerate(docs):

            print(f"\nChunk {i+1}")

            print(f"Page: {doc.metadata.get('page')}")

            print(doc.page_content[:400])

            print("\n--------------------------")

    else:

        print("\n========== AI KNOWLEDGE ==========")

    # =====================================================
    # STEP 7 → FINAL RESPONSE
    # =====================================================
    print("\n========== AI RESPONSE ==========")

    print(response.content)

    # =====================================================
    # STEP 8 → STORE NORMAL CHAT MEMORY
    # =====================================================
    chat_history.append(f"User: {question}")

    chat_history.append(f"AI: {response.content}")

    # =====================================================
    # STEP 9 → STORE CONVERSATION IN FAISS
    # =====================================================
    from langchain_core.documents import Document

    conversation_doc = Document(page_content=f"""User: {question}.. AI: {response.content}""")

    vectorstore.add_documents([conversation_doc])

    print("\n✅ Conversation stored in FAISS")