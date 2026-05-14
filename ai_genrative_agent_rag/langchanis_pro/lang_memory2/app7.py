import os
from datetime import datetime
from dotenv import load_dotenv

from fastapi import FastAPI
from pydantic import BaseModel

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_redis import RedisChatMessageHistory

from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.messages import HumanMessage

from langchain.tools import tool

load_dotenv()

# ---------------------------
# FASTAPI APP
# ---------------------------
app = FastAPI()

# ---------------------------
# TOOL
# ---------------------------
@tool
def fetch_today_date_time() -> str:
    """this tool fetches the current date and time"""
    now = datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S")

# ---------------------------
# MODEL
# ---------------------------
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    convert_system_message_to_human=True
)

# ---------------------------
# SIMPLE CHAIN (NO create_agent)
# ---------------------------
chain = model

# ---------------------------
# REDIS MEMORY
# ---------------------------
def get_session_history(session_id: str):

    return RedisChatMessageHistory(
        session_id=session_id,
        redis_url="redis://localhost:6380"
    )

# ---------------------------
# MEMORY WRAPPER
# ---------------------------
chain_with_memory = RunnableWithMessageHistory(
    chain,
    get_session_history,
)

# ---------------------------
# REQUEST MODEL
# ---------------------------
class ChatRequest(BaseModel):
    session_id: str
    message: str

# ---------------------------
# API
# ---------------------------
@app.post("/chat")
async def chat(request: ChatRequest):

    try:

        response = chain_with_memory.invoke(

            [HumanMessage(content=request.message)],

            config={
                "configurable": {
                    "session_id": request.session_id
                }
            }
        )

        return {
            "response": response.content
        }

    except Exception as e:
        return {"error": str(e)}