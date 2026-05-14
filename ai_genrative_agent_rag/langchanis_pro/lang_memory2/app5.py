# add fastapi and uvicorn to req.txt 

import os
from dotenv import load_dotenv

from fastapi import FastAPI

from pydantic import BaseModel

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain.agents import create_agent

from langchain_core.chat_history import InMemoryChatMessageHistory

from langchain_core.runnables.history import RunnableWithMessageHistory

from langchain.tools import tool

load_dotenv()

# FASTAPI APP
app = FastAPI()

# TOOL
@tool
def get_weather(city: str) -> str:
    """
    Get weather of a city
    """

    return f"The weather in {city} is 32°C"


# MODEL
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    convert_system_message_to_human=True
)

# AGENT
agent = create_agent(
    model=model,
    tools=[get_weather],
    system_prompt="You are a helpful assistant."
)

# MEMORY STORE
store = {}

# MEMORY FUNCTION
def get_session_history(session_id: str):

    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()

    return store[session_id]

# MEMORY WRAPPER
agent_with_memory = RunnableWithMessageHistory(
    agent,
    get_session_history,
    input_messages_key="messages"
)

# REQUEST MODEL
class ChatRequest(BaseModel):
    session_id: str
    message: str

# API ROUTE
@app.post("/chat")
async def chat(request: ChatRequest):

    try:

        response = agent_with_memory.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": request.message
                    }
                ]
            },

            config={
                "configurable": {
                    "session_id": request.session_id
                }
            }
        )

        ai_response = response["messages"][-1].content

        return {
            "response": ai_response
        }

    except Exception as e:

        return {
            "error": str(e)
        }