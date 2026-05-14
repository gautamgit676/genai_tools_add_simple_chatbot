# add fastapi and uvicorn to req.txt 

import os
from datetime import datetime
from dotenv import load_dotenv

from fastapi import FastAPI
from pydantic import BaseModel

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain.agents import create_agent

from langchain_redis import RedisChatMessageHistory

from langchain_core.runnables.history import RunnableWithMessageHistory

from langchain_core.messages import HumanMessage

from langchain.tools import tool

# -----------------------------------
# LOAD ENV
# -----------------------------------
load_dotenv()

# -----------------------------------
# FASTAPI APP
# -----------------------------------
app = FastAPI()

# -----------------------------------
# TOOL
# -----------------------------------
@tool
def fetch_today_date_time() -> str:
    """Fetch current date and time"""

    now = datetime.now()

    return now.strftime("%Y-%m-%d %H:%M:%S")


# -----------------------------------
# MODEL
# -----------------------------------
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    convert_system_message_to_human=True
    
)

# -----------------------------------
# AGENT
# -----------------------------------
agent = create_agent(
    model=model,
    tools=[fetch_today_date_time],

    system_prompt="""
    
You are a helpful AI assistant.

Remember previous conversation from chat history.

Use tools whenever needed.
"""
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
# MEMORY WRAPPER
# -----------------------------------
agent_with_memory = RunnableWithMessageHistory(
    agent,
    get_session_history,
    input_messages_key="messages",
    # history_messages_key="history",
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

        response = agent_with_memory.invoke(

            {
                "messages": [
                    HumanMessage(content=request.message)
                ]
            },

            config={
                "configurable": {
                    "session_id": request.session_id
                }
            }
        )

        ai_messages = response["messages"][-1].content

        # DEBUG HISTORY
        history = get_session_history(request.session_id)

        print("\n========== CHAT HISTORY ==========")

        for msg in history.messages:
            print(msg)

        print("==================================\n")

        return {
            "response": ai_messages
        }

    except Exception as e:

        return {
            "error": str(e)
        }







# import os
# from dotenv import load_dotenv

# from fastapi import FastAPI
# from pydantic import BaseModel
# from langchain.agents import create_agent

# from langchain_google_genai import ChatGoogleGenerativeAI

# from langchain_redis import RedisChatMessageHistory

# from langchain_core.runnables.history import RunnableWithMessageHistory

# from langchain_core.messages import HumanMessage

# load_dotenv()
# from datetime import datetime
# from langchain.tools import tool
# # add fastapi and uvicorn to requirements.txt



# # LOAD ENV
# load_dotenv()

# # FASTAPI APP
# app = FastAPI()

# # ---------------------------------------------------
# # TOOL
# # ---------------------------------------------------
# @tool
# def fetch_today_date_time() -> str:
#     """
#     Fetch current date and time
#     """

#     now = datetime.now()

#     return now.strftime("%Y-%m-%d %H:%M:%S")


# # ---------------------------------------------------
# # MODEL
# # ---------------------------------------------------
# model = ChatGoogleGenerativeAI(
#     model="gemini-2.5-flash",
#     google_api_key=os.getenv("GOOGLE_API_KEY"),
#     convert_system_message_to_human=True
# )

# # ---------------------------------------------------
# # AGENT
# # ---------------------------------------------------
# agent = create_agent(
#     model=model,
#     tools=[fetch_today_date_time],
#     system_prompt="""
#     You are a helpful AI assistant.
    
#     Use tools whenever needed.
#     """
# )

# # ---------------------------------------------------
# # REDIS MEMORY
# # ---------------------------------------------------
# def get_session_history(session_id: str):

#     return RedisChatMessageHistory(
#         session_id=session_id,
#         redis_url="redis://localhost:6380"
#     )

# # ---------------------------------------------------
# # MEMORY WRAPPER
# # ---------------------------------------------------
# agent_with_memory = RunnableWithMessageHistory(
#     agent,
#     get_session_history,
#     input_messages_key="messages",
#     history_messages_key="history"
# )

# # ---------------------------------------------------
# # REQUEST MODEL
# # ---------------------------------------------------
# class ChatRequest(BaseModel):

#     session_id: str
#     message: str

# # ---------------------------------------------------
# # CHAT API
# # ---------------------------------------------------
# @app.post("/chat")
# async def chat(request: ChatRequest):

#     try:

#         # AGENT INVOKE
#         response = agent_with_memory.invoke(

#             {
#                 "messages": [
#                     HumanMessage(content=request.message)
#                 ],

#                 # IMPORTANT FOR MEMORY
#                 "history": []
#             },

#             config={
#                 "configurable": {
#                     "session_id": request.session_id
#                 }
#             }
#         )

#         # FINAL AI RESPONSE
#         ai_response = response["messages"][-1].content

#         # DEBUG MEMORY
#         history = get_session_history(request.session_id)

#         print("\n========== CHAT HISTORY ==========")

#         for msg in history.messages:
#             print(msg)

#         print("==================================\n")

#         return {
#             "response": ai_response
#         }

#     except Exception as e:

#         return {
#             "error": str(e)
#         }










# # FASTAPI
# app = FastAPI()

# # TOOL
# @tool
# def fetch_today_date_time() -> str:
#     """this is a tool to fetch current date and time"""
#     now = datetime.now()
#     return now.strftime("%Y-%m-%d %H:%M:%S")    



# # MODEL
# model = ChatGoogleGenerativeAI(
#     model="gemini-2.5-flash",
#     google_api_key=os.getenv("GOOGLE_API_KEY"),
#     convert_system_message_to_human=True
# )

# # AGENT
# agent = create_agent(
#     model=model,
#     tools=[fetch_today_date_time],
#     system_prompt="You are a helpful assistant."
# )



# # REDIS MEMORY
# def get_session_history(session_id: str):

#     return RedisChatMessageHistory(
#         session_id=session_id,
#         redis_url="redis://localhost:6380"
#     )

# # MEMORY WRAPPER
# chain_with_memory = RunnableWithMessageHistory(
#     agent,
#     get_session_history
# )

# # REQUEST MODEL
# class ChatRequest(BaseModel):
#     session_id: str
#     message: str

# # API
# @app.post("/chat")
# async def chat(request: ChatRequest):

#     try:

#         response = chain_with_memory.invoke(

#             [
#                 HumanMessage(content=request.message)
#             ],

#             config={
#                 "configurable": {
#                     "session_id": request.session_id
#                 }
#             }
#         )

#         return {
#             "response": response.content
#         }

#     except Exception as e:

#         return {
#             "error": str(e)
#         }







"""

import os
from dotenv import load_dotenv

from fastapi import FastAPI

from pydantic import BaseModel

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain.agents import create_agent
# temparily memory restart server chats history deleted
# from langchain_core.chat_history import InMemoryChatMessageHistory

# perment memory using redis
from langchain_redis import RedisChatMessageHistory

from langchain_core.runnables.history import RunnableWithMessageHistory

from langchain.tools import tool

load_dotenv()

# FASTAPI APP
app = FastAPI()

# TOOL
@tool
def get_weather(city: str) -> str:
    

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
    
    # new redis based memory store for perment chat history even if server restarts
    return RedisChatMessageHistory(
        session_id=session_id,
        redis_url="redis://localhost:6380"
    )
    
    # old in memory code temporary storeg
    # if session_id not in store:
    #     store[session_id] = InMemoryChatMessageHistory()
    # return store[session_id]

# MEMORY WRAPPER
# agent_with_memory = RunnableWithMessageHistory(
    agent,
    get_session_history,
    input_messages_key="messages"
# )


agent_with_memory = RunnableWithMessageHistory(
    agent,
    get_session_history,
    input_messages_key="messages",
    history_messages_key="history"
)



# REQUEST MODEL
class ChatRequest(BaseModel):
    session_id: str
    message: str

# API ROUTE
@app.post("/chat")
async def chat(request: ChatRequest):

    try:

        # RUN AGENT
        response = agent_with_memory.invoke(

            {
                "messages": [
                    {
                        "role": "user",
                        "content": request.message
                    }
                ],

                # IMPORTANT FOR MEMORY
                "history": []
            },

            config={
                "configurable": {
                    "session_id": request.session_id
                }
            }
        )

        # FINAL AI RESPONSE
        ai_response = response["messages"][-1].content

        # DEBUG MEMORY
        history = get_session_history(request.session_id)

        print("\n===== MEMORY =====")
        print(history.messages)
        print("==================\n")

        return {
            "response": ai_response
        }

    except Exception as e:

        return {
            "error": str(e)
        }
        
"""