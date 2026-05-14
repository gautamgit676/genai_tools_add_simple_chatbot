import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv

from langchain.agents import create_agent

from langchain_core.chat_history import InMemoryChatMessageHistory

from langchain_core.runnables.history import RunnableWithMessageHistory

from langchain.tools import tool

load_dotenv()


# TOOL
@tool
def get_weather(city: str) -> str:
    """
    Get weather of a city
    """

    return f"The weather in {city} is 32°C"


# MODEL
model = ChatGoogleGenerativeAI(
    model = "gemini-3-flash-preview",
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

# SESSION MEMORY FUNCTION
def get_session_history(session_id: str):

    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()

    return store[session_id]


# MODERN MEMORY WRAPPER
agent_with_memory = RunnableWithMessageHistory(
    agent,
    get_session_history,
    input_messages_key="messages"
)

print("Chatbot Started (type 'exit')\n")

while True:

    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    try:

        response = agent_with_memory.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": user_input
                    }
                ]
            },

            config={
                "configurable": {
                    "session_id": "user_1"
                }
            }
        )

        ai_response = response["messages"][-1].content

        print("\nAI:", ai_response, "\n")

    except Exception as e:
        print("ERROR:", str(e))






# # old version without  agent and tool, just to test memory
# import os
# from dotenv import load_dotenv

# from langchain_google_genai import ChatGoogleGenerativeAI

# from langchain.agents import initialize_agent
# from langchain.agents import AgentType

# from langchain.memory import ConversationBufferWindowMemory

# from langchain.tools import tool

# load_dotenv()

# # TOOL
# @tool
# def get_weather(city: str) -> str:
#     """
#     Get weather of a city
#     """

#     return f"The weather in {city} is 32°C"


# MODEL
# model = ChatGoogleGenerativeAI(
#     model = "gemini-3-flash-preview",
#     google_api_key=os.getenv("GOOGLE_API_KEY"),
#     convert_system_message_to_human=True
# )

# # MEMORY
# memory = ConversationBufferWindowMemory(
#     k=5,
#     memory_key="chat_history",
#     return_messages=True
# )

# # AGENT
# agent = initialize_agent(
#     tools=[get_weather],
#     llm=model,
#     agent=AgentType.CHAT_CONVERSATIONAL_REACT_DESCRIPTION,
#     memory=memory,
#     verbose=True
# )

# print("Chatbot Started (type 'exit')\n")

# # LOOP
# while True:

#     user_input = input("You: ")

#     if user_input.lower() == "exit":
#         break

#     try:

#         response = agent.invoke({
#             "input": user_input
#         })

#         print("\nAI:", response["output"], "\n")

#     except Exception as e:
#         print("ERROR:", str(e))