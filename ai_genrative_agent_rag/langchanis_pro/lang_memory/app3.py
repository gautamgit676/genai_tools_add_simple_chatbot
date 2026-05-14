import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain.memory import ConversationBufferMemory
from langchain.memory import ConversationBufferWindowMemory
# from langchain_community.memory import ConversationBufferMemory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# ✅ Model
model = ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    convert_system_message_to_human=True
)

# ✅ Memory (AUTO chat history)
# memory = ConversationBufferMemory(return_messages=True)
# memory = ConversationBufferMemory(
#     memory_key="chat_history",
#     return_messages=True
# )

memory = ConversationBufferWindowMemory(
    k=5,# only last 5 interactions
    memory_key="chat_history",
    return_messages=True
)

# ✅ Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

# ✅ Parser
parser = StrOutputParser()

# ✅ Chain
chain = prompt | model | parser

print("Chatbot (type 'exit' to quit)\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    # ✅ Load memory
    chat_history = memory.load_memory_variables({})["chat_history"]

    # ✅ Run chain user send inputs like querys 
    response = chain.invoke({
        "input": user_input,
        "chat_history": chat_history
    })

    print("AI:", response)

    # ✅ Save memory automatically
    memory.save_context(
        {"input": user_input},
        {"output": response}
    )