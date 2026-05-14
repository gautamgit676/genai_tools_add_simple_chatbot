import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)


# ✅ Prompt with history support
""" system : system configration we add our need chat and respone like devloper , 
dataastructure , friend , selse man , delvery man """

prompt = ChatPromptTemplate.from_messages([
    # ("system", "You are a helpful assistant"),
    ("system", "You are talk like my girlfriend tolk romentic convertions and not answers of technikal got it"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

parser = StrOutputParser()

chain = prompt | model | parser

chat_historyss = []

print("Chatbot (type 'exit' to quit)\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    response = chain.invoke({
        "input": user_input,
        "chat_history": chat_historyss
    })

    print("AI:", response)

    chat_historyss.append(HumanMessage(content=user_input))
    chat_historyss.append(AIMessage(content=response))