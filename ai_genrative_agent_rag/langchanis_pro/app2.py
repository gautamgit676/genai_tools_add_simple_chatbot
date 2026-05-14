import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate



load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3-flash-preview",
                                google_api_key=os.getenv("GOOGLE_API_KEY"))

chat_history = []

print("Simple AI Chatbot (type 'exit' to quit)\n")

while True:
    user_input = input("You: ")
    
    if user_input.lower() == "exit":
        break

    chat_history.append(HumanMessage(content=user_input))

    response = model.invoke(chat_history)

    print("AI:", response.text)

    chat_history.append(response)