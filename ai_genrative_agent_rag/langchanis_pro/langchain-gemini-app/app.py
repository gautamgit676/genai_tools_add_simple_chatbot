import os
from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser

# Load API key
load_dotenv()
""" in this simple use langchain and make simple chatbot """

print(os.getenv("GOOGLE_API_KEY"))

while True:
    # Create model
    model = ChatGoogleGenerativeAI(
        model="gemini-3-flash-preview",
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )

    # Create prompt
    prompt = ChatPromptTemplate.from_template(
        "Explain {topic} in simple words with example"
    )

    # Output parser
    parser = StrOutputParser()

    # Create chain (NEW STYLE)// importent part
    'User Input → Prompt → Model → Output Parser → Final Answer '
    chain = prompt | model | parser


    # Run
    topic = input("Enter a topic: ")
    result = chain.invoke({"topic": topic})

    print("\nResult:\n")
    print(result)



"""
{topic}
   ↓
Prompt Template
   ↓
Gemini Model
   ↓
Output Parser
   ↓
Final Text Output
"""