import langchain
print(langchain.__version__)
import os 
from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI



os.environ['GOOGLE_API_KEY'] = os.getenv('GOOGLE_API_KEY')
print(os.getenv('GOOGLE_API_KEY'))

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")


# response = model.invoke("what is python in single line ")
# response = model.invoke("today wethers in ahemedabad use externul tools help ")
# print({'AI' : response.content})

from langchain.messages import SystemMessage , HumanMessage , AIMessage


message = [
    SystemMessage("you are python devloper "),
    HumanMessage("what is php in simple way ?")
]

res = model.invoke(message)
print(res.content)
print(res.usage_metadata) # traking token how much useed
