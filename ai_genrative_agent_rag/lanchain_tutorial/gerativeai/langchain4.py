
# cerate multiple tools and add in agent important 

import langchain
print(langchain.__version__)
import os 
from dotenv import load_dotenv
load_dotenv()
from langchain_tavily import TavilySearch # use for search latest information from internet

os.environ['GOOGLE_API_KEY'] = os.getenv('GOOGLE_API_KEY')
os.environ['TAVILY_API_KEY'] = os.getenv('TAVILY_API_KEY')
print(os.getenv('GOOGLE_API_KEY'))


# ####genrate ai application   gemini key 
from langchain_google_genai import ChatGoogleGenerativeAI


model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

# ####this hole paragraph show when genrate 

# #response = model.invoke("what is python in single line ")
# response = model.invoke("today wethers in ahemedabad use externul tools help ")
# = model.invoke("today wethers in ahemedabad use externul tools help ")
# print(response.content)


from langchain.tools import tool



# @tool
# def extool(query: str) -> str:
#     """Search latest information from internet"""

#     tool_search = TavilySearch(
#         max_results=5,
#         topic="general",
#     )

#     result = tool_search.invoke(query)

#     return str(result)

tool_search = TavilySearch(
    max_results=5,
    topic="general",
    
    )

# responce = tool.invoke('today news in gujarat')
# print(responce['results'])



# second tool for sum 
@tool("calculator", description="Performs arithmetic calculations. Use this for any math problems.")
def calc(expression: str) -> str:
    """Evaluate mathematical expressions."""
    return str(eval(expression))


# -=--=-=-=-=-=-= ceratea agent 
from langchain.agents import create_agent

agent = create_agent(model=model ,tools = [tool_search , calc])

user_inputs = "today news in gujarat and do calculate of 5 + 500 "

for step in  agent.stream({"messages":user_inputs },stream_mode="values"):
    
    a = step['messages'][-1].pretty_print()
    
    print(a)
    