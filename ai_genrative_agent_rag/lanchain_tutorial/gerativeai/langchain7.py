#  ceate using langraph checkpoint memory and google gemini model
# use for store context and create agent for multiple
# user and store context in memory and use that context for next question answer


import langchain
print(langchain.__version__)
import os 
from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver # use for context store

os.environ['GOOGLE_API_KEY'] = os.getenv('GOOGLE_API_KEY')
print(os.getenv('GOOGLE_API_KEY'))


# ####genrate ai application   gemini key 
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite") # use for context store

agent = create_agent(model=model, checkpointer=InMemorySaver())

# Thread/session ID
# create a thread/session and add some messages to the thread firest demo

config = {
    "configurable": {
        "thread_id": "user-1"
    }
}

from langchain.messages import SystemMessage , HumanMessage , AIMessage
repo = agent.invoke({'messages':[HumanMessage(content="my name is gautam")]}, config=config)
# response = model.invoke("dangal movie totle collection  ")
repo = agent.invoke({'messages':[HumanMessage(content="what is my name?")]}, config=config)
print(repo['messages'][-1].content)

# create a thread/session and add some messages to the thread second demo
# Thread/session ID
config2 = {
    "configurable": {
        "thread_id": "user-2"
    }
}

repo2 = agent.invoke({'messages':[HumanMessage(content="what is python? one line answers")]}, config=config2)
print(repo2['messages'][-1].content)
repo2 = agent.invoke({'messages':[HumanMessage(content="did you know my previous message?")]}, config=config2)
print(repo2['messages'][-1].content)
